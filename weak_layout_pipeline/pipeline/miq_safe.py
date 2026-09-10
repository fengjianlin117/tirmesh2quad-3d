"""``miq-safe-coarse-layout`` 方法：macro-arc 候选 + 解析 probe + 保守准入。

这是待办 §阶段5 的入口雏形，但它承载阶段 1 与阶段 3 的机制。**它不替换旧的
Joint Pipeline**（待办 §阶段0 要求「保留当前 Joint Pipeline，增加新 method/mode，
不直接覆盖旧算法」）——旧路径仍是默认，只有显式 `--method miq-safe-coarse-layout`
时才走这里。

数据流：

```text
atomic graph (sparse)
  -> macro_candidates.aggregate_macro_arcs        # 阶段1：合并成宏观结构线
  -> compute_arc_evidence                         # 复用现有证据（priority/utility/state）
  -> run_miq_probe (baseline, --solve)            # 拿 x0 / H / A0 / c0
  -> run_miq_probe (每个 macro 弧一次，不带 --solve)  # 拿该弧的 hard-feature 约束行
  -> admission.admit                              # 阶段3：顺序保守准入
  -> selection dict（与 select_arcs 同形，可直接喂给现有后端/评估）
```

阶段 2 已核实：不同候选 dump 的 baseline 约束行 / ``Fcut`` / ``Vcut`` / 系统尺寸
逐位相同，所以可以跨 dump 叠加约束行——**每个候选只需一次 probe**，准入是 O(N)。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.pipeline.mesh import Mesh
from weak_layout_pipeline.structural_lines.admission import (
    AdmissionConfig,
    Candidate,
    ProbeDump,
    admit,
    assert_pool_compatible,
    detect_cycles,
)
from weak_layout_pipeline.structural_lines.evidence import (
    arc_edges,
    compute_arc_evidence,
)
from weak_layout_pipeline.structural_lines.macro_candidates import (
    MacroConfig,
    aggregate_macro_arcs,
)
from weak_layout_pipeline.structural_lines.selection import arc_utility


@dataclass(frozen=True)
class UtilityWeights:
    """Subset of ``JointConfig`` that :func:`arc_utility` reads.

    Duplicated here (same defaults) so this module does not import ``joint``,
    which would be circular — ``joint`` imports this module.
    """

    lambda_persistence: float = 0.35
    lambda_field: float = 0.75
    lambda_realizability: float = 0.85


@dataclass(frozen=True)
class MiqSafeConfig:
    """Knobs of the new method; admission thresholds live in AdmissionConfig."""

    macro: MacroConfig = dataclass_field(default_factory=MacroConfig)
    admission: AdmissionConfig = dataclass_field(default_factory=AdmissionConfig)
    utility: UtilityWeights = dataclass_field(default_factory=UtilityWeights)
    uniform_density_value: float = 1.0


def _write_density(path: Path, face_count: int, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.full(face_count, float(value)), fmt="%.17g")


def _write_hard_edges(path: Path, edges: Sequence[Sequence[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for u, v in sorted({(int(e[0]), int(e[1])) for e in edges}):
            stream.write(f"{u} {v}\n")


def _run_probe(
    *, probe: str | Path, mesh_path: Path, pd1: Path, pd2: Path, density: Path,
    prefix: Path, gsize: float, hard_edges: Path | None, solve: bool, timeout: int,
) -> dict[str, Any]:
    argv = [
        str(probe), str(mesh_path), str(pd1), str(pd2), str(density),
        str(prefix), f"{float(gsize):.17g}",
    ]
    if hard_edges is not None:
        argv.append(str(hard_edges))
    if solve:
        argv.append("--solve")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
    )
    return {
        "argv": argv,
        "returncode": process.returncode,
        "stdout": process.stdout[-4000:],
        "stderr": process.stderr[-4000:],
    }


def make_probe_runner(
    *,
    probe_executable: str | Path,
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    gsize: float,
    timeout_seconds: int = 900,
) -> Any:
    """Return a ``run_probe(density=, prefix=, hard_edges=, solve=)`` callable.

    Injected into :func:`weak_layout_pipeline.size_field.reconciled.reconcile_size_field`
    so that module stays free of subprocess plumbing (and stays testable).
    """

    def run_probe(
        *, density: Path, prefix: Path, hard_edges: Path | None, solve: bool
    ) -> dict[str, Any]:
        return _run_probe(
            probe=probe_executable,
            mesh_path=mesh_path,
            pd1=pd1_path,
            pd2=pd2_path,
            density=density,
            prefix=prefix,
            gsize=gsize,
            hard_edges=hard_edges,
            solve=solve,
            timeout=timeout_seconds,
        )

    return run_probe


def select_miq_safe_arcs(
    *,
    mesh: Mesh,
    field: Any,
    graph: Mapping[str, Any],
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    gsize: float,
    probe_executable: str | Path,
    work_dir: Path,
    config: MiqSafeConfig | None = None,
    timeout_seconds: int = 900,
) -> dict[str, Any]:
    """Return a ``select_arcs``-shaped selection plus a full audit record."""

    settings = config or MiqSafeConfig()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    # --- 阶段1：macro-arc 聚合 -------------------------------------------------
    macro_graph = aggregate_macro_arcs(
        vertices, faces, graph, field=field, config=settings.macro
    )
    (work / "macro_candidates.json").write_text(
        json.dumps(
            {k: v for k, v in macro_graph.items() if k != "arcs"},
            indent=2, sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # --- 复用现有证据（priority / utility / state） ----------------------------
    evidence = compute_arc_evidence(mesh, field, macro_graph)
    ranking = {
        str(row["arc_id"]): {
            "priority": float(row.get("priority", 0.0)),
            "utility": float(arc_utility(row, settings.utility)),
        }
        for row in evidence.get("arcs", ())
    }

    # --- 阶段2/3：probe + 保守准入 --------------------------------------------
    density = work / "uniform_density.txt"
    _write_density(density, mesh.face_count, settings.uniform_density_value)
    dump_dir = work / "probe_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)

    baseline = _run_probe(
        probe=probe_executable, mesh_path=mesh_path, pd1=pd1_path, pd2=pd2_path,
        density=density, prefix=dump_dir / "base", gsize=gsize,
        hard_edges=None, solve=True, timeout=timeout_seconds,
    )
    if baseline["returncode"] != 0:
        raise RuntimeError(f"baseline probe failed: {baseline['stderr']}")

    candidates: list[Candidate] = []
    probe_calls: list[dict[str, Any]] = []
    for row in macro_graph.get("arcs", ()):
        identifier = str(row["arc_id"])
        edges = arc_edges(row)
        if not edges:
            continue
        hard_edges = work / "probe_hard_edges" / f"{identifier}.txt"
        _write_hard_edges(hard_edges, edges)
        dump = _run_probe(
            probe=probe_executable, mesh_path=mesh_path, pd1=pd1_path, pd2=pd2_path,
            density=density, prefix=dump_dir / identifier, gsize=gsize,
            hard_edges=hard_edges, solve=False, timeout=timeout_seconds,
        )
        probe_calls.append({"arc_id": identifier, "returncode": dump["returncode"]})
        if dump["returncode"] != 0:
            continue
        size_path = dump_dir / f"{identifier}_sizes.tsv"
        if not size_path.is_file():
            continue
        d = ProbeDump(dump_dir / identifier)
        n_base = d.baseline_constraint_rows
        meta = ranking.get(identifier, {"priority": 0.0, "utility": 0.0})
        candidates.append(
            Candidate(
                arc_id=identifier,
                rows=d.A[n_base:],
                rhs=np.asarray(d.c[n_base:], dtype=float),
                priority=float(meta["priority"]),
                utility=float(meta["utility"]),
                mesh_edges=list(edges),
            )
        )

    base_dump = ProbeDump(dump_dir / "base")
    compatible = bool(candidates)
    compatibility_error = ""
    if compatible:
        try:
            assert_pool_compatible(base_dump, candidates)
        except ValueError as exc:
            compatible = False
            compatibility_error = str(exc)

    if compatible:
        admission = admit(base_dump, candidates, config=settings.admission)
    else:
        admission = {
            "schema_version": "weak-layout.arc-admission.v1",
            "selected_arc_ids": [],
            "selected_count": 0,
            "rejected": [],
            "sequence": [],
            "skipped_reason": compatibility_error or "no probed candidates",
        }

    admitted = set(admission.get("selected_arc_ids", ()))
    by_id = {str(row["arc_id"]): row for row in evidence.get("arcs", ())}
    selected_rows = [
        by_id[identifier] for identifier in admission.get("selected_arc_ids", ())
        if identifier in by_id
    ]
    for row in selected_rows:
        row["state"] = "optional"
    hard_edges = sorted(
        {
            (int(e[0]), int(e[1]))
            for row in selected_rows
            for e in row["arc"].get("mesh_edges", ())
        }
    )
    cycles = detect_cycles([row["arc"] for row in selected_rows])
    selection = {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": "miq_safe_coarse_layout",
        "method": "miq-safe-coarse-layout",
        "whole_arc_only": True,
        "backend_semantics": "only admitted macro arcs are hard features",
        "selected_arc_count": len(selected_rows),
        "selected_mandatory_count": sum(
            row["state"] == "mandatory" for row in selected_rows
        ),
        "selected_optional_count": len(selected_rows),
        "selected_arc_ids": [str(row["arc_id"]) for row in selected_rows],
        "selected_arcs": selected_rows,
        "hard_edges": [list(edge) for edge in hard_edges],
        "topology": {
            "edge_count": len(hard_edges),
            "cycle_count": len(cycles),
        },
        "rejected": admission.get("rejected", []),
        "warnings": [],
        "admission": admission,
    }
    audit = {
        "schema_version": "weak-layout.miq-safe-selection.v1",
        "macro": {k: v for k, v in macro_graph.items() if k != "arcs"},
        "probe_calls": probe_calls,
        "baseline_probe_stdout": baseline["stdout"][-2000:],
        "candidates_probed": len(candidates),
        "pool_compatible": compatible,
        "pool_compatibility_error": compatibility_error,
        "admission": admission,
        "selected_arc_ids": selection["selected_arc_ids"],
        "probe_executable": {
            "path": str(Path(probe_executable).resolve()),
            "sha256": sha256(probe_executable),
        },
    }
    (work / "miq_safe_selection.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"selection": selection, "audit": audit, "macro_graph": macro_graph}
