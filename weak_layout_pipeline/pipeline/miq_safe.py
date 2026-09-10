"""``miq-safe-coarse-layout`` 方法：macro-arc 候选 + oracle 试跑准入。

这是待办 §阶段5 的入口雏形，但它承载阶段 1 与阶段 3 的机制。**它不替换旧的
Joint Pipeline**（待办 §阶段0 要求「保留当前 Joint Pipeline，增加新 method/mode，
不直接覆盖旧算法」）——旧路径仍是默认，只有显式 `--method miq-safe-coarse-layout`
时才走这里。

数据流：

```text
atomic graph (sparse)
  -> macro_candidates.aggregate_macro_arcs         # 阶段1：合并成宏观结构线
  -> compute_arc_evidence                          # 复用现有 priority/utility/state
  -> 对每个候选集合跑一次真实 MIQ+QEx 试跑          # 判据：quad 质量层
  -> admission.admit_oracle                        # 阶段3：顺序保守准入
  -> selection dict（与 select_arcs 同形，可直接喂给现有后端/评估）
```

**为什么判据是 oracle 而不是解析**：判据探索（`research_runs/pilot/判据探索.md`）
实测表明失败**不在 UV 层**——`quality.scaled_jacobian_min` 是四边形网格在 3D 下的
几何形状指标（反向/蝴蝶结 quad），而这些失败案例的 UV 参数化是干净的。因此基于 UV
的解析判据（ρ、修正端点退化、near-zero UV、mismatch 环闭合）全都看不见它，
只有「真实试跑 + quad 质量层相对退化」能对准真实求解器。代价是 **O(N) 次 MIQ+QEx**。

解析路径仍保留在 :mod:`weak_layout_pipeline.structural_lines.admission` 的 ``admit``
与 :mod:`weak_layout_pipeline.structural_lines.miq_certificate`，供消融对照调用。
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.pipeline.mesh import Mesh
from weak_layout_pipeline.structural_lines.admission import (
    AdmissionConfig,
    OracleAdmissionConfig,
    admit_oracle,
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
    oracle_admission: OracleAdmissionConfig = dataclass_field(
        default_factory=OracleAdmissionConfig
    )
    utility: UtilityWeights = dataclass_field(default_factory=UtilityWeights)
    uniform_density_value: float = 1.0

    # ---- 分层策略（成本控制）------------------------------------------------
    # oracle 准入是 O(N) 次 MIQ+QEx。实测成本**不是面数的干净函数**：
    # model2（11,244 面）1.2s vs model7（10,066 面）14.6s，同规模差 12 倍；
    # model3（33,862 面）的瓶颈是 QEx（>240s）而不是 MIQ。
    # 所以不能用「面数 → 成本」的公式，必须**用 baseline 试跑实测本次成本**
    # （那个试跑本来就要跑），再据此决定这一轮负担得起多少个候选。
    trial_budget_seconds: float = 600.0
    trial_overhead_factor: float = 1.15  # 带 hard feature 的试跑比 baseline 略贵
    min_candidates: int = 4              # 至少试这几条，否则判据没有选择空间
    max_candidates: int = 24             # 与 macro 候选池上限一致
    on_out_of_domain: str = "empty"      # "empty" = 返回空集（退化为仅用 baseline）


def affordable_pool_cap(
    *,
    baseline_seconds: float,
    settings: "MiqSafeConfig",
    pool_size: int,
) -> tuple[int, dict[str, Any]]:
    """由**实测的** baseline 试跑耗时决定这一轮负担得起多少候选。

    不用「面数 → 成本」的公式：实测同一量级的面数成本可差 12 倍
    （model2 11,244 面 1.2s vs model7 10,066 面 14.6s），且 model3 的瓶颈是 QEx
    而非 MIQ。所以只用本次真实测到的 baseline 耗时外推。

    连一次试跑都超预算时返回 ``cap = 0`` 并标 ``out_of_domain``——判据无法评估，
    此时不假装有判据。
    """

    per_trial = max(float(baseline_seconds) * settings.trial_overhead_factor, 1e-9)
    affordable = int(settings.trial_budget_seconds / per_trial)
    out_of_domain = float(baseline_seconds) > settings.trial_budget_seconds
    if out_of_domain:
        cap = 0
    else:
        # min_candidates 是「预算够时不要卡得比这更少」的下限，但它**绝不能超过
        # 真实池子大小**（否则报告的 cap 与实际候选数不符）。
        budget_cap = min(int(settings.max_candidates), affordable, int(pool_size))
        floor = min(int(settings.min_candidates), int(pool_size))
        cap = max(floor, budget_cap)
    return cap, {
        "baseline_seconds": round(float(baseline_seconds), 4),
        "per_trial_seconds_estimate": round(per_trial, 4),
        "trial_budget_seconds": settings.trial_budget_seconds,
        "trial_overhead_factor": settings.trial_overhead_factor,
        "affordable_trials": affordable,
        "pool_cap": cap,
        "out_of_domain": out_of_domain,
        "ranked_pool_size": int(pool_size),
        "tier1_pruned": max(0, int(pool_size) - cap),
    }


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


def make_trial_runner(
    *,
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    field: Any,
    mesh: Mesh,
    h0: float,
    gsize: float,
    miq_executable: str | Path,
    qex_executable: str | Path,
    output_dir: Path,
    timeout_seconds: int = 900,
    prefix: str = "trial",
    arc_edges: Mapping[str, Any] | None = None,
    arc_ids: Sequence[str] = (),
) -> Any:
    """Return ``run_trial(density) -> trial record`` for arbitrary densities.

    The hard-feature set is bound up front (``arc_edges`` / ``arc_ids``), so the
    returned callable matches what
    :func:`weak_layout_pipeline.size_field.reconciled.reconcile_size_field`
    expects. Injected so the reconciliation uses the *same* judging code path as
    admission (阶段 4 与阶段 3 判据不分叉).
    """

    from weak_layout_pipeline.pipeline.attempts import run_attempt

    state = {"n": 0}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bound_edges = dict(arc_edges or {})
    bound_ids = list(arc_ids)

    def run_trial(density: np.ndarray) -> dict[str, Any]:
        state["n"] += 1
        density_dir = output_dir / f"density_{state['n']:03d}"
        density_dir.mkdir(parents=True, exist_ok=True)
        rho = np.asarray(density, dtype=float)
        np.savetxt(density_dir / "face_density.txt", rho, fmt="%.17g")
        selection = _oracle_selection(bound_ids, bound_edges)
        attempt = run_attempt(
            name=f"{prefix}_{state['n']:03d}",
            output=output_dir,
            mesh_path=Path(mesh_path),
            pd1_path=Path(pd1_path),
            pd2_path=Path(pd2_path),
            field=field,
            selection=selection,
            size_result={"directory": density_dir, "rho": rho, "size": rho * h0},
            h0=h0,
            gsize=float(gsize),
            miq_executable=miq_executable,
            qex_executable=qex_executable,
            timeout_seconds=timeout_seconds,
        )
        return _trial_record(attempt)

    return run_trial


def _executable_record(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.is_file():
        return {"path": str(resolved), "missing": True}
    return {"path": str(resolved.resolve()), "sha256": sha256(resolved)}


def _trial_record(attempt: Mapping[str, Any]) -> dict[str, Any]:
    """Quad-level quality of one real MIQ+QEx attempt."""

    evaluation = attempt.get("evaluation") or {}
    quality = evaluation.get("quality") or {}
    return {
        "miq_returncode": attempt["backend"]["miq"]["returncode"],
        "qex_returncode": attempt["backend"]["qex"].get("returncode"),
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "failure_categories": list(evaluation.get("failure_categories", ())),
    }


def _oracle_selection(arc_ids: Sequence[str], arc_edges: Mapping[str, Sequence]) -> dict:
    hard = sorted(
        {(int(e[0]), int(e[1])) for a in arc_ids for e in arc_edges.get(a, ())}
    )
    return {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": "miq_safe_oracle_trial",
        "whole_arc_only": True,
        "backend_semantics": "trial arcs are hard features",
        "selected_arc_count": len(arc_ids),
        "selected_arc_ids": list(arc_ids),
        "selected_arcs": [
            {
                "arc": {"arc_id": a,
                        "mesh_edges": [list(e) for e in arc_edges.get(a, ())]},
                "state": "optional",
            }
            for a in arc_ids
        ],
        "hard_edges": [list(e) for e in hard],
        "rejected": [],
        "warnings": [],
    }


def select_miq_safe_arcs(
    *,
    mesh: Mesh,
    field: Any,
    graph: Mapping[str, Any],
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    gsize: float,
    work_dir: Path,
    h0: float,
    miq_executable: str | Path | None = None,
    qex_executable: str | Path | None = None,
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

    # --- 阶段2/3：准入 --------------------------------------------------------
    # run_backend 固定读 <size_result.directory>/face_density.txt，所以放进独立目录。
    uniform_dir = work / "uniform_density"
    uniform_dir.mkdir(parents=True, exist_ok=True)
    density = uniform_dir / "face_density.txt"
    _write_density(density, mesh.face_count, settings.uniform_density_value)
    probe_calls: list[dict[str, Any]] = []

    arc_edges_by_id = {
        str(row["arc_id"]): arc_edges(row) for row in macro_graph.get("arcs", ())
    }
    ranked_ids = [
        str(row["arc_id"])
        for row in sorted(
            evidence.get("arcs", ()),
            key=lambda r: (
                -float(r.get("priority", 0.0)),
                -float(ranking.get(str(r["arc_id"]), {}).get("utility", 0.0)),
                str(r["arc_id"]),
            ),
        )
        if str(row["arc_id"]) in arc_edges_by_id
    ]

    # 判据探索（research_runs/pilot/判据探索.md）证明基于 UV 的解析判据全部失效
    # ——失败在 quad 层不在 UV 层；有效判据是对每个候选集合跑一次真实 MIQ+QEx，
    # 用 quad 质量指标相对成功 baseline 判退化。解析路径仍可在
    # ``structural_lines/admission.py::admit`` 中单独调用（消融对照用）。
    from weak_layout_pipeline.pipeline.attempts import run_attempt

    if miq_executable is None or qex_executable is None:
        raise ValueError("miq-safe-coarse-layout requires miq and qex executables")
    if h0 is None or not math.isfinite(h0) or h0 <= 0.0:
        raise ValueError("miq-safe-coarse-layout requires a positive finite h0")

    trial_dir = work / "oracle_trials"
    trial_dir.mkdir(parents=True, exist_ok=True)

    def _common() -> dict[str, Any]:
        rho = np.full(mesh.face_count, settings.uniform_density_value)
        return {
            "mesh_path": Path(mesh_path),
            "pd1_path": Path(pd1_path),
            "pd2_path": Path(pd2_path),
            "field": field,
            "size_result": {"directory": uniform_dir, "rho": rho, "size": rho * h0},
            "h0": h0,
            "gsize": float(gsize),
            "miq_executable": miq_executable,
            "qex_executable": qex_executable,
            "timeout_seconds": timeout_seconds,
        }

    counter = {"n": 0, "seconds": 0.0}

    def run_trial(arc_ids: Sequence[str]) -> dict[str, Any]:
        counter["n"] += 1
        started = time.perf_counter()
        attempt = run_attempt(
            name=f"oracle_{counter['n']:03d}",
            output=trial_dir,
            selection=_oracle_selection(arc_ids, arc_edges_by_id),
            **_common(),
        )
        elapsed = time.perf_counter() - started
        counter["seconds"] += elapsed
        record = _trial_record(attempt)
        record["seconds"] = round(elapsed, 4)
        probe_calls.append(
            {"trial": counter["n"], "arcs": list(arc_ids),
             "scaled_jacobian_min": record["scaled_jacobian_min"],
             "seconds": record["seconds"]}
        )
        return record

    baseline_trial = run_trial([])

    # --- 分层：用实测的 baseline 成本决定这一轮负担得起多少候选 ---------------
    pool_cap, layered = affordable_pool_cap(
        baseline_seconds=float(counter["seconds"]),
        settings=settings,
        pool_size=len(ranked_ids),
    )
    out_of_domain = bool(layered["out_of_domain"])

    if out_of_domain:
        cap = 0
    else:
        # min_candidates 是「预算够时不要卡得比这更少」的下限，但它**绝不能超过
        # 真实池子大小**（否则报告的 cap 与实际候选数不符）。
        budget_cap = min(int(settings.max_candidates), affordable, int(pool_size))
        floor = min(int(settings.min_candidates), int(pool_size))
        cap = max(floor, budget_cap)
    return cap, {
        "baseline_seconds": round(float(baseline_seconds), 4),
        "per_trial_seconds_estimate": round(per_trial, 4),
        "trial_budget_seconds": settings.trial_budget_seconds,
        "trial_overhead_factor": settings.trial_overhead_factor,
        "affordable_trials": affordable,
        "pool_cap": cap,
        "out_of_domain": out_of_domain,
        "ranked_pool_size": int(pool_size),
        "tier1_pruned": max(0, int(pool_size) - cap),
    }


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


def make_trial_runner(
    *,
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    field: Any,
    mesh: Mesh,
    h0: float,
    gsize: float,
    miq_executable: str | Path,
    qex_executable: str | Path,
    output_dir: Path,
    timeout_seconds: int = 900,
    prefix: str = "trial",
    arc_edges: Mapping[str, Any] | None = None,
    arc_ids: Sequence[str] = (),
) -> Any:
    """Return ``run_trial(density) -> trial record`` for arbitrary densities.

    The hard-feature set is bound up front (``arc_edges`` / ``arc_ids``), so the
    returned callable matches what
    :func:`weak_layout_pipeline.size_field.reconciled.reconcile_size_field`
    expects. Injected so the reconciliation uses the *same* judging code path as
    admission (阶段 4 与阶段 3 判据不分叉).
    """

    from weak_layout_pipeline.pipeline.attempts import run_attempt

    state = {"n": 0}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bound_edges = dict(arc_edges or {})
    bound_ids = list(arc_ids)

    def run_trial(density: np.ndarray) -> dict[str, Any]:
        state["n"] += 1
        density_dir = output_dir / f"density_{state['n']:03d}"
        density_dir.mkdir(parents=True, exist_ok=True)
        rho = np.asarray(density, dtype=float)
        np.savetxt(density_dir / "face_density.txt", rho, fmt="%.17g")
        selection = _oracle_selection(bound_ids, bound_edges)
        attempt = run_attempt(
            name=f"{prefix}_{state['n']:03d}",
            output=output_dir,
            mesh_path=Path(mesh_path),
            pd1_path=Path(pd1_path),
            pd2_path=Path(pd2_path),
            field=field,
            selection=selection,
            size_result={"directory": density_dir, "rho": rho, "size": rho * h0},
            h0=h0,
            gsize=float(gsize),
            miq_executable=miq_executable,
            qex_executable=qex_executable,
            timeout_seconds=timeout_seconds,
        )
        return _trial_record(attempt)

    return run_trial


def _executable_record(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.is_file():
        return {"path": str(resolved), "missing": True}
    return {"path": str(resolved.resolve()), "sha256": sha256(resolved)}


def _trial_record(attempt: Mapping[str, Any]) -> dict[str, Any]:
    """Quad-level quality of one real MIQ+QEx attempt."""

    evaluation = attempt.get("evaluation") or {}
    quality = evaluation.get("quality") or {}
    return {
        "miq_returncode": attempt["backend"]["miq"]["returncode"],
        "qex_returncode": attempt["backend"]["qex"].get("returncode"),
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "failure_categories": list(evaluation.get("failure_categories", ())),
    }


def _oracle_selection(arc_ids: Sequence[str], arc_edges: Mapping[str, Sequence]) -> dict:
    hard = sorted(
        {(int(e[0]), int(e[1])) for a in arc_ids for e in arc_edges.get(a, ())}
    )
    return {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": "miq_safe_oracle_trial",
        "whole_arc_only": True,
        "backend_semantics": "trial arcs are hard features",
        "selected_arc_count": len(arc_ids),
        "selected_arc_ids": list(arc_ids),
        "selected_arcs": [
            {
                "arc": {"arc_id": a,
                        "mesh_edges": [list(e) for e in arc_edges.get(a, ())]},
                "state": "optional",
            }
            for a in arc_ids
        ],
        "hard_edges": [list(e) for e in hard],
        "rejected": [],
        "warnings": [],
    }


def select_miq_safe_arcs(
    *,
    mesh: Mesh,
    field: Any,
    graph: Mapping[str, Any],
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    gsize: float,
    work_dir: Path,
    h0: float,
    miq_executable: str | Path | None = None,
    qex_executable: str | Path | None = None,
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

    # --- 阶段2/3：准入 --------------------------------------------------------
    # run_backend 固定读 <size_result.directory>/face_density.txt，所以放进独立目录。
    uniform_dir = work / "uniform_density"
    uniform_dir.mkdir(parents=True, exist_ok=True)
    density = uniform_dir / "face_density.txt"
    _write_density(density, mesh.face_count, settings.uniform_density_value)
    probe_calls: list[dict[str, Any]] = []

    arc_edges_by_id = {
        str(row["arc_id"]): arc_edges(row) for row in macro_graph.get("arcs", ())
    }
    ranked_ids = [
        str(row["arc_id"])
        for row in sorted(
            evidence.get("arcs", ()),
            key=lambda r: (
                -float(r.get("priority", 0.0)),
                -float(ranking.get(str(r["arc_id"]), {}).get("utility", 0.0)),
                str(r["arc_id"]),
            ),
        )
        if str(row["arc_id"]) in arc_edges_by_id
    ]

    # 判据探索（research_runs/pilot/判据探索.md）证明基于 UV 的解析判据全部失效
    # ——失败在 quad 层不在 UV 层；有效判据是对每个候选集合跑一次真实 MIQ+QEx，
    # 用 quad 质量指标相对成功 baseline 判退化。解析路径仍可在
    # ``structural_lines/admission.py::admit`` 中单独调用（消融对照用）。
    from weak_layout_pipeline.pipeline.attempts import run_attempt

    if miq_executable is None or qex_executable is None:
        raise ValueError("miq-safe-coarse-layout requires miq and qex executables")
    if h0 is None or not math.isfinite(h0) or h0 <= 0.0:
        raise ValueError("miq-safe-coarse-layout requires a positive finite h0")

    trial_dir = work / "oracle_trials"
    trial_dir.mkdir(parents=True, exist_ok=True)

    def _common() -> dict[str, Any]:
        rho = np.full(mesh.face_count, settings.uniform_density_value)
        return {
            "mesh_path": Path(mesh_path),
            "pd1_path": Path(pd1_path),
            "pd2_path": Path(pd2_path),
            "field": field,
            "size_result": {"directory": uniform_dir, "rho": rho, "size": rho * h0},
            "h0": h0,
            "gsize": float(gsize),
            "miq_executable": miq_executable,
            "qex_executable": qex_executable,
            "timeout_seconds": timeout_seconds,
        }

    counter = {"n": 0, "seconds": 0.0}

    def run_trial(arc_ids: Sequence[str]) -> dict[str, Any]:
        counter["n"] += 1
        started = time.perf_counter()
        attempt = run_attempt(
            name=f"oracle_{counter['n']:03d}",
            output=trial_dir,
            selection=_oracle_selection(arc_ids, arc_edges_by_id),
            **_common(),
        )
        elapsed = time.perf_counter() - started
        counter["seconds"] += elapsed
        record = _trial_record(attempt)
        record["seconds"] = round(elapsed, 4)
        probe_calls.append(
            {"trial": counter["n"], "arcs": list(arc_ids),
             "scaled_jacobian_min": record["scaled_jacobian_min"],
             "seconds": record["seconds"]}
        )
        return record

    baseline_trial = run_trial([])

    # --- 分层：用实测的 baseline 成本决定这一轮负担得起多少候选 ---------------
    baseline_seconds = float(counter["seconds"])
    per_trial = max(baseline_seconds * settings.trial_overhead_factor, 1e-6)
    affordable = int(settings.trial_budget_seconds / per_trial)
    if baseline_seconds > settings.trial_budget_seconds:
        # 连一次试跑都超预算 -> 判据无法评估，明确判为**域外**，不假装有判据
        out_of_domain = True
        pool_cap = 0
    else:
        out_of_domain = False
        pool_cap = max(
            settings.min_candidates,
            min(settings.max_candidates, affordable, len(ranked_ids)),
        )
    layered = {
        "baseline_seconds": round(baseline_seconds, 4),
        "per_trial_seconds_estimate": round(per_trial, 4),
        "trial_budget_seconds": settings.trial_budget_seconds,
        "affordable_trials": affordable,
        "pool_cap": pool_cap,
        "out_of_domain": out_of_domain,
        "ranked_pool_size": len(ranked_ids),
        "tier1_pruned": max(0, len(ranked_ids) - pool_cap),
    }

    if out_of_domain:
        admission = {
            "schema_version": "weak-layout.oracle-admission.v1",
            "admission_rule": "out of domain: baseline trial alone exceeds the budget",
            "selected_arc_ids": [],
            "selected_count": 0,
            "sequence": [],
            "rejected": [],
            "baseline": baseline_trial,
            "candidate_count": len(ranked_ids),
        }
    else:
        admission = admit_oracle(
            ranked_arc_ids=ranked_ids[:pool_cap],
        arc_edges=arc_edges_by_id,
        baseline_trial=baseline_trial,
            run_trial=run_trial,
            config=settings.oracle_admission,
        )
    audit_extra = {
        "criterion": "oracle",
        "baseline_trial": baseline_trial,
        "oracle_trials": len(probe_calls),
        "layered_cost_control": layered,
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
        **audit_extra,
        "macro": {k: v for k, v in macro_graph.items() if k != "arcs"},
        "ranked_arc_ids": ranked_ids,
        "trials": probe_calls,
        "admission": admission,
        "selected_arc_ids": selection["selected_arc_ids"],
        "miq_executable": _executable_record(miq_executable),
        "qex_executable": _executable_record(qex_executable),
    }
    (work / "miq_safe_selection.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"selection": selection, "audit": audit, "macro_graph": macro_graph}
