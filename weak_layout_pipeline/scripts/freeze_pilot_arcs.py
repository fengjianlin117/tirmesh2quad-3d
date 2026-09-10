#!/usr/bin/env python3
"""Freeze a deterministic pilot arc set and reproduce the helpful/harmful difference.

待办 §阶段0 要求「恢复或重新冻结一组 helpful arc 和 harmful arc」。历史 A3/A4 的
manifest 在服务器上且已不可得，也没有保留完整唯一的 Arc3/Arc4 ID 映射，因此这里
按待办给出的 fallback 走：**重新人工冻结**，并在报告里如实写明是重新冻结而非恢复。

本脚本对给定的 Ours 运行目录做三件事：

1. 从 atomic graph 里按确定性规则选出一小组候选弧（默认 8 条），冻结它们的
   稳定 ID、ordered vertices、mesh edges、几何证据与长度；
2. 对每条弧单独跑一次「无弧 baseline + 该弧作为唯一 hard feature」的 MIQ/QEx，
   与无弧 baseline 逐门对比，复现 helpful / harmful 差异；
3. 输出 arc 可视化、逐弧试验记录与全部输入/二进制哈希。

helpful / harmful 的判定口径（写死在本文件，可追溯）：

- ``backend_failure``：MIQ 或 QEx 返回非 0；
- ``harmful``：candidate 的 ``scaled_jacobian_min`` 相对成功 baseline 退化超过
  ``OracleAdmissionConfig.min_margin``（**与准入判据同一口径**），或引入了
  baseline 本来没有的失败门；
- ``helpful``：候选通过了 baseline 通过的全部门，且 ``planarity_p95`` 相对
  baseline 有 ``--improve-margin``（默认 5%）以上的改善；
- ``neutral``：其余。

Usage:
    python freeze_pilot_arcs.py \
        --ours /path/to/research_runs/<ours_run> \
        --out /path/to/research_runs/pilot_arcs \
        --gsize 30 \
        --miq /path/to/run_weak_layout_miq \
        --qex /path/to/run_qex_from_miq \
        [--graph /path/to/sparsified_structural_graph.json] \
        [--max-arcs 8] [--min-arc-edges 2] [--timeout 900] [--improve-margin 0.05]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.pipeline.attempts import run_attempt
from weak_layout_pipeline.pipeline.mesh import load_obj, triangle_geometry
from weak_layout_pipeline.structural_lines.admission import OracleAdmissionConfig


SCHEMA = "weak-layout.pilot-arcs.v1"
DEFAULT_GRAPH = "structural_graph/sparse/sparsified_structural_graph.json"
DEFAULT_FIELD = "structural_graph/field_adapter"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _uniform_size(directory: Path, face_count: int, h0: float) -> dict[str, Any]:
    """Frozen uniform size field: rho == 1, size == h0 (no resolution search)."""

    directory.mkdir(parents=True, exist_ok=True)
    rho = np.ones(face_count)
    size = np.full(face_count, h0)
    np.savetxt(directory / "face_density.txt", rho, fmt="%.15g")
    np.savetxt(directory / "face_size.txt", size, fmt="%.15g")
    return {"directory": directory, "rho": rho, "size": size, "h0": h0}


def _selection(stage: str, arcs: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Arc-selection shaped payload consumed by write_hard_edges / evaluate_run."""

    hard_edges = sorted(
        {
            (int(u), int(v))
            for arc in arcs
            for u, v in arc.get("mesh_edges", ())
        }
    )
    return {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": stage,
        "whole_arc_only": True,
        "backend_semantics": "only listed arcs are hard features",
        "selected_arc_count": len(arcs),
        "selected_arc_ids": [str(arc.get("arc_id", arc.get("id"))) for arc in arcs],
        "selected_arcs": [{"arc": dict(arc), "state": "optional"} for arc in arcs],
        "hard_edges": [list(edge) for edge in hard_edges],
        "rejected": [],
        "warnings": [],
    }


def _pilot_arcs(
    graph: Mapping[str, Any], max_arcs: int, min_edges: int
) -> list[dict[str, Any]]:
    """Deterministic pilot pick: longest arcs first, then confidence, then id."""

    usable = [
        dict(arc)
        for arc in graph.get("arcs", ())
        if len(arc.get("mesh_edges", ())) >= min_edges
    ]
    usable.sort(
        key=lambda arc: (
            -len(arc.get("mesh_edges", ())),
            -float(arc.get("confidence", 0.0)),
            str(arc.get("arc_id", arc.get("id", ""))),
        )
    )
    return usable[:max_arcs]


def _gate_summary(report: Mapping[str, Any] | None) -> dict[str, Any]:
    if report is None:
        return {"success": False, "failure_categories": ["missing_evaluation"]}
    quality = report.get("quality", {})
    uv = report.get("miq", {})
    return {
        "success": bool(report.get("success")),
        "failure_categories": list(report.get("failure_categories", ())),
        "gates": dict(report.get("gates", {})),
        "planarity_p95": quality.get("planarity_p95"),
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "near_zero_uv_faces": uv.get("near_zero_uv_faces"),
        "orientation_flips": uv.get("orientation_flips"),
    }


def _classify(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    margin: float,
    *,
    guard: str = "scaled_jacobian_min",
    guard_margin: float = OracleAdmissionConfig.min_margin,
) -> tuple[str, str]:
    """Label a single arc consistent with the admission criterion.

    与准入判据统一：**guard 指标（quad 质量层的 ``scaled_jacobian_min``）相对成功
    baseline 退化**即判 harmful。旧定义只看「是否引入新的失败门 + planarity 是否
    改善」，与准入判据矛盾——实测 ``geo-000000`` 按旧定义是 helpful，但按严格口径
    它把 ``sj_min`` 从 −0.0323 推到 −0.0433（退化）。
    """

    if candidate.get("backend_failure"):
        return "backend_failure", "MIQ or QEx returned non-zero"

    base_guard = baseline.get(guard)
    cand_guard = candidate.get(guard)
    if base_guard is not None and cand_guard is not None:
        if float(cand_guard) < float(base_guard) - float(guard_margin):
            return (
                "harmful",
                f"{guard} regressed: {float(cand_guard):+.5f} < "
                f"{float(base_guard):+.5f} − {guard_margin}",
            )

    base_passed = {name for name, ok in baseline["gates"].items() if ok}
    introduced = sorted(
        name
        for name, ok in candidate["gates"].items()
        if not ok and name in base_passed
    )
    if introduced:
        return "harmful", f"introduced failing gate(s): {', '.join(introduced)}"

    base_plan = baseline.get("planarity_p95")
    cand_plan = candidate.get("planarity_p95")
    if base_plan and cand_plan is not None:
        improvement = (float(base_plan) - float(cand_plan)) / float(base_plan)
        if improvement >= margin:
            return "helpful", f"planarity_p95 improved by {improvement:.1%}"
        return "neutral", f"planarity_p95 changed by {improvement:+.1%}"
    return "neutral", "no comparable planarity metric"


def _write_arc_visualization(path: Path, mesh, arcs: list[Mapping[str, Any]]) -> None:
    """Polyline OBJ (`v` + `l`) so each arc is visible against the input mesh."""

    lines = ["# pilot arcs; l = arc polyline (1-based vertex indices)\n"]
    for vertex in mesh.vertices:
        lines.append(f"v {vertex[0]:.15g} {vertex[1]:.15g} {vertex[2]:.15g}\n")
    for arc in arcs:
        vertices = [int(v) for v in arc.get("mesh_vertices", ())]
        if len(vertices) >= 2:
            lines.append("l " + " ".join(str(v + 1) for v in vertices) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def _hash_record(paths: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    record: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        resolved = Path(path)
        if not resolved.is_file():
            record[name] = {"path": str(resolved), "missing": True}
            continue
        record[name] = {
            "path": str(resolved.resolve()),
            "sha256": sha256(resolved),
            "bytes": resolved.stat().st_size,
        }
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gsize", type=float, required=True)
    parser.add_argument("--miq", type=Path, required=True)
    parser.add_argument("--qex", type=Path, required=True)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--max-arcs", type=int, default=8)
    parser.add_argument("--min-arc-edges", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--improve-margin", type=float, default=0.05)
    args = parser.parse_args()

    ours = args.ours.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"pilot output already exists: {out}")
    out.mkdir(parents=True)

    report_path = ours / "pipeline_report.json"
    if not report_path.is_file():
        print(f"missing Ours pipeline report: {report_path}", file=sys.stderr)
        return 2
    ours_report = json.loads(report_path.read_text(encoding="utf-8"))
    inputs = ours_report.get("inputs", {})

    mesh_path = (args.mesh or Path(str(inputs["mesh"]["path"]))).resolve()
    field_path = (args.field or Path(str(inputs["field"]["path"]))).resolve()
    graph_path = (args.graph or ours / DEFAULT_GRAPH).resolve()
    field_dir = ours / DEFAULT_FIELD
    pd1_path = field_dir / "PD1.txt"
    pd2_path = field_dir / "PD2.txt"
    for label, path in {
        "mesh": mesh_path,
        "field": field_path,
        "pd1": pd1_path,
        "pd2": pd2_path,
        "graph": graph_path,
    }.items():
        if not path.is_file():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    mesh = load_obj(mesh_path)
    _, areas, _ = triangle_geometry(mesh)
    h0 = math.sqrt(float(areas.sum()) / float(ours_report["config"]["target_quads"]))
    field = load_direction_field(mesh, pd1_path, pd2_path)

    size_dir = out / "size_field"
    size_result = _uniform_size(size_dir, mesh.face_count, h0)

    arcs = _pilot_arcs(graph, args.max_arcs, args.min_arc_edges)
    print(f"pilot arcs: {len(arcs)} selected from {len(graph.get('arcs', ()))} atomic arcs")
    _write_arc_visualization(out / "visualizations" / "pilot_arcs.obj", mesh, arcs)

    common = {
        "mesh_path": mesh_path,
        "pd1_path": pd1_path,
        "pd2_path": pd2_path,
        "field": field,
        "size_result": size_result,
        "h0": h0,
        "gsize": args.gsize,
        "miq_executable": args.miq,
        "qex_executable": args.qex,
        "timeout_seconds": args.timeout,
    }

    baseline_attempt = run_attempt(
        name="baseline_no_arc",
        output=out / "trials",
        selection=_selection("baseline", []),
        **common,
    )
    baseline = _gate_summary(baseline_attempt["evaluation"])
    baseline["backend_failure"] = not baseline_attempt["success"] and (
        baseline_attempt["evaluation"] is None
    )
    baseline["backend"] = {
        "miq_returncode": baseline_attempt["backend"]["miq"]["returncode"],
        "qex_returncode": baseline_attempt["backend"]["qex"].get("returncode"),
    }
    print(f"baseline: success={baseline['success']} gates={baseline['gates']}")

    trials: list[dict[str, Any]] = []
    for arc in arcs:
        arc_id = str(arc.get("arc_id", arc.get("id")))
        attempt = run_attempt(
            name=f"arc_{arc_id}",
            output=out / "trials",
            selection=_selection("pilot_single_arc", [arc]),
            **common,
        )
        candidate = _gate_summary(attempt["evaluation"])
        candidate["backend_failure"] = attempt["backend"]["miq"]["returncode"] != 0 or (
            attempt["backend"]["qex"].get("returncode") not in (0, None)
        )
        label, reason = _classify(baseline, candidate, args.improve_margin)
        trials.append(
            {
                "arc_id": arc_id,
                "label": label,
                "reason": reason,
                "edge_count": len(arc.get("mesh_edges", ())),
                "vertex_count": len(arc.get("mesh_vertices", ())),
                "closed": bool(arc.get("closed", False)),
                "confidence": float(arc.get("confidence", 0.0)),
                "length": float(arc.get("length", 0.0)),
                "source": str(arc.get("source", "")),
                "constraint": str(arc.get("constraint", "")),
                "mesh_edges": [list(map(int, edge)) for edge in arc.get("mesh_edges", ())],
                "mesh_vertices": [int(v) for v in arc.get("mesh_vertices", ())],
                "candidate": candidate,
                "candidate_backend": {
                    "miq_returncode": attempt["backend"]["miq"]["returncode"],
                    "qex_returncode": attempt["backend"]["qex"].get("returncode"),
                },
                "attempt_report": str(
                    (out / "trials" / "backend" / f"arc_{arc_id}" / "evaluation.json")
                ),
            }
        )
        print(
            f"  {arc_id}: {label:15s} edges={len(arc.get('mesh_edges', ())):>3} "
            f"planarity_p95={candidate.get('planarity_p95')} — {reason}"
        )

    payload = {
        "schema_version": SCHEMA,
        "note": (
            "Pilot arcs were RE-FROZEN, not recovered: the historical A3/A4 manifest "
            "is unavailable and no unique Arc3/Arc4 id mapping survives, so the todo's "
            "fallback (re-freeze a helpful/harmful pair) is used."
        ),
        "ours_run": str(ours),
        "graph": str(graph_path),
        "gsize": args.gsize,
        "h0": h0,
        "target_quads": ours_report["config"]["target_quads"],
        "pilot_selection_rule": (
            f"longest arcs first, then confidence, then arc_id; min {args.min_arc_edges} "
            f"mesh edges; cap {args.max_arcs}"
        ),
        "baseline": baseline,
        "trials": trials,
        "counts": {
            label: sum(row["label"] == label for row in trials)
            for label in ("helpful", "neutral", "harmful", "backend_failure")
        },
        "hashes": _hash_record(
            {
                "mesh": mesh_path,
                "field": field_path,
                "pd1": pd1_path,
                "pd2": pd2_path,
                "graph": graph_path,
                "miq_executable": args.miq,
                "qex_executable": args.qex,
            }
        ),
    }
    _write_json(out / "pilot_arcs.json", payload)
    print(f"\ncounts: {payload['counts']}")
    print(f"wrote {out / 'pilot_arcs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
