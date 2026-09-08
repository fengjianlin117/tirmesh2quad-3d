#!/usr/bin/env python3
"""Run frozen B0/B1/B2/Ours comparisons without resolution search."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.backend.runner import run_backend, sha256
from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.pipeline.evaluate import evaluate_run
from weak_layout_pipeline.pipeline.joint import JointConfig, run_joint_pipeline
from weak_layout_pipeline.pipeline.reporting import (
    _append_experiment_index,
    _environment,
    _git_state,
    _input_record,
    _write_json,
)
from weak_layout_pipeline.pipeline.mesh import load_obj, triangle_geometry
from weak_layout_pipeline.structural_lines.selection import write_hard_edges

METHODS = ("B0", "B1", "B2", "Ours")


def _run_name(model: str, method: str) -> str:
    date = dt.datetime.now().strftime("%Y-%m-%d")
    return f"{date}_{model}_{method.lower()}_{uuid.uuid4().hex[:8]}"


def _empty_selection(stage: str = "baseline") -> dict[str, Any]:
    return {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": stage,
        "whole_arc_only": True,
        "backend_semantics": "no structural graph",
        "selected_arc_count": 0,
        "selected_mandatory_count": 0,
        "selected_optional_count": 0,
        "selected_arc_ids": [],
        "selected_arcs": [],
        "hard_edges": [],
        "topology": {
            "edge_count": 0,
            "vertex_count": 0,
            "component_count": 0,
            "cycle_rank": 0,
            "maximum_degree": 0,
        },
        "rejected": [],
        "warnings": [],
    }


def _write_uniform_size(output: Path, face_count: int, h0: float) -> Path:
    target = output / "size_field"
    target.mkdir()
    rho = np.ones(face_count)
    size = np.full(face_count, h0)
    np.savetxt(target / "face_density.txt", rho, fmt="%.15g")
    np.savetxt(target / "face_size.txt", size, fmt="%.15g")
    np.savetxt(target / "face_log_density.txt", np.zeros(face_count), fmt="%.15g")
    _write_json(
        target / "size_field.json",
        {
            "schema_version": "weak-layout.frozen-uniform-size.v1",
            "h0": h0,
            "rho": 1.0,
            "face_count": face_count,
            "automatic_resolution_search": False,
        },
    )
    return target


def _failure_categories(
    backend: Mapping[str, Any], evaluation: Mapping[str, Any] | None
) -> list[str]:
    if backend["miq"]["returncode"] != 0:
        return ["backend_miq"]
    if backend["qex"].get("returncode") != 0:
        return ["backend_qex"]
    return (
        list(evaluation.get("failure_categories", ()))
        if evaluation
        else ["missing_evaluation"]
    )


def _baseline_run(
    *,
    method: str,
    output: Path,
    ours: Path,
    mesh_path: Path,
    field_path: Path,
    miq: Path,
    qex: Path,
    target_quads: int,
    gsize: float,
    timeout: int,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / "visualizations").mkdir()
    started = time.perf_counter()
    ours_report = json.loads(
        (ours / "pipeline_report.json").read_text(encoding="utf-8")
    )
    initial_selection = json.loads(
        (ours / "initial_selection.json").read_text(encoding="utf-8")
    )
    selection = _empty_selection() if method == "B0" else initial_selection
    _write_json(output / "initial_selection.json", selection)
    _write_json(output / "final_selection.json", selection)
    shutil.copy2(ours / "arc_evidence.json", output / "arc_evidence.json")
    structural = output / "structural_graph"
    structural.mkdir()
    hard_edges = structural / "hard_edges.txt"
    write_hard_edges(hard_edges, selection)

    source_structural = ours / "structural_graph"
    pd1 = source_structural / "field_adapter" / "PD1.txt"
    pd2 = source_structural / "field_adapter" / "PD2.txt"
    direction = output / "direction_field"
    direction.mkdir()
    shutil.copy2(pd1, direction / "PD1.txt")
    shutil.copy2(pd2, direction / "PD2.txt")
    pd1 = direction / "PD1.txt"
    pd2 = direction / "PD2.txt"

    mesh = load_obj(mesh_path)
    _, areas, _ = triangle_geometry(mesh)
    h0 = math.sqrt(float(areas.sum()) / target_quads)
    if method in {"B0", "B1"}:
        size_dir = _write_uniform_size(output, mesh.face_count, h0)
        rho = np.ones(mesh.face_count)
        size = np.full(mesh.face_count, h0)
    elif method == "B2":
        size_dir = output / "size_field"
        shutil.copytree(ours / "size_field" / "initial", size_dir)
        rho = np.loadtxt(size_dir / "face_density.txt", ndmin=1)
        size = np.loadtxt(size_dir / "face_size.txt", ndmin=1)
        shutil.copy2(
            size_dir / "size_field.ply", output / "visualizations" / "size_field.ply"
        )
    else:
        raise ValueError(method)
    size_report = json.loads((size_dir / "size_field.json").read_text(encoding="utf-8"))

    config = {
        "schema_version": "weak-layout.frozen-baseline-config.v1",
        "method": method,
        "definitions": {
            "B0": "fixed direction field + uniform size + no structural graph",
            "B1": "fixed direction field + initial fixed graph + uniform size",
            "B2": "fixed direction field + initial fixed graph + constrained size",
        },
        "target_quads": target_quads,
        "gsize": gsize,
        "automatic_resolution_search": False,
        "source_ours_run": str(ours.resolve()),
    }
    _write_json(output / "config.json", config)
    git_state = _git_state()
    _write_json(output / "git_state.json", git_state)
    _write_json(output / "environment.json", _environment())
    inputs = {
        "mesh": _input_record(mesh_path),
        "field": _input_record(field_path),
        "pd1": _input_record(pd1),
        "pd2": _input_record(pd2),
        "miq": _input_record(miq),
        "qex": _input_record(qex),
        "candidate_graph": _input_record(
            Path(str(ours_report["candidate_graph"]["sparse_graph"]))
        ),
        "config": _input_record(output / "config.json"),
    }
    _write_json(output / "input_manifest.json", inputs)
    backend = run_backend(
        mesh=mesh_path,
        pd1=pd1,
        pd2=pd2,
        density=size_dir / "face_density.txt",
        gsize=gsize,
        output_dir=output / "backend",
        miq_executable=miq,
        qex_executable=qex,
        hard_edges=hard_edges,
        timeout_seconds=timeout,
    )
    field = load_direction_field(mesh, pd1, pd2)
    evaluation = None
    if backend["success"]:
        try:
            evaluation = evaluate_run(
                mesh_path,
                output / "backend" / "quad.obj",
                output / "backend",
                field,
                selection,
                rho,
                size,
                h0,
                output / "backend" / "evaluation.json",
            )
        except Exception as exc:  # Keep invalid backend output and continue the suite.
            evaluation = {
                "schema_version": "weak-layout.evaluation-error.v1",
                "success": False,
                "failure_categories": ["evaluation_exception"],
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            }
            _write_json(output / "backend" / "evaluation.json", evaluation)
    failures = _failure_categories(backend, evaluation)
    success = not failures
    optional_retention = selection["selected_optional_count"] / max(
        initial_selection["selected_optional_count"], 1
    )
    final = None
    if backend["success"]:
        (output / "final").mkdir()
        shutil.copy2(output / "backend" / "quad.obj", output / "final" / "quad.obj")
        final = _input_record(output / "final" / "quad.obj")
    runtime = {"total": time.perf_counter() - started}
    _write_json(output / "runtime.json", runtime)
    _write_json(
        output / "failures.json",
        {
            "failures": []
            if success
            else [{"stage": "backend_or_evaluation", "categories": failures}]
        },
    )
    _write_json(
        output / "metrics.json",
        {
            "evaluation": evaluation,
            "backend_call_count": 1,
            "selected_arc_count": selection["selected_arc_count"],
            "optional_arc_retention": optional_retention,
            "capacity_residual_mean": size_report.get("capacity_final", {}).get(
                "mean_absolute_residual"
            ),
        },
    )
    report = {
        "schema_version": "weak-layout.frozen-baseline-run.v1",
        "success": success,
        "method": method,
        "inputs": inputs,
        "config": config,
        "selection": {
            "selected_arc_count": selection["selected_arc_count"],
            "selected_mandatory_count": selection["selected_mandatory_count"],
            "selected_optional_count": selection["selected_optional_count"],
            "selected_arc_ids": selection["selected_arc_ids"],
            "topology": selection["topology"],
        },
        "backend_call_count": 1,
        "optional_arc_retention": optional_retention,
        "backend": backend,
        "size_field": {"final": size_report},
        "evaluation": evaluation,
        "failure_categories": failures,
        "runtime_seconds": runtime,
        "final": final,
        "hashes": {
            "arc_evidence": sha256(output / "arc_evidence.json"),
            "initial_selection": sha256(output / "initial_selection.json"),
            "final_selection": sha256(output / "final_selection.json"),
            "face_density": sha256(size_dir / "face_density.txt"),
            "quad": (
                sha256(output / "final" / "quad.obj") if backend["success"] else None
            ),
        },
    }
    _write_json(output / "pipeline_report.json", report)
    _append_experiment_index(
        output, report=report, git_state=git_state, target_quads=target_quads
    )
    commands = [backend["miq"]["shell_command"]]
    if not backend["qex"].get("skipped", False):
        commands.append(backend["qex"]["shell_command"])
    (output / "commands.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(commands) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "stdout.log").write_text(
        f"method={method}\nsuccess={success}\nbackend_calls=1\n", encoding="utf-8"
    )
    (output / "stderr.log").write_text(
        "\n".join(failures) + ("\n" if failures else ""), encoding="utf-8"
    )
    evaluation_record: Mapping[str, Any] = evaluation or {}
    topology_record = evaluation_record.get("topology", {})
    ours_eval = ours_report.get("evaluation") or {}
    ours_topology = (
        ours_eval.get("topology", {}) if isinstance(ours_eval, Mapping) else {}
    )
    quad_count = (
        topology_record.get("quad_count")
        if isinstance(topology_record, Mapping)
        else None
    )
    ours_quads = (
        ours_topology.get("quad_count") if isinstance(ours_topology, Mapping) else None
    )
    current_quality = evaluation_record.get("quality", {})
    ours_quality = (
        ours_eval.get("quality", {}) if isinstance(ours_eval, Mapping) else {}
    )
    current_surface = evaluation_record.get("surface", {})
    ours_surface = (
        ours_eval.get("surface", {}) if isinstance(ours_eval, Mapping) else {}
    )

    def metric(record: object, name: str) -> object:
        return record.get(name) if isinstance(record, Mapping) else None

    def delta(current: object, reference: object, *, digits: int = 6) -> str:
        if not isinstance(current, (int, float)) or not isinstance(
            reference, (int, float)
        ):
            return "n/a"
        return f"{float(current) - float(reference):+.{digits}g}"

    (output / "summary.md").write_text(
        "\n".join(
            [
                f"# {method} frozen baseline summary",
                "",
                f"- Target quads: `{target_quads}`; gsize: `{gsize:.8g}`",
                f"- Selected arcs: `{selection['selected_arc_count']}`",
                f"- Quad count: `{quad_count}`; paired Ours: `{ours_quads}`",
                f"- Quad-count delta versus Ours: `{delta(quad_count, ours_quads, digits=0)}`.",
                "- Signed scaled-Jacobian P05 delta versus Ours: "
                f"`{delta(metric(current_quality, 'scaled_jacobian_p05'), metric(ours_quality, 'scaled_jacobian_p05'))}`.",
                "- Planarity P95 delta versus Ours: "
                f"`{delta(metric(current_quality, 'planarity_p95'), metric(ours_quality, 'planarity_p95'))}`.",
                "- Surface-distance P95 delta versus Ours: "
                f"`{delta(metric(current_surface, 'symmetric_p95_bbox'), metric(ours_surface, 'symmetric_p95_bbox'))}`.",
                f"- Success: `{success}`",
                f"- Failures: `{', '.join(failures) or 'none'}`",
                "- Backend calls: `1`; no automatic search or fallback.",
                "- Next check: inspect matched-count and Pareto suite tables.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return report


def _metric_row(
    case: Mapping[str, Any],
    method: str,
    target: int,
    path: Path,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    evaluation = report.get("evaluation") or {}
    quality = evaluation.get("quality", {})
    surface = evaluation.get("surface", {})
    field = evaluation.get("field_alignment", {})
    structure = evaluation.get("structure", {})
    coverage = [
        row["coverage_within_h0"]
        for row in structure.values()
        if row.get("coverage_within_h0") is not None
    ]
    selection = report.get("selection", {})
    capacity = report.get("size_field", {}).get("final", {}).get("capacity_final", {})
    return {
        "model": case["model"],
        "surface_group": case.get("surface_group", case["model"]),
        "method": method,
        "target_quads": target,
        "gsize": report["config"]["gsize"],
        "selected_arcs": selection.get("selected_arc_count", 0),
        "selected_optional_arcs": selection.get("selected_optional_count", 0),
        "optional_arc_retention": report.get("optional_arc_retention"),
        "quad_count": evaluation.get("topology", {}).get("quad_count"),
        "surface_p95_bbox": surface.get("symmetric_p95_bbox"),
        "signed_scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "signed_scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "field_mean_degrees": field.get("mean_degrees"),
        "structural_coverage": min(coverage) if coverage else None,
        "capacity_residual_mean": capacity.get("mean_absolute_residual"),
        "backend_calls": report.get("backend_call_count"),
        "runtime_total_seconds": report.get("runtime_seconds", {}).get("total"),
        "success": report.get("success"),
        "failure_categories": ";".join(report.get("failure_categories", ())),
        "field_arc_candidates": report.get("candidate_graph", {}).get(
            "field_arc_count"
        ),
        "output_dir": str(path.resolve()),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_suite(manifest: Path, root: Path, miq: Path, qex: Path, timeout: int) -> Path:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    cases = payload["cases"]
    suite = (
        root
        / "suites"
        / f"{dt.datetime.now():%Y-%m-%d}_joint_graph_size_{uuid.uuid4().hex[:8]}"
    )
    suite.mkdir(parents=True)
    git_state = _git_state()
    _write_json(
        suite / "baseline_manifest.json",
        {
            "schema_version": "weak-layout.frozen-comparison.v1",
            "git": git_state,
            "manifest": _input_record(manifest),
            "miq": _input_record(miq),
            "qex": _input_record(qex),
            "methods": list(METHODS),
            "resolution_search": False,
        },
    )
    rows: list[dict[str, Any]] = []
    historical: list[dict[str, Any]] = []
    for case in cases:
        mesh = Path(case["mesh"]).resolve(strict=True)
        field = Path(case["field"]).resolve(strict=True)
        for target in map(int, case["targets"]):
            ours_path = root / _run_name(str(case["model"]), "Ours")
            ours_report = run_joint_pipeline(
                mesh_path=mesh,
                raw_field_path=field,
                output_dir=ours_path,
                miq_executable=miq,
                qex_executable=qex,
                target_quads=target,
                config=JointConfig(),
                timeout_seconds=timeout,
            )
            rows.append(_metric_row(case, "Ours", target, ours_path, ours_report))
            for method in ("B0", "B1", "B2"):
                path = root / _run_name(str(case["model"]), method)
                report = _baseline_run(
                    method=method,
                    output=path,
                    ours=ours_path,
                    mesh_path=mesh,
                    field_path=field,
                    miq=miq,
                    qex=qex,
                    target_quads=target,
                    gsize=math.sqrt(target),
                    timeout=timeout,
                )
                rows.append(_metric_row(case, method, target, path, report))
            if case.get("historical_arc_case"):
                selection = json.loads(
                    (ours_path / "final_selection.json").read_text(encoding="utf-8")
                )
                selected = set(selection["selected_arc_ids"])
                selected_edges = {
                    tuple(sorted((int(edge[0]), int(edge[1]))))
                    for edge in selection.get("hard_edges", ())
                }

                def historical_edges(key: str) -> dict[str, Any] | None:
                    raw_path = case.get(key)
                    if raw_path is None:
                        return None
                    edge_path = Path(str(raw_path)).resolve(strict=True)
                    edges = {
                        tuple(sorted(map(int, line.split())))
                        for line in edge_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    }
                    overlap = sorted(edges & selected_edges)
                    return {
                        "input": _input_record(edge_path),
                        "edge_count": len(edges),
                        "selected_edge_count": len(overlap),
                        "selected_edge_fraction": len(overlap) / max(len(edges), 1),
                        "missing_edges": [
                            list(edge) for edge in sorted(edges - selected_edges)
                        ],
                    }

                arc3_id = case.get("arc3_id")
                arc4_id = case.get("arc4_id")
                historical.append(
                    {
                        "model": case["model"],
                        "target_quads": target,
                        "artifact_status": (
                            "ids_supplied"
                            if arc3_id is not None and arc4_id is not None
                            else "missing_exact_historical_arc_id_mapping"
                        ),
                        "arc3_id": arc3_id,
                        "arc3_selected": (
                            arc3_id in selected if arc3_id is not None else None
                        ),
                        "arc4_id": arc4_id,
                        "arc4_selected": (
                            arc4_id in selected if arc4_id is not None else None
                        ),
                        "historical_successful_graph": historical_edges(
                            "historical_successful_graph_edges"
                        ),
                        "historical_failing_graph": historical_edges(
                            "historical_failing_graph_edges"
                        ),
                        "output_dir": str(ours_path.resolve()),
                    }
                )

    _write_csv(suite / "same_resolution.csv", rows)
    pareto_rows = [dict(row) for row in rows]
    for row in pareto_rows:
        quad_count = row.get("quad_count")
        quality = row.get("signed_scaled_jacobian_p05")
        if quad_count is None or quality is None:
            row["pareto_nondominated"] = None
            continue
        comparable = [
            other
            for other in rows
            if other["model"] == row["model"]
            and other.get("quad_count") is not None
            and other.get("signed_scaled_jacobian_p05") is not None
        ]
        row["pareto_nondominated"] = not any(
            int(other["quad_count"]) <= int(quad_count)
            and float(other["signed_scaled_jacobian_p05"]) >= float(quality)
            and (
                int(other["quad_count"]) < int(quad_count)
                or float(other["signed_scaled_jacobian_p05"]) > float(quality)
            )
            for other in comparable
        )
    _write_csv(suite / "pareto.csv", pareto_rows)
    _write_json(
        suite / "pareto_definition.json",
        {
            "cost": "quad_count (lower is better)",
            "quality": "signed_scaled_jacobian_p05 (higher is better)",
            "scope": "all methods and explicit targets within each model",
        },
    )
    matched: list[dict[str, Any]] = []
    ours_rows = [
        row for row in rows if row["method"] == "Ours" and row["quad_count"] is not None
    ]
    for ours_row in ours_rows:
        for method in ("B0", "B1", "B2"):
            candidates = [
                row
                for row in rows
                if row["model"] == ours_row["model"]
                and row["method"] == method
                and row["quad_count"] is not None
            ]
            if not candidates:
                continue
            baseline = min(
                candidates,
                key=lambda row: (
                    abs(int(row["quad_count"]) - int(ours_row["quad_count"])),
                    int(row["target_quads"]),
                ),
            )
            matched.append(
                {
                    "model": ours_row["model"],
                    "ours_target": ours_row["target_quads"],
                    "ours_quad_count": ours_row["quad_count"],
                    "baseline_method": method,
                    "baseline_target": baseline["target_quads"],
                    "baseline_quad_count": baseline["quad_count"],
                    "absolute_quad_count_difference": abs(
                        int(baseline["quad_count"]) - int(ours_row["quad_count"])
                    ),
                    "ours_signed_scaled_jacobian_p05": ours_row[
                        "signed_scaled_jacobian_p05"
                    ],
                    "baseline_signed_scaled_jacobian_p05": baseline[
                        "signed_scaled_jacobian_p05"
                    ],
                    "signed_scaled_jacobian_p05_delta": (
                        float(ours_row["signed_scaled_jacobian_p05"])
                        - float(baseline["signed_scaled_jacobian_p05"])
                        if ours_row["signed_scaled_jacobian_p05"] is not None
                        and baseline["signed_scaled_jacobian_p05"] is not None
                        else None
                    ),
                    "ours_planarity_p95": ours_row["planarity_p95"],
                    "baseline_planarity_p95": baseline["planarity_p95"],
                    "planarity_p95_delta": (
                        float(ours_row["planarity_p95"])
                        - float(baseline["planarity_p95"])
                        if ours_row["planarity_p95"] is not None
                        and baseline["planarity_p95"] is not None
                        else None
                    ),
                    "ours_output": ours_row["output_dir"],
                    "baseline_output": baseline["output_dir"],
                }
            )
    _write_csv(suite / "matched_quad_count.csv", matched)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["surface_group"]), []).append(row)
    invariance = {
        group: values
        for group, values in groups.items()
        if len({row["model"] for row in values}) > 1
    }
    _write_json(suite / "triangulation_invariance.json", invariance)
    _write_json(
        suite / "field_arc_cases.json",
        {
            "runs": [
                row
                for row in rows
                if row["method"] == "Ours"
                and int(row.get("field_arc_candidates") or 0) > 0
            ]
        },
    )
    _write_json(suite / "historical_arc3_arc4.json", {"runs": historical})
    negative = [row for row in rows if not row["success"]]
    _write_json(suite / "negative_results.json", {"runs": negative})
    result_table = [
        "| Model | Method | Target | Quads | SJ P05 | Planarity P95 | Success | Failure |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        result_table.append(
            "| {model} | {method} | {target_quads} | {quad_count} | "
            "{signed_scaled_jacobian_p05} | {planarity_p95} | {success} | "
            "{failure_categories} |".format(**row)
        )
    per_method = {
        method: {
            "runs": sum(row["method"] == method for row in rows),
            "successes": sum(
                row["method"] == method and bool(row["success"]) for row in rows
            ),
        }
        for method in METHODS
    }
    (suite / "summary.md").write_text(
        "\n".join(
            [
                "# Joint graph-size comparison suite",
                "",
                f"- Cases: `{len(cases)}`; total runs: `{len(rows)}`.",
                "- Every row used the same fixed field and backend executables within its case.",
                "- No run used automatic gsize search.",
                f"- Successful runs: `{sum(bool(row['success']) for row in rows)}`.",
                f"- Failed runs retained: `{len(negative)}`.",
                "- Per-method success: "
                + ", ".join(
                    f"{method}={record['successes']}/{record['runs']}"
                    for method, record in per_method.items()
                )
                + ".",
                "- See `same_resolution.csv`, `matched_quad_count.csv`, and `pareto.csv` for engineering results.",
                "",
                *result_table,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--research-root", required=True)
    parser.add_argument("--miq", required=True)
    parser.add_argument("--qex", required=True)
    parser.add_argument("--timeout", type=int, default=7200)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    suite = run_suite(
        Path(args.manifest).resolve(strict=True),
        Path(args.research_root).resolve(strict=True),
        Path(args.miq).resolve(strict=True),
        Path(args.qex).resolve(strict=True),
        args.timeout,
    )
    print(json.dumps({"suite": str(suite)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
