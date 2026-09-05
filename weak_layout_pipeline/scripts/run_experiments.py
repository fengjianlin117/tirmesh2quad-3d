#!/usr/bin/env python3
"""Reproducible weak-layout experiment suite; failures are isolated per run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from weak_layout_pipeline.backend.runner import run_backend
from weak_layout_pipeline.direction_field.adapter import load_direction_field, write_indexed
from weak_layout_pipeline.pipeline.evaluate import evaluate_run
from weak_layout_pipeline.pipeline.mesh import Mesh, load_obj, triangle_geometry, unique_edges, write_obj
from weak_layout_pipeline.pipeline.run import run_pipeline
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig, build_size_field, infer_h0
from weak_layout_pipeline.structural_lines.roles import classify_roles, write_all_selected_edges


def load_models(path: Path) -> list[dict[str, object]]:
    candidates = json.loads(path.read_text(encoding="utf-8"))["models"]
    required_paths = ("mesh", "pd1", "pd2", "selected_graph")
    return [model for model in candidates
            if all(Path(str(model[key])).is_file() for key in required_paths)
            and float(model.get("gsize", 0)) > 0]


def safe_run(name: str, function, failures: list[dict[str, str]]):
    try:
        return function()
    except Exception as exc:
        failures.append({"name": name, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        return {"name": name, "success": False, "error": str(exc)}


def legacy_run(model: dict[str, object], output: Path, legacy_miq: Path, qex: Path, *, all_hard: bool) -> dict[str, object]:
    output.mkdir(parents=True)
    mesh = load_obj(model["mesh"]); field = load_direction_field(mesh, model["pd1"], model["pd2"])
    graph = json.loads(Path(model["selected_graph"]).read_text()); roles = classify_roles(graph, output / "roles")
    h0, h0_source = infer_h0(mesh, baseline_quad=model.get("baseline_quad"), target_quads=round(float(model["gsize"]) ** 2))
    sizes = build_size_field(mesh, field, roles, mode="uniform", config=SizeFieldConfig(), h0=h0, h0_source=h0_source, output_dir=output / "size_field")
    prefix = output / "miq"
    argv = [str(legacy_miq), str(model["mesh"]), str(model["pd1"]), str(model["pd2"]), str(prefix), str(model["gsize"])]
    if all_hard:
        edge_path = output / "all_selected_edges.txt"; write_all_selected_edges(edge_path, roles); argv.append(str(edge_path))
    started = time.perf_counter(); miq = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=1800)
    (output / "miq.stdout.log").write_bytes(miq.stdout); (output / "miq.stderr.log").write_bytes(miq.stderr)
    qargv = [str(qex), str(model["mesh"]), str(prefix), str(output / "quad.obj"), "0", "0.02", "50"]
    qrun = subprocess.run(qargv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=1800) if miq.returncode == 0 else None
    if qrun:
        (output / "qex.stdout.log").write_bytes(qrun.stdout); (output / "qex.stderr.log").write_bytes(qrun.stderr)
    evaluation = evaluate_run(model["mesh"], output / "quad.obj", output, field, roles, sizes["rho"], sizes["size"], h0, output / "evaluation.json") if qrun and qrun.returncode == 0 else None
    result = {
        "name": "legacy-all-hard" if all_hard else "legacy-field-only", "success": bool(evaluation and evaluation["success"]),
        "miq": {"returncode": miq.returncode, "argv": argv}, "qex": {"returncode": qrun.returncode if qrun else None, "argv": qargv},
        "evaluation": evaluation, "h0": h0, "runtime_seconds": {"total": time.perf_counter() - started},
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def synthetic_cube(output: Path, miq: Path, qex: Path) -> dict[str, object]:
    output.mkdir(parents=True)
    tri = trimesh.creation.box(extents=(2, 2, 2))
    vertices, faces = tri.vertices.copy(), tri.faces.copy()
    for _ in range(2): vertices, faces = trimesh.remesh.subdivide(vertices, faces)
    mesh = Mesh(np.asarray(vertices), np.asarray(faces, dtype=int)); mesh_path = output / "cube.obj"; write_obj(mesh_path, mesh)
    normals, _, centers = triangle_geometry(mesh)
    pd1 = np.empty_like(normals)
    for face, normal in enumerate(normals):
        axis = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < .8 else np.array([1.0, 0.0, 0.0])
        pd1[face] = axis - np.dot(axis, normal) * normal; pd1[face] /= np.linalg.norm(pd1[face])
    pd2 = np.cross(normals, pd1)
    pd1_path = output / "PD1.txt"; pd2_path = output / "PD2.txt"; write_indexed(pd1_path, pd1); write_indexed(pd2_path, pd2)
    # Exactly rho=1 and rho=2 with a two-ring-like linear transition around z=0.
    rho = np.where(centers[:, 2] <= -.25, 1.0, np.where(centers[:, 2] >= .25, 2.0, 1.5 + 2 * centers[:, 2]))
    density = output / "face_density.txt"; np.savetxt(density, rho, fmt="%.15g")
    backend = run_backend(mesh=mesh_path, pd1=pd1_path, pd2=pd2_path, density=density, gsize=18,
                          output_dir=output / "backend", miq_executable=miq, qex_executable=qex)
    if not backend["success"]: raise RuntimeError("synthetic MIQ/QEx failed")
    quad = load_obj(output / "backend/quad.obj", require_triangles=False); edges = unique_edges(quad)
    midpoint = 0.5 * (quad.vertices[edges[:, 0]] + quad.vertices[edges[:, 1]])
    lengths = np.linalg.norm(quad.vertices[edges[:, 1]] - quad.vertices[edges[:, 0]], axis=1)
    face_ids = cKDTree(centers).query(midpoint)[1]
    low = lengths[rho[face_ids] <= 1.05]; high = lengths[rho[face_ids] >= 1.95]
    if not len(low) or not len(high): raise RuntimeError("synthetic density regions received no output edges")
    low_median, high_median = float(np.median(low)), float(np.median(high))
    result = {"success": high_median < low_median, "low_density_median_edge": low_median,
              "high_density_median_edge": high_median, "response_ratio": high_median / low_median,
              "low_edge_count": len(low), "high_edge_count": len(high), "backend": backend}
    (output / "synthetic_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def summary_row(name: str, result: dict[str, object], reused_from: str | None = None) -> dict[str, object]:
    evaluation = result.get("evaluation") or {}
    topology = evaluation.get("topology", {}); surface = evaluation.get("surface", {}); quality = evaluation.get("quality", {})
    size = evaluation.get("size_response", {}); field = evaluation.get("field_alignment", {})
    miq_metrics = evaluation.get("miq", {}); structure = evaluation.get("structure", {})
    backend = result.get("backend", {}); miq_run = backend.get("miq", {}) if backend else result.get("miq", {})
    qex_run = backend.get("qex", {}) if backend else result.get("qex", {})
    hard = structure.get("hard_feature", {})
    return {
        "name": name, "success": result.get("success", False), "reused_from": reused_from or "",
        "miq_return_code": miq_run.get("returncode"), "qex_return_code": qex_run.get("returncode"),
        "uv_near_zero": miq_metrics.get("near_zero_uv_faces"), "uv_orientation_flips": miq_metrics.get("orientation_flips"),
        "singularities": miq_metrics.get("singularities"), "seam_entries": miq_metrics.get("seam_entries"),
        "quad_count": topology.get("quad_count"), "pure_quad": topology.get("pure_quad"), "closed": topology.get("closed"),
        "connected": topology.get("connected"), "edge_manifold": topology.get("edge_manifold"), "vertex_manifold": topology.get("vertex_manifold"),
        "surface_p95_bbox": surface.get("symmetric_p95_bbox"), "surface_max_bbox": surface.get("symmetric_max_bbox"),
        "planarity_p95": quality.get("planarity_p95"), "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "size_spearman": size.get("spearman_log_rho_vs_negative_log_edge_length"), "size_log_rmse": size.get("log_ratio_rmse"),
        "field_mean_degrees": field.get("mean_degrees"),
        "hard_coverage_within_h0": hard.get("coverage_within_h0"), "hard_alignment_p95_bbox": hard.get("alignment_p95_bbox"),
        "runtime_total_seconds": result.get("runtime_seconds", {}).get("total"),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0]) if rows else ["name", "success"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def collect_commands(root: Path, output: Path) -> None:
    commands = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    records = lambda pattern: (path for path in root.rglob(pattern) if not any(part.startswith("superseded") for part in path.relative_to(root).parts))
    for record in sorted(records("*_command.json")):
        payload = json.loads(record.read_text()); commands.append(f"# {record.relative_to(root)}"); commands.append(payload["shell_command"]); commands.append("")
    for record in sorted(records("result.json")):
        payload = json.loads(record.read_text())
        for phase in ("miq", "qex"):
            if isinstance(payload.get(phase), dict) and payload[phase].get("argv"):
                commands.append(f"# {record.relative_to(root)} {phase}"); commands.append(shlex.join(map(str, payload[phase]["argv"]))); commands.append("")
    output.write_text("\n".join(commands) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True); parser.add_argument("--miq", type=Path, required=True); parser.add_argument("--legacy-miq", type=Path, required=True); parser.add_argument("--qex", type=Path, required=True)
    args = parser.parse_args(); run = args.run.resolve(); run.mkdir(parents=True, exist_ok=True)
    models = load_models(args.models); failures: list[dict[str, str]] = []; results: dict[str, object] = {}
    if not models: raise RuntimeError("no model has mesh, PD1/PD2, selected graph, and gsize")
    model4 = next((model for model in models if model["name"] == "model4"), models[0])
    baseline = run / "baseline"
    results["B0"] = safe_run("B0", lambda: legacy_run(model4, baseline / "B0", args.legacy_miq, args.qex, all_hard=False), failures)
    results["B1"] = safe_run("B1", lambda: legacy_run(model4, baseline / "B1", args.legacy_miq, args.qex, all_hard=True), failures)
    common = dict(mesh_path=model4["mesh"], pd1_path=model4["pd1"], pd2_path=model4["pd2"], graph_path=model4["selected_graph"],
                  gsize=model4["gsize"], miq_executable=args.miq, qex_executable=args.qex, baseline_quad=model4.get("baseline_quad"))
    results["U0"] = safe_run("U0", lambda: run_pipeline(**common, output_dir=run / "uniform_equivalence/U0", size_mode="uniform", constraint_mode="legacy-all-hard"), failures)
    results["synthetic"] = safe_run("synthetic", lambda: synthetic_cube(run / "synthetic_size_response", args.miq, args.qex), failures)
    variants = {
        "M0": dict(size_mode="uniform"), "M1": dict(size_mode="geometry-only"), "M2": dict(size_mode="structure-only"),
        "M3": dict(size_mode="field-only"), "M4": dict(size_mode="full"),
        "M5": dict(size_mode="full", field_mode="local-reconcile"), "M6": dict(size_mode="full", fitting=True),
    }
    for name, options in variants.items():
        results[name] = safe_run(name, lambda name=name, options=options: run_pipeline(**common, output_dir=run / f"model4_ablation/{name}", **options), failures)
    # Three bounded parameter trials establish that defaults were selected before
    # the full-model pass; there is no per-model retuning after this point.
    trials = {
        "balanced": SizeFieldConfig(alpha_geometry=.65, alpha_structure=.75, alpha_field=.45, rho_max=2.2),
        "mild": SizeFieldConfig(),
        "strong": SizeFieldConfig(alpha_geometry=.85, alpha_structure=1.0, alpha_field=.60, rho_max=2.5),
    }
    trial_results = {}
    for name, config in trials.items():
        trial_results[name] = safe_run(f"trial-{name}", lambda name=name, config=config: run_pipeline(**common, output_dir=run / f"model4_parameter_trials/{name}", size_mode="full", size_config=config), failures)
    results["parameter_trials"] = trial_results
    (run / "frozen_default_config.json").write_text(json.dumps(SizeFieldConfig().__dict__, indent=2, sort_keys=True) + "\n")
    model4_rows = [summary_row(name, results[name]) for name in variants]
    write_csv(run / "model4_ablation.csv", model4_rows)
    all_rows = []
    for model in models:
        # Existing model4 artifacts are exact semantic matches and are reused;
        # additional eligible models would execute independently here.
        if model["name"] == model4["name"]:
            mapping = {"A0": "B0", "A1": "B1", "A2": "M0", "A3": "M4", "A4": "M6"}
            for name, source in mapping.items(): all_rows.append({"model": model["name"], **summary_row(name, results[source], source)})
        else:
            per_model = dict(mesh_path=model["mesh"], pd1_path=model["pd1"], pd2_path=model["pd2"], graph_path=model["selected_graph"], gsize=model["gsize"],
                             miq_executable=args.miq, qex_executable=args.qex, baseline_quad=model.get("baseline_quad"))
            options = {"A2": dict(size_mode="uniform"), "A3": dict(size_mode="full"), "A4": dict(size_mode="full", fitting=True)}
            for name, option in options.items():
                value = safe_run(f"{model['name']}-{name}", lambda name=name, option=option: run_pipeline(**per_model, output_dir=run / f"all_models/{model['name']}/{name}", **option), failures)
                all_rows.append({"model": model["name"], **summary_row(name, value)})
    write_csv(run / "all_models.csv", all_rows)
    payload = {"schema_version": "weak-layout.all-results.v1", "eligible_model_count": len(models), "results": results, "model4_ablation": model4_rows, "all_models": all_rows, "failure_count": len(failures), "failures": failures}
    (run / "all_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (run / "failure_cases.md").open("w", encoding="utf-8") as stream:
        stream.write("# Failure cases\n\n")
        if not failures: stream.write("No isolated execution failures.\n")
        for failure in failures: stream.write(f"## {failure['name']}\n\n`{failure['error']}`\n\n```text\n{failure['traceback']}\n```\n")
    collect_commands(run, run / "commands.sh")
    print(json.dumps({"eligible_models": len(models), "failures": len(failures), "run": str(run)}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
