"""One-model weak-layout adaptive pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from weak_layout_pipeline.backend.runner import run_backend
from weak_layout_pipeline.direction_field.adapter import load_direction_field, write_indexed
from weak_layout_pipeline.direction_field.compatibility import audit_graph_compatibility, write_compatibility
from weak_layout_pipeline.direction_field.reconcile import local_reconcile
from weak_layout_pipeline.pipeline.evaluate import evaluate_run
from weak_layout_pipeline.pipeline.fitting import fit_structures
from weak_layout_pipeline.pipeline.mesh import load_obj
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig, build_size_field, infer_h0
from weak_layout_pipeline.structural_lines.roles import classify_roles, write_all_selected_edges


def final_success(gates: dict[str, bool]) -> bool:
    """A run succeeds only when every declared gate passes."""
    return bool(gates) and all(bool(value) for value in gates.values())


def run_pipeline(
    *,
    mesh_path: str | Path,
    pd1_path: str | Path,
    pd2_path: str | Path,
    graph_path: str | Path,
    gsize: float,
    output_dir: str | Path,
    miq_executable: str | Path,
    qex_executable: str | Path,
    size_mode: str = "full",
    constraint_mode: str = "role-aware",
    field_mode: str = "original",
    fitting: bool = False,
    baseline_quad: str | Path | None = None,
    size_config: SizeFieldConfig | None = None,
    timeout_seconds: int = 1800,
    gate_profile: str = "moderate",
) -> dict[str, object]:
    if constraint_mode not in {"role-aware", "legacy-all-hard"}:
        raise ValueError(f"unknown constraint mode: {constraint_mode}")
    if field_mode not in {"original", "local-reconcile"}:
        raise ValueError(f"unknown field mode: {field_mode}")
    output = Path(output_dir)
    if output.exists(): raise FileExistsError(f"output exists: {output}")
    output.mkdir(parents=True)
    timing: dict[str, float] = {}; started_total = time.perf_counter()
    mesh = load_obj(mesh_path)
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))

    started = time.perf_counter()
    field = load_direction_field(mesh, pd1_path, pd2_path)
    compatibility = audit_graph_compatibility(mesh, field, graph)
    (output / "direction_field_audit.json").write_text(json.dumps(field.audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_compatibility(output / "graph_field_compatibility.json", compatibility)
    reconciliation: dict[str, object] | None = None
    if field_mode == "local-reconcile":
        field, reconciliation = local_reconcile(mesh, field, graph)
        (output / "field_reconciliation.json").write_text(json.dumps(reconciliation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    normalized = output / "normalized_field"; normalized.mkdir()
    write_indexed(normalized / "PD1.txt", field.pd1); write_indexed(normalized / "PD2.txt", field.pd2)
    timing["direction_field"] = time.perf_counter() - started

    started = time.perf_counter()
    role_dir = output / "structural_roles"
    roles = classify_roles(graph, role_dir)
    timing["structural_roles"] = time.perf_counter() - started

    started = time.perf_counter()
    h0, h0_source = infer_h0(mesh, baseline_quad=baseline_quad, target_quads=max(16, round(gsize * gsize)))
    config = size_config or SizeFieldConfig()
    size_dir = output / "size_field"
    size_result = build_size_field(mesh, field, roles, mode=size_mode, config=config, compatibility=compatibility,
                                   h0=h0, h0_source=h0_source, output_dir=size_dir)
    timing["size_field"] = time.perf_counter() - started

    if constraint_mode == "role-aware":
        hard_edges = role_dir / "hard_feature_edges.txt"
    else:
        hard_edges = role_dir / "legacy_all_selected_edges.txt"
        write_all_selected_edges(hard_edges, roles)
    backend_dir = output / "backend"
    backend = run_backend(mesh=mesh_path, pd1=normalized / "PD1.txt", pd2=normalized / "PD2.txt",
                          density=size_dir / "face_density.txt", gsize=gsize, output_dir=backend_dir,
                          miq_executable=miq_executable, qex_executable=qex_executable,
                          hard_edges=hard_edges, timeout_seconds=timeout_seconds)
    timing["miq"] = float(backend["miq"]["elapsed_seconds"])
    timing["qex"] = float(backend["qex"].get("elapsed_seconds", 0.0))

    evaluation = None; fit_report = None
    if backend["success"]:
        started = time.perf_counter()
        evaluation = evaluate_run(mesh_path, backend_dir / "quad.obj", backend_dir, field, roles,
                                  size_result["rho"], size_result["size"], h0, output / "evaluation.json",
                                  gate_profile=gate_profile)
        timing["evaluation"] = time.perf_counter() - started
        if fitting:
            started = time.perf_counter()
            def evaluate(path):
                return evaluate_run(
                    mesh_path,
                    path,
                    backend_dir,
                    field,
                    roles,
                    size_result["rho"],
                    size_result["size"],
                    h0,
                    gate_profile=gate_profile,
                )
            fit_report = fit_structures(source_path=mesh_path, quad_path=backend_dir / "quad.obj", roles=roles,
                                        h0=h0, output_dir=output / "fitting", evaluate=evaluate,
                                        face_size=size_result["size"], field=field)
            timing["fitting"] = time.perf_counter() - started
            final_eval = fit_report["before"] if fit_report["rollback"] else fit_report["candidate"]
            (output / "final_evaluation.json").write_text(json.dumps(final_eval, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            timing["fitting"] = 0.0
    else:
        timing["evaluation"] = 0.0; timing["fitting"] = 0.0
    timing["total"] = time.perf_counter() - started_total
    final_eval = (fit_report["before"] if fit_report and fit_report["rollback"] else
                  fit_report["candidate"] if fit_report else evaluation)
    gates = {
        "miq_return_code_zero": backend["miq"]["returncode"] == 0,
        "qex_return_code_zero": backend["qex"].get("returncode") == 0,
        "evaluation_gates": bool(final_eval and final_eval["success"]),
    }
    result = {
        "schema_version": "weak-layout.pipeline-run.v1",
        "inputs": {"mesh": str(Path(mesh_path).resolve()), "pd1": str(Path(pd1_path).resolve()),
                   "pd2": str(Path(pd2_path).resolve()), "graph": str(Path(graph_path).resolve()), "gsize": gsize},
        "modes": {
            "size": size_mode,
            "constraint": constraint_mode,
            "field": field_mode,
            "fitting": fitting,
            "gate_profile": gate_profile,
        },
        "size_config": asdict(config), "h0": h0, "h0_source": h0_source,
        "role_summary": roles["summary"], "compatibility_summary": {k: v for k, v in compatibility.items() if k != "arcs"},
        "backend": backend, "evaluation": final_eval, "fitting": fit_report,
        "runtime_seconds": timing, "gates": gates, "success": final_success(gates),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
