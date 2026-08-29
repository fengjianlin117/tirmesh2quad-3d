"""Frozen paired backend-suite orchestration for the Structural Graph study."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..core.io import (
    ContractError,
    atomic_output_dir,
    field_to_pd,
    graph_edges,
    load_field_array,
    load_structural_graph,
    load_triangle_obj,
    read_json,
    sha256_file,
    write_json,
    write_pd_files,
)
from ..core.mesh import load_triangle_mesh
from ..evaluation.gates import SURFACE_THRESHOLDS
from ..evaluation.uv import NEAR_ZERO_CANDIDATES
from ..field.graph import (
    FieldCompletionError,
    TraceConfig,
    complete_field_graph,
    write_field_outputs,
)
from ..workflows.backend import QExConfig, evaluate_backend
from ..workflows.selection import MIQConfig, run_selection


SUITE_SCHEMA = "trimesh2quad.paired_backend_suite_spec.v1"
PAIRED_SEEDS = (3627473, 98765, 12345)
PRIMARY_STEP = 1500
GRID_RES = 2
ALIGNMENT_PENALTIES = (1.0, 4.0, 16.0)
DEVELOPMENT_MESH_IDS = ("model4_tri.obj", "model_tri2_test.obj")
TEST_MESH_IDS = (
    "model2_tri.obj",
    "model3_tri.obj",
    "model5_tri.obj",
    "model_tri.obj",
    "model_tri3_test.obj",
    "model_tri_test.obj",
)
PRIMARY_ARMS: Mapping[str, Mapping[str, str]] = {
    "Baseline": {"field": "base", "graph": "automatic_sharp", "policy": "none"},
    "GeoInit": {"field": "geometry", "graph": "automatic_sharp", "policy": "none"},
    "GeometryOnly": {"field": "base", "graph": "geometry", "policy": "compatibility"},
    "Complete-AllHard": {"field": "base", "graph": "complete_base", "policy": "all_hard"},
    "Complete-Selected": {"field": "base", "graph": "complete_base", "policy": "compatibility"},
    "Full": {"field": "geometry", "graph": "complete_geometry", "policy": "compatibility"},
}
TERMINAL_ARMS: Mapping[str, Mapping[str, str]] = {
    "Baseline": {"field": "base", "graph": "automatic_sharp", "policy": "none"},
    "GeoInit": {"field": "geometry", "graph": "automatic_sharp", "policy": "none"},
    "Full": {"field": "geometry", "graph": "complete_geometry", "policy": "compatibility"},
}
PROTOCOL_DAG: Mapping[str, tuple[str, ...]] = {
    "primary.Baseline": ("primary.adapt.base",),
    "primary.GeoInit": ("primary.adapt.geometry",),
    "primary.complete.base": ("primary.Baseline",),
    "primary.complete.geometry": ("primary.GeoInit",),
    "primary.GeometryOnly": ("primary.adapt.base",),
    "primary.Complete-AllHard": ("primary.complete.base",),
    "primary.Complete-Selected": ("primary.complete.base",),
    "primary.Full": ("primary.complete.geometry",),
    "terminal.Baseline": ("terminal.adapt.base",),
    "terminal.GeoInit": ("terminal.adapt.geometry",),
    "terminal.complete.geometry": ("terminal.GeoInit",),
    "terminal.Full": ("terminal.complete.geometry",),
}


class SuiteInfrastructureError(RuntimeError):
    """An infrastructure failure that invalidates the atomic suite."""


def validate_protocol_invariants() -> None:
    if tuple(PRIMARY_ARMS) != (
        "Baseline", "GeoInit", "GeometryOnly", "Complete-AllHard",
        "Complete-Selected", "Full",
    ):
        raise RuntimeError("the primary suite must contain exactly six frozen arms")
    if tuple(TERMINAL_ARMS) != ("Baseline", "GeoInit", "Full"):
        raise RuntimeError("terminal evaluation is limited to Baseline/GeoInit/Full")
    for name in ("Baseline", "GeometryOnly", "Complete-AllHard", "Complete-Selected"):
        if PRIMARY_ARMS[name]["field"] != "base":
            raise RuntimeError("four primary arms must share F_base")
    if any(PRIMARY_ARMS[name]["field"] != "geometry" for name in ("GeoInit", "Full")):
        raise RuntimeError("GeoInit and Full must share F_geo")
    if PRIMARY_ARMS["Complete-AllHard"]["graph"] != PRIMARY_ARMS["Complete-Selected"]["graph"]:
        raise RuntimeError("AllHard and Selected must share one complete graph")
    if PROTOCOL_DAG["primary.complete.base"] != ("primary.Baseline",):
        raise RuntimeError("base completion must follow its no-graph reference")
    if PROTOCOL_DAG["primary.complete.geometry"] != ("primary.GeoInit",):
        raise RuntimeError("geometry completion must follow its no-graph reference")


validate_protocol_invariants()


def _strict_file(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a nonempty path string")
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{label} does not exist: {value}") from exc
    if not path.is_file():
        raise ContractError(f"{label} must be a file: {path}")
    return path


def _float(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ContractError(f"{label} must be a JSON number")
    result = float(value)
    if not (-float("inf") < result < float("inf")):
        raise ContractError(f"{label} must be finite")
    return result


def _report_mapping(path: Path, label: str) -> Mapping[str, Any]:
    report = read_json(path)
    if not isinstance(report, Mapping):
        raise ContractError(f"{label} must be a JSON object")
    return report


def _validate_field_artifact(
    artifact: Any, field_path: Path, face_count: int, label: str
) -> None:
    if not isinstance(artifact, Mapping):
        raise ContractError(f"{label} field artifact evidence must be an object")
    if artifact.get("rows") != face_count or artifact.get("columns") != 6:
        raise ContractError(f"{label} field dimensions disagree with the mesh")
    if artifact.get("sha256") != sha256_file(field_path):
        raise ContractError(f"{label} field SHA256 does not match its report")


def _validate_initialization_evidence(
    container: Mapping[str, Any], angle_init: str, label: str
) -> None:
    evidence = container.get("geometry_initialization")
    if angle_init == "geometry" and not isinstance(evidence, Mapping):
        raise ContractError(f"{label} geometry initialization evidence is missing")
    if angle_init == "random" and "geometry_initialization" in container:
        raise ContractError(f"{label} random initialization carries geometry evidence")


def _validate_checkpoint_report(
    report: Mapping[str, Any], report_path: Path, field_path: Path, mesh: Any,
    seed: int, angle_init: str, label: str,
) -> dict[str, Any]:
    expected = {
        "step": PRIMARY_STEP,
        "completed_updates": PRIMARY_STEP,
        "seed": seed,
        "mesh_sha256": mesh.sha256,
        "face_count": mesh.face_count,
        "grid_res": GRID_RES,
        "angle_init": angle_init,
        "field_state": "step_1500",
    }
    if report.get("schema_version") != "trimesh2quad.neurcross.research_checkpoint.v1":
        raise ContractError(f"{label} has an unsupported checkpoint schema")
    for key, value in expected.items():
        if report.get(key) != value or type(report.get(key)) is not type(value):
            raise ContractError(f"{label} {key} does not match the suite contract")
    _validate_initialization_evidence(report, angle_init, label)
    _validate_field_artifact(report.get("cross_field"), field_path, mesh.face_count, label)
    return {
        "report_sha256": sha256_file(report_path),
        "angle_init": angle_init,
        "field_state": "step_1500",
    }


def _validate_terminal_report(
    report: Mapping[str, Any], report_path: Path, field_path: Path, mesh: Any,
    seed: int, angle_init: str, label: str,
) -> dict[str, Any]:
    if report.get("termination") != "automatic":
        raise ContractError(f"{label} must be an automatic terminal report")
    updates = report.get("completed_updates")
    if type(updates) is not int or updates < 1:
        raise ContractError(f"{label} completed_updates must be positive")
    elapsed = report.get("end_to_end_elapsed_seconds")
    if type(elapsed) not in (int, float) or not (0.0 <= float(elapsed) < float("inf")):
        raise ContractError(f"{label} requires finite end-to-end elapsed time")
    provenance = report.get("research_provenance")
    if not isinstance(provenance, Mapping):
        raise ContractError(f"{label} research_provenance is missing")
    expected = {
        "seed": seed,
        "mesh_sha256": mesh.sha256,
        "grid_res": GRID_RES,
        "angle_init": angle_init,
        "field_state": "automatic_terminal",
        "termination": "automatic",
        "automatic_terminal": True,
    }
    for key, value in expected.items():
        if provenance.get(key) != value or type(provenance.get(key)) is not type(value):
            raise ContractError(f"{label} provenance {key} does not match")
    _validate_initialization_evidence(provenance, angle_init, label)
    _validate_field_artifact(
        report.get("terminal_cross_field"), field_path, mesh.face_count, label
    )
    return {
        "report_sha256": sha256_file(report_path),
        "angle_init": angle_init,
        "field_state": "automatic_terminal",
        "completed_updates": updates,
        "end_to_end_elapsed_seconds": float(elapsed),
    }


def validate_suite_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate every external input before an output directory is touched."""

    if not isinstance(spec, Mapping):
        raise ContractError("suite spec must be a JSON object")
    required = {
        "schema_version", "mesh_id", "dataset_split", "mesh", "seed",
        "primary_step", "grid_res", "field_base", "field_geometry",
        "field_base_report", "field_geometry_report", "terminal_fields",
        "geometry_graph", "miq_executable", "qex_executable",
        "near_zero_threshold", "surface_p95_threshold",
        "surface_max_threshold", "alignment_penalties",
        "backend_timeout_seconds",
    }
    allowed = required
    missing = sorted(required - set(spec))
    unknown = sorted(set(spec) - allowed)
    if missing or unknown:
        raise ContractError(f"suite spec keys invalid; missing={missing}, unknown={unknown}")
    if spec["schema_version"] != SUITE_SCHEMA:
        raise ContractError("unsupported paired suite schema")
    split = spec["dataset_split"]
    if split not in {"development", "test"}:
        raise ContractError("dataset_split must be development or test")
    frozen_ids = DEVELOPMENT_MESH_IDS if split == "development" else TEST_MESH_IDS
    if spec["mesh_id"] not in frozen_ids:
        raise ContractError(f"mesh_id is not frozen in split {split}")
    if type(spec["seed"]) is not int or spec["seed"] not in PAIRED_SEEDS:
        raise ContractError(f"seed must be one of {PAIRED_SEEDS}")
    if type(spec["primary_step"]) is not int or spec["primary_step"] != PRIMARY_STEP:
        raise ContractError(f"primary_step is frozen to {PRIMARY_STEP}")
    if type(spec["grid_res"]) is not int or spec["grid_res"] != GRID_RES:
        raise ContractError(f"grid_res is frozen to {GRID_RES}")
    penalties = spec["alignment_penalties"]
    if (
        not isinstance(penalties, list)
        or len(penalties) != 3
        or tuple(_float(x, "alignment penalty") for x in penalties) != ALIGNMENT_PENALTIES
    ):
        raise ContractError(f"alignment_penalties are frozen to {ALIGNMENT_PENALTIES}")
    near = _float(spec["near_zero_threshold"], "near_zero_threshold")
    if near not in NEAR_ZERO_CANDIDATES:
        raise ContractError("near_zero_threshold is not predeclared")
    surface = (
        _float(spec["surface_p95_threshold"], "surface_p95_threshold"),
        _float(spec["surface_max_threshold"], "surface_max_threshold"),
    )
    if surface not in SURFACE_THRESHOLDS:
        raise ContractError(f"surface threshold pair is not predeclared: {surface}")
    timeout = spec["backend_timeout_seconds"]
    if type(timeout) is not int or timeout <= 0:
        raise ContractError("backend_timeout_seconds must be a positive integer")
    terminal = spec["terminal_fields"]
    if not isinstance(terminal, Mapping) or set(terminal) != {
        "base", "base_report", "geometry", "geometry_report"
    }:
        raise ContractError(
            "terminal_fields must contain base/base_report/geometry/geometry_report"
        )

    path_keys = (
        "mesh", "field_base", "field_base_report", "field_geometry",
        "field_geometry_report", "geometry_graph",
        "miq_executable", "qex_executable",
    )
    paths = {key: _strict_file(spec[key], key) for key in path_keys}
    if paths["mesh"].name != spec["mesh_id"]:
        raise ContractError("mesh basename must equal the frozen mesh_id")
    paths["terminal.base"] = _strict_file(terminal["base"], "terminal base field")
    paths["terminal.base_report"] = _strict_file(
        terminal["base_report"], "terminal base report"
    )
    paths["terminal.geometry"] = _strict_file(
        terminal["geometry"], "terminal geometry field"
    )
    paths["terminal.geometry_report"] = _strict_file(
        terminal["geometry_report"], "terminal geometry report"
    )

    miq = MIQConfig(
        executable=paths["miq_executable"], gsize=16, mode=3,
        feature_angle_deg=41.0, miq_iter=0, direct_round=0,
        near_zero_threshold=near, timeout_seconds=timeout,
    )
    qex = QExConfig(
        executable=paths["qex_executable"], planarize=0, timeout_seconds=timeout
    )
    trace = TraceConfig(alignment_penalties=ALIGNMENT_PENALTIES)
    miq.validate()
    qex.validate()
    mesh = load_triangle_obj(paths["mesh"])
    algorithm_mesh = load_triangle_mesh(paths["mesh"])
    if (
        mesh.sha256 != algorithm_mesh.sha256
        or mesh.face_count != algorithm_mesh.n_faces
        or mesh.vertex_count != algorithm_mesh.n_vertices
    ):
        raise ContractError("mesh loaders disagree on the input contract")
    geometry = load_structural_graph(
        paths["geometry_graph"], mesh, require_unique_global_edges=True
    )
    fields = {
        "primary.base": load_field_array(paths["field_base"]),
        "primary.geometry": load_field_array(paths["field_geometry"]),
    }
    fields["terminal.base"] = load_field_array(paths["terminal.base"])
    fields["terminal.geometry"] = load_field_array(paths["terminal.geometry"])
    for field in fields.values():
        field_to_pd(mesh, field)
    reports: dict[str, Mapping[str, Any]] = {}
    for key in (
        "field_base_report", "field_geometry_report",
        "terminal.base_report", "terminal.geometry_report",
    ):
        reports[key] = dict(_report_mapping(paths[key], key))
    provenance = {
        "primary.base": _validate_checkpoint_report(
            reports["field_base_report"], paths["field_base_report"],
            paths["field_base"], mesh,
            spec["seed"], "random", "field_base_report",
        ),
        "primary.geometry": _validate_checkpoint_report(
            reports["field_geometry_report"], paths["field_geometry_report"],
            paths["field_geometry"], mesh,
            spec["seed"], "geometry", "field_geometry_report",
        ),
        "terminal.base": _validate_terminal_report(
            reports["terminal.base_report"], paths["terminal.base_report"],
            paths["terminal.base"], mesh,
            spec["seed"], "random", "terminal base report",
        ),
        "terminal.geometry": _validate_terminal_report(
            reports["terminal.geometry_report"], paths["terminal.geometry_report"],
            paths["terminal.geometry"], mesh,
            spec["seed"], "geometry", "terminal geometry report",
        ),
    }
    return {
        "spec": dict(spec), "paths": paths, "mesh": mesh,
        "algorithm_mesh": algorithm_mesh, "geometry": geometry, "fields": fields,
        "hashes": {key: sha256_file(path) for key, path in paths.items()},
        "reports": reports, "provenance": provenance,
        "reference_signatures": {},
        "miq": miq, "qex": qex, "trace": trace, "has_terminal": True,
    }


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _verify_external_inputs(prepared: Mapping[str, Any]) -> None:
    for key, expected in prepared["hashes"].items():
        path = prepared["paths"][key]
        if not path.is_file() or sha256_file(path) != expected:
            raise ContractError(f"suite input changed after validation: {key}")


def _source_key(phase: str, role: str) -> str:
    if phase == "primary":
        return "field_base" if role == "base" else "field_geometry"
    return f"terminal.{role}"


def _source_report_key(phase: str, role: str) -> str:
    if phase == "primary":
        return "field_base_report" if role == "base" else "field_geometry_report"
    return f"terminal.{role}_report"


def _adapter(
    prepared: Mapping[str, Any], root: Path, phase: str, role: str
) -> dict[str, Any]:
    _verify_external_inputs(prepared)
    field_key = f"{phase}.{role}"
    source_key = _source_key(phase, role)
    report_key = _source_report_key(phase, role)
    output = root / "shared" / phase / "fields" / role
    with atomic_output_dir(output) as work:
        manifest = write_pd_files(
            prepared["mesh"], prepared["fields"][field_key],
            work / "PD1.txt", work / "PD2.txt",
        )
        manifest.update({
            "phase": phase, "field_role": role,
            "source_field": str(prepared["paths"][source_key]),
            "source_field_sha256": prepared["hashes"][source_key],
            "source_report": str(prepared["paths"][report_key]),
            "source_report_sha256": prepared["hashes"][report_key],
            "provenance": prepared["provenance"][field_key],
        })
        write_json(work / "adapter_manifest.json", manifest)
    return {
        "directory": _rel(root, output),
        "pd1": output / "PD1.txt", "pd2": output / "PD2.txt",
        "pd1_sha256": sha256_file(output / "PD1.txt"),
        "pd2_sha256": sha256_file(output / "PD2.txt"),
        "source_field_sha256": prepared["hashes"][source_key],
        "source_report_sha256": prepared["hashes"][report_key],
        "provenance": prepared["provenance"][field_key],
    }


def _scan_timeouts(directory: Path) -> None:
    for path in directory.rglob("run.json"):
        record = read_json(path)
        if isinstance(record, Mapping) and record.get("timed_out") is True:
            raise SuiteInfrastructureError(f"backend timeout recorded at {path}")


def _reference_signature(record: Any, label: str) -> str:
    if not isinstance(record, Mapping):
        raise ContractError(f"{label} omitted its no-graph MIQ reference record")
    evidence = {
        key: record.get(key)
        for key in (
            "returncode", "timed_out", "compatibility_key", "uv_diagnostics",
            "uv_diagnostic_error", "qex_required_artifacts",
            "completion_singularity_artifact",
        )
    }
    return _canonical_sha(evidence)


def _reference_audit(
    prepared: Mapping[str, Any], adapter: Mapping[str, Any],
    record: Any, label: str,
) -> dict[str, Any]:
    signature = _reference_signature(record, label)
    field_key = (
        f"{adapter['directory']}:{adapter['pd1_sha256']}:{adapter['pd2_sha256']}"
    )
    registry = prepared["reference_signatures"]
    if not isinstance(registry, dict):
        raise RuntimeError("suite reference registry is not mutable")
    was_new = field_key not in registry
    expected = registry.setdefault(field_key, signature)
    return {
        "signature_sha256": signature,
        "expected_signature_sha256": expected,
        "matches_first_no_graph_reference": signature == expected,
        "established_first_reference": was_new,
    }


def _evaluate(
    prepared: Mapping[str, Any],
    adapter: Mapping[str, Any],
    output: Path,
    edges: Sequence[tuple[int, int]] | None,
) -> dict[str, Any]:
    _verify_external_inputs(prepared)
    spec = prepared["spec"]
    report = evaluate_backend(
        prepared["mesh"], adapter["pd1"], adapter["pd2"], output,
        prepared["miq"], prepared["qex"], structural_edges=edges,
        p95_threshold=float(spec["surface_p95_threshold"]),
        max_threshold=float(spec["surface_max_threshold"]),
    )
    _scan_timeouts(output)
    error = report.get("qex_error")
    if isinstance(error, str) and error.startswith(
        ("OSError:", "PermissionError:", "FileNotFoundError:", "RuntimeError:")
    ):
        raise SuiteInfrastructureError(error)
    report["_suite_reference_audit"] = _reference_audit(
        prepared, adapter, report.get("reference_miq"), str(output)
    )
    return report


def _base_arm(
    phase: str, name: str, adapter: Mapping[str, Any]
) -> dict[str, Any]:
    definition = (PRIMARY_ARMS if phase == "primary" else TERMINAL_ARMS)[name]
    return {
        "name": name, "phase": phase, **definition,
        "field_adapter": adapter["directory"],
        "source_field_sha256": adapter["source_field_sha256"],
        "source_report_sha256": adapter["source_report_sha256"],
        "field_state": adapter["provenance"]["field_state"],
        "pd1_sha256": adapter["pd1_sha256"],
        "pd2_sha256": adapter["pd2_sha256"],
    }


def _evaluation_hard_edges_sha(report: Mapping[str, Any]) -> str | None:
    candidate = report.get("candidate_miq")
    if not isinstance(candidate, Mapping):
        return None
    artifacts = candidate.get("input_artifacts")
    if not isinstance(artifacts, Mapping):
        return None
    hard_edges = artifacts.get("hard_edges")
    if not isinstance(hard_edges, Mapping):
        return None
    digest = hard_edges.get("sha256")
    return digest if isinstance(digest, str) else None


def _write_arm(root: Path, result: dict[str, Any]) -> dict[str, Any]:
    path = root / "arms" / result["phase"] / result["name"] / "arm_report.json"
    write_json(path, result)
    return result


def _direct_arm(
    prepared: Mapping[str, Any], root: Path, phase: str, name: str,
    adapter: Mapping[str, Any], graph: Mapping[str, Any] | None,
    graph_reference: str | None, graph_sha: str | None,
) -> dict[str, Any]:
    arm_dir = root / "arms" / phase / name
    arm_dir.mkdir(parents=True)
    report = _evaluate(
        prepared, adapter, arm_dir / "evaluation",
        None if graph is None else graph_edges(graph),
    )
    reference_audit = report.pop("_suite_reference_audit")
    reference_matches = bool(
        reference_audit["matches_first_no_graph_reference"]
    )
    passed = bool(report["all_gates_passed"] and reference_matches)
    failure = None
    if not reference_matches:
        failure = "no-graph MIQ reference differs from the paired first reference"
    elif not report["all_gates_passed"]:
        failure = "backend gates failed"
    return _write_arm(root, {
        **_base_arm(phase, name, adapter),
        "status": "passed" if passed else "scientific_failure",
        "failure": failure,
        "input_graph": graph_reference, "input_graph_sha256": graph_sha,
        "selection": None,
        "evaluation": _rel(root, arm_dir / "evaluation/evaluation.json"),
        "evaluation_hard_edges_sha256": _evaluation_hard_edges_sha(report),
        "reference_consistency": reference_audit,
        "all_gates_passed": passed,
    })


def _selected_arm(
    prepared: Mapping[str, Any], root: Path, phase: str, name: str,
    adapter: Mapping[str, Any], descriptor: Mapping[str, Any],
) -> dict[str, Any]:
    _verify_external_inputs(prepared)
    arm_dir = root / "arms" / phase / name
    arm_dir.mkdir(parents=True)
    selection_dir = arm_dir / "selection"
    try:
        selection = run_selection(
            prepared["mesh"], descriptor["graph"], adapter["pd1"], adapter["pd2"],
            selection_dir, prepared["miq"],
        )
    except ContractError as exc:
        selection = {
            "schema_version": "trimesh2quad.compatibility_selection.v1",
            "success": False,
            "failure": f"{type(exc).__name__}: {exc}",
        }
        with atomic_output_dir(selection_dir) as work:
            write_json(work / "compatibility_report.json", selection)
    _scan_timeouts(selection_dir)
    selected_path = selection_dir / "selected_structural_graph.json"
    selected_edges_path = selection_dir / "selected_hard_edges.txt"
    selection_reference_audit = None
    if isinstance(selection.get("reference"), Mapping):
        selection_reference_audit = _reference_audit(
            prepared, adapter, selection["reference"], str(selection_dir)
        )
    elif selection["success"]:
        raise ContractError("successful selection omitted its no-graph reference")
    base = {
        **_base_arm(phase, name, adapter),
        "input_graph": descriptor["reference"],
        "input_graph_sha256": descriptor["sha256"],
        "selection": _rel(root, selection_dir / "compatibility_report.json"),
        "selection_success": bool(selection["success"]),
        "selection_reference_consistency": selection_reference_audit,
    }
    if not selection["success"]:
        if os.path.lexists(selected_path):
            raise RuntimeError("failed selection published a selected graph")
        return _write_arm(root, {
            **base, "status": "scientific_failure",
            "failure": selection["failure"], "selected_graph": None,
            "selected_graph_sha256": None, "selected_hard_edges_sha256": None,
            "evaluation_hard_edges_sha256": None,
            "evaluation": None, "all_gates_passed": False,
        })
    if not selected_edges_path.is_file():
        raise RuntimeError("successful selection omitted selected_hard_edges.txt")
    if not selection_reference_audit[
        "matches_first_no_graph_reference"
    ]:
        return _write_arm(root, {
            **base, "status": "scientific_failure",
            "failure": "selection no-graph MIQ reference is inconsistent",
            "selected_graph": _rel(root, selected_path),
            "selected_graph_sha256": sha256_file(selected_path),
            "selected_hard_edges_sha256": sha256_file(selected_edges_path),
            "evaluation_hard_edges_sha256": None,
            "evaluation": None, "all_gates_passed": False,
        })
    selected = load_structural_graph(
        selected_path, prepared["mesh"], require_unique_global_edges=False
    )
    report = _evaluate(
        prepared, adapter, arm_dir / "evaluation", graph_edges(selected)
    )
    evaluation_reference_audit = report.pop("_suite_reference_audit")
    reference_matches = bool(
        evaluation_reference_audit["matches_first_no_graph_reference"]
    )
    passed = bool(report["all_gates_passed"] and reference_matches)
    failure = None
    if not reference_matches:
        failure = "evaluation no-graph MIQ reference is inconsistent"
    elif not report["all_gates_passed"]:
        failure = "backend gates failed"
    return _write_arm(root, {
        **base, "status": "passed" if passed else "scientific_failure",
        "failure": failure,
        "selected_graph": _rel(root, selected_path),
        "selected_graph_sha256": sha256_file(selected_path),
        "selected_hard_edges_sha256": sha256_file(selected_edges_path),
        "evaluation": _rel(root, arm_dir / "evaluation/evaluation.json"),
        "evaluation_hard_edges_sha256": _evaluation_hard_edges_sha(report),
        "evaluation_reference_consistency": evaluation_reference_audit,
        "all_gates_passed": passed,
    })


def _skip_arm(
    root: Path, phase: str, name: str,
    adapter: Mapping[str, Any], dependency: str,
) -> dict[str, Any]:
    (root / "arms" / phase / name).mkdir(parents=True)
    return _write_arm(root, {
        **_base_arm(phase, name, adapter),
        "status": "skipped_dependency",
        "failure": f"dependency failed: {dependency}",
        "selection": None, "evaluation": None, "all_gates_passed": False,
    })


def _singularities(root: Path, phase: str, arm: str) -> Path:
    return (
        root / "arms" / phase / arm / "evaluation"
        / "reference_no_external_graph" / "miq_singularities_detailed.txt"
    )


def _completion(
    prepared: Mapping[str, Any], root: Path, phase: str,
    role: str, reference_arm: str,
) -> dict[str, Any]:
    _verify_external_inputs(prepared)
    field_key = f"{phase}.{role}"
    output = root / "shared" / phase / "completion" / role
    singularities = _singularities(root, phase, reference_arm)
    graph: Mapping[str, Any] | None = None
    with atomic_output_dir(output) as work:
        try:
            result = complete_field_graph(
                prepared["algorithm_mesh"], prepared["fields"][field_key],
                prepared["geometry"], config=prepared["trace"],
                backend_singularities=singularities,
            )
            write_field_outputs(
                prepared["algorithm_mesh"], result, work / "artifacts"
            )
            cross = result["complete_graph"].get(
                "singularity_audit", {}
            ).get("miq_cross_validation")
            if not isinstance(cross, Mapping):
                raise ContractError(
                    "completion omitted MIQ singularity cross-validation"
                )
            if cross.get("exact_match") is not True:
                raise FieldCompletionError(
                    "MIQ singularity cross-validation is not an exact match"
                )
            graph_path = work / "artifacts/complete_structural_graph.json"
            graph = load_structural_graph(
                graph_path, prepared["mesh"], require_unique_global_edges=False
            )
        except (FieldCompletionError, ContractError) as exc:
            report = {
                "schema_version": "trimesh2quad.suite_completion.v1",
                "success": False, "failure_type": type(exc).__name__,
                "failure": str(exc), "reference_arm": reference_arm,
                "reference_singularities": _rel(root, singularities),
                "complete_graph": None,
                "diagnostic_artifacts": (
                    "artifacts" if (work / "artifacts").exists() else None
                ),
            }
        else:
            report = {
                "schema_version": "trimesh2quad.suite_completion.v1",
                "success": True, "failure_type": None, "failure": None,
                "reference_arm": reference_arm,
                "reference_singularities": _rel(root, singularities),
                "reference_singularities_sha256": sha256_file(singularities),
                "miq_cross_validation": dict(cross),
                "complete_graph": "artifacts/complete_structural_graph.json",
                "complete_graph_sha256": sha256_file(graph_path),
            }
        write_json(work / "completion_report.json", report)
    if not report["success"]:
        return {**report, "descriptor": None}
    if graph is None:
        raise RuntimeError("successful completion did not retain a validated graph")
    published_graph = output / "artifacts/complete_structural_graph.json"
    return {
        **report,
        "descriptor": {
            "graph": graph, "reference": _rel(root, published_graph),
            "sha256": sha256_file(published_graph),
        },
    }


def _public_adapter(adapter: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in adapter.items() if key not in {"pd1", "pd2"}}


def _public_completion(completion: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in completion.items() if key != "descriptor"}


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _canonical_sha(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_paired_backend_suite(
    spec: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Any]:
    """Run one paired mesh/seed suite; scientific failures remain publishable."""

    prepared = validate_suite_spec(spec)
    started = _utc()
    start = time.monotonic()
    with atomic_output_dir(output_dir) as root:
        (root / "shared").mkdir()
        (root / "arms").mkdir()
        adapters = {
            role: _adapter(prepared, root, "primary", role)
            for role in ("base", "geometry")
        }
        primary: dict[str, dict[str, Any]] = {}

        # Both no-graph references deliberately precede both completions.
        primary["Baseline"] = _direct_arm(
            prepared, root, "primary", "Baseline", adapters["base"],
            None, None, None,
        )
        primary["GeoInit"] = _direct_arm(
            prepared, root, "primary", "GeoInit", adapters["geometry"],
            None, None, None,
        )
        complete_base = _completion(prepared, root, "primary", "base", "Baseline")
        complete_geometry = _completion(
            prepared, root, "primary", "geometry", "GeoInit"
        )

        geometry_descriptor = {
            "graph": prepared["geometry"], "reference": "input.geometry_graph",
            "sha256": prepared["hashes"]["geometry_graph"],
        }
        primary["GeometryOnly"] = _selected_arm(
            prepared, root, "primary", "GeometryOnly",
            adapters["base"], geometry_descriptor,
        )
        if complete_base["success"]:
            descriptor = complete_base["descriptor"]
            primary["Complete-AllHard"] = _direct_arm(
                prepared, root, "primary", "Complete-AllHard",
                adapters["base"], descriptor["graph"],
                descriptor["reference"], descriptor["sha256"],
            )
            primary["Complete-Selected"] = _selected_arm(
                prepared, root, "primary", "Complete-Selected",
                adapters["base"], descriptor,
            )
        else:
            primary["Complete-AllHard"] = _skip_arm(
                root, "primary", "Complete-AllHard", adapters["base"],
                "primary.complete.base",
            )
            primary["Complete-Selected"] = _skip_arm(
                root, "primary", "Complete-Selected", adapters["base"],
                "primary.complete.base",
            )
        if complete_geometry["success"]:
            primary["Full"] = _selected_arm(
                prepared, root, "primary", "Full",
                adapters["geometry"], complete_geometry["descriptor"],
            )
        else:
            primary["Full"] = _skip_arm(
                root, "primary", "Full", adapters["geometry"],
                "primary.complete.geometry",
            )

        terminal_adapters: dict[str, dict[str, Any]] = {}
        terminal: dict[str, dict[str, Any]] = {}
        terminal_completion: dict[str, Any] | None = None
        if prepared["has_terminal"]:
            terminal_adapters = {
                role: _adapter(prepared, root, "terminal", role)
                for role in ("base", "geometry")
            }
            terminal["Baseline"] = _direct_arm(
                prepared, root, "terminal", "Baseline",
                terminal_adapters["base"], None, None, None,
            )
            terminal["GeoInit"] = _direct_arm(
                prepared, root, "terminal", "GeoInit",
                terminal_adapters["geometry"], None, None, None,
            )
            terminal_completion = _completion(
                prepared, root, "terminal", "geometry", "GeoInit"
            )
            if terminal_completion["success"]:
                terminal["Full"] = _selected_arm(
                    prepared, root, "terminal", "Full",
                    terminal_adapters["geometry"], terminal_completion["descriptor"],
                )
            else:
                terminal["Full"] = _skip_arm(
                    root, "terminal", "Full", terminal_adapters["geometry"],
                    "terminal.complete.geometry",
                )

        primary_rows = [primary[name] for name in PRIMARY_ARMS]
        terminal_rows = [terminal[name] for name in TERMINAL_ARMS] if terminal else []
        rows = primary_rows + terminal_rows
        completions = [complete_base, complete_geometry]
        if terminal_completion is not None:
            completions.append(terminal_completion)
        passed = sum(row["status"] == "passed" for row in rows)
        scientific = sum(row["status"] == "scientific_failure" for row in rows)
        skipped = sum(row["status"] == "skipped_dependency" for row in rows)
        completion_failures = sum(not item["success"] for item in completions)
        allhard_sha = primary["Complete-AllHard"].get("input_graph_sha256")
        selected_sha = primary["Complete-Selected"].get("input_graph_sha256")
        report = {
            "schema_version": "trimesh2quad.paired_backend_suite.v1",
            "started_at_utc": started, "finished_at_utc": _utc(),
            "elapsed_seconds": time.monotonic() - start,
            "success": passed == len(rows) and completion_failures == 0,
            "arm_count": len(rows), "passed_arm_count": passed,
            "scientific_failure_arm_count": scientific,
            "dependency_skipped_arm_count": skipped,
            "completion_failure_count": completion_failures,
            "suite_spec_sha256": _canonical_sha(spec),
            "protocol": {
                "paired_seeds": list(PAIRED_SEEDS), "selected_seed": spec["seed"],
                "primary_step": PRIMARY_STEP, "grid_res": GRID_RES,
                "development_mesh_ids": list(DEVELOPMENT_MESH_IDS),
                "test_mesh_ids": list(TEST_MESH_IDS),
                "alignment_penalties": list(ALIGNMENT_PENALTIES),
                "miq": {
                    "mode": 3, "gsize": 16, "feature_angle_deg": 41.0,
                    "miq_iter": 0, "direct_round": 0,
                    "near_zero_threshold": spec["near_zero_threshold"],
                },
                "qex": {"planarize": 0},
                "backend_timeout_seconds": spec["backend_timeout_seconds"],
                "surface_thresholds": [
                    spec["surface_p95_threshold"], spec["surface_max_threshold"],
                ],
                "primary_arms": PRIMARY_ARMS, "terminal_arms": TERMINAL_ARMS,
                "dag": {key: list(value) for key, value in PROTOCOL_DAG.items()},
            },
            "mesh": prepared["mesh"].audit(),
            "inputs": {
                key: {"path": str(prepared["paths"][key]), "sha256": digest}
                for key, digest in prepared["hashes"].items()
            },
            "shared": {
                "primary": {
                    "field_adapters": {
                        key: _public_adapter(value) for key, value in adapters.items()
                    },
                    "completions": {
                        "base": _public_completion(complete_base),
                        "geometry": _public_completion(complete_geometry),
                    },
                },
                "terminal": None if not terminal else {
                    "field_adapters": {
                        key: _public_adapter(value)
                        for key, value in terminal_adapters.items()
                    },
                    "completion": _public_completion(terminal_completion or {}),
                },
            },
            "sharing_invariants": {
                "base_field_arms": [
                    "Baseline", "GeometryOnly", "Complete-AllHard",
                    "Complete-Selected",
                ],
                "geometry_field_arms": ["GeoInit", "Full"],
                "complete_allhard_selected_same_graph": (
                    allhard_sha is not None and allhard_sha == selected_sha
                ),
                "complete_allhard_graph_sha256": allhard_sha,
                "complete_selected_graph_sha256": selected_sha,
            },
            "primary_arms": primary_rows,
            "terminal_executed": bool(terminal),
            "terminal_arms": terminal_rows,
        }
        write_json(root / "suite_report.json", report)
    return report


__all__ = [
    "ALIGNMENT_PENALTIES", "DEVELOPMENT_MESH_IDS", "GRID_RES",
    "PAIRED_SEEDS", "PRIMARY_ARMS", "PRIMARY_STEP", "PROTOCOL_DAG",
    "SUITE_SCHEMA", "SuiteInfrastructureError", "TERMINAL_ARMS",
    "TEST_MESH_IDS", "run_paired_backend_suite", "validate_protocol_invariants",
    "validate_suite_spec",
]
