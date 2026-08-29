"""Strict builder for immutable Structural Graph claim observations."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import claims as claims_module
from .claims import DEVELOPMENT_MESH_IDS, OBSERVATIONS_SCHEMA, SEEDS, TEST_MESH_IDS
from ..core.io import (
    ContractError, Mesh, field_to_pd, graph_edges, load_field_array,
    load_structural_graph, load_triangle_obj, read_edges, read_json,
    sha256_file,
)
from .suite import ALIGNMENT_PENALTIES, GRID_RES, PRIMARY_ARMS, PRIMARY_STEP, TERMINAL_ARMS

BUILD_SPEC_SCHEMA = "trimesh2quad.observation_build_spec.v1"
BUILD_AUDIT_SCHEMA = "trimesh2quad.observation_build_audit.v1"
CHECKPOINT_SCHEMA = "trimesh2quad.neurcross.research_checkpoint.v1"
TRACE_SCHEMA = "trimesh2quad.neurcross.research_trace.v1"
SUITE_REPORT_SCHEMA = "trimesh2quad.paired_backend_suite.v1"
FROZEN_CONFIG_SCHEMA = "trimesh2quad.frozen_config.v1"
FROZEN_CONFIG_KEYS = {
    "schema_version", "frozen_at_utc", "development_evidence", "dataset",
    "geometry", "geometry_initialization", "training", "field_completion",
    "backend", "claims", "source_commits", "qex_build",
}
SPEC_KEYS = {"schema_version", "frozen_config", "dataset_manifest", "cells"}
FILE_REFERENCE_KEYS = {"path", "sha256"}
CELL_KEYS = {"mesh", "split", "seed", "training", "suite_report"}
TRAINING_KEYS = {"baseline", "geometry"}
CHECKPOINT_FIELD = Path("research_checkpoints/step_00001500/post_update_eval_cross_field.txt")
CHECKPOINT_REPORT = Path("research_checkpoints/step_00001500/post_update_eval.json")
TERMINAL_FIELD = Path("convergence_stop/final_post_update_eval_cross_field.txt")
TERMINAL_REPORT = Path("convergence_stop/final_post_update_eval.json")
TRACE_FILE = Path("research_trace.jsonl")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
CHECKPOINTS = {
    "Baseline": ("step1500", "terminal"),
    "GeoInit": ("step1500", "terminal"),
    "GeometryOnly": ("step1500",),
    "Complete-AllHard": ("step1500",),
    "Complete-Selected": ("step1500",),
    "Full": ("step1500", "terminal"),
}


def _obj(value: Any, label: str, keys: set[str] | None = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a JSON object")
    if keys is not None:
        missing, extra = sorted(keys - set(value)), sorted(set(value) - keys)
        if missing or extra:
            raise ContractError(f"{label} invalid fields; missing={missing}, extra={extra}")
    return value


def _arr(value: Any, label: str) -> list[Any]:
    if type(value) is not list:
        raise ContractError(f"{label} must be a JSON array")
    return value


def _int(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{label} must be an integer >= {minimum}")
    return value


def _num(value: Any, label: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ContractError(f"{label} must be a JSON number")
    result = float(value)
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ContractError(f"{label} must be finite and {'positive' if positive else 'non-negative'}")
    return result


def _str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a nonempty string")
    return value


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or SHA_RE.fullmatch(value) is None:
        raise ContractError(f"{label} must be a lowercase SHA256")
    return value


def _same(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-15)


def _path(value: Any, base: Path, label: str, *, directory: bool) -> Path:
    raw = value.expanduser() if isinstance(value, Path) else Path(_str(value, label)).expanduser()
    candidate = raw if raw.is_absolute() else base / raw
    try:
        result = candidate.resolve(strict=True)
    except OSError as exc:
        raise ContractError(f"{label} does not exist: {candidate}") from exc
    if directory != result.is_dir():
        raise ContractError(f"{label} must be a {'directory' if directory else 'file'}")
    return result


def _relative_file(root: Path, value: Any, label: str) -> Path:
    raw = Path(_str(value, label))
    if raw.is_absolute():
        raise ContractError(f"{label} must be relative to suite root")
    path = _path(root / raw, Path.cwd(), label, directory=False)
    if root != path and root not in path.parents:
        raise ContractError(f"{label} escapes suite root")
    return path


def _file_ref(value: Any, base: Path, label: str) -> tuple[Path, str]:
    item = _obj(value, label, FILE_REFERENCE_KEYS)
    expected = _sha(item["sha256"], f"{label}.sha256")
    path = _path(item["path"], base, f"{label}.path", directory=False)
    actual = sha256_file(path)
    if actual != expected:
        raise ContractError(f"{label} SHA256 mismatch: {actual} != {expected}")
    return path, actual


def _mapping(parent: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    return _obj(parent.get(key), f"{label}.{key}")


def _validate_frozen(config: Any, config_sha: str, dataset_sha: str) -> dict[str, Any]:
    root = _obj(config, "frozen_config", FROZEN_CONFIG_KEYS)
    if root["schema_version"] != FROZEN_CONFIG_SCHEMA:
        raise ContractError("unsupported frozen_config schema")
    _str(root["frozen_at_utc"], "frozen_config.frozen_at_utc")
    for key in FROZEN_CONFIG_KEYS - {"schema_version", "frozen_at_utc"}:
        _obj(root[key], f"frozen_config.{key}")
    dataset = _mapping(root, "dataset", "frozen_config")
    if _sha(dataset.get("manifest_sha256"), "frozen dataset manifest SHA") != dataset_sha:
        raise ContractError("frozen config does not bind dataset manifest SHA256")
    if tuple(_arr(dataset.get("development_meshes"), "frozen development meshes")) != DEVELOPMENT_MESH_IDS:
        raise ContractError("frozen development mesh IDs differ")
    if tuple(_arr(dataset.get("test_meshes"), "frozen test meshes")) != TEST_MESH_IDS:
        raise ContractError("frozen test mesh IDs differ")
    if tuple(_arr(dataset.get("seeds"), "frozen seeds")) != SEEDS:
        raise ContractError("frozen seeds differ")
    geometry_preset = _mapping(root, "geometry", "frozen_config").get("preset")
    if geometry_preset not in {"strict", "balanced", "permissive"}:
        raise ContractError(
            "frozen geometry preset must be one predeclared candidate")
    training = _mapping(root, "training", "frozen_config")
    if _int(training.get("grid_res"), "frozen grid_res", 1) != GRID_RES:
        raise ContractError("frozen grid_res must be 2")
    if _arr(training.get("research_checkpoint_steps"), "frozen checkpoints") != [PRIMARY_STEP]:
        raise ContractError("frozen checkpoints must equal [1500]")
    completion = _mapping(root, "field_completion", "frozen_config")
    penalties = tuple(_num(x, "alignment penalty", positive=True) for x in _arr(completion.get("alignment_penalties"), "frozen penalties"))
    if penalties != ALIGNMENT_PENALTIES:
        raise ContractError("frozen field completion penalties differ")
    backend = _mapping(root, "backend", "frozen_config")
    miq = _mapping(backend, "miq", "frozen backend")
    for key, expected in {"mode": 3, "gsize": 16, "feature_angle_deg": 41.0, "miq_iter": 0, "direct_round": 0}.items():
        actual = miq.get(key)
        if actual != expected or type(actual) not in (int, float):
            raise ContractError(f"frozen MIQ {key} differs")
    near = _num(miq.get("near_zero_threshold"), "frozen near-zero threshold", positive=True)
    if _int(_mapping(backend, "qex", "frozen backend").get("planarize"), "frozen planarize") != 0:
        raise ContractError("frozen QEx planarize must be zero")
    surface = _arr(backend.get("surface_thresholds"), "frozen surface thresholds")
    if len(surface) != 2:
        raise ContractError("surface thresholds must contain P95 and max")
    return {"sha256": config_sha, "geometry_preset": geometry_preset,
            "near_zero_threshold": near,
            "surface_thresholds": tuple(_num(x, "surface threshold", positive=True) for x in surface)}


def _validate_dataset(document: Any) -> dict[str, dict[str, Any]]:
    keys = {"schema_version", "created_at", "root", "split_frozen_before_new_method_results",
            "development", "test", "seeds", "meshes", "common_contract"}
    root = _obj(document, "dataset_manifest", keys)
    if root["schema_version"] != 1 or root["split_frozen_before_new_method_results"] is not True:
        raise ContractError("dataset manifest is not the frozen v1 split")
    _str(root["created_at"], "dataset_manifest.created_at")
    common = _obj(
        root["common_contract"],
        "dataset_manifest.common_contract",
        {
            "face_components", "closed", "oriented", "triangle_only",
            "boundary_edges", "nonmanifold_edges", "degenerate_faces",
        },
    )
    if common != {
        "face_components": 1, "closed": True, "oriented": True,
        "triangle_only": True, "boundary_edges": 0,
        "nonmanifold_edges": 0, "degenerate_faces": 0,
    }:
        raise ContractError("dataset common mesh contract differs from frozen v1")
    if tuple(_arr(root["development"], "dataset development")) != DEVELOPMENT_MESH_IDS:
        raise ContractError("dataset development IDs differ")
    if tuple(_arr(root["test"], "dataset test")) != TEST_MESH_IDS:
        raise ContractError("dataset test IDs differ")
    if tuple(_arr(root["seeds"], "dataset seeds")) != SEEDS:
        raise ContractError("dataset seeds differ")
    dataset_root = _path(root["root"], Path.cwd(), "dataset root", directory=True)
    expected_ids = (*DEVELOPMENT_MESH_IDS, *TEST_MESH_IDS)
    by_name: dict[str, dict[str, Any]] = {}
    row_keys = {"name", "sha256", "bytes", "vertices", "faces", "edges", "euler", "genus"}
    for index, raw in enumerate(_arr(root["meshes"], "dataset meshes")):
        row = _obj(raw, f"dataset mesh[{index}]", row_keys)
        name = _str(row["name"], f"dataset mesh[{index}].name")
        if name in by_name or name not in expected_ids:
            raise ContractError(f"duplicate or unfrozen dataset mesh {name}")
        path = _path(dataset_root / name, Path.cwd(), f"dataset mesh {name}", directory=False)
        mesh = load_triangle_obj(path)
        checks = ((mesh.sha256, _sha(row["sha256"], f"{name}.sha256"), "sha256"),
                  (path.stat().st_size, _int(row["bytes"], f"{name}.bytes", 1), "bytes"),
                  (mesh.vertex_count, _int(row["vertices"], f"{name}.vertices", 1), "vertices"),
                  (mesh.face_count, _int(row["faces"], f"{name}.faces", 1), "faces"),
                  (mesh.edge_count, _int(row["edges"], f"{name}.edges", 1), "edges"),
                  (mesh.euler_characteristic, row["euler"], "euler"),
                  ((2 - mesh.euler_characteristic) // 2, _int(row["genus"], f"{name}.genus"), "genus"))
        for actual, expected, field in checks:
            if type(expected) not in (str, int) or actual != expected:
                raise ContractError(f"dataset mesh {name} {field} mismatch")
        by_name[name] = {"path": path, "mesh": mesh, "sha256": mesh.sha256}
    if set(by_name) != set(expected_ids) or len(by_name) != 8:
        raise ContractError("dataset manifest must contain exactly eight frozen meshes")
    return by_name


def _jsonl(path: Path, label: str) -> list[Mapping[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        raise ContractError(f"{label} must end with a newline")
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line:
            raise ContractError(f"{label} line {line_number} is blank")
        try:
            row = json.loads(line, parse_constant=lambda token: (_ for _ in ()).throw(
                ContractError(f"{label} has non-standard constant {token}")))
        except json.JSONDecodeError as exc:
            raise ContractError(f"{label} line {line_number} is invalid JSON") from exc
        rows.append(_obj(row, f"{label}[{line_number - 1}]"))
    if not rows:
        raise ContractError(f"{label} is empty")
    for sequence, row in enumerate(rows):
        if row.get("sequence") != sequence:
            raise ContractError(f"{label} sequence is not contiguous at {sequence}")
        _str(row.get("event"), f"{label}[{sequence}].event")
    return rows


def _probe_loss(value: Any, label: str) -> float:
    return _num(_obj(value, label).get("uniform_final_weight_score"),
                f"{label}.uniform_final_weight_score", positive=True)


def _artifact_path(value: Any, expected: Path, label: str) -> None:
    actual = _path(value, Path.cwd(), label, directory=False)
    if actual != expected.resolve(strict=True):
        raise ContractError(f"{label} does not point to the bound artifact")


def _field_record(record: Any, field_path: Path, relative: str,
                  mesh: Mesh, label: str) -> str:
    item = _obj(record, label)
    if item.get("relative_path") != relative:
        raise ContractError(f"{label}.relative_path is not frozen")
    if _int(item.get("rows"), f"{label}.rows", 1) != mesh.face_count:
        raise ContractError(f"{label}.rows differs from mesh")
    if _int(item.get("columns"), f"{label}.columns", 1) != 6:
        raise ContractError(f"{label}.columns must be 6")
    expected = _sha(item.get("sha256"), f"{label}.sha256")
    actual = sha256_file(field_path)
    if actual != expected:
        raise ContractError(f"{label} field SHA256 mismatch")
    field_to_pd(mesh, load_field_array(field_path))
    return actual


def _add_probe(series: dict[int, dict[str, Any]], step: int, loss: float,
               elapsed: float, origin: str) -> None:
    if step not in series:
        series[step] = {"step": step, "probe_loss": loss,
                        "elapsed_seconds": elapsed, "origins": [origin]}
        return
    existing = series[step]
    if not _same(existing["probe_loss"], loss):
        raise ContractError(f"fixed-probe loss disagreement at step {step}")
    existing["elapsed_seconds"] = min(existing["elapsed_seconds"], elapsed)
    existing["origins"].append(origin)


def _read_training(root: Path, role: str, mesh: Mesh, seed: int) -> dict[str, Any]:
    label = f"training.{role}"
    cp_field = _path(root / CHECKPOINT_FIELD, Path.cwd(), f"{label}.checkpoint field", directory=False)
    cp_report_path = _path(root / CHECKPOINT_REPORT, Path.cwd(), f"{label}.checkpoint report", directory=False)
    term_field = _path(root / TERMINAL_FIELD, Path.cwd(), f"{label}.terminal field", directory=False)
    term_report_path = _path(root / TERMINAL_REPORT, Path.cwd(), f"{label}.terminal report", directory=False)
    trace_path = _path(root / TRACE_FILE, Path.cwd(), f"{label}.trace", directory=False)
    cp = _obj(read_json(cp_report_path), f"{label}.checkpoint")
    term = _obj(read_json(term_report_path), f"{label}.terminal")

    if cp.get("schema_version") != CHECKPOINT_SCHEMA or cp.get("mode") != "auto":
        raise ContractError(f"{label} checkpoint schema/mode mismatch")
    if _int(cp.get("step"), f"{label}.step", 1) != PRIMARY_STEP or _int(
            cp.get("completed_updates"), f"{label}.updates", 1) != PRIMARY_STEP:
        raise ContractError(f"{label} checkpoint is not post-update step 1500")
    if cp.get("seed") != seed or cp.get("mesh_sha256") != mesh.sha256:
        raise ContractError(f"{label} checkpoint seed/mesh mismatch")
    if _int(cp.get("face_count"), f"{label}.face_count", 1) != mesh.face_count:
        raise ContractError(f"{label} checkpoint face count mismatch")
    if _int(cp.get("grid_res"), f"{label}.grid_res", 1) != GRID_RES:
        raise ContractError(f"{label} checkpoint grid_res must be 2")
    if _obj(cp.get("artifact_commit"), f"{label}.artifact_commit").get("status") != "complete":
        raise ContractError(f"{label} checkpoint publication is incomplete")
    cp_sha = _field_record(cp.get("cross_field"), cp_field,
                           CHECKPOINT_FIELD.as_posix(), mesh, f"{label}.cross_field")
    cp_loss = _probe_loss(cp.get("fixed_probe"), f"{label}.fixed_probe")
    cp_elapsed = _num(cp.get("end_to_end_elapsed_seconds_at_probe"),
                      f"{label}.checkpoint elapsed", positive=True)
    expected_angle = "random" if role == "baseline" else "geometry"
    if cp.get("angle_init") != expected_angle:
        raise ContractError(f"{label} checkpoint angle_init mismatch")
    if cp.get("field_state") != "step_1500":
        raise ContractError(f"{label} checkpoint field_state is not step_1500")
    initialization = cp.get("geometry_initialization")
    if role == "baseline" and initialization is not None:
        raise ContractError("Baseline unexpectedly carries geometry initialization")
    if role == "geometry" and not isinstance(initialization, Mapping):
        raise ContractError("GeoInit omitted geometry initialization evidence")

    if term.get("schema_version") != 1 or term.get("mode") != "auto":
        raise ContractError(f"{label} terminal schema/mode mismatch")
    term_step = _int(term.get("completed_updates"), f"{label}.terminal updates", 1)
    if term_step < PRIMARY_STEP or term.get("fixed_steps") is not None:
        raise ContractError(f"{label} terminal run is not the required automatic run")
    if _obj(term.get("artifact_commit"), f"{label}.terminal commit").get("status") != "complete":
        raise ContractError(f"{label} terminal publication is incomplete")
    term_sha = _field_record(term.get("terminal_cross_field"), term_field,
                             TERMINAL_FIELD.as_posix(), mesh, f"{label}.terminal field")
    term_loss = _probe_loss(term.get("final_probe"), f"{label}.final_probe")
    term_elapsed = _num(term.get("end_to_end_elapsed_seconds"),
                        f"{label}.terminal elapsed", positive=True)
    terminal_initialization = term.get("geometry_initialization")
    if role == "baseline" and terminal_initialization is not None:
        raise ContractError("Baseline terminal report contains geometry initialization")
    if role == "geometry" and not isinstance(terminal_initialization, Mapping):
        raise ContractError("GeoInit terminal report omits geometry initialization")
    provenance = _obj(term.get("research_provenance"), f"{label}.research_provenance")
    expected_provenance_keys = {
        "seed", "mesh_sha256", "grid_res", "angle_init", "field_state",
        "termination", "automatic_terminal",
    }
    if role == "geometry":
        expected_provenance_keys.add("geometry_initialization")
    if set(provenance) != expected_provenance_keys:
        raise ContractError(f"{label} terminal research provenance fields differ")
    termination_name = term.get("termination")
    if termination_name != "automatic":
        raise ContractError(f"{label} terminal is not an automatic-stop outcome")
    expected_state = "automatic_terminal"
    if (
        provenance.get("seed") != seed
        or provenance.get("mesh_sha256") != mesh.sha256
        or provenance.get("grid_res") != GRID_RES
        or provenance.get("angle_init") != expected_angle
        or provenance.get("field_state") != expected_state
        or provenance.get("termination") != termination_name
        or provenance.get("automatic_terminal") is not True
    ):
        raise ContractError(f"{label} terminal research provenance mismatch")
    if role == "geometry" and provenance["geometry_initialization"] != terminal_initialization:
        raise ContractError(f"{label} terminal geometry evidence mismatch")

    checkpoints = _obj(term.get("research_checkpoints"), f"{label}.checkpoints")
    if checkpoints.get("requested_steps") != [PRIMARY_STEP]:
        raise ContractError(f"{label} does not bind checkpoint 1500")
    published = _obj(checkpoints.get("published"), f"{label}.published")
    entry = _obj(published.get(str(PRIMARY_STEP)), f"{label}.published.1500")
    _artifact_path(entry.get("field"), cp_field, f"{label}.published field")
    _artifact_path(entry.get("report"), cp_report_path, f"{label}.published report")
    trace_record = _obj(term.get("research_trace"), f"{label}.trace record")
    if trace_record.get("schema_version") != TRACE_SCHEMA:
        raise ContractError(f"{label} terminal trace schema mismatch")
    _artifact_path(trace_record.get("path"), trace_path, f"{label}.trace path")

    rows = _jsonl(trace_path, f"{label}.research_trace")
    starts = [row for row in rows if row["event"] == "trace_start"]
    if len(starts) != 1 or starts[0].get("sequence") != 0 or starts[0].get("schema_version") != TRACE_SCHEMA:
        raise ContractError(f"{label} trace_start contract mismatch")
    metadata = _obj(starts[0].get("metadata"), f"{label}.trace metadata")
    if metadata.get("mesh_sha256") != mesh.sha256 or metadata.get("checkpoint_steps") != [PRIMARY_STEP]:
        raise ContractError(f"{label} trace mesh/checkpoint contract mismatch")
    if metadata.get("elapsed_seconds_origin") != "immediately after argument parsing":
        raise ContractError(f"{label} trace elapsed origin is not end-to-end")
    if Path(_str(metadata.get("data_path"), f"{label}.data_path")).name != mesh.path.name:
        raise ContractError(f"{label} trace mesh basename mismatch")

    automatic = [row for row in rows if row["event"] == "automatic_probe"]
    if not automatic:
        raise ContractError(f"{label} trace has no automatic probes")
    series: dict[int, dict[str, Any]] = {}
    previous_step, previous_elapsed = 0, 0.0
    for index, row in enumerate(automatic):
        step = _int(row.get("step"), f"{label}.automatic[{index}].step", 1)
        elapsed = _num(row.get("elapsed_seconds"), f"{label}.automatic[{index}].elapsed", positive=True)
        loss = _probe_loss(row.get("probe"), f"{label}.automatic[{index}].probe")
        if step <= previous_step or elapsed <= previous_elapsed:
            raise ContractError(f"{label} automatic probes are not strictly ordered")
        previous_step, previous_elapsed = step, elapsed
        _add_probe(series, step, loss, elapsed, "automatic_trace")
    if PRIMARY_STEP not in series:
        raise ContractError(f"{label} trace omits automatic step-1500 probe")
    _add_probe(series, PRIMARY_STEP, cp_loss, cp_elapsed, "research_checkpoint")
    _add_probe(series, term_step, term_loss, term_elapsed, "terminal_report")

    cp_events = [row for row in rows if row["event"] == "research_checkpoint" and row.get("step") == PRIMARY_STEP]
    if len(cp_events) != 1:
        raise ContractError(f"{label} trace must contain one checkpoint event")
    cp_event = cp_events[0]
    if _num(cp_event.get("elapsed_seconds"), f"{label}.checkpoint event elapsed", positive=True) + 1e-12 < cp_elapsed:
        raise ContractError(f"{label} checkpoint event predates probe")
    _artifact_path(cp_event.get("field_path"), cp_field, f"{label}.checkpoint event field")
    _artifact_path(cp_event.get("report_path"), cp_report_path, f"{label}.checkpoint event report")
    terminations = [row for row in rows if row["event"] == "training_termination"]
    finals = [row for row in rows if row["event"] == "final_artifacts"]
    if len(terminations) != 1 or len(finals) != 1:
        raise ContractError(f"{label} trace must contain termination/final events")
    termination = terminations[0]
    if termination.get("completed_updates") != term_step or not _same(
            _probe_loss(termination.get("final_probe"), f"{label}.termination probe"), term_loss):
        raise ContractError(f"{label} trace terminal state mismatch")
    if _num(termination.get("elapsed_seconds"), f"{label}.termination elapsed", positive=True) + 1e-12 < term_elapsed:
        raise ContractError(f"{label} termination elapsed is inconsistent")
    final = finals[0]
    _artifact_path(final.get("field_path"), term_field, f"{label}.final field")
    _artifact_path(final.get("report_path"), term_report_path, f"{label}.final report")
    if _num(final.get("elapsed_seconds"), f"{label}.final elapsed", positive=True) + 1e-12 < term_elapsed:
        raise ContractError(f"{label} final elapsed is inconsistent")
    ordered = [series[step] for step in sorted(series)]
    if any(right["elapsed_seconds"] <= left["elapsed_seconds"] for left, right in zip(ordered, ordered[1:])):
        raise ContractError(f"{label} consolidated probe elapsed times are not increasing")
    return {
        "checkpoint": {"step": PRIMARY_STEP, "elapsed_seconds": cp_elapsed,
                       "probe_loss": cp_loss, "field_sha256": cp_sha,
                       "field_state": "step_1500", "angle_init": expected_angle,
                       "report_sha256": sha256_file(cp_report_path)},
        "terminal": {"step": term_step, "elapsed_seconds": term_elapsed,
                     "probe_loss": term_loss, "field_sha256": term_sha,
                     "field_state": expected_state, "angle_init": expected_angle,
                     "report_sha256": sha256_file(term_report_path)},
        "probe_series": ordered, "trace_sha256": sha256_file(trace_path),
    }


def compute_common_loss(baseline_series: Sequence[Mapping[str, Any]],
                        geometry_series: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Use the worse paired best-reachable loss and first timed crossing."""
    def normalize(series: Sequence[Mapping[str, Any]], label: str) -> list[dict[str, Any]]:
        if isinstance(series, (str, bytes)) or not isinstance(series, Sequence) or not series:
            raise ContractError(f"{label} must be a nonempty probe series")
        result, previous_step, previous_elapsed = [], 0, 0.0
        for index, raw in enumerate(series):
            row = _obj(raw, f"{label}[{index}]")
            step = _int(row.get("step"), f"{label}[{index}].step", 1)
            elapsed = _num(row.get("elapsed_seconds"), f"{label}[{index}].elapsed", positive=True)
            loss = _num(row.get("probe_loss"), f"{label}[{index}].loss", positive=True)
            if step <= previous_step or elapsed <= previous_elapsed:
                raise ContractError(f"{label} must be strictly ordered")
            result.append({"step": step, "elapsed_seconds": elapsed, "probe_loss": loss})
            previous_step, previous_elapsed = step, elapsed
        return result
    baseline, geometry = normalize(baseline_series, "baseline_series"), normalize(geometry_series, "geometry_series")
    target = max(min(row["probe_loss"] for row in baseline),
                 min(row["probe_loss"] for row in geometry))
    def crossing(series: list[dict[str, Any]]) -> dict[str, Any]:
        hit = next((row for row in series if row["probe_loss"] <= target + 1e-15), None)
        return {"target_probe_loss": target, "reached": hit is not None,
                "elapsed_seconds": None if hit is None else hit["elapsed_seconds"]}
    return {"target_probe_loss": target, "baseline": crossing(baseline),
            "geometry": crossing(geometry)}


def audit_arc_realization(candidate_graph: Mapping[str, Any],
                          retained_graph: Mapping[str, Any] | None,
                          resolved_edges: Sequence[tuple[int, int]], *,
                          all_gates_passed: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """Count an arc only when every one of its real edges is resolved."""
    if type(all_gates_passed) is not bool:
        raise ContractError("all_gates_passed must be boolean")
    candidate_rows = list(candidate_graph.get("arcs", []))
    candidates = {str(arc["arc_id"]): arc for arc in candidate_rows}
    if len(candidates) != len(candidate_rows):
        raise ContractError("candidate graph contains duplicate arc IDs")
    retained = {} if retained_graph is None else {
        str(arc["arc_id"]): arc for arc in retained_graph.get("arcs", [])}
    if retained_graph is not None and len(retained) != len(retained_graph.get("arcs", [])):
        raise ContractError("retained graph contains duplicate arc IDs")
    unknown = sorted(set(retained) - set(candidates))
    if unknown:
        raise ContractError(f"retained graph contains non-candidate arcs: {unknown}")
    for arc_id, arc in retained.items():
        source = candidates[arc_id]
        for key in ("source", "vertices", "edges", "closed"):
            if arc.get(key) != source.get(key):
                raise ContractError(f"retained arc {arc_id} changed {key}")
        if not _same(arc.get("length"), source.get("length")):
            raise ContractError(f"retained arc {arc_id} changed length")
    resolved = set(resolved_edges)
    if len(resolved) != len(resolved_edges):
        raise ContractError("resolved MIQ structural edges contain duplicates")
    totals = {f"{scope}_{stage}_{quantity}": 0 if quantity == "arc_count" else 0.0
              for scope in ("field", "total")
              for stage in ("candidate", "retained", "realized")
              for quantity in ("arc_count", "length")}
    evidence = []
    for arc_id in sorted(candidates):
        arc = candidates[arc_id]
        required = {tuple(edge) for edge in arc["edges"]}
        kept = arc_id in retained
        realized = bool(kept and all_gates_passed and required.issubset(resolved))
        scopes = ("total", "field") if arc["source"] == "field" else ("total",)
        for scope in scopes:
            totals[f"{scope}_candidate_arc_count"] += 1
            totals[f"{scope}_candidate_length"] += float(arc["length"])
            if kept:
                totals[f"{scope}_retained_arc_count"] += 1
                totals[f"{scope}_retained_length"] += float(arc["length"])
            if realized:
                totals[f"{scope}_realized_arc_count"] += 1
                totals[f"{scope}_realized_length"] += float(arc["length"])
        evidence.append({
            "arc_id": arc_id, "source": arc["source"], "length": float(arc["length"]),
            "confidence": arc.get("confidence"),
            "patches": arc.get("patches"),
            "fit_error": arc.get("fit_error"),
            "graph_evidence": arc.get("evidence"),
            "candidate": True, "retained": kept, "realized": realized,
            "realization_requires_all_gates": True,
            "all_gates_passed": all_gates_passed,
            "required_edge_count": len(required),
            "resolved_edge_count": sum(edge in resolved for edge in required),
            "all_required_edges_resolved": required.issubset(resolved),
            "edges": [{"u": edge[0], "v": edge[1], "resolved": edge in resolved}
                      for edge in sorted(required)],
        })
    return totals, {"arcs": evidence}


def _zero_structure() -> dict[str, Any]:
    return {f"{scope}_{stage}_{quantity}": 0 if quantity == "arc_count" else 0.0
            for scope in ("field", "total")
            for stage in ("candidate", "retained", "realized")
            for quantity in ("arc_count", "length")}


def _suite_input(suite: Mapping[str, Any], key: str, label: str) -> tuple[Path, str]:
    item = _obj(_obj(suite.get("inputs"), f"{label}.inputs").get(key),
                f"{label}.inputs.{key}", FILE_REFERENCE_KEYS)
    path = _path(item["path"], Path.cwd(), f"{label}.inputs.{key}.path", directory=False)
    expected = _sha(item["sha256"], f"{label}.inputs.{key}.sha256")
    actual = sha256_file(path)
    if actual != expected:
        raise ContractError(f"{label}.inputs.{key} current SHA256 mismatch")
    return path, actual


def _evaluation_gate(path: Path, arm: Mapping[str, Any], label: str) -> tuple[dict[str, Any], Mapping[str, Any]]:
    report = _obj(read_json(path), f"{label}.evaluation")
    if report.get("schema_version") != "trimesh2quad.backend_evaluation.v1":
        raise ContractError(f"{label} backend evaluation schema mismatch")
    values = []
    for number in (1, 2, 3):
        gate = _obj(report.get(f"gate{number}"), f"{label}.gate{number}")
        if type(gate.get("passed")) is not bool:
            raise ContractError(f"{label}.gate{number}.passed must be boolean")
        values.append(gate["passed"])
    aggregate = all(values)
    if report.get("all_gates_passed") is not aggregate or arm.get("all_gates_passed") is not aggregate:
        raise ContractError(f"{label} aggregate Gate result is inconsistent")
    one, two, three = values
    return {"gate1_passed": one, "gate2_passed": two if one else None,
            "gate3_passed": three if one and two else None,
            "all_gates_passed": aggregate}, report


def _missing_gate(arm: Mapping[str, Any], label: str) -> dict[str, Any]:
    if arm.get("all_gates_passed") is not False:
        raise ContractError(f"{label} omitted evaluation but claims Gate success")
    return {"gate1_passed": False, "gate2_passed": None,
            "gate3_passed": None, "all_gates_passed": False}


def _arm_rows(rows: Any, expected: Mapping[str, Mapping[str, str]], phase: str,
              sources: Mapping[str, Mapping[str, str]], label: str) -> dict[str, Mapping[str, Any]]:
    values = _arr(rows, label)
    if [row.get("name") if isinstance(row, Mapping) else None for row in values] != list(expected):
        raise ContractError(f"{label} arm order/names differ from frozen protocol")
    result = {}
    for index, raw in enumerate(values):
        arm = _obj(raw, f"{label}[{index}]")
        name, definition = arm["name"], expected[arm["name"]]
        if arm.get("phase") != phase:
            raise ContractError(f"{label}.{name} phase mismatch")
        for key in ("field", "graph", "policy"):
            if arm.get(key) != definition[key]:
                raise ContractError(f"{label}.{name} {key} differs")
        source = sources[definition["field"]]
        if arm.get("source_field_sha256") != source["field_sha256"]:
            raise ContractError(f"{label}.{name} does not share its frozen field")
        if arm.get("source_report_sha256") != source["report_sha256"]:
            raise ContractError(f"{label}.{name} does not share its field report")
        if arm.get("field_state") != source["field_state"]:
            raise ContractError(f"{label}.{name} field state mismatch")
        for digest_key in ("pd1_sha256", "pd2_sha256"):
            _sha(arm.get(digest_key), f"{label}.{name}.{digest_key}")
        status = arm.get("status")
        if status not in {"passed", "scientific_failure", "skipped_dependency"}:
            raise ContractError(f"{label}.{name} invalid status")
        if (status == "passed") is not (arm.get("all_gates_passed") is True):
            raise ContractError(f"{label}.{name} status/Gate mismatch")
        result[name] = arm
    return result


def _adapter_evidence(
    suite_root: Path,
    arm: Mapping[str, Any],
    phase: str,
    source: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    role = arm["field"]
    expected_reference = f"shared/{phase}/fields/{role}"
    if arm.get("field_adapter") != expected_reference:
        raise ContractError(f"{label} field adapter path mismatch")
    directory = _path(
        suite_root / expected_reference,
        Path.cwd(),
        f"{label}.field_adapter",
        directory=True,
    )
    if suite_root not in directory.parents:
        raise ContractError(f"{label} field adapter escapes suite root")
    manifest_path = _path(
        directory / "adapter_manifest.json",
        Path.cwd(),
        f"{label}.adapter_manifest",
        directory=False,
    )
    manifest = _obj(read_json(manifest_path), f"{label}.adapter_manifest")
    if manifest.get("schema_version") != "trimesh2quad.face_direction_field.v1":
        raise ContractError(f"{label} adapter schema mismatch")
    if (
        manifest.get("source_field_sha256") != source["field_sha256"]
        or manifest.get("source_report_sha256") != source["report_sha256"]
        or manifest.get("pd1_sha256") != arm.get("pd1_sha256")
        or manifest.get("pd2_sha256") != arm.get("pd2_sha256")
    ):
        raise ContractError(f"{label} adapter SHA sharing mismatch")
    provenance = _obj(manifest.get("provenance"), f"{label}.adapter provenance")
    if (
        provenance.get("field_state") != source["field_state"]
        or provenance.get("angle_init") != source["angle_init"]
    ):
        raise ContractError(f"{label} adapter provenance mismatch")
    for name in ("PD1.txt", "PD2.txt"):
        expected = arm["pd1_sha256" if name == "PD1.txt" else "pd2_sha256"]
        if sha256_file(_path(directory / name, Path.cwd(), f"{label}.{name}", directory=False)) != expected:
            raise ContractError(f"{label} {name} SHA mismatch")
    return {"directory": str(directory), "manifest_sha256": sha256_file(manifest_path)}




def _graph_path(suite_root: Path, suite: Mapping[str, Any], reference: Any,
                label: str) -> Path:
    if reference == "input.geometry_graph":
        return _suite_input(suite, "geometry_graph", label)[0]
    return _relative_file(suite_root, reference, f"{label}.input_graph")


def _structure_for_arm(suite_root: Path, suite: Mapping[str, Any], mesh: Mesh,
                       arm: Mapping[str, Any], gate: Mapping[str, Any],
                       label: str) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    name = str(arm["name"])
    if name in {"Baseline", "GeoInit"}:
        if arm.get("input_graph") is not None:
            raise ContractError(f"{label} no-graph arm names a graph")
        return _zero_structure(), {"candidate_graph": None, "retained_graph": None,
                                  "resolved_edges": None, "arcs": []}, None
    reference = arm.get("input_graph")
    if reference is None:
        if name not in {"Complete-AllHard", "Complete-Selected", "Full"}:
            raise ContractError(f"{label} required input graph is missing")
        return _zero_structure(), {"candidate_graph": None, "retained_graph": None,
                                  "resolved_edges": None, "arcs": [],
                                  "reason": "completion dependency failed"}, None
    candidate_path = _graph_path(suite_root, suite, reference, label)
    candidate_sha = sha256_file(candidate_path)
    if _sha(arm.get("input_graph_sha256"), f"{label}.input_graph_sha256") != candidate_sha:
        raise ContractError(f"{label} input graph SHA256 mismatch")
    candidate = load_structural_graph(candidate_path, mesh, require_unique_global_edges=False)
    retained: Mapping[str, Any] | None
    retained_path: Path | None
    if name == "Complete-AllHard":
        if arm.get("selection") is not None:
            raise ContractError(f"{label} AllHard unexpectedly ran selection")
        retained, retained_path = candidate, candidate_path
    else:
        selection_path = _relative_file(suite_root, arm.get("selection"), f"{label}.selection")
        selection = _obj(read_json(selection_path), f"{label}.selection")
        if selection.get("schema_version") != "trimesh2quad.compatibility_report.v1":
            raise ContractError(f"{label} selection schema mismatch")
        success = selection.get("success")
        if type(success) is not bool or arm.get("selection_success") is not success:
            raise ContractError(f"{label} selection success mismatch")
        if success:
            retained_path = _relative_file(suite_root, arm.get("selected_graph"), f"{label}.selected_graph")
            retained = load_structural_graph(retained_path, mesh, require_unique_global_edges=False)
            if selection.get("retained_arc_ids") != sorted(str(arc["arc_id"]) for arc in retained["arcs"]):
                raise ContractError(f"{label} retained arc IDs disagree")
        else:
            if arm.get("selected_graph") is not None or arm.get("evaluation") is not None:
                raise ContractError(f"{label} failed selection published downstream artifacts")
            retained, retained_path = None, None
    resolved: list[tuple[int, int]] = []
    resolved_path = hard_path = None
    if retained is not None:
        if arm.get("evaluation") is None:
            raise ContractError(f"{label} retained graph was never evaluated")
        evaluation_path = _relative_file(suite_root, arm["evaluation"], f"{label}.evaluation")
        evaluation = _obj(read_json(evaluation_path), f"{label}.evaluation")
        layout = _obj(evaluation.get("artifact_layout"), f"{label}.artifact_layout")
        if layout.get("candidate_miq_directory") != "candidate_external_graph":
            raise ContractError(f"{label} did not use candidate external MIQ")
        miq_dir = evaluation_path.parent / "candidate_external_graph"
        resolved_path = _path(miq_dir / "miq_resolved_structural_edges.txt",
                              Path.cwd(), f"{label}.resolved edges", directory=False)
        hard_path = _path(miq_dir / "hard_edges.txt", Path.cwd(),
                          f"{label}.hard edges", directory=False)
        resolved = read_edges(resolved_path, mesh)
        submitted = read_edges(hard_path, mesh)
        if submitted != graph_edges(retained):
            raise ContractError(f"{label} submitted hard edges differ from retained arcs")
        if not set(resolved).issubset(submitted):
            raise ContractError(f"{label} MIQ resolved an edge that was not submitted")
        candidate_attempt = _obj(
            evaluation.get("candidate_miq"), f"{label}.candidate_miq"
        )
        if candidate_attempt.get("external_edge_count") != len(submitted):
            raise ContractError(f"{label} MIQ external edge count mismatch")
        artifacts = _obj(
            candidate_attempt.get("input_artifacts"),
            f"{label}.candidate_miq.input_artifacts",
        )
        if _obj(artifacts.get("mesh"), f"{label}.candidate mesh").get("sha256") != mesh.sha256:
            raise ContractError(f"{label} candidate MIQ mesh SHA mismatch")
        if _obj(artifacts.get("pd1"), f"{label}.candidate PD1").get("sha256") != arm["pd1_sha256"]:
            raise ContractError(f"{label} candidate MIQ PD1 SHA mismatch")
        if _obj(artifacts.get("pd2"), f"{label}.candidate PD2").get("sha256") != arm["pd2_sha256"]:
            raise ContractError(f"{label} candidate MIQ PD2 SHA mismatch")
        hard_artifact = _obj(
            artifacts.get("hard_edges"), f"{label}.candidate hard edges"
        )
        if hard_artifact.get("sha256") != sha256_file(hard_path):
            raise ContractError(f"{label} candidate MIQ hard-edge SHA mismatch")
        _, expected_miq_sha = _suite_input(suite, "miq_executable", label)
        if _obj(
            artifacts.get("miq_executable"),
            f"{label}.candidate MIQ executable",
        ).get("sha256") != expected_miq_sha:
            raise ContractError(f"{label} candidate MIQ executable SHA mismatch")
    structure, evidence = audit_arc_realization(candidate, retained, resolved,
                                                 all_gates_passed=bool(gate["all_gates_passed"]))
    if name == "GeometryOnly" and any(v for k, v in structure.items() if k.startswith("field_")):
        raise ContractError(f"{label} GeometryOnly contains field arcs")
    if name == "Complete-AllHard":
        for scope in ("field", "total"):
            for quantity in ("arc_count", "length"):
                if structure[f"{scope}_candidate_{quantity}"] != structure[f"{scope}_retained_{quantity}"]:
                    raise ContractError(f"{label} AllHard did not retain all arcs")
    evidence.update({
        "candidate_graph": {"path": str(candidate_path), "sha256": candidate_sha,
                            "arc_count": len(candidate["arcs"])},
        "retained_graph": None if retained_path is None else {
            "path": str(retained_path), "sha256": sha256_file(retained_path),
            "arc_count": len(retained["arcs"]) if retained is not None else 0},
        "resolved_edges": None if resolved_path is None else {
            "path": str(resolved_path), "sha256": sha256_file(resolved_path),
            "edge_count": len(resolved)},
        "submitted_hard_edges": None if hard_path is None else {
            "path": str(hard_path), "sha256": sha256_file(hard_path)},
        "length_summary": dict(structure),
    })
    return structure, evidence, candidate_sha


def _suite_protocol(report: Mapping[str, Any], mesh_id: str, split: str,
                    seed: int, mesh: Mesh, frozen: Mapping[str, Any], label: str) -> None:
    if report.get("schema_version") != SUITE_REPORT_SCHEMA:
        raise ContractError(f"{label} suite report schema mismatch")
    protocol = _obj(report.get("protocol"), f"{label}.protocol")
    if protocol.get("selected_seed") != seed or tuple(protocol.get("paired_seeds", ())) != SEEDS:
        raise ContractError(f"{label} seed contract mismatch")
    if protocol.get("primary_step") != PRIMARY_STEP or protocol.get("grid_res") != GRID_RES:
        raise ContractError(f"{label} step/grid contract mismatch")
    if tuple(protocol.get("development_mesh_ids", ())) != DEVELOPMENT_MESH_IDS or tuple(
            protocol.get("test_mesh_ids", ())) != TEST_MESH_IDS:
        raise ContractError(f"{label} dataset IDs mismatch")
    if tuple(protocol.get("alignment_penalties", ())) != ALIGNMENT_PENALTIES:
        raise ContractError(f"{label} completion penalties mismatch")
    miq = _obj(protocol.get("miq"), f"{label}.miq")
    for key, expected in {"mode": 3, "gsize": 16, "feature_angle_deg": 41.0,
                          "miq_iter": 0, "direct_round": 0}.items():
        if miq.get(key) != expected:
            raise ContractError(f"{label} MIQ {key} mismatch")
    if not _same(miq.get("near_zero_threshold"), frozen["near_zero_threshold"]):
        raise ContractError(f"{label} near-zero threshold differs from frozen config")
    if _obj(protocol.get("qex"), f"{label}.qex").get("planarize") != 0:
        raise ContractError(f"{label} QEx planarize mismatch")
    surface = protocol.get("surface_thresholds")
    if not isinstance(surface, list) or len(surface) != 2 or any(
            not _same(surface[i], frozen["surface_thresholds"][i]) for i in range(2)):
        raise ContractError(f"{label} surface thresholds differ from frozen config")
    mesh_report = _obj(report.get("mesh"), f"{label}.mesh")
    if (mesh_report.get("sha256"), mesh_report.get("vertex_count"),
            mesh_report.get("face_count"), mesh_report.get("edge_count")) != (
            mesh.sha256, mesh.vertex_count, mesh.face_count, mesh.edge_count):
        raise ContractError(f"{label} mesh contract mismatch")
    expected_split = "development" if mesh_id in DEVELOPMENT_MESH_IDS else "test"
    if split != expected_split or mesh.path.name != mesh_id:
        raise ContractError(f"{label} mesh/split mismatch")

def _complete_graph_sharing(sharing: Any, label: str) -> str | None:
    value = _obj(sharing, label)
    allhard = value.get("complete_allhard_graph_sha256")
    selected = value.get("complete_selected_graph_sha256")
    if (allhard is None) != (selected is None):
        raise ContractError(f"{label} AllHard/Selected graph SHA presence mismatch")
    if allhard is None:
        if value.get("complete_allhard_selected_same_graph") is not False:
            raise ContractError(f"{label} missing complete graphs have invalid sharing flag")
        return None
    digest = _sha(allhard, f"{label}.AllHard SHA")
    if (
        digest != _sha(selected, f"{label}.Selected SHA")
        or value.get("complete_allhard_selected_same_graph") is not True
    ):
        raise ContractError(f"{label} AllHard/Selected complete graph SHA mismatch")
    return digest



def _build_cell(cell: Mapping[str, Any], *, base: Path,
                dataset: Mapping[str, Mapping[str, Any]],
                frozen: Mapping[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    mesh_id, split, seed = str(cell["mesh"]), str(cell["split"]), int(cell["seed"])
    mesh = dataset[mesh_id]["mesh"]
    training_paths = _obj(cell["training"], f"cell {mesh_id}/{seed}.training", TRAINING_KEYS)
    base_root = _path(training_paths["baseline"], base, f"cell {mesh_id}/{seed}.baseline", directory=True)
    geo_root = _path(training_paths["geometry"], base, f"cell {mesh_id}/{seed}.geometry", directory=True)
    if base_root == geo_root:
        raise ContractError(f"cell {mesh_id}/{seed} does not isolate initialization")
    baseline = _read_training(base_root, "baseline", mesh, seed)
    geometry = _read_training(geo_root, "geometry", mesh, seed)
    common = compute_common_loss(baseline["probe_series"], geometry["probe_series"])

    suite_path = _path(cell["suite_report"], base, f"cell {mesh_id}/{seed}.suite", directory=False)
    if suite_path.name != "suite_report.json":
        raise ContractError("suite report path must name suite_report.json")
    suite_root, label = suite_path.parent.resolve(strict=True), f"suite {mesh_id}/{seed}"
    suite = _obj(read_json(suite_path), label)
    _suite_protocol(suite, mesh_id, split, seed, mesh, frozen, label)
    mesh_path, mesh_sha = _suite_input(suite, "mesh", label)
    if mesh_sha != mesh.sha256 or mesh_path.name != mesh_id:
        raise ContractError(f"{label} input mesh differs from dataset")
    input_hashes = {}
    for key in (
        "field_base", "field_base_report",
        "field_geometry", "field_geometry_report",
        "terminal.base", "terminal.base_report",
        "terminal.geometry", "terminal.geometry_report",
        "geometry_graph", "miq_executable", "qex_executable",
    ):
        _, input_hashes[key] = _suite_input(suite, key, label)
    expected_inputs = {
        "field_base": baseline["checkpoint"]["field_sha256"],
        "field_base_report": baseline["checkpoint"]["report_sha256"],
        "field_geometry": geometry["checkpoint"]["field_sha256"],
        "field_geometry_report": geometry["checkpoint"]["report_sha256"],
        "terminal.base": baseline["terminal"]["field_sha256"],
        "terminal.base_report": baseline["terminal"]["report_sha256"],
        "terminal.geometry": geometry["terminal"]["field_sha256"],
        "terminal.geometry_report": geometry["terminal"]["report_sha256"],
    }
    for key, expected in expected_inputs.items():
        if input_hashes[key] != expected:
            raise ContractError(f"{label} {key} is not its paired training artifact")
    primary = _arm_rows(suite.get("primary_arms"), PRIMARY_ARMS, "primary",
                        {"base": baseline["checkpoint"],
                         "geometry": geometry["checkpoint"]},
                        f"{label}.primary_arms")
    if suite.get("terminal_executed") is not True:
        raise ContractError(f"{label} omitted terminal evaluation")
    terminal = _arm_rows(suite.get("terminal_arms"), TERMINAL_ARMS, "terminal",
                         {"base": baseline["terminal"],
                          "geometry": geometry["terminal"]},
                         f"{label}.terminal_arms")
    _complete_graph_sharing(suite.get("sharing_invariants"), f"{label}.sharing")

    observations, arm_audits, candidate_shas = {}, [], {}
    for phase, arms in (("primary", primary), ("terminal", terminal)):
        for name, arm in arms.items():
            arm_label = f"{label}.{phase}.{name}"
            if arm.get("evaluation") is None:
                gate, evaluation_sha = _missing_gate(arm, arm_label), None
            else:
                evaluation_path = _relative_file(suite_root, arm["evaluation"], f"{arm_label}.evaluation")
                gate, _ = _evaluation_gate(evaluation_path, arm, arm_label)
                evaluation_sha = sha256_file(evaluation_path)
            structure, structure_audit, candidate_sha = _structure_for_arm(
                suite_root, suite, mesh, arm, gate, arm_label)
            candidate_shas[f"{phase}.{name}"] = candidate_sha
            checkpoint = "step1500" if phase == "primary" else "terminal"
            evidence = baseline if name in {"Baseline", "GeometryOnly", "Complete-AllHard", "Complete-Selected"} else geometry
            source_evidence = evidence["checkpoint" if phase == "primary" else "terminal"]
            adapter_audit = _adapter_evidence(
                suite_root, arm, phase, source_evidence, arm_label
            )
            training = dict(source_evidence)
            training.pop("field_sha256")
            training.pop("field_state")
            training.pop("report_sha256")
            training.pop("angle_init")
            training["time_to_common_loss"] = (
                common["baseline"] if phase == "terminal" and name == "Baseline"
                else common["geometry"] if phase == "terminal" and name == "GeoInit"
                else None)
            observations[name, checkpoint] = {
                "mesh": mesh_id, "split": split, "seed": seed, "arm": name,
                "checkpoint": checkpoint, "training": training,
                "gate": gate, "structure": structure,
            }
            arm_audits.append({"phase": phase, "arm": name, "checkpoint": checkpoint,
                               "evaluation_sha256": evaluation_sha, "adapter": adapter_audit, "gate": gate,
                               "structure": structure_audit})
    if candidate_shas["primary.Complete-AllHard"] != candidate_shas["primary.Complete-Selected"]:
        raise ContractError(f"{label} loaded AllHard/Selected graph SHA mismatch")
    audit = {
        "mesh": mesh_id, "split": split, "seed": seed,
        "suite_report": {"path": str(suite_path), "sha256": sha256_file(suite_path)},
        "training": {
            "baseline": {"root": str(base_root),
                         "checkpoint_field_sha256": baseline["checkpoint"]["field_sha256"],
                         "terminal_field_sha256": baseline["terminal"]["field_sha256"],
                         "trace_sha256": baseline["trace_sha256"],
                         "probe_series": baseline["probe_series"]},
            "geometry": {"root": str(geo_root),
                         "checkpoint_field_sha256": geometry["checkpoint"]["field_sha256"],
                         "terminal_field_sha256": geometry["terminal"]["field_sha256"],
                         "trace_sha256": geometry["trace_sha256"],
                         "probe_series": geometry["probe_series"]},
            "common_loss": common,
        },
        "arms": arm_audits,
    }
    return observations, audit


def _cell_specs(raw_cells: Any, base: Path) -> list[Mapping[str, Any]]:
    split = {**{name: "development" for name in DEVELOPMENT_MESH_IDS},
             **{name: "test" for name in TEST_MESH_IDS}}
    indexed, roots, suites = {}, set(), set()
    for index, raw in enumerate(_arr(raw_cells, "spec.cells")):
        cell = _obj(raw, f"spec.cells[{index}]", CELL_KEYS)
        mesh, seed = _str(cell["mesh"], f"cell[{index}].mesh"), _int(cell["seed"], f"cell[{index}].seed")
        if mesh not in split or cell["split"] != split[mesh] or seed not in SEEDS:
            raise ContractError(f"spec.cells[{index}] mesh/split/seed is not frozen")
        if (mesh, seed) in indexed:
            raise ContractError(f"duplicate observation-build cell {(mesh, seed)}")
        training = _obj(cell["training"], f"cell[{index}].training", TRAINING_KEYS)
        for role in ("baseline", "geometry"):
            path = _path(training[role], base, f"cell[{index}].{role}", directory=True)
            if path in roots:
                raise ContractError(f"training root reused across cells: {path}")
            roots.add(path)
        suite = _path(cell["suite_report"], base, f"cell[{index}].suite", directory=False)
        if suite in suites:
            raise ContractError(f"suite report reused across cells: {suite}")
        suites.add(suite)
        indexed[mesh, seed] = cell
    expected = {(mesh, seed) for mesh in (*DEVELOPMENT_MESH_IDS, *TEST_MESH_IDS) for seed in SEEDS}
    if set(indexed) != expected:
        raise ContractError(f"observation-build matrix incomplete; missing={sorted(expected-set(indexed))[:10]}")
    return [indexed[mesh, seed] for mesh in (*DEVELOPMENT_MESH_IDS, *TEST_MESH_IDS) for seed in SEEDS]


def assemble_observation_documents(*, frozen_config_sha256: str,
        dataset_manifest_sha256: str,
        cell_observations: Sequence[Mapping[tuple[str, str], Mapping[str, Any]]],
        cell_audits: Sequence[Mapping[str, Any]],
        source_spec_sha256: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Order and revalidate exactly 216 observations."""
    frozen_sha, dataset_sha = (_sha(frozen_config_sha256, "frozen config SHA"),
                               _sha(dataset_manifest_sha256, "dataset manifest SHA"))
    if len(cell_observations) != 24 or len(cell_audits) != 24:
        raise ContractError("observation builder requires exactly 24 audited cells")
    rows = []
    order = [(mesh, seed) for mesh in (*DEVELOPMENT_MESH_IDS, *TEST_MESH_IDS) for seed in SEEDS]
    expected_rows = {(arm, checkpoint) for arm, checkpoints in CHECKPOINTS.items() for checkpoint in checkpoints}
    for index, ((mesh, seed), cell_rows, audit) in enumerate(zip(order, cell_observations, cell_audits)):
        if audit.get("mesh") != mesh or audit.get("seed") != seed:
            raise ContractError(f"cell audit order mismatch at {index}")
        if set(cell_rows) != expected_rows:
            raise ContractError(f"cell {mesh}/{seed} does not contain nine observations")
        for arm, checkpoints in CHECKPOINTS.items():
            for checkpoint in checkpoints:
                rows.append(dict(cell_rows[arm, checkpoint]))
    document = {"schema_version": OBSERVATIONS_SCHEMA,
                "frozen_config_sha256": frozen_sha,
                "dataset": {"development_meshes": list(DEVELOPMENT_MESH_IDS),
                            "test_meshes": list(TEST_MESH_IDS)},
                "seeds": list(SEEDS), "observations": rows}
    claims_module._validate(document)
    audit = {
        "schema_version": BUILD_AUDIT_SCHEMA,
        "source": {"observation_build_spec_sha256": source_spec_sha256,
                   "frozen_config_sha256": frozen_sha,
                   "dataset_manifest_sha256": dataset_sha},
        "definitions": {
            "candidate": "every complete input-graph arc for the arm",
            "retained": "all candidate arcs for AllHard, or arcs in a successfully selected graph",
            "realized": "retained whole arc whose every real OBJ edge appears in candidate MIQ resolved edges, counted only when all three Gates pass",
            "length": "sum of validated ordered real-OBJ-edge arc lengths; arcs are indivisible",
            "field_scope": "only arcs with source=field",
            "total_scope": "geometry and field arcs",
            "common_loss_target": "max of paired Baseline/GeoInit minimum reachable fixed-probe losses",
            "time_to_common_loss": "first fixed probe with loss <= paired target",
        },
        "cell_count": 24, "observation_count": len(rows),
        "cells": [dict(value) for value in cell_audits],
    }
    return document, audit


def build_observations(spec: Any, *, base_dir: str | Path = ".",
                       source_spec_sha256: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    base = Path(base_dir).expanduser().resolve(strict=True)
    root = _obj(spec, "observation_build_spec", SPEC_KEYS)
    if root["schema_version"] != BUILD_SPEC_SCHEMA:
        raise ContractError("unsupported observation-build spec schema")
    frozen_path, frozen_sha = _file_ref(root["frozen_config"], base, "spec.frozen_config")
    dataset_path, dataset_sha = _file_ref(root["dataset_manifest"], base, "spec.dataset_manifest")
    frozen = _validate_frozen(read_json(frozen_path), frozen_sha, dataset_sha)
    dataset = _validate_dataset(read_json(dataset_path))
    cells = _cell_specs(root["cells"], base)
    cell_rows, audits = [], []
    for cell in cells:
        rows, audit = _build_cell(cell, base=base, dataset=dataset, frozen=frozen)
        cell_rows.append(rows)
        audits.append(audit)
    return assemble_observation_documents(
        frozen_config_sha256=frozen_sha, dataset_manifest_sha256=dataset_sha,
        cell_observations=cell_rows, cell_audits=audits,
        source_spec_sha256=source_spec_sha256)


def build_observations_from_file(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = Path(path).expanduser().resolve(strict=True)
    return build_observations(read_json(source), base_dir=source.parent,
                              source_spec_sha256=sha256_file(source))


__all__ = ["BUILD_AUDIT_SCHEMA", "BUILD_SPEC_SCHEMA",
           "assemble_observation_documents", "audit_arc_realization",
           "build_observations", "build_observations_from_file",
           "compute_common_loss"]
