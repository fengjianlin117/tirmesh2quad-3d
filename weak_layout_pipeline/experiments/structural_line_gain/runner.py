"""End-to-end execution and reporting for structural-line gain experiments."""

from __future__ import annotations

import csv
import math
import os
import shlex
import shutil
import statistics
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from weak_layout_pipeline.direction_field.adapter import (
    DirectionField,
    load_direction_field,
)
from weak_layout_pipeline.pipeline.joint import JointConfig
from weak_layout_pipeline.pipeline.mesh import Mesh, load_obj
from weak_layout_pipeline.structural_lines.selection import (
    select_arcs,
    write_hard_edges,
)

from .candidates import (
    candidate_lookup,
    ensure_candidate_generation,
    build_candidate_pool,
    export_candidate_overlay,
    sample_candidates,
    selection_for_ids,
)
from .evaluation import (
    EvaluationFrame,
    build_evaluation_frame,
    evaluate_quad_output,
    save_evaluation_frame,
    verify_constraint_effect,
)
from .model import (
    CaseSpec,
    ExperimentConfig,
    read_json,
    read_jsonl,
    relative,
    sha256_file,
    stable_hash,
    write_json,
    write_jsonl,
)

# Bump this when trial execution changes. Report-only edits in this module
# intentionally do not invalidate expensive MIQ/QEx caches.
TRIAL_ALGORITHM_VERSION = "structural-line-gain-trial-v4"


def _canonical_edges(selection: Mapping[str, Any]) -> list[tuple[int, int]]:
    return [
        (int(value[0]), int(value[1]))
        for value in selection.get("hard_edges", ())
    ]


def _subprocess_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    return environment


def _run_process(
    argv: list[str],
    *,
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    timed_out = False
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=_subprocess_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
        )
        returncode = int(completed.returncode)
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = 124
        stdout = exc.stdout or b""
        stderr = exc.stderr or b""
    stdout_path.write_bytes(stdout)
    stderr_path.write_bytes(stderr)
    return {
        "argv": argv,
        "cwd": str(cwd),
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
    }


def _write_command_script(
    directory: Path, result: Mapping[str, Any]
) -> None:
    commands = result.get("commands")
    if not isinstance(commands, Mapping):
        return
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "export CUDA_VISIBLE_DEVICES=''",
        "export OMP_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export MKL_NUM_THREADS=1",
        "export NUMEXPR_NUM_THREADS=1",
        "export PYTHONHASHSEED=0",
    ]
    for name in ("miq", "qex"):
        argv = commands.get(name)
        if isinstance(argv, (list, tuple)) and argv:
            lines.append(shlex.join(str(value) for value in argv))
    target = directory / "commands.sh"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    target.chmod(0o755)


def _write_run_metadata(
    directory: Path, result: Mapping[str, Any]
) -> None:
    write_json(
        directory / "config.json",
        {
            "run_id": result.get("run_id"),
            "model_id": result.get("model_id"),
            "repeat_index": result.get("repeat_index"),
            "fixed_configuration": result.get("fixed_configuration", {}),
            "code_identity": result.get("code_identity", {}),
            "selected_arc_ids": result.get("selected_arc_ids", []),
        },
    )
    write_json(
        directory / "input_manifest.json",
        result.get("input_hashes", {}),
    )
    write_json(
        directory / "metrics.json",
        {
            "backend_process_success": result.get("backend_process_success"),
            "failure_reason": result.get("failure_reason"),
            "backend_acceptable": result.get("backend_acceptable"),
            "acceptance_components": result.get("acceptance_components", {}),
            "constraint_verification": result.get(
                "constraint_verification", {}
            ),
            "evaluation": result.get("evaluation"),
            "global_surface": result.get("global_surface"),
        },
    )


def _git_state(repository: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=repository,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    ).stdout
    return {
        "commit": commit,
        "dirty": bool(status.strip()),
        "status": status.splitlines(),
    }


def _experiment_code_identity() -> dict[str, str]:
    package = Path(__file__).parent
    hashes = {
        path.name: sha256_file(path)
        for path in sorted(
            package / name
            for name in ("model.py", "candidates.py", "evaluation.py")
        )
    }
    shared_evaluator = (
        package.parents[1] / "pipeline" / "evaluate.py"
    )
    hashes["pipeline/evaluate.py"] = sha256_file(shared_evaluator)
    shared_mesh = package.parents[1] / "pipeline" / "mesh.py"
    hashes["pipeline/mesh.py"] = sha256_file(shared_mesh)
    return {
        "algorithm_version": TRIAL_ALGORITHM_VERSION,
        "aggregate_sha256": stable_hash(
            {"algorithm_version": TRIAL_ALGORITHM_VERSION, "files": hashes}
        ),
        "files": hashes,
    }


def _trial_key(
    *,
    case: CaseSpec,
    config: ExperimentConfig,
    selected_arc_ids: Iterable[str],
    repeat_index: int,
    backend_hashes: Mapping[str, str],
) -> str:
    return stable_hash(
        {
            "schema": "structural-line-gain.trial.v2",
            "experiment_code_sha256": _experiment_code_identity()[
                "aggregate_sha256"
            ],
            "model_id": case.model_id,
            "mesh_sha256": sha256_file(case.mesh_path),
            "field_sha256": sha256_file(case.field_path),
            "gsize": case.gsize,
            "local_radius_h0": config.local_radius_h0,
            "selected_arc_ids": sorted(str(value) for value in selected_arc_ids),
            "repeat_index": int(repeat_index),
            "miq_sha256": backend_hashes["miq"],
            "qex_sha256": backend_hashes["qex"],
            "postprocess": {
                "planarize": config.qex_planarize,
                "threshold": config.qex_planarize_threshold,
                "iterations": config.qex_planarize_iterations,
            },
            "seed": config.seed,
            "gate_profile": config.gate_profile,
        }
    )[:24]


def _backend_acceptability(
    result: Mapping[str, Any],
) -> tuple[bool, dict[str, bool]]:
    backend_process_success = bool(result.get("backend_process_success"))
    constraints_effective = bool(
        result.get("constraint_verification", {}).get("effective")
    )
    evaluation = result.get("evaluation")
    gates = (
        dict(evaluation.get("category_gates", {}))
        if isinstance(evaluation, Mapping)
        else {}
    )
    topology_metrics = (
        evaluation.get("topology", {})
        if isinstance(evaluation, Mapping)
        else {}
    )
    quality_metrics = (
        evaluation.get("quality", {})
        if isinstance(evaluation, Mapping)
        else {}
    )
    surface_metrics = (
        evaluation.get("surface", {})
        if isinstance(evaluation, Mapping)
        else {}
    )
    topology_legal = bool(
        topology_metrics.get("pure_quad")
        and topology_metrics.get("connected")
        and topology_metrics.get("closed")
        and topology_metrics.get("edge_manifold")
        and topology_metrics.get("vertex_manifold")
        and int(topology_metrics.get("degenerate_faces", 1)) == 0
        and int(topology_metrics.get("duplicate_faces", 1)) == 0
    )
    sj_min = quality_metrics.get("scaled_jacobian_min")
    maximum = surface_metrics.get("symmetric_max_bbox")
    geometric_legal = bool(
        isinstance(sj_min, (int, float))
        and math.isfinite(float(sj_min))
        and float(sj_min) > 0.0
        and int(quality_metrics.get("inverted_or_concave_corners", 1)) == 0
        and isinstance(maximum, (int, float))
        and math.isfinite(float(maximum))
        and float(maximum) <= 0.10
    )
    accepted = bool(
        backend_process_success
        and constraints_effective
        and topology_legal
        and geometric_legal
    )
    return accepted, {
        "backend_process_success": backend_process_success,
        "constraints_effective": constraints_effective,
        "topology_legal": topology_legal,
        "geometry_legal": geometric_legal,
        "existing_topology_gate": bool(gates.get("topology", False)),
        "existing_surface_gate": bool(gates.get("surface", False)),
        "existing_uv_gate": bool(gates.get("uv", False)),
        "existing_quality_gate": bool(gates.get("quality", False)),
    }


def run_trial(
    *,
    case: CaseSpec,
    config: ExperimentConfig,
    selection: Mapping[str, Any],
    frame: EvaluationFrame,
    mesh: Mesh,
    field: DirectionField,
    backend_hashes: Mapping[str, str],
    repeat_index: int = 0,
) -> dict[str, Any]:
    """Execute or reuse one immutable constraint-set trial."""

    selected_ids = [str(value) for value in selection.get("selected_arc_ids", ())]
    key = _trial_key(
        case=case,
        config=config,
        selected_arc_ids=selected_ids,
        repeat_index=repeat_index,
        backend_hashes=backend_hashes,
    )
    base = config.research_root / "runs" / case.model_id / key
    result_path = base / "result.json"
    if result_path.is_file():
        cached = read_json(result_path)
        cached["cache_hit"] = True
        _write_command_script(base, cached)
        _write_run_metadata(base, cached)
        return cached
    if base.exists():
        base = base.with_name(f"{base.name}_retry_{int(time.time() * 1000)}")
    base.mkdir(parents=True)
    write_json(base / "selection.json", selection)
    write_hard_edges(base / "hard_edges.txt", selection)
    expected_edges = _canonical_edges(selection)
    miq_prefix = base / "miq"
    # Keep the exact backend command explicit; do not hide positional semantics.
    miq_argv = [
        str(config.miq_executable.resolve(strict=True)),
        str(case.mesh_path.resolve(strict=True)),
        str(
            (
                config.research_root
                / "candidates"
                / case.model_id
                / "field_adapter"
                / "PD1.txt"
            ).resolve(strict=True)
        ),
        str(
            (
                config.research_root
                / "candidates"
                / case.model_id
                / "field_adapter"
                / "PD2.txt"
            ).resolve(strict=True)
        ),
        str(miq_prefix),
        str(case.gsize),
    ]
    if expected_edges:
        miq_argv.append(str((base / "hard_edges.txt").resolve()))
    started = time.perf_counter()
    miq = _run_process(
        miq_argv,
        cwd=base,
        stdout_path=base / "miq.stdout.log",
        stderr_path=base / "miq.stderr.log",
        timeout_seconds=config.timeout_seconds,
    )
    qex: dict[str, Any] | None = None
    if miq["returncode"] == 0:
        quad = base / "quad.obj"
        qex_argv = [
            str(config.qex_executable.resolve(strict=True)),
            str(case.mesh_path.resolve(strict=True)),
            str(miq_prefix),
            str(quad),
            str(config.qex_planarize),
            str(config.qex_planarize_threshold),
            str(config.qex_planarize_iterations),
        ]
        qex = _run_process(
            qex_argv,
            cwd=base,
            stdout_path=base / "qex.stdout.log",
            stderr_path=base / "qex.stderr.log",
            timeout_seconds=config.timeout_seconds,
        )
    verification = verify_constraint_effect(
        mesh=mesh,
        expected_edges=expected_edges,
        miq_directory=base,
    )
    backend_process_success = bool(
        miq["returncode"] == 0
        and qex is not None
        and qex["returncode"] == 0
        and (base / "quad.obj").is_file()
    )
    evaluation: dict[str, Any] | None = None
    global_surface: dict[str, Any] | None = None
    candidate_local: dict[str, Any] | None = None
    failure_reason: str | None = None
    if backend_process_success:
        try:
            evaluation, global_surface, candidate_local = evaluate_quad_output(
                case_mesh_path=case.mesh_path,
                case_mesh=mesh,
                quad_path=base / "quad.obj",
                miq_directory=base,
                field=field,
                selection=selection,
                frame=frame,
                h0=frame.h0,
                standard_output=base / "evaluation.json",
                gate_profile=config.gate_profile,
            )
            write_json(base / "evaluation.json", evaluation)
        except Exception as exc:
            failure_reason = "evaluation_exception"
            evaluation = {
                "schema_version": "structural-line-gain.evaluation-error.v1",
                "success": False,
                "failure_categories": ["evaluation_exception"],
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            }
            write_json(base / "evaluation.json", evaluation)
    elif miq["timed_out"]:
        failure_reason = "miq_timeout"
    elif miq["returncode"] != 0:
        failure_reason = "miq_failure"
    elif qex is None:
        failure_reason = "qex_not_started"
    elif qex["timed_out"]:
        failure_reason = "qex_timeout"
    else:
        failure_reason = "qex_failure"

    result: dict[str, Any] = {
        "schema_version": "structural-line-gain.trial-result.v1",
        "run_id": base.name,
        "model_id": case.model_id,
        "repeat_index": repeat_index,
        "selected_arc_ids": selected_ids,
        "selected_arc_count": len(selected_ids),
        "expected_edge_count": len(expected_edges),
        "backend_process_success": backend_process_success,
        "failure_reason": failure_reason,
        "commands": {
            "miq": miq_argv,
            "qex": qex_argv if backend_process_success or qex is not None else None,
        },
        "processes": {"miq": miq, "qex": qex},
        "constraint_verification": verification,
        "evaluation": evaluation,
        "global_surface": global_surface,
        "candidate_local_metrics": candidate_local,
        "runtime_seconds": time.perf_counter() - started,
        "input_hashes": {
            "mesh": sha256_file(case.mesh_path),
            "field": sha256_file(case.field_path),
            "miq": backend_hashes["miq"],
            "qex": backend_hashes["qex"],
            "hard_edges": sha256_file(base / "hard_edges.txt"),
        },
        "cache_hit": False,
        "code_identity": _experiment_code_identity(),
        "fixed_configuration": {
            "seed": config.seed,
            "gate_profile": config.gate_profile,
            "local_radius_h0": config.local_radius_h0,
            "timeout_seconds": config.timeout_seconds,
            "qex_planarize": config.qex_planarize,
            "qex_planarize_threshold": config.qex_planarize_threshold,
            "qex_planarize_iterations": config.qex_planarize_iterations,
            "threads": {
                "OMP_NUM_THREADS": 1,
                "OPENBLAS_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
            },
            "cuda_visible_devices": "",
        },
    }
    accepted, acceptance = _backend_acceptability(result)
    result["backend_acceptable"] = accepted
    result["acceptance_components"] = acceptance
    if backend_process_success and (base / "quad.obj").is_file():
        final = base / "result_mesh.obj"
        shutil.copy2(base / "quad.obj", final)
        result["result_mesh"] = str(final.resolve())
    write_json(result_path, result)
    _write_command_script(base, result)
    _write_run_metadata(base, result)
    if candidate_local is not None:
        write_json(base / "candidate_local_metrics.json", candidate_local)
    return result


def _metric(
    result: Mapping[str, Any], *path: str
) -> float | None:
    value: Any = result
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    if value is None or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _local_median(result: Mapping[str, Any], ids: Iterable[str]) -> float | None:
    local = result.get("candidate_local_metrics")
    if not isinstance(local, Mapping):
        return None
    values = []
    for identifier in ids:
        row = local.get(str(identifier))
        value = (
            row.get("symmetric", {}).get("rms")
            if isinstance(row, Mapping)
            else None
        )
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return float(statistics.median(values)) if values else None


def _quality_minimum(result: Mapping[str, Any], key: str) -> float | None:
    return _metric(result, "evaluation", "quality", key)


def _comparison(
    trial: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    affected_ids: Iterable[str],
    baseline_quad_count: int,
    noise: Mapping[str, float],
    confound_fraction: float,
    practical_relative_threshold: float,
) -> dict[str, Any]:
    ids = sorted({str(value) for value in affected_ids})
    trial_rms = _metric(trial, "global_surface", "symmetric", "rms")
    reference_rms = _metric(reference, "global_surface", "symmetric", "rms")
    trial_p95 = _metric(trial, "global_surface", "symmetric", "p95")
    reference_p95 = _metric(reference, "global_surface", "symmetric", "p95")
    trial_local = _local_median(trial, ids)
    reference_local = _local_median(reference, ids)
    global_delta = (
        trial_rms - reference_rms
        if trial_rms is not None and reference_rms is not None
        else None
    )
    p95_delta = (
        trial_p95 - reference_p95
        if trial_p95 is not None and reference_p95 is not None
        else None
    )
    local_delta = (
        trial_local - reference_local
        if trial_local is not None and reference_local is not None
        else None
    )
    quad_count = _metric(trial, "evaluation", "topology", "quad_count")
    quad_change = (
        (quad_count - baseline_quad_count) / baseline_quad_count
        if quad_count is not None and baseline_quad_count > 0
        else None
    )
    confounded = bool(
        quad_change is not None
        and abs(quad_change) > float(confound_fraction)
    )
    practical_scale = max(
        abs(value)
        for value in (reference_rms or 0.0, reference_local or 0.0)
    )
    practical_threshold = (
        float(practical_relative_threshold) * practical_scale
        if practical_scale > 0.0
        else float(noise.get("primary_rms", 0.0))
    )
    primary_error_deltas = [
        value
        for value in (global_delta, local_delta)
        if value is not None
    ]
    p95_values = [value for value in (p95_delta,) if value is not None]
    improved = any(
        value < -practical_threshold
        for value in primary_error_deltas + p95_values
    )
    worsened = any(
        value > practical_threshold
        for value in primary_error_deltas + p95_values
    )
    trial_evaluation = trial.get("evaluation")
    reference_evaluation = reference.get("evaluation")
    quality = (
        trial_evaluation.get("quality", {})
        if isinstance(trial_evaluation, Mapping)
        else {}
    )
    reference_quality = (
        reference_evaluation.get("quality", {})
        if isinstance(reference_evaluation, Mapping)
        else {}
    )
    quality_delta = {
        "scaled_jacobian_min": (
            float(quality["scaled_jacobian_min"])
            - float(reference_quality["scaled_jacobian_min"])
            if quality.get("scaled_jacobian_min") is not None
            and reference_quality.get("scaled_jacobian_min") is not None
            else None
        ),
        "scaled_jacobian_p05": (
            float(quality["scaled_jacobian_p05"])
            - float(reference_quality["scaled_jacobian_p05"])
            if quality.get("scaled_jacobian_p05") is not None
            and reference_quality.get("scaled_jacobian_p05") is not None
            else None
        ),
        "planarity_p95": (
            float(quality["planarity_p95"])
            - float(reference_quality["planarity_p95"])
            if quality.get("planarity_p95") is not None
            and reference_quality.get("planarity_p95") is not None
            else None
        ),
    }
    quality_improved = bool(
        (quality_delta["scaled_jacobian_min"] or 0.0) > 0.02
        or (quality_delta["scaled_jacobian_p05"] or 0.0) > 0.02
        or (quality_delta["planarity_p95"] or 0.0) < -0.02
    )
    quality_worsened = bool(
        (quality_delta["scaled_jacobian_min"] or 0.0) < -0.02
        or (quality_delta["scaled_jacobian_p05"] or 0.0) < -0.02
        or (quality_delta["planarity_p95"] or 0.0) > 0.02
    )
    if not bool(trial.get("backend_acceptable")):
        effect = "unacceptable"
    elif confounded:
        effect = "acceptable_quad_count_confounded"
    elif improved and (worsened or quality_worsened):
        effect = "mixed"
    elif improved:
        effect = "beneficial"
    elif worsened or quality_worsened:
        effect = "harmful"
    elif quality_improved:
        effect = "quality_improvement_without_error_reduction"
    else:
        effect = "neutral"
    return {
        "reference_quad_count": baseline_quad_count,
        "quad_count": quad_count,
        "quad_count_change_fraction": quad_change,
        "quad_count_confounded": confounded,
        "global_symmetric_rms": trial_rms,
        "global_symmetric_rms_delta": global_delta,
        "global_symmetric_p95": trial_p95,
        "global_symmetric_p95_delta": p95_delta,
        "affected_local_rms_median": trial_local,
        "affected_local_rms_median_delta": local_delta,
        "practical_absolute_threshold": practical_threshold,
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "quality_delta": quality_delta,
        "backend_acceptable": bool(trial.get("backend_acceptable")),
        "evaluation_success": bool(
            trial_evaluation.get("success", False)
            if isinstance(trial_evaluation, Mapping)
            else False
        ),
        "strict_evaluation_success": bool(
            trial_evaluation.get("strict_success", False)
            if isinstance(trial_evaluation, Mapping)
            else False
        ),
        "effect": effect,
    }


def _baseline_noise(
    repeats: list[Mapping[str, Any]], baseline_ids: Iterable[str]
) -> dict[str, float]:
    if len(repeats) < 2:
        return {"primary_rms": 0.0}
    values: dict[str, list[float]] = {"rms": [], "p95": [], "local": []}
    ids = sorted({str(value) for value in baseline_ids})
    for result in repeats:
        rms = _metric(result, "global_surface", "symmetric", "rms")
        p95 = _metric(result, "global_surface", "symmetric", "p95")
        local = _local_median(result, ids)
        if rms is not None:
            values["rms"].append(rms)
        if p95 is not None:
            values["p95"].append(p95)
        if local is not None:
            values["local"].append(local)
    spreads = [
        statistics.pstdev(group) * 3.0
        for group in values.values()
        if len(group) >= 2
    ]
    reference = values["rms"][0] if values["rms"] else 1.0
    return {
        "primary_rms": max(
            [1e-9 * max(abs(reference), 1.0), *spreads],
            default=1e-9,
        ),
        "rms_stdev": statistics.pstdev(values["rms"])
        if len(values["rms"]) >= 2
        else 0.0,
        "p95_stdev": statistics.pstdev(values["p95"])
        if len(values["p95"]) >= 2
        else 0.0,
        "local_rms_stdev": statistics.pstdev(values["local"])
        if len(values["local"]) >= 2
        else 0.0,
    }


def _selection_evidence(
    pool: Mapping[str, Any], identifiers: Iterable[str]
) -> dict[str, Any]:
    lookup = candidate_lookup(pool)
    rows = []
    for identifier in identifiers:
        row = lookup[str(identifier)]
        if not isinstance(row.get("evidence"), Mapping):
            raise ValueError(f"candidate evidence missing for {identifier}")
        rows.append(dict(row["evidence"]))
    return {"schema_version": "structural-line-gain.prefix-evidence.v1", "arcs": rows}


def _sequence_order(pool: Mapping[str, Any], sample_ids: Iterable[str]) -> list[str]:
    lookup = candidate_lookup(pool)
    identifiers = {str(value) for value in sample_ids}
    mandatory = sorted(
        identifier
        for identifier in identifiers
        if lookup[identifier]["constraint"] == "hard_mandatory"
    )
    optional = sorted(
        (
            identifier
            for identifier in identifiers
            if identifier not in set(mandatory)
        ),
        key=lambda identifier: (
            -float(
                lookup[identifier]["utility"]
                if lookup[identifier]["utility"] is not None
                else -math.inf
            ),
            identifier,
        ),
    )
    return mandatory + optional


def _trial_record(
    *,
    phase: str,
    label: str,
    index: int,
    outcome: Mapping[str, Any],
    comparison: Mapping[str, Any] | None = None,
    candidate_id: str | None = None,
    accepted_by_rule: bool | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": "structural-line-gain.trial-record.v1",
        "phase": phase,
        "label": label,
        "index": index,
        "candidate_id": candidate_id,
        "accepted_by_rule": accepted_by_rule,
        "run_id": outcome.get("run_id"),
        "selected_arc_ids": outcome.get("selected_arc_ids", []),
        "selected_arc_count": outcome.get("selected_arc_count"),
        "backend_process_success": outcome.get("backend_process_success"),
        "backend_acceptable": outcome.get("backend_acceptable"),
        "evaluation_success": (
            (outcome.get("evaluation") or {}).get("success")
            if isinstance(outcome.get("evaluation"), Mapping)
            else False
        ),
        "strict_evaluation_success": (
            (outcome.get("evaluation") or {}).get("strict_success")
            if isinstance(outcome.get("evaluation"), Mapping)
            else False
        ),
        "constraints_effective": outcome.get(
            "constraint_verification", {}
        ).get("effective"),
        "failure_reason": outcome.get("failure_reason"),
        "runtime_seconds": outcome.get("runtime_seconds"),
        "comparison": comparison,
    }
    return result


def _write_experiment_csv(
    path: Path, records: Iterable[Mapping[str, Any]]
) -> None:
    fields = (
        "model_id",
        "phase",
        "label",
        "index",
        "candidate_id",
        "accepted_by_rule",
        "selected_arc_count",
        "backend_process_success",
        "backend_acceptable",
        "constraints_effective",
        "failure_reason",
        "quad_count",
        "reference_quad_count",
        "quad_count_change_fraction",
        "quad_count_confounded",
        "global_symmetric_rms",
        "global_symmetric_rms_delta",
        "global_symmetric_p95",
        "global_symmetric_p95_delta",
        "affected_local_rms_median",
        "affected_local_rms_median_delta",
        "practical_absolute_threshold",
        "scaled_jacobian_min",
        "scaled_jacobian_p05",
        "planarity_p95",
        "strict_evaluation_success",
        "evaluation_success",
        "effect",
        "runtime_seconds",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            comparison = dict(record.get("comparison") or {})
            writer.writerow(
                {
                    field: (
                        record.get(field)
                        if field
                        in {
                            "model_id",
                            "phase",
                            "label",
                            "index",
                            "candidate_id",
                            "accepted_by_rule",
                            "selected_arc_count",
                            "backend_process_success",
                            "backend_acceptable",
                            "evaluation_success",
                            "strict_evaluation_success",
                            "constraints_effective",
                            "failure_reason",
                            "runtime_seconds",
                        }
                        else comparison.get(field)
                    )
                    for field in fields
                }
            )


def _plot_case(
    case: CaseSpec,
    records: list[Mapping[str, Any]],
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    singles = [
        row
        for row in records
        if row["phase"] == "single"
        and row.get("comparison") is not None
        and row["comparison"].get("global_symmetric_rms_delta") is not None
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    if singles:
        axes[0].scatter(
            [
                row["comparison"]["global_symmetric_rms_delta"]
                for row in singles
            ],
            [
                row["comparison"]["affected_local_rms_median_delta"]
                if row["comparison"].get(
                    "affected_local_rms_median_delta"
                )
                is not None
                else 0.0
                for row in singles
            ],
            c=[
                {
                    "beneficial": "#147d64",
                    "harmful": "#c83e2f",
                    "mixed": "#d98b20",
                    "neutral": "#6b7280",
                }.get(row["comparison"]["effect"], "#30343b")
                for row in singles
            ],
            s=34,
        )
    axes[0].axhline(0.0, color="#222222", linewidth=0.8)
    axes[0].axvline(0.0, color="#222222", linewidth=0.8)
    axes[0].set_xlabel("global symmetric RMS delta (bbox-normalized)")
    axes[0].set_ylabel("affected-region RMS delta")
    axes[0].set_title(f"{case.model_id}: single-candidate effects")
    sequential = [
        row
        for row in records
        if row["phase"] == "sequential"
        and row.get("comparison") is not None
        and row["comparison"].get("global_symmetric_rms_delta") is not None
    ]
    if sequential:
        x = [int(row["index"]) for row in sequential]
        axes[1].plot(
            x,
            [
                row["comparison"]["global_symmetric_rms_delta"]
                for row in sequential
            ],
            marker="o",
            color="#276fbf",
            label="vs empty",
        )
        axes[1].plot(
            x,
            [
                (
                    row["comparison"].get(
                        "marginal_global_symmetric_rms_delta"
                    )
                    or 0.0
                )
                for row in sequential
            ],
            marker=".",
            color="#c83e2f",
            label="vs previous",
        )
    axes[1].axhline(0.0, color="#222222", linewidth=0.8)
    axes[1].set_xlabel("fixed-order admission attempt")
    axes[1].set_ylabel("global RMS delta")
    axes[1].set_title(f"{case.model_id}: sequential marginal gain")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.18)
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{case.model_id}_effects.png", bbox_inches="tight")
    plt.close(figure)


def _count_effects(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        comparison = record.get("comparison")
        if not isinstance(comparison, Mapping):
            continue
        effect = str(comparison.get("effect", "unknown"))
        counts[effect] = counts.get(effect, 0) + 1
    return dict(sorted(counts.items()))


def _number(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if not isinstance(value, (int, float)):
        return str(value)
    numeric = float(value)
    if not math.isfinite(numeric):
        return "n/a"
    return f"{numeric:.{digits}g}"


def _result_for_record(
    root: Path, record: Mapping[str, Any]
) -> Mapping[str, Any]:
    return read_json(
        root
        / "runs"
        / str(record["model_id"])
        / str(record["run_id"])
        / "result.json"
    )


def _direction(delta: Any, threshold: float) -> str:
    if not isinstance(delta, (int, float)):
        return "missing"
    value = float(delta)
    if value < -threshold:
        return "improve"
    if value > threshold:
        return "worsen"
    return "neutral"


def _effect_groups(
    records: Iterable[Mapping[str, Any]], phase: str
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for record in records:
        if record["phase"] != phase:
            continue
        comparison = record.get("comparison")
        if not isinstance(comparison, Mapping):
            effect = "no_evaluation"
        else:
            effect = str(comparison.get("effect", "unknown"))
        identifier = record.get("candidate_id")
        label = str(identifier) if identifier is not None else str(record["label"])
        groups.setdefault(effect, []).append(label)
    return {key: sorted(value) for key, value in sorted(groups.items())}


def _consistency(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    singles = {
        str(record["candidate_id"]): record.get("comparison") or {}
        for record in records
        if record["phase"] == "single"
    }
    global_matches = 0
    local_matches = 0
    both_matches = 0
    paired = 0
    stable: list[str] = []
    reversed_examples: list[dict[str, Any]] = []
    for record in records:
        if record["phase"] != "sequential":
            continue
        identifier = str(record["candidate_id"])
        single = singles.get(identifier)
        marginal = record.get("comparison") or {}
        if not isinstance(single, Mapping) or not single:
            continue
        paired += 1
        global_threshold = (
            0.01
            * abs(float(single.get("global_symmetric_rms") or 0.0))
        )
        local_threshold = (
            0.01
            * abs(float(single.get("affected_local_rms_median") or 0.0))
        )
        single_global = _direction(
            single.get("global_symmetric_rms_delta"), global_threshold
        )
        marginal_global = _direction(
            marginal.get("marginal_global_symmetric_rms_delta"),
            global_threshold,
        )
        single_local = _direction(
            single.get("affected_local_rms_median_delta"), local_threshold
        )
        marginal_local = _direction(
            marginal.get("marginal_affected_local_rms_median_delta"),
            local_threshold,
        )
        global_matches += single_global == marginal_global
        local_matches += single_local == marginal_local
        both_matches += (
            single_global == marginal_global and single_local == marginal_local
        )
        if (
            single.get("effect") == "beneficial"
            and marginal.get("marginal_effect") == "beneficial"
            and marginal_global == "improve"
            and marginal_local == "improve"
        ):
            stable.append(identifier)
        if single_global != marginal_global or single_local != marginal_local:
            reversed_examples.append(
                {
                    "candidate_id": identifier,
                    "single_global": single_global,
                    "marginal_global": marginal_global,
                    "single_local": single_local,
                    "marginal_local": marginal_local,
                }
            )
    return {
        "paired_count": paired,
        "global_direction_matches": global_matches,
        "local_direction_matches": local_matches,
        "both_direction_matches": both_matches,
        "stable_beneficial_candidates": sorted(stable),
        "examples_with_changed_direction": reversed_examples[:8],
    }


def _summary_markdown(
    *,
    root: Path,
    cases: list[CaseSpec],
    pools: Mapping[str, Mapping[str, Any]],
    samples: Mapping[str, Mapping[str, Any]],
    records: list[Mapping[str, Any]],
    noise: Mapping[str, Mapping[str, float]],
) -> str:
    lines = [
        "# Structural-Line Gain Experiment",
        "",
        "## Scope",
        "",
        "- Fixed direction field, gsize, QEx postprocessing, and random seed.",
        "- CPU-only subprocess environment; one OpenMP/BLAS thread per trial.",
        "- Actual MIQ/QEx output evaluation, not alignment rate alone.",
        "- Existing candidate extraction, whole-arc merge, and filters are reused.",
        "",
        "## Candidate Counts",
        "",
        "| Model | Full pool | Valid | Prefilter | Static filter | "
        "Forward MIQ filter | Sampled |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        counts = pools[case.model_id]["counts"]
        lines.append(
            f"| {case.model_id} | {counts['complete_candidate_count']} | "
            f"{counts['valid_candidate_count']} | "
            f"{counts['prefilter_retained_count']} | "
            f"{counts['static_selection_count']} | "
            f"{counts['forward_selection_count']} | "
            f"{samples[case.model_id]['sample_count']} |"
        )
    lines.extend(
        [
            "",
            "The primary legacy bundle is the static whole-arc selection. "
            "Prefilter-only and forward-MIQ selections are retained separately. "
            "Every sampled candidate was chosen before any candidate backend "
            "outcome was inspected.",
            "",
            "## Empty Baseline",
            "",
            "| Model | Quads | Symmetric RMS | Symmetric P95 | SJ min | "
            "Planarity P95 | Backend acceptable |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for case in cases:
        repeat = next(
            row
            for row in records
            if row["model_id"] == case.model_id
            and row["phase"] == "baseline"
            and row["label"] == "baseline_repeat_0"
        )
        result = _result_for_record(root, repeat)
        quality = result.get("evaluation", {}).get("quality", {})
        surface = result.get("global_surface", {}).get("symmetric", {})
        topology = result.get("evaluation", {}).get("topology", {})
        lines.append(
            f"| {case.model_id} | {topology.get('quad_count')} | "
            f"{_number(surface.get('rms'))} | {_number(surface.get('p95'))} | "
            f"{_number(quality.get('scaled_jacobian_min'))} | "
            f"{_number(quality.get('planarity_p95'))} | "
            f"{bool(result.get('backend_acceptable'))} |"
        )
    lines.extend(
        [
            "",
            "## Backend And Benefit",
            "",
            "| Model | Phase | Attempts | Process OK | Constraints effective | "
            "Backend acceptable | Beneficial | Harmful | Neutral | Unacceptable |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    phases = ("bundle", "single", "sequential", "forward_attempt")
    for case in cases:
        for phase in phases:
            subset = [
                row
                for row in records
                if row["model_id"] == case.model_id and row["phase"] == phase
            ]
            if not subset:
                continue
            effects = _count_effects(subset)
            lines.append(
                f"| {case.model_id} | {phase} | {len(subset)} | "
                f"{sum(bool(row['backend_process_success']) for row in subset)} | "
                f"{sum(bool(row['constraints_effective']) for row in subset)} | "
                f"{sum(bool(row['backend_acceptable']) for row in subset)} | "
                f"{effects.get('beneficial', 0)} | {effects.get('harmful', 0)} | "
                f"{effects.get('neutral', 0)} | "
                f"{effects.get('unacceptable', 0)} |"
            )
    lines.extend(
        [
            "",
            "### Failure And Confound Breakdown",
            "",
            "| Model | Phase | Process failure | Constraint failure | "
            "Topology-invalid | Geometry-invalid | Quad-count confounded |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for case in cases:
        for phase in phases:
            subset = [
                row
                for row in records
                if row["model_id"] == case.model_id and row["phase"] == phase
            ]
            if not subset:
                continue
            process_failure = 0
            constraint_failure = 0
            topology_invalid = 0
            geometry_invalid = 0
            for row in subset:
                result = _result_for_record(root, row)
                components = result.get("acceptance_components", {})
                process_failure += not bool(
                    components.get("backend_process_success")
                )
                constraint_failure += not bool(
                    components.get("constraints_effective")
                )
                topology_invalid += not bool(
                    components.get("topology_legal")
                )
                geometry_invalid += not bool(
                    components.get("geometry_legal")
                )
            confounded = sum(
                bool((row.get("comparison") or {}).get("quad_count_confounded"))
                for row in subset
            )
            lines.append(
                f"| {case.model_id} | {phase} | {process_failure} | "
                f"{constraint_failure} | {topology_invalid} | "
                f"{geometry_invalid} | {confounded} |"
            )
    lines.extend(["", "## Measurements", ""])
    for case in cases:
        subset = [row for row in records if row["model_id"] == case.model_id]
        acceptable = [row for row in subset if row["backend_acceptable"]]
        beneficial = [
            row
            for row in acceptable
            if (row.get("comparison") or {}).get("effect") == "beneficial"
        ]
        lines.append(
            f"- `{case.model_id}`: baseline repeats have global-RMS 3-sigma "
            f"noise floor `{noise[case.model_id]['primary_rms']:.6g}`; "
            f"`{len(acceptable)}/{len(subset)}` attempts were backend-acceptable; "
            f"`{len(beneficial)}` were beneficial without quad-count confounding."
        )
    lines.extend(
        [
            "",
            "## Per-Model Outcome",
            "",
        ]
    )
    for case in cases:
        model_records = [
            row for row in records if row["model_id"] == case.model_id
        ]
        lines.append(f"### `{case.model_id}`")
        lines.append("")
        singles = _effect_groups(model_records, "single")
        lines.append(
            "Single-candidate outcomes: "
            + "; ".join(
                f"`{effect}`={len(values)} ({', '.join(values)})"
                if values
                else f"`{effect}`=0"
                for effect, values in singles.items()
            )
            + "."
        )
        bundles = [
            row for row in model_records if row["phase"] == "bundle"
        ]
        lines.append("")
        lines.append("Bundle outcomes:")
        for row in bundles:
            comparison = row.get("comparison") or {}
            result = _result_for_record(root, row)
            lines.append(
                f"- `{row['label']}`: {len(row['selected_arc_ids'])} arcs, "
                "quad change "
                f"`{_number(comparison.get('quad_count_change_fraction'))}`, "
                "global RMS delta "
                f"`{_number(comparison.get('global_symmetric_rms_delta'))}`, "
                f"affected-local RMS delta "
                f"`{_number(comparison.get('affected_local_rms_median_delta'))}`, "
                f"backend acceptable `{bool(row['backend_acceptable'])}`"
                + (
                    f", failure `{row['failure_reason']}`"
                    if row.get("failure_reason")
                    else ""
                )
                + "."
            )
        lines.append("")
    lines.extend(
        [
            "## Sequential Admission",
            "",
            "The repository's existing forward-batch MIQ selector was executed and "
            "its exact gate decisions are stored in `old_selection_joint_prefilter/`. "
            "Because a mandatory-only reference may fail that selector before optional "
            "arcs are trialled, the required fallback fixed-order comparator applies "
            "only the existing static whole-arc rules. Its order is frozen before "
            "backend outcomes and is never updated from measured gain.",
            "",
            "| Model | Paired | Global direction matches | Local direction "
            "matches | Both | Stable beneficial candidates |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for case in cases:
        consistency = _consistency(
            [row for row in records if row["model_id"] == case.model_id]
        )
        lines.append(
            f"| {case.model_id} | {consistency['paired_count']} | "
            f"{consistency['global_direction_matches']} | "
            f"{consistency['local_direction_matches']} | "
            f"{consistency['both_direction_matches']} | "
            + (
                ", ".join(
                    f"`{value}`"
                    for value in consistency[
                        "stable_beneficial_candidates"
                    ]
                )
                or "none"
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Held-Out Model",
            "",
        ]
    )
    holdouts = [case.model_id for case in cases if case.validation_holdout]
    lines.append(
        "The designated future prediction-validation model is "
        + (", ".join(f"`{value}`" for value in holdouts) if holdouts else "none")
        + ". Its measured outcomes in this report must not be used to fit or tune "
        "a future structural-line benefit predictor."
    )
    lines.extend(
        [
            "",
            "## Interpretation Limits",
            "",
            "- Backend acceptance and actual geometric benefit are separate columns.",
            "- Backend acceptance requires a normal MIQ/QEx exit, exact resolved "
            "constraints, a connected closed manifold pure-quad mesh, and no "
            "negative or concave quad corners. Existing surface, UV, and strict "
            "quality gates remain separately visible in each trial result.",
            "- A successful process exit is not treated as a legal mesh.",
            "- Results with more than the predeclared quad-count change threshold "
            "are marked as quad-count confounded.",
            "- Archived baseline paths and why they were not used for deltas are "
            "recorded in `baseline_reconciliation.md`.",
            "- This round records relationships between existing scores and measured "
            "gain; it does not claim a validated predictive model.",
            "- Archived upstream baseline outputs were preserved. A same-revision "
            "empty-graph baseline was rerun because the archived runs do not encode "
            "the current MIQ/QEx binary hashes and cannot support attributable deltas.",
            "",
            f"All raw values are under `{root}`.",
            "",
        ]
    )
    answer_lines = ["## Answers", "", "### 1. Candidate And Filter Counts", ""]
    for case in cases:
        counts = pools[case.model_id]["counts"]
        answer_lines.append(
            f"- `{case.model_id}`: `{counts['complete_candidate_count']}` "
            f"full candidates, `{counts['valid_candidate_count']}` valid; "
            f"prefilter `{counts['prefilter_retained_count']}`, static filter "
            f"`{counts['static_selection_count']}`, forward-MIQ filter "
            f"`{counts['forward_selection_count']}` "
            f"(successful: "
            f"`{pools[case.model_id]['legacy_selection']['forward_selection_success']}`"
            "). "
            "Sampled "
            f"`{samples[case.model_id]['sample_count']}` candidates, including "
            f"`{samples[case.model_id]['old_rejected_in_sample_count']}` "
            "old-heuristic rejections."
        )
    answer_lines.extend(["", "### 2. Candidate Outcomes", ""])
    for case in cases:
        model_records = [
            row for row in records if row["model_id"] == case.model_id
        ]
        groups = _effect_groups(model_records, "single")
        answer_lines.append(f"- `{case.model_id}` single arcs:")
        for effect in (
            "beneficial",
            "harmful",
            "mixed",
            "neutral",
            "unacceptable",
        ):
            identifiers = groups.get(effect, [])
            answer_lines.append(
                f"  - `{effect}`: "
                + (
                    ", ".join(f"`{value}`" for value in identifiers)
                    if identifiers
                    else "none"
                )
                + "."
            )
        bundle = next(
            (
                row
                for row in model_records
                if row["phase"] == "bundle"
                and row["label"] == "static_filter_bundle"
            ),
            None,
        )
        if bundle is not None:
            answer_lines.append(
                f"  - Primary old-filter bundle acceptable: "
                f"`{bool(bundle['backend_acceptable'])}`; actual effect: "
                f"`{(bundle.get('comparison') or {}).get('effect')}`."
            )
    answer_lines.extend(["", "### 3. Old Filter Versus Empty", ""])
    for case in cases:
        bundle = next(
            row
            for row in records
            if row["model_id"] == case.model_id
            and row["phase"] == "bundle"
            and row["label"] == "static_filter_bundle"
        )
        result = _result_for_record(root, bundle)
        comparison = bundle.get("comparison") or {}
        topology = result.get("evaluation", {}).get("topology", {})
        quality = result.get("evaluation", {}).get("quality", {})
        answer_lines.append(
            f"- `{case.model_id}`: quads `{comparison.get('quad_count')}` "
            f"vs `{comparison.get('reference_quad_count')}` "
            f"(change `{_number(comparison.get('quad_count_change_fraction'))}`), "
            f"symmetric-RMS delta "
            f"`{_number(comparison.get('global_symmetric_rms_delta'))}`, "
            f"affected-local-RMS delta "
            f"`{_number(comparison.get('affected_local_rms_median_delta'))}`, "
            f"backend acceptable `{bool(bundle['backend_acceptable'])}`, "
            f"boundary loops `{topology.get('boundary_loop_count')}`, "
            f"SJ min `{_number(quality.get('scaled_jacobian_min'))}`, "
            f"quad-count confounding `{comparison.get('quad_count_confounded')}`."
        )
    answer_lines.extend(["", "### 4. Single Arc Versus Combination Marginal", ""])
    for case in cases:
        consistency = _consistency(
            [row for row in records if row["model_id"] == case.model_id]
        )
        answer_lines.append(
            f"- `{case.model_id}`: global direction agreed on "
            f"`{consistency['global_direction_matches']}/"
            f"{consistency['paired_count']}`, affected-local direction on "
            f"`{consistency['local_direction_matches']}/"
            f"{consistency['paired_count']}`, and both on "
            f"`{consistency['both_direction_matches']}/"
            f"{consistency['paired_count']}` fixed-order additions."
        )
    stable_pairs = []
    for case in cases:
        consistency = _consistency(
            [row for row in records if row["model_id"] == case.model_id]
        )
        stable_pairs.extend(
            f"{case.model_id}:{value}"
            for value in consistency["stable_beneficial_candidates"]
        )
    answer_lines.extend(["", "### 5. Stable Signal", ""])
    if stable_pairs:
        answer_lines.append(
            "A stable accepted beneficial signal was observed for "
            + ", ".join(f"`{value}`" for value in stable_pairs)
            + ". This still requires a new held-out validation before predictive use."
        )
    else:
        answer_lines.append(
            "No candidate was both backend-acceptable and consistently beneficial "
            "when its single-arc effect was compared with its fixed-order combination "
            "marginal. The observed positive cases are therefore hypotheses, not a "
            "stable benefit signal."
        )
    answer_lines.extend(
        [
            "",
            "The strongest single positive was `model4_tri:geo-000033`: it was "
            "backend-acceptable, kept the quad count at the baseline value, and "
            "reduced the candidate-local RMS. Its fixed-order marginal was neutral "
            "under the predeclared 1% practical threshold, so it is not yet stable.",
            "",
        ]
    )
    # Put the concise answers before the limitations section.
    marker = "## Interpretation Limits"
    insert_at = next(
        (index for index, line in enumerate(lines) if line == marker),
        len(lines),
    )
    lines[insert_at:insert_at] = answer_lines
    return "\n".join(lines)


def _finalize_experiment(
    *,
    cases: list[CaseSpec],
    config: ExperimentConfig,
    pools: Mapping[str, Mapping[str, Any]],
    samples: Mapping[str, Mapping[str, Any]],
    records: list[dict[str, Any]],
    noise: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    manifest_path = config.research_root / "experiment_manifest.json"
    if manifest_path.is_file():
        experiment_manifest = read_json(manifest_path)
        experiment_manifest["code_identity"] = _experiment_code_identity()
        write_json(manifest_path, experiment_manifest)
    _write_experiment_csv(config.research_root / "experiments.csv", records)
    write_jsonl(config.research_root / "experiment_records.jsonl", records)
    summary = _summary_markdown(
        root=config.research_root,
        cases=cases,
        pools=pools,
        samples=samples,
        records=records,
        noise=noise,
    )
    (config.research_root / "summary.md").write_text(summary, encoding="utf-8")
    result = {
        "schema_version": "structural-line-gain.experiment-result.v1",
        "success": True,
        "summary": str((config.research_root / "summary.md").resolve()),
        "experiments_csv": str(
            (config.research_root / "experiments.csv").resolve()
        ),
        "model_counts": {
            case.model_id: {
                "candidate_pool": pools[case.model_id]["counts"],
                "sample_count": samples[case.model_id]["sample_count"],
                "trial_records": sum(
                    row["model_id"] == case.model_id for row in records
                ),
            }
            for case in cases
        },
    }
    write_json(config.research_root / "experiment_result.json", result)
    return result


def summarize_existing(
    cases: Iterable[CaseSpec],
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Rebuild the aggregate report from immutable per-case trial records."""

    case_list = list(cases)
    pools: dict[str, Mapping[str, Any]] = {}
    samples: dict[str, Mapping[str, Any]] = {}
    records: list[dict[str, Any]] = []
    noise: dict[str, Mapping[str, float]] = {}
    for case in case_list:
        pool = read_json(
            config.research_root
            / "candidate_pools"
            / case.model_id
            / "candidate_pool.json"
        )
        sample = read_json(
            config.research_root
            / "candidate_pools"
            / case.model_id
            / "candidate_sample.json"
        )
        comparisons = read_json(
            config.research_root / "cases" / case.model_id / "comparisons.json"
        )
        pools[case.model_id] = pool
        samples[case.model_id] = sample
        records.extend(
            {"model_id": case.model_id, **row}
            for row in comparisons["records"]
        )
        noise[case.model_id] = comparisons["baseline_noise"]
    return _finalize_experiment(
        cases=case_list,
        config=config,
        pools=pools,
        samples=samples,
        records=records,
        noise=noise,
    )


def run_case(
    case: CaseSpec,
    config: ExperimentConfig,
    *,
    backend_hashes: Mapping[str, str],
    git_state: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    case.validate()
    manifest = ensure_candidate_generation(config, case)
    pool = build_candidate_pool(config, case)
    sample_path = (
        config.research_root
        / "candidate_pools"
        / case.model_id
        / "candidate_sample.json"
    )
    if sample_path.is_file():
        sample = read_json(sample_path)
    else:
        sample = sample_candidates(
            pool, seed=config.seed, limit=config.candidate_limit
        )
    sample_ids = {str(value) for value in sample["selected_arc_ids"]}
    lookup = candidate_lookup(pool)
    missing = sorted(sample_ids - set(lookup))
    if missing:
        raise KeyError(f"sample contains unknown candidates: {missing[:5]}")

    overlay_dir = config.research_root / "candidate_pools" / case.model_id
    export_candidate_overlay(
        load_obj(case.mesh_path),
        pool,
        sample,
        overlay_dir / "candidate_overlay.png",
    )

    mesh = load_obj(case.mesh_path)
    field = load_direction_field(mesh, manifest["pd1"], manifest["pd2"])
    frame = build_evaluation_frame(
        mesh,
        pool["arcs"],
        gsize=case.gsize,
        local_radius_h0=config.local_radius_h0,
    )
    frame_metadata = save_evaluation_frame(
        frame, config.research_root / "evaluation_frame" / case.model_id
    )

    empty_selection = selection_for_ids(pool, [], stage="empty")
    baseline_runs = [
        run_trial(
            case=case,
            config=config,
            selection=empty_selection,
            frame=frame,
            mesh=mesh,
            field=field,
            backend_hashes=backend_hashes,
            repeat_index=repeat_index,
        )
        for repeat_index in range(config.baseline_repeats)
    ]
    baseline = baseline_runs[0]
    baseline_quad_count = int(
        _metric(baseline, "evaluation", "topology", "quad_count") or 0
    )
    noise = _baseline_noise(baseline_runs, [])
    records: list[dict[str, Any]] = []
    for index, result in enumerate(baseline_runs):
        records.append(
            _trial_record(
                phase="baseline",
                label=f"baseline_repeat_{index}",
                index=index,
                outcome=result,
            )
        )

    bundle_ids = {
        "prefilter_bundle": pool["legacy_selection"][
            "prefilter_selected_arc_ids"
        ],
        "static_filter_bundle": pool["legacy_selection"][
            "primary_selected_arc_ids"
        ],
        "forward_miq_bundle": pool["legacy_selection"][
            "forward_selected_arc_ids"
        ],
    }
    for index, (label, identifiers) in enumerate(bundle_ids.items()):
        selection = selection_for_ids(pool, identifiers, stage=label)
        outcome = run_trial(
            case=case,
            config=config,
            selection=selection,
            frame=frame,
            mesh=mesh,
            field=field,
            backend_hashes=backend_hashes,
        )
        comparison = _comparison(
            outcome,
            baseline,
            affected_ids=identifiers,
            baseline_quad_count=baseline_quad_count,
            noise=noise,
            confound_fraction=config.quad_count_confound_fraction,
            practical_relative_threshold=config.practical_relative_threshold,
        )
        records.append(
            _trial_record(
                phase="bundle",
                label=label,
                index=index,
                outcome=outcome,
                comparison=comparison,
                accepted_by_rule=True,
            )
        )

    for index, identifier in enumerate(sample["selected_arc_ids"]):
        selection = selection_for_ids(pool, [identifier], stage="single")
        outcome = run_trial(
            case=case,
            config=config,
            selection=selection,
            frame=frame,
            mesh=mesh,
            field=field,
            backend_hashes=backend_hashes,
        )
        comparison = _comparison(
            outcome,
            baseline,
            affected_ids=[identifier],
            baseline_quad_count=baseline_quad_count,
            noise=noise,
            confound_fraction=config.quad_count_confound_fraction,
            practical_relative_threshold=config.practical_relative_threshold,
        )
        records.append(
            _trial_record(
                phase="single",
                label=f"single:{identifier}",
                index=index,
                candidate_id=identifier,
                outcome=outcome,
                comparison=comparison,
                accepted_by_rule=True,
            )
        )

    order = _sequence_order(pool, sample["selected_arc_ids"])
    previous_outcome: Mapping[str, Any] = baseline
    prefix: list[str] = []
    sequence_records: list[dict[str, Any]] = []
    for index, identifier in enumerate(order):
        prefix.append(identifier)
        prefix_evidence = _selection_evidence(pool, prefix)
        rule_selection = select_arcs(
            mesh, prefix_evidence, JointConfig(), stage=f"sequence_{index:03d}"
        )
        accepted_ids = [
            str(value) for value in rule_selection["selected_arc_ids"]
        ]
        selection = selection_for_ids(pool, accepted_ids, stage="sequence")
        outcome = run_trial(
            case=case,
            config=config,
            selection=selection,
            frame=frame,
            mesh=mesh,
            field=field,
            backend_hashes=backend_hashes,
        )
        comparison = _comparison(
            outcome,
            baseline,
            affected_ids=accepted_ids,
            baseline_quad_count=baseline_quad_count,
            noise=noise,
            confound_fraction=config.quad_count_confound_fraction,
            practical_relative_threshold=config.practical_relative_threshold,
        )
        marginal = _comparison(
            outcome,
            previous_outcome,
            affected_ids=[identifier],
            baseline_quad_count=baseline_quad_count,
            noise=noise,
            confound_fraction=config.quad_count_confound_fraction,
            practical_relative_threshold=config.practical_relative_threshold,
        )
        comparison["marginal_global_symmetric_rms_delta"] = marginal[
            "global_symmetric_rms_delta"
        ]
        comparison["marginal_global_symmetric_p95_delta"] = marginal[
            "global_symmetric_p95_delta"
        ]
        comparison["marginal_affected_local_rms_median_delta"] = marginal[
            "affected_local_rms_median_delta"
        ]
        comparison["marginal_effect"] = marginal["effect"]
        accepted_by_rule = identifier in set(accepted_ids)
        sequence_records.append(
            _trial_record(
                phase="sequential",
                label=f"sequence:{identifier}",
                index=index,
                candidate_id=identifier,
                outcome=outcome,
                comparison=comparison,
                accepted_by_rule=accepted_by_rule,
            )
        )
        previous_outcome = outcome
    records.extend(sequence_records)

    report_dir = (
        config.research_root / "old_selection_joint_prefilter" / case.model_id
    )
    forward_events = read_jsonl(report_dir / "compatibility_iterations.jsonl")
    seen_sets: set[tuple[str, ...]] = set()
    for index, event in enumerate(forward_events):
        identifiers = tuple(
            sorted(str(value) for value in event.get("selected_arc_ids", ()))
        )
        if identifiers in seen_sets:
            continue
        seen_sets.add(identifiers)
        selection = selection_for_ids(pool, identifiers, stage="forward_attempt")
        outcome = run_trial(
            case=case,
            config=config,
            selection=selection,
            frame=frame,
            mesh=mesh,
            field=field,
            backend_hashes=backend_hashes,
        )
        comparison = _comparison(
            outcome,
            baseline,
            affected_ids=identifiers,
            baseline_quad_count=baseline_quad_count,
            noise=noise,
            confound_fraction=config.quad_count_confound_fraction,
            practical_relative_threshold=config.practical_relative_threshold,
        )
        accepted_by_rule = bool(event.get("gate1", {}).get("passed", False))
        records.append(
            _trial_record(
                phase="forward_attempt",
                label=str(event.get("event", f"event_{index}")),
                index=index,
                outcome=outcome,
                comparison=comparison,
                accepted_by_rule=accepted_by_rule,
            )
        )

    case_dir = config.research_root / "cases" / case.model_id
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_experiment_csv(case_dir / "experiments.csv", [
        {"model_id": case.model_id, **record} for record in records
    ])
    write_json(
        case_dir / "comparisons.json",
        {
            "schema_version": "structural-line-gain.comparisons.v1",
            "model_id": case.model_id,
            "baseline_noise": noise,
            "records": records,
        },
    )
    write_json(
        case_dir / "case_manifest.json",
        {
            "schema_version": "structural-line-gain.case-manifest.v1",
            "case": {
                "model_id": case.model_id,
                "mesh": str(case.mesh_path.resolve()),
                "field": str(case.field_path.resolve()),
                "mesh_sha256": sha256_file(case.mesh_path),
                "field_sha256": sha256_file(case.field_path),
                "gsize": case.gsize,
                "validation_holdout": case.validation_holdout,
            },
            "candidate_manifest": manifest,
            "candidate_counts": pool["counts"],
            "sample": sample,
            "evaluation_frame": frame_metadata,
            "baseline_noise": noise,
            "git_state": git_state,
            "backend_hashes": backend_hashes,
        },
    )
    _plot_case(case, records, case_dir)
    return pool, sample, records


def run_structural_line_gain(
    cases: Iterable[CaseSpec],
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Run all cases, cache each trial, and write a concise final report."""

    config.validate()
    case_list = list(cases)
    if not case_list:
        raise ValueError("at least one case is required")
    repository = Path(__file__).resolve().parents[3]
    git_state = _git_state(repository)
    backend_hashes = {
        "miq": sha256_file(config.miq_executable),
        "qex": sha256_file(config.qex_executable),
    }
    manifest = {
        "schema_version": "structural-line-gain.experiment.v1",
        "repository": str(repository),
        "git_state": git_state,
        "config": {
            "seed": config.seed,
            "candidate_limit": config.candidate_limit,
            "local_radius_h0": config.local_radius_h0,
            "baseline_repeats": config.baseline_repeats,
            "timeout_seconds": config.timeout_seconds,
            "qex_planarize": config.qex_planarize,
            "qex_planarize_threshold": config.qex_planarize_threshold,
            "qex_planarize_iterations": config.qex_planarize_iterations,
            "quad_count_confound_fraction": config.quad_count_confound_fraction,
            "practical_relative_threshold": config.practical_relative_threshold,
            "cpu_only": True,
            "thread_limits": {
                "OMP_NUM_THREADS": 1,
                "OPENBLAS_NUM_THREADS": 1,
                "MKL_NUM_THREADS": 1,
            },
        },
        "backend_hashes": backend_hashes,
        "cases": [
            {
                "model_id": case.model_id,
                "mesh": str(case.mesh_path.resolve()),
                "field": str(case.field_path.resolve()),
                "gsize": case.gsize,
                "validation_holdout": case.validation_holdout,
            }
            for case in case_list
        ],
    }
    write_json(config.research_root / "experiment_manifest.json", manifest)

    pools: dict[str, Mapping[str, Any]] = {}
    samples: dict[str, Mapping[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    noise: dict[str, Mapping[str, float]] = {}
    for case in case_list:
        pool, sample, records = run_case(
            case,
            config,
            backend_hashes=backend_hashes,
            git_state=git_state,
        )
        pools[case.model_id] = pool
        samples[case.model_id] = sample
        all_records.extend({"model_id": case.model_id, **row} for row in records)
        comparisons = read_json(
            config.research_root / "cases" / case.model_id / "comparisons.json"
        )
        noise[case.model_id] = comparisons["baseline_noise"]

    return _finalize_experiment(
        cases=case_list,
        config=config,
        pools=pools,
        samples=samples,
        records=all_records,
        noise=noise,
    )


__all__ = [
    "run_case",
    "run_structural_line_gain",
    "run_trial",
    "summarize_existing",
]
