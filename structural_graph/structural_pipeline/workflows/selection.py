"""Whole-arc compatibility selection driven by strict MIQ UV diagnostics."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..core.io import (
    ContractError,
    Mesh,
    atomic_output_dir,
    decode_subprocess_output,
    graph_edges,
    read_pd_file,
    sha256_file,
    validate_structural_graph,
    write_edges,
    write_json,
)
from ..evaluation.gates import gate1
from ..evaluation.uv import (
    NEAR_ZERO_CANDIDATES,
    analyze_miq_uv,
    compatibility_key,
    compatibility_key_json,
)


@dataclass(frozen=True)
class MIQConfig:
    executable: Path
    gsize: int = 16
    mode: int = 3
    feature_angle_deg: float = 41.0
    miq_iter: int = 0
    direct_round: int = 0
    near_zero_threshold: float = 1e-5
    timeout_seconds: int = 7200

    def validate(self) -> None:
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise ContractError(f"MIQ executable is not runnable: {self.executable}")
        if self.gsize != 16 or self.mode != 3 or self.miq_iter != 0:
            raise ContractError("v1 freezes MIQ to mode=3, gsize=16, miq_iter=0")
        if self.direct_round != 0 or self.feature_angle_deg != 41.0:
            raise ContractError("v1 freezes direct_round=0 and feature_angle=41")
        if self.near_zero_threshold not in NEAR_ZERO_CANDIDATES:
            raise ContractError(
                "near-zero threshold must be one predeclared candidate"
            )
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise ContractError("MIQ timeout_seconds must be a positive integer")


@dataclass
class MIQEvaluation:
    selected_arc_ids: tuple[str, ...]
    returncode: int
    diagnostics: dict[str, Any] | None
    key: tuple[int, int, int, int, float]
    directory: Path
    run_record: dict[str, Any]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _selection_digest(ids: Iterable[str]) -> str:
    canonical = "\n".join(sorted(ids)).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def run_miq_only(
    mesh: Mesh,
    pd1_path: str | Path,
    pd2_path: str | Path,
    out_dir: str | Path,
    config: MIQConfig,
    *,
    edges: Sequence[tuple[int, int]] | None,
    selected_arc_ids: Sequence[str] = (),
) -> MIQEvaluation:
    """Run one immutable MIQ attempt. QEx is intentionally not invoked here."""
    config.validate()
    executable_path = config.executable.expanduser().resolve(strict=True)
    mesh_path = mesh.path.expanduser().resolve(strict=True)
    resolved_pd1 = Path(pd1_path).expanduser().resolve(strict=True)
    resolved_pd2 = Path(pd2_path).expanduser().resolve(strict=True)
    read_pd_file(resolved_pd1, mesh.face_count)
    read_pd_file(resolved_pd2, mesh.face_count)
    mesh_sha256 = sha256_file(mesh_path)
    if mesh_sha256 != mesh.sha256:
        raise ContractError("mesh changed after it was loaded")
    with atomic_output_dir(out_dir) as work:
        prefix = work / "miq"
        edge_path: Path | None = None
        if edges is not None:
            edge_path = work / "hard_edges.txt"
            write_edges(edge_path, edges)
        argv = [
            str(executable_path),
            str(mesh_path),
            str(resolved_pd1),
            str(resolved_pd2),
            str(prefix),
            str(config.gsize),
            str(config.mode),
            f"{config.feature_angle_deg:g}",
            str(config.miq_iter),
            str(config.direct_round),
        ]
        if edge_path is not None:
            argv.append(str(edge_path))
        replay_argv = list(argv)
        replay_argv[0] = "${MIQ_EXECUTABLE}"
        replay_argv[1] = "${INPUT_MESH}"
        replay_argv[2] = "${FIELD_ADAPTER_DIR}/PD1.txt"
        replay_argv[3] = "${FIELD_ADAPTER_DIR}/PD2.txt"
        replay_argv[4] = "${MIQ_ATTEMPT_DIR}/miq"
        if edge_path is not None:
            replay_argv[-1] = "${MIQ_ATTEMPT_DIR}/hard_edges.txt"
        started_at = _utc_now()
        start = time.monotonic()
        timed_out = False
        try:
            completed = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=config.timeout_seconds,
                check=False,
            )
            returncode = int(completed.returncode)
            stdout, stderr = completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout = decode_subprocess_output(exc.stdout)
            stderr = decode_subprocess_output(exc.stderr)
            stderr += f"\nTIMEOUT after {config.timeout_seconds}s\n"
        elapsed = time.monotonic() - start
        (work / "stdout.log").write_text(stdout, encoding="utf-8")
        (work / "stderr.log").write_text(stderr, encoding="utf-8")
        diagnostics: dict[str, Any] | None = None
        diagnostic_error: str | None = None
        uv_path = Path(f"{prefix}_uv.txt")
        fuv_path = Path(f"{prefix}_fuv.txt")
        seams_path = Path(f"{prefix}_seams.txt")
        singularities_path = Path(f"{prefix}_singularities_detailed.txt")
        required_artifacts = {
            "uv": uv_path,
            "fuv": fuv_path,
            "seams": seams_path,
        }
        artifact_evidence = {
            name: {
                "relative_path": path.name,
                "present": path.is_file(),
                "sha256": sha256_file(path) if path.is_file() else None,
            }
            for name, path in required_artifacts.items()
        }
        singularity_evidence = {
            "relative_path": singularities_path.name,
            "present": singularities_path.is_file(),
            "sha256": (
                sha256_file(singularities_path)
                if singularities_path.is_file() else None
            ),
        }
        if returncode == 0:
            missing_artifacts = [
                name for name, evidence in artifact_evidence.items()
                if not evidence["present"]
            ]
            if missing_artifacts:
                diagnostic_error = (
                    "MIQ success omitted QEx-required artifacts: "
                    + ", ".join(missing_artifacts)
                )
                returncode = 66
            else:
                try:
                    diagnostics = analyze_miq_uv(
                        mesh,
                        uv_path,
                        fuv_path,
                        near_zero_threshold=config.near_zero_threshold,
                    )
                except Exception as exc:
                    diagnostic_error = f"{type(exc).__name__}: {exc}"
                    returncode = 65
        key = compatibility_key(diagnostics, miq_failed=returncode != 0)
        record = {
            "schema_version": "trimesh2quad.miq_attempt.v1",
            "argv": argv,
            "executed_argv": argv,
            "argv_semantics": "exact executed argv, including atomic staging paths",
            "replay_argv": replay_argv,
            "replay_placeholders": {
                "MIQ_EXECUTABLE": "the recorded MIQ executable with the recorded SHA256",
                "INPUT_MESH": "the recorded input OBJ with the recorded SHA256",
                "FIELD_ADAPTER_DIR": "directory containing the recorded PD1.txt and PD2.txt",
                "MIQ_ATTEMPT_DIR": "directory containing this run.json and MIQ outputs",
            },
            "input_artifacts": {
                "miq_executable": {
                    "executed_path": str(executable_path),
                    "replay_path": "${MIQ_EXECUTABLE}",
                    "sha256": sha256_file(executable_path),
                },
                "mesh": {
                    "executed_path": str(mesh_path),
                    "replay_path": "${INPUT_MESH}",
                    "sha256": mesh_sha256,
                },
                "pd1": {
                    "executed_path": str(resolved_pd1),
                    "replay_path": "${FIELD_ADAPTER_DIR}/PD1.txt",
                    "sha256": sha256_file(resolved_pd1),
                },
                "pd2": {
                    "executed_path": str(resolved_pd2),
                    "replay_path": "${FIELD_ADAPTER_DIR}/PD2.txt",
                    "sha256": sha256_file(resolved_pd2),
                },
                "hard_edges": None if edge_path is None else {
                    "executed_path": str(edge_path),
                    "replay_path": "${MIQ_ATTEMPT_DIR}/hard_edges.txt",
                    "sha256": sha256_file(edge_path),
                },
            },
            "started_at_utc": started_at,
            "elapsed_seconds": elapsed,
            "returncode": returncode,
            "timed_out": timed_out,
            "selected_arc_ids": sorted(selected_arc_ids),
            "external_edge_count": None if edges is None else len(set(edges)),
            "uv_diagnostics": diagnostics,
            "uv_diagnostic_error": diagnostic_error,
            "qex_required_artifacts": artifact_evidence,
            "completion_singularity_artifact": singularity_evidence,
            "compatibility_key": compatibility_key_json(key),
        }
        write_json(work / "run.json", record)
    published = Path(out_dir).resolve()
    return MIQEvaluation(
        tuple(sorted(selected_arc_ids)),
        returncode,
        diagnostics,
        key,
        published,
        record,
    )


def expand_face_ring(mesh: Mesh, seeds: Iterable[int], rings: int) -> set[int]:
    visited = {int(face) for face in seeds}
    if any(face < 0 or face >= mesh.face_count for face in visited):
        raise ContractError("bad UV face id is outside original OBJ face order")
    frontier = set(visited)
    for _ in range(rings):
        frontier = {
            neighbor
            for face in frontier
            for neighbor in mesh.face_adjacency[face]
            if neighbor not in visited
        }
        if not frontier:
            break
        visited.update(frontier)
    return visited


def _arc_id(arc: Mapping[str, Any]) -> str:
    return str(arc.get("arc_id", arc.get("id")))


def deletion_priority(arc: Mapping[str, Any]) -> tuple[float, float, int, str]:
    """Frozen compatibility tie-break: weak, short, field, then stable id."""
    return (
        float(arc["confidence"]),
        float(arc["length"]),
        0 if arc["source"] == "field" else 1,
        _arc_id(arc),
    )


def select_compatible_arcs(
    mesh: Mesh,
    graph: Mapping[str, Any],
    reference: MIQEvaluation,
    evaluate: Callable[[set[str]], MIQEvaluation],
) -> dict[str, Any]:
    """Pure selection loop. The evaluator makes it unit-testable without MIQ."""
    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    arcs = {_arc_id(arc): arc for arc in normalized["arcs"]}
    if reference.returncode != 0 or reference.diagnostics is None:
        return {
            "success": False,
            "failure": "reference MIQ failed; no compatibility comparison is valid",
            "kept_arc_ids": sorted(arcs),
            "rejected": [],
            "iterations": [],
            "final_evaluation": None,
        }

    kept = set(arcs)
    rejected: list[dict[str, Any]] = []
    iterations: list[dict[str, Any]] = []
    current = evaluate(kept)
    iteration = 0
    while True:
        current_gate = gate1(
            reference.diagnostics,
            current.diagnostics,
            miq_returncode=current.returncode,
        )
        iterations.append(
            {
                "iteration": iteration,
                "event": "state",
                "kept_arc_ids": sorted(kept),
                "compatibility_key": compatibility_key_json(current.key),
                "gate1": current_gate,
                "evaluation_directory": current.directory.name,
                "evaluation_path_base": "selection_output/miq_evaluations",
            }
        )
        if current_gate["passed"]:
            return {
                "success": True,
                "failure": None,
                "kept_arc_ids": sorted(kept),
                "rejected": rejected,
                "iterations": iterations,
                "final_evaluation": current,
            }
        if not kept:
            return {
                "success": False,
                "failure": "Gate 1 failed after every structural arc was removed",
                "kept_arc_ids": [],
                "rejected": rejected,
                "iterations": iterations,
                "final_evaluation": current,
            }

        if current.diagnostics is None:
            bad_faces = set(range(mesh.face_count))
        else:
            bad_faces = set(map(int, current.diagnostics["bad_face_ids"]))
            if not bad_faces:
                bad_faces = set(range(mesh.face_count))

        accepted: tuple[str, MIQEvaluation, str, list[dict[str, Any]]] | None = None
        all_trials: list[dict[str, Any]] = []
        for tier, face_scope in (
            ("2-ring", expand_face_ring(mesh, bad_faces, 2)),
            ("4-ring", expand_face_ring(mesh, bad_faces, 4)),
            ("all-arcs", set(range(mesh.face_count))),
        ):
            candidate_ids = [
                arc_id
                for arc_id in kept
                if set(map(int, arcs[arc_id]["incident_faces"])) & face_scope
            ]
            if tier == "all-arcs":
                candidate_ids = list(kept)
            candidate_ids.sort(key=lambda item: deletion_priority(arcs[item]))
            tier_trials: list[tuple[str, MIQEvaluation]] = []
            for arc_id in candidate_ids:
                trial_kept = set(kept)
                trial_kept.remove(arc_id)
                trial = evaluate(trial_kept)
                tier_trials.append((arc_id, trial))
                all_trials.append(
                    {
                        "tier": tier,
                        "removed_arc_id": arc_id,
                        "compatibility_key": compatibility_key_json(trial.key),
                        "evaluation_directory": trial.directory.name,
                        "evaluation_path_base": "selection_output/miq_evaluations",
                    }
                )
            feasible = [
                (arc_id, trial)
                for arc_id, trial in tier_trials
                if trial.key <= current.key
            ]
            if feasible:
                arc_id, trial = min(
                    feasible,
                    key=lambda item: (item[1].key, deletion_priority(arcs[item[0]])),
                )
                accepted = (arc_id, trial, tier, all_trials)
                break

        if accepted is None:
            iterations.append(
                {
                    "iteration": iteration,
                    "event": "failure",
                    "reason": "all whole-arc leave-one-out candidates worsen compatibility",
                    "trials": all_trials,
                }
            )
            return {
                "success": False,
                "failure": "all whole-arc leave-one-out candidates worsen compatibility",
                "kept_arc_ids": sorted(kept),
                "rejected": rejected,
                "iterations": iterations,
                "final_evaluation": current,
            }
        removed, next_evaluation, tier, trials = accepted
        rejected.append(
            {
                "iteration": iteration,
                "arc_id": removed,
                "reason": "whole-arc compatibility leave-one-out",
                "search_tier": tier,
                "before_key": compatibility_key_json(current.key),
                "after_key": compatibility_key_json(next_evaluation.key),
                "arc": arcs[removed],
            }
        )
        iterations.append(
            {
                "iteration": iteration,
                "event": "delete",
                "removed_arc_id": removed,
                "search_tier": tier,
                "before_key": compatibility_key_json(current.key),
                "after_key": compatibility_key_json(next_evaluation.key),
                "trials": trials,
            }
        )
        kept.remove(removed)
        current = next_evaluation
        iteration += 1


def run_selection(
    mesh: Mesh,
    graph: Mapping[str, Any],
    pd1_path: str | Path,
    pd2_path: str | Path,
    output_dir: str | Path,
    config: MIQConfig,
) -> dict[str, Any]:
    """Run reference + cached whole-arc selection and atomically publish all evidence."""
    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    with atomic_output_dir(output_dir) as work:
        eval_root = work / "miq_evaluations"
        eval_root.mkdir()
        cache: dict[tuple[str, ...], MIQEvaluation] = {}
        reference = run_miq_only(
            mesh,
            pd1_path,
            pd2_path,
            work / "reference_no_external_graph",
            config,
            edges=None,
        )

        def evaluate(ids: set[str]) -> MIQEvaluation:
            key = tuple(sorted(ids))
            if key not in cache:
                digest = _selection_digest(key)
                edges = graph_edges(normalized, set(key))
                cache[key] = run_miq_only(
                    mesh,
                    pd1_path,
                    pd2_path,
                    eval_root / f"selection_{len(cache):04d}_{digest}",
                    config,
                    edges=edges,
                    selected_arc_ids=key,
                )
            return cache[key]

        result = select_compatible_arcs(mesh, normalized, reference, evaluate)
        kept = set(result["kept_arc_ids"])
        input_geometry_count = int(normalized.get(
            "input_geometry_arc_count",
            sum(arc["source"] == "geometry" for arc in normalized["arcs"]),
        ))
        input_field_count = int(normalized.get(
            "input_field_arc_count",
            sum(arc["source"] == "field" for arc in normalized["arcs"]),
        ))
        retained_arcs = [
            arc for arc in normalized["arcs"] if _arc_id(arc) in kept
        ]
        selected_geometry_count = sum(
            arc["source"] == "geometry" for arc in retained_arcs
        )
        selected_field_count = sum(
            arc["source"] == "field" for arc in retained_arcs
        )
        input_snapshot: str | None = None
        if result["success"]:
            selected_graph = dict(normalized)
            selected_graph["schema_version"] = (
                "trimesh2quad.selected_structural_graph.v1"
            )
            selected_graph["arcs"] = retained_arcs
            selected_graph["input_geometry_arc_count"] = input_geometry_count
            selected_graph["input_field_arc_count"] = input_field_count
            selected_graph["geometry_arc_count"] = selected_geometry_count
            selected_graph["field_arc_count"] = selected_field_count
            selected_graph["candidate_edges"] = [
                list(edge) for edge in graph_edges(selected_graph)
            ]
            selected_graph["selection"] = {
                "policy": "whole-arc-loo-v1",
                "success": True,
                "failure": None,
                "reference_key": compatibility_key_json(reference.key),
                "selected_arc_ids": sorted(kept),
                "rejected_arc_ids": [x["arc_id"] for x in result["rejected"]],
                "input_geometry_arc_count": input_geometry_count,
                "input_field_arc_count": input_field_count,
                "selected_geometry_arc_count": selected_geometry_count,
                "selected_field_arc_count": selected_field_count,
            }
            selected_graph = validate_structural_graph(
                selected_graph, mesh, require_unique_global_edges=False
            )
            write_json(work / "selected_structural_graph.json", selected_graph)
            write_edges(
                work / "selected_hard_edges.txt", graph_edges(selected_graph)
            )
        else:
            input_snapshot = "input_graph_snapshot.json"
            write_json(work / input_snapshot, normalized)
        write_json(
            work / "rejected_arcs.json",
            {
                "schema_version": "trimesh2quad.rejected_arcs.v1",
                "arcs": result["rejected"],
            },
        )
        report = {
            "schema_version": "trimesh2quad.compatibility_report.v1",
            "success": result["success"],
            "failure": result["failure"],
            "selected_graph_published": bool(result["success"]),
            "diagnostic_input_graph_snapshot": input_snapshot,
            "retained_arc_ids": sorted(kept),
            "rejected_arc_ids": [x["arc_id"] for x in result["rejected"]],
            "reference": reference.run_record,
            "final": (
                None
                if result["final_evaluation"] is None
                else result["final_evaluation"].run_record
            ),
            "input_arc_count": len(normalized["arcs"]),
            "selected_arc_count": len(kept),
            "rejected_arc_count": len(result["rejected"]),
            "input_geometry_arc_count": input_geometry_count,
            "input_field_arc_count": input_field_count,
            "selected_geometry_arc_count": selected_geometry_count,
            "selected_field_arc_count": selected_field_count,
            "retained_length": float(
                sum(float(x["length"]) for x in retained_arcs)
            ),
            "input_length": float(
                sum(float(x["length"]) for x in normalized["arcs"])
            ),
            "frozen_miq_config": {
                "gsize": config.gsize,
                "mode": config.mode,
                "feature_angle_deg": config.feature_angle_deg,
                "miq_iter": config.miq_iter,
                "direct_round": config.direct_round,
                "near_zero_threshold": config.near_zero_threshold,
            },
        }
        write_json(work / "compatibility_report.json", report)
        with (work / "compatibility_iterations.jsonl").open("x", encoding="utf-8") as stream:
            for event in result["iterations"]:
                stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    return report
