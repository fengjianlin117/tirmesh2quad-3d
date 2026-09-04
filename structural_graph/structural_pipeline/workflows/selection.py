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
from ..core.cache import PersistentCache, cache_key
from ..evaluation.gates import gate1
from ..evaluation.uv import (
    NEAR_ZERO_CANDIDATES,
    analyze_miq_uv,
    compatibility_key,
    compatibility_key_json,
)
from .prefilter import PrefilterConfig, prefilter_structural_arcs
from .forward_selection import is_mandatory, select_forward_batches


@dataclass(frozen=True)
class MIQConfig:
    executable: Path
    gsize: int = 16
    near_zero_threshold: float = 1e-5
    timeout_seconds: int = 7200
    soft_miq_call_budget: int = 15
    hard_miq_call_warning: int = 20
    max_batch_split_depth: int = 6
    persistent_cache_dir: Path | None = None
    code_version: str = "working-tree"

    def validate(self) -> None:
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise ContractError(f"MIQ executable is not runnable: {self.executable}")
        if type(self.gsize) is not int or self.gsize <= 0:
            raise ContractError("MIQ gsize must be a positive integer")
        if self.near_zero_threshold not in NEAR_ZERO_CANDIDATES:
            raise ContractError(
                "near-zero threshold must be one predeclared candidate"
            )
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise ContractError("MIQ timeout_seconds must be a positive integer")
        if not 1 <= self.soft_miq_call_budget <= self.hard_miq_call_warning:
            raise ContractError("MIQ call budgets must satisfy 1 <= soft <= hard")
        if type(self.max_batch_split_depth) is not int or self.max_batch_split_depth < 0:
            raise ContractError("max_batch_split_depth must be a non-negative integer")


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


def _arc_id(arc: Mapping[str, Any]) -> str:
    return str(arc.get("arc_id", arc.get("id")))


def run_selection(
    mesh: Mesh,
    graph: Mapping[str, Any],
    pd1_path: str | Path,
    pd2_path: str | Path,
    output_dir: str | Path,
    config: MIQConfig,
    *,
    prefilter_config: PrefilterConfig | None = None,
    selector: Callable[..., dict[str, Any]] = select_forward_batches,
) -> dict[str, Any]:
    """Run reference + cached whole-arc selection and atomically publish all evidence."""
    selection_started = time.monotonic()
    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    prefilter = prefilter_structural_arcs(mesh, normalized, prefilter_config)
    prefilter_kept = set(prefilter["kept_arc_ids"])
    prefilter_kept.update(
        _arc_id(arc) for arc in normalized["arcs"] if is_mandatory(arc)
    )
    pre_miq_arc_count = len(prefilter_kept)
    pre_miq_edge_count = len(graph_edges(normalized, prefilter_kept))
    with atomic_output_dir(output_dir) as work:
        eval_root = work / "miq_evaluations"
        eval_root.mkdir()
        cache: dict[tuple[str, ...], MIQEvaluation] = {}
        persistent = (
            PersistentCache(config.persistent_cache_dir)
            if config.persistent_cache_dir is not None
            else None
        )
        persistent_miq_hits = 0
        field_hash = (
            hashlib.sha256(
                (sha256_file(pd1_path) + sha256_file(pd2_path)).encode("ascii")
            ).hexdigest()
            if persistent is not None
            else "process-local"
        )
        reference = run_miq_only(
            mesh,
            pd1_path,
            pd2_path,
            work / "reference_no_external_graph",
            config,
            edges=None,
        )

        def evaluate(ids: set[str]) -> MIQEvaluation:
            nonlocal persistent_miq_hits
            key = tuple(sorted(ids))
            if key not in cache:
                digest = _selection_digest(key)
                edges = graph_edges(normalized, set(key))
                cache_id = cache_key(
                    "miq_evaluation",
                    mesh_sha256=mesh.sha256,
                    field_sha256=field_hash,
                    config={
                        "hard_edge_set_hash": hashlib.sha256(
                            repr(sorted(edges)).encode("utf-8")
                        ).hexdigest(),
                        "gsize": config.gsize,
                        "near_zero_threshold": config.near_zero_threshold,
                        "backend_executable": str(config.executable),
                    },
                    code_version=config.code_version,
                )
                restored = persistent.get("miq", cache_id) if persistent else None
                if isinstance(restored, Mapping):
                    directory = eval_root / f"selection_{len(cache):04d}_{digest}_cache"
                    directory.mkdir()
                    write_json(directory / "persistent_cache_record.json", restored)
                    restored_key = tuple(restored["key"])
                    cache[key] = MIQEvaluation(
                        key,
                        int(restored["returncode"]),
                        restored.get("diagnostics"),
                        restored_key,  # type: ignore[arg-type]
                        directory,
                        dict(restored.get("run_record", {})),
                    )
                    persistent_miq_hits += 1
                else:
                    cache[key] = run_miq_only(
                        mesh,
                        pd1_path,
                        pd2_path,
                        eval_root / f"selection_{len(cache):04d}_{digest}",
                        config,
                        edges=edges,
                        selected_arc_ids=key,
                    )
                    if persistent:
                        evaluation = cache[key]
                        persistent.put(
                            "miq",
                            cache_id,
                            {
                                "selected_arc_ids": list(key),
                                "returncode": evaluation.returncode,
                                "diagnostics": evaluation.diagnostics,
                                "key": list(evaluation.key),
                                "run_record": evaluation.run_record,
                            },
                        )
            return cache[key]

        selection_kwargs: dict[str, Any] = {
            "initial_arc_ids": prefilter_kept,
        }
        if selector is select_forward_batches:
            selection_kwargs.update(
                {
                    "soft_call_budget": config.soft_miq_call_budget,
                    "max_batch_split_depth": config.max_batch_split_depth,
                }
            )
        result = selector(
            mesh, normalized, reference, evaluate, **selection_kwargs
        )
        kept = set(result["kept_arc_ids"])
        postfilter_report: dict[str, Any] = {
            "attempted": False,
            "accepted": False,
            "removed_arc_ids": [],
        }
        if result["success"]:
            coherence_graph = dict(normalized)
            coherence_graph["arcs"] = [
                arc for arc in normalized["arcs"] if _arc_id(arc) in kept
            ]
            coherence_graph["geometry_arc_count"] = sum(
                arc["source"] == "geometry"
                for arc in coherence_graph["arcs"]
            )
            coherence_graph["field_arc_count"] = sum(
                arc["source"] == "field"
                for arc in coherence_graph["arcs"]
            )
            coherence_graph["candidate_edges"] = [
                list(edge) for edge in graph_edges(coherence_graph)
            ]
            postfilter = prefilter_structural_arcs(
                mesh, coherence_graph, prefilter_config
            )
            coherent = set(postfilter["kept_arc_ids"])
            coherent.update(
                _arc_id(arc)
                for arc in coherence_graph["arcs"]
                if is_mandatory(arc)
            )
            post_removed = kept - coherent
            if post_removed:
                postfilter_report["attempted"] = True
                post_evaluation = evaluate(coherent)
                post_gate = gate1(
                    reference.diagnostics,
                    post_evaluation.diagnostics,
                    miq_returncode=post_evaluation.returncode,
                )
                postfilter_report.update({
                    "accepted": bool(post_gate["passed"]),
                    "removed_arc_ids": sorted(post_removed),
                    "gate": post_gate,
                    "output_topology": postfilter["output_topology"],
                    "rejection_reason_counts": postfilter[
                        "rejection_reason_counts"
                    ],
                })
                if post_gate["passed"]:
                    post_rejections = []
                    for rejection in postfilter["rejected"]:
                        if rejection["arc_id"] not in post_removed:
                            continue
                        item = dict(rejection)
                        item["stage"] = "postselection-coherence-v1"
                        post_rejections.append(item)
                    result["rejected"].extend(post_rejections)
                    result["iterations"].append({
                        "iteration": len(result["iterations"]),
                        "event": "postselection-coherence-cleanup",
                        "removed_arc_ids": sorted(post_removed),
                        "compatibility_key": compatibility_key_json(
                            post_evaluation.key
                        ),
                    })
                    result["kept_arc_ids"] = sorted(coherent)
                    result["final_evaluation"] = post_evaluation
                    kept = coherent
        all_rejected = list(prefilter["rejected"]) + list(result["rejected"])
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
            selection_elapsed = time.monotonic() - selection_started
            selected_graph["selection"] = {
                "policy": result.get(
                    "policy", "mandatory-forward-batch-v2"
                ),
                "success": True,
                "failure": None,
                "reference_key": compatibility_key_json(reference.key),
                "selected_arc_ids": sorted(kept),
                "rejected_arc_ids": [x["arc_id"] for x in all_rejected],
                "prefilter": {
                    key: value
                    for key, value in prefilter.items()
                    if key != "rejected"
                },
                "postselection_coherence": postfilter_report,
                "input_geometry_arc_count": input_geometry_count,
                "input_field_arc_count": input_field_count,
                "selected_geometry_arc_count": selected_geometry_count,
                "selected_field_arc_count": selected_field_count,
                "miq_evaluation_call_count": 1 + len(cache),
                "miq_backend_call_count": 1 + len(cache) - persistent_miq_hits,
                "miq_cache_hits": persistent_miq_hits,
                "soft_miq_call_budget": config.soft_miq_call_budget,
                "hard_miq_call_warning": config.hard_miq_call_warning,
                "hard_miq_call_warning_exceeded": (
                    1 + len(cache) > config.hard_miq_call_warning
                ),
                "candidate_to_selected_arc_ratio": (
                    pre_miq_arc_count / max(len(retained_arcs), 1)
                ),
                "raw_input_to_selected_arc_ratio": (
                    len(normalized["arcs"]) / max(len(retained_arcs), 1)
                ),
                "pre_miq_arc_count": pre_miq_arc_count,
                "pre_miq_edge_count": pre_miq_edge_count,
                "elapsed_seconds": selection_elapsed,
            }
            input_diagnostics = normalized.get("diagnostics")
            selected_diagnostics = (
                dict(input_diagnostics)
                if isinstance(input_diagnostics, Mapping)
                else {}
            )
            input_runtime = selected_diagnostics.get("runtime")
            selected_runtime = (
                dict(input_runtime) if isinstance(input_runtime, Mapping) else {}
            )
            selected_runtime.update({
                "miq_evaluation_call_count": 1 + len(cache),
                "miq_backend_call_count": 1 + len(cache) - persistent_miq_hits,
                "selection_elapsed_seconds": selection_elapsed,
            })
            selected_diagnostics["runtime"] = selected_runtime
            operation_counters = dict(
                selected_diagnostics.get("operation_counters", {})
            )
            operation_counters.update(
                {
                    "pre_miq_arc_count": pre_miq_arc_count,
                    "pre_miq_edge_count": pre_miq_edge_count,
                    "MIQ_call_count": 1 + len(cache) - persistent_miq_hits,
                    "MIQ_cache_hits": persistent_miq_hits,
                }
            )
            selected_diagnostics["operation_counters"] = operation_counters
            selected_diagnostics["candidate_to_selected_ratio"] = (
                pre_miq_arc_count / max(len(retained_arcs), 1)
            )
            selected_graph["diagnostics"] = selected_diagnostics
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
                "arcs": all_rejected,
            },
        )
        report = {
            "schema_version": "trimesh2quad.compatibility_report.v1",
            "success": result["success"],
            "failure": result["failure"],
            "selected_graph_published": bool(result["success"]),
            "diagnostic_input_graph_snapshot": input_snapshot,
            "retained_arc_ids": sorted(kept),
            "rejected_arc_ids": [x["arc_id"] for x in all_rejected],
            "prefilter": {
                key: value
                for key, value in prefilter.items()
                if key != "rejected"
            },
            "postselection_coherence": postfilter_report,
            "reference": reference.run_record,
            "final": (
                None
                if result["final_evaluation"] is None
                else result["final_evaluation"].run_record
            ),
            "input_arc_count": len(normalized["arcs"]),
            "selected_arc_count": len(kept),
            "rejected_arc_count": len(all_rejected),
            "input_geometry_arc_count": input_geometry_count,
            "input_field_arc_count": input_field_count,
            "selected_geometry_arc_count": selected_geometry_count,
            "selected_field_arc_count": selected_field_count,
            "miq_evaluation_call_count": 1 + len(cache),
            "miq_backend_call_count": 1 + len(cache) - persistent_miq_hits,
            "miq_cache_hits": persistent_miq_hits,
            "selection_policy": result.get("policy", "injected-selector"),
            "candidate_to_selected_arc_ratio": (
                pre_miq_arc_count / max(len(kept), 1)
            ),
            "raw_input_to_selected_arc_ratio": (
                len(normalized["arcs"]) / max(len(kept), 1)
            ),
            "pre_miq_arc_count": pre_miq_arc_count,
            "pre_miq_edge_count": pre_miq_edge_count,
            "soft_miq_call_budget": config.soft_miq_call_budget,
            "hard_miq_call_warning": config.hard_miq_call_warning,
            "elapsed_seconds": time.monotonic() - selection_started,
            "retained_length": float(
                sum(float(x["length"]) for x in retained_arcs)
            ),
            "input_length": float(
                sum(float(x["length"]) for x in normalized["arcs"])
            ),
            "frozen_miq_config": {
                "gsize": config.gsize,
                "near_zero_threshold": config.near_zero_threshold,
            },
        }
        if persistent is not None:
            cache_report = persistent.report()
            write_json(work / "cache_report.json", cache_report)
            (work / "cache_report.md").write_text(
                "# Selection Cache Report\n\n"
                f"- hits: {cache_report['hits']}\n"
                f"- misses: {cache_report['misses']}\n"
                f"- hit ratio: {cache_report['hit_ratio']:.6f}\n"
                f"- entries: {cache_report['entry_count']}\n"
                f"- disk bytes: {cache_report['disk_bytes']}\n",
                encoding="utf-8",
            )
        write_json(work / "compatibility_report.json", report)
        with (work / "compatibility_iterations.jsonl").open("x", encoding="utf-8") as stream:
            for event in result["iterations"]:
                stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    return report
