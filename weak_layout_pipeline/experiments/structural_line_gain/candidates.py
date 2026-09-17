"""Candidate generation, audit, legacy decisions, and deterministic sampling."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from structural_graph.structural_pipeline.core.io import (
    load_triangle_obj as load_sg_triangle_obj,
)
from structural_graph.structural_pipeline.workflows.prefilter import PrefilterConfig
from structural_graph.structural_pipeline.workflows.selection import (
    MIQConfig,
    run_selection as run_forward_selection,
)
from weak_layout_pipeline.direction_field.adapter import (
    DirectionField,
    load_direction_field,
)
from weak_layout_pipeline.pipeline.generated import generate_structural_graph
from weak_layout_pipeline.pipeline.joint import JointConfig
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    canonical_edge,
    edge_topology,
    load_obj,
)
from weak_layout_pipeline.structural_lines.evidence import (
    arc_edges,
    compute_arc_evidence,
)
from weak_layout_pipeline.structural_lines.selection import (
    arc_utility,
    select_arcs,
)

from .model import (
    CaseSpec,
    ExperimentConfig,
    read_json,
    sha256_file,
    stable_hash,
    write_json,
)


def _candidate_generation_dir(
    config: ExperimentConfig, case: CaseSpec
) -> Path:
    return config.research_root / "candidates" / case.model_id


def ensure_candidate_generation(
    config: ExperimentConfig, case: CaseSpec
) -> dict[str, Any]:
    """Reuse a complete generation cache or create it from frozen inputs."""

    output = _candidate_generation_dir(config, case)
    manifest_path = output / "generation_manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        required = ("complete_graph", "sparse_graph", "pd1", "pd2")
        if all(Path(manifest[key]).is_file() for key in required):
            return manifest
        raise RuntimeError(f"incomplete candidate generation cache: {output}")
    if output.exists():
        raise RuntimeError(f"partial candidate generation directory: {output}")
    return generate_structural_graph(
        mesh_path=case.mesh_path,
        raw_field_path=case.field_path,
        output_dir=output,
        geometry_preset="permissive",
        arc_evidence_mode="per-arc-v2",
        preserve_mandatory=True,
    )


def _forward_selection_dir(config: ExperimentConfig, case: CaseSpec) -> Path:
    return config.research_root / "old_selection_joint_prefilter" / case.model_id


def ensure_forward_selection(
    config: ExperimentConfig,
    case: CaseSpec,
    complete_graph: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the repository's existing MIQ compatibility admission workflow."""

    output = _forward_selection_dir(config, case)
    report_path = output / "compatibility_report.json"
    if report_path.is_file():
        return read_json(report_path)
    if output.exists():
        raise RuntimeError(f"partial forward-selection directory: {output}")
    if not float(case.gsize).is_integer():
        raise ValueError("the reused MIQ selector requires an integer gsize")
    code_identity = stable_hash(
        {
            "mesh_sha256": sha256_file(case.mesh_path),
            "field_sha256": sha256_file(case.field_path),
            "selection_source_sha256": sha256_file(
                Path(__file__).parents[3]
                / "structural_graph"
                / "structural_pipeline"
                / "workflows"
                / "selection.py"
            ),
            "forward_source_sha256": sha256_file(
                Path(__file__).parents[3]
                / "structural_graph"
                / "structural_pipeline"
                / "workflows"
                / "forward_selection.py"
            ),
        }
    )
    miq_config = MIQConfig(
        executable=config.miq_executable.resolve(strict=True),
        gsize=int(case.gsize),
        near_zero_threshold=1e-5,
        timeout_seconds=config.timeout_seconds,
        soft_miq_call_budget=15,
        hard_miq_call_warning=20,
        max_batch_split_depth=6,
        persistent_cache_dir=None,
        code_version=code_identity,
    )
    mesh = load_sg_triangle_obj(case.mesh_path)
    return run_forward_selection(
        mesh,
        complete_graph,
        _load_manifest(config, case)["pd1"],
        _load_manifest(config, case)["pd2"],
        output,
        miq_config,
        prefilter_config=PrefilterConfig(preserve_mandatory=True),
    )


def _load_manifest(config: ExperimentConfig, case: CaseSpec) -> dict[str, Any]:
    return read_json(
        _candidate_generation_dir(config, case) / "generation_manifest.json"
    )


def _canonical_pairs(values: Iterable[Iterable[int]]) -> set[tuple[int, int]]:
    return {
        canonical_edge(int(value[0]), int(value[1]))
        for value in values
    }


def audit_candidate_arc(mesh: Mesh, arc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate vertex order, mesh-edge membership, and edge-index mapping."""

    vertices = [int(value) for value in arc.get("mesh_vertices", ())]
    declared = _canonical_pairs(arc.get("mesh_edges", ()))
    closed = bool(arc.get("closed", False))
    pairs: list[tuple[int, int]] = []
    for left, right in zip(vertices, vertices[1:]):
        pairs.append(canonical_edge(left, right))
    if closed and len(vertices) >= 2:
        pairs.append(canonical_edge(vertices[-1], vertices[0]))
    traced = _canonical_pairs(pairs)
    mesh_edges = _canonical_pairs(mesh.faces[:, [0, 1]])
    mesh_edges.update(_canonical_pairs(mesh.faces[:, [1, 2]]))
    mesh_edges.update(_canonical_pairs(mesh.faces[:, [2, 0]]))
    missing_declared = sorted(declared - mesh_edges)
    missing_traced = sorted(traced - mesh_edges)
    duplicate_sequence = sorted(
        edge for edge, count in Counter(pairs).items() if count > 1
    )
    repeated_vertices = sorted(
        vertex
        for vertex, count in Counter(vertices).items()
        if count > 1 and not (closed and vertex in {vertices[0], vertices[-1]})
    )
    incident, _ = edge_topology(mesh)
    edge_face_counts = {
        f"{edge[0]}:{edge[1]}": len(incident.get(edge, ()))
        for edge in sorted(traced)
    }
    reasons: list[str] = []
    if len(vertices) < 2:
        reasons.append("fewer_than_two_vertices")
    if missing_declared:
        reasons.append("declared_edge_not_in_mesh")
    if missing_traced:
        reasons.append("traced_edge_not_in_mesh")
    if declared != traced:
        reasons.append("declared_traced_edge_mismatch")
    if duplicate_sequence:
        reasons.append("repeated_mesh_edge")
    if repeated_vertices:
        reasons.append("repeated_mesh_vertex")
    if closed and len(vertices) < 3:
        reasons.append("short_closed_arc")
    return {
        "valid": not reasons,
        "valid_for_backend": not reasons,
        "continuous": declared == traced and not missing_traced,
        "vertex_count": len(vertices),
        "edge_count": len(traced),
        "closed": closed,
        "missing_declared_edges": [list(value) for value in missing_declared],
        "missing_traced_edges": [list(value) for value in missing_traced],
        "duplicate_sequence_edges": [list(value) for value in duplicate_sequence],
        "repeated_vertices": repeated_vertices,
        "edge_face_counts": edge_face_counts,
        "reasons": reasons,
    }


def _rejection_reason_map(
    payload: Mapping[str, Any] | None,
) -> dict[str, str]:
    if not payload:
        return {}
    result: dict[str, str] = {}
    for row in payload.get("arcs", ()):
        if isinstance(row, Mapping) and row.get("arc_id") is not None:
            result[str(row["arc_id"])] = str(row.get("reason", "unknown"))
    return result


def _arc_diagnostics(path: Path) -> dict[str, Mapping[str, Any]]:
    if not path.is_file():
        return {}
    payload = read_json(path)
    return {
        str(row["arc_id"]): row
        for row in payload.get("arcs", ())
        if isinstance(row, Mapping) and row.get("arc_id") is not None
    }


def build_candidate_pool(
    config: ExperimentConfig, case: CaseSpec
) -> dict[str, Any]:
    """Publish the complete pool with all existing filter decisions attached."""

    manifest = ensure_candidate_generation(config, case)
    complete_path = Path(manifest["complete_graph"])
    sparse_path = Path(manifest["sparse_graph"])
    complete = read_json(complete_path)
    sparse = read_json(sparse_path)
    forward = ensure_forward_selection(config, case, complete)

    mesh = load_obj(case.mesh_path)
    field = load_direction_field(mesh, manifest["pd1"], manifest["pd2"])
    evidence_all = compute_arc_evidence(mesh, field, complete)
    evidence_sparse = compute_arc_evidence(mesh, field, sparse)
    static_selection = select_arcs(
        mesh, evidence_sparse, JointConfig(), stage="legacy_static"
    )
    static_ids = {str(value) for value in static_selection["selected_arc_ids"]}
    static_reasons = {
        str(row["arc_id"]): str(row.get("reason", "unknown"))
        for row in static_selection.get("rejected", ())
    }
    sparse_ids = {
        str(arc.get("arc_id", arc.get("id"))) for arc in sparse.get("arcs", ())
    }
    prefilter_reasons = _rejection_reason_map(
        read_json(sparse_path.parent / "rejected_arcs.json")
        if (sparse_path.parent / "rejected_arcs.json").is_file()
        else None
    )
    forward_ids = {
        str(value) for value in forward.get("retained_arc_ids", ())
    }
    forward_reasons: dict[str, str] = {}
    forward_rejected_path = (
        _forward_selection_dir(config, case) / "rejected_arcs.json"
    )
    if forward_rejected_path.is_file():
        forward_reasons = _rejection_reason_map(
            read_json(forward_rejected_path)
        )
    diagnostics = _arc_diagnostics(sparse_path.parent / "arc_diagnostics.json")
    evidence_by_id = {
        str(row["arc_id"]): row for row in evidence_all.get("arcs", ())
    }
    incidents, _ = edge_topology(mesh)

    records: list[dict[str, Any]] = []
    for raw in complete.get("arcs", ()):
        arc = dict(raw)
        identifier = str(arc.get("arc_id", arc.get("id")))
        evidence = evidence_by_id.get(identifier)
        utility = (
            arc_utility(evidence, JointConfig()) if evidence is not None else None
        )
        audit = audit_candidate_arc(mesh, arc)
        diagnostic = diagnostics.get(identifier, {})
        prefilter_kept = identifier in sparse_ids
        static_kept = identifier in static_ids
        forward_kept = identifier in forward_ids
        rejection_reasons: list[dict[str, str]] = []
        if not prefilter_kept:
            rejection_reasons.append(
                {
                    "stage": "topology-prefilter-v1",
                    "reason": prefilter_reasons.get(
                        identifier, "not_retained_by_prefilter"
                    ),
                }
            )
        if prefilter_kept and not static_kept:
            rejection_reasons.append(
                {
                    "stage": "legacy-static-whole-arc-selection-v2",
                    "reason": static_reasons.get(
                        identifier, "not_selected_by_static_rule"
                    ),
                }
            )
        if not forward_kept:
            rejection_reasons.append(
                {
                    "stage": "mandatory-forward-batch-v2",
                    "reason": forward_reasons.get(
                        identifier,
                        "not_selected_by_forward_rule"
                        if forward.get("success")
                        else "forward_selection_failed_before_trial",
                    ),
                }
            )
        record = {
            "arc_id": identifier,
            "source": str(arc.get("source", "unknown")),
            "constraint": str(arc.get("constraint", "candidate")),
            "confidence": float(arc.get("confidence", 0.0)),
            "length": float(arc.get("length", 0.0)),
            "closed": bool(arc.get("closed", False)),
            "mesh_vertices": [int(value) for value in arc.get("mesh_vertices", ())],
            "mesh_edges": [
                [int(value[0]), int(value[1])]
                for value in arc_edges(arc)
            ],
            "declared_mesh_edges": [
                [int(value[0]), int(value[1])]
                for value in arc.get("mesh_edges", ())
            ],
            "incident_faces": sorted(
                {
                    int(face)
                    for edge in arc_edges(arc)
                    for face, _ in incidents.get(edge, ())
                }
            ),
            "utility": utility,
            "structural_score": diagnostic.get("structural_score"),
            "diagnostic": {
                key: diagnostic.get(key)
                for key in (
                    "edge_count",
                    "normalized_length",
                    "dihedral_mean_degrees",
                    "dihedral_p95_degrees",
                    "preset_support",
                    "endpoint_degree",
                    "singleton",
                )
            },
            "evidence": evidence,
            "audit": audit,
            "filter_decisions": {
                "prefilter_retained": prefilter_kept,
                "static_selection_retained": static_kept,
                "forward_selection_retained": forward_kept,
                "old_heuristic_rejected": bool(rejection_reasons),
                "rejections": rejection_reasons,
            },
        }
        records.append(record)

    records.sort(key=lambda row: row["arc_id"])
    pool = {
        "schema_version": "structural-line-gain.candidate-pool.v1",
        "model_id": case.model_id,
        "mesh": str(case.mesh_path.resolve()),
        "mesh_sha256": sha256_file(case.mesh_path),
        "field": str(case.field_path.resolve()),
        "field_sha256": sha256_file(case.field_path),
        "complete_graph": str(complete_path.resolve()),
        "sparse_graph": str(sparse_path.resolve()),
        "index_mapping": {
            "kind": "identity",
            "mesh_reordered": False,
            "mesh_rebuilt": False,
            "vertex_mapping": "candidate vertex i -> input vertex i",
            "edge_mapping": "candidate edge (u, v) -> input mesh edge (u, v)",
        },
        "counts": {
            "complete_candidate_count": len(records),
            "valid_candidate_count": sum(row["audit"]["valid"] for row in records),
            "prefilter_retained_count": len(sparse_ids),
            "static_selection_count": len(static_ids),
            "forward_selection_count": len(forward_ids),
            "source_counts": dict(
                sorted(Counter(row["source"] for row in records).items())
            ),
            "old_rejected_count": sum(
                row["filter_decisions"]["old_heuristic_rejected"]
                for row in records
            ),
        },
        "legacy_selection": {
            "primary_policy": "legacy-static-whole-arc-selection-v2",
            "primary_selected_arc_ids": sorted(static_ids),
            "prefilter_selected_arc_ids": sorted(sparse_ids),
            "forward_selected_arc_ids": sorted(forward_ids),
            "forward_selection_success": bool(forward.get("success")),
            "forward_selection_failure": forward.get("failure"),
        },
        "arcs": records,
    }
    output = config.research_root / "candidate_pools" / case.model_id
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "candidate_pool.json", pool)
    _write_candidate_csv(output / "candidate_pool.csv", records)
    write_json(output / "legacy_filter_selection.json", pool["legacy_selection"])
    return pool


def _write_candidate_csv(path: Path, records: list[Mapping[str, Any]]) -> None:
    fields = (
        "arc_id",
        "source",
        "constraint",
        "closed",
        "length",
        "confidence",
        "utility",
        "structural_score",
        "valid_for_backend",
        "prefilter_retained",
        "static_selection_retained",
        "forward_selection_retained",
        "old_heuristic_rejected",
        "rejection_summary",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            decisions = row["filter_decisions"]
            writer.writerow(
                {
                    "arc_id": row["arc_id"],
                    "source": row["source"],
                    "constraint": row["constraint"],
                    "closed": row["closed"],
                    "length": row["length"],
                    "confidence": row["confidence"],
                    "utility": row["utility"],
                    "structural_score": row["structural_score"],
                    "valid_for_backend": row["audit"]["valid_for_backend"],
                    "prefilter_retained": decisions["prefilter_retained"],
                    "static_selection_retained": decisions[
                        "static_selection_retained"
                    ],
                    "forward_selection_retained": decisions[
                        "forward_selection_retained"
                    ],
                    "old_heuristic_rejected": decisions[
                        "old_heuristic_rejected"
                    ],
                    "rejection_summary": ";".join(
                        f"{item['stage']}:{item['reason']}"
                        for item in decisions["rejections"]
                    ),
                }
            )


def _quantile_bin(value: float, boundaries: list[float]) -> int:
    for index, boundary in enumerate(boundaries):
        if value <= boundary:
            return index
    return len(boundaries)


def _stratified_order(
    rows: list[Mapping[str, Any]], rng: random.Random
) -> list[Mapping[str, Any]]:
    if not rows:
        return []
    lengths = sorted(float(row["length"]) for row in rows)
    utilities = sorted(
        float(row["utility"])
        if row.get("utility") is not None
        else -math.inf
        for row in rows
    )
    length_boundaries = [
        float(np.quantile(lengths, q)) for q in (0.25, 0.50, 0.75)
    ]
    utility_boundaries = [
        float(np.quantile(utilities, q)) for q in (0.25, 0.50, 0.75)
    ]
    strata: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        utility = (
            float(row["utility"])
            if row.get("utility") is not None
            else -math.inf
        )
        key = (
            str(row["source"]),
            _quantile_bin(float(row["length"]), length_boundaries),
            _quantile_bin(utility, utility_boundaries),
        )
        strata[key].append(row)
    for key in sorted(strata):
        rng.shuffle(strata[key])
    result: list[Mapping[str, Any]] = []
    keys = sorted(strata)
    while any(strata[key] for key in keys):
        for key in keys:
            if strata[key]:
                result.append(strata[key].pop())
    return result


def sample_candidates(
    pool: Mapping[str, Any],
    *,
    seed: int,
    limit: int,
) -> dict[str, Any]:
    """Sample without consulting any backend-quality result."""

    valid = [
        row
        for row in pool.get("arcs", ())
        if bool(row.get("audit", {}).get("valid_for_backend"))
    ]
    if len(valid) <= limit:
        selected = sorted(valid, key=lambda row: row["arc_id"])
        method = "all_valid_candidates"
    else:
        rng = random.Random(seed)
        rejected = [
            row
            for row in valid
            if row["filter_decisions"]["old_heuristic_rejected"]
        ]
        rejected_slots = min(len(rejected), max(1, limit // 3))
        selected = _stratified_order(rejected, rng)[:rejected_slots]
        selected_ids = {str(row["arc_id"]) for row in selected}
        remaining = [
            row
            for row in valid
            if str(row["arc_id"]) not in selected_ids
        ]
        selected.extend(
            _stratified_order(remaining, rng)[: limit - len(selected)]
        )
        selected.sort(key=lambda row: row["arc_id"])
        method = (
            "stratified_by_source_length_utility_with_rejected_heuristic_reserve"
        )
    sample = {
        "schema_version": "structural-line-gain.candidate-sample.v1",
        "model_id": pool["model_id"],
        "selection_time_stage": "before_any_candidate_backend_trial",
        "random_seed": seed,
        "candidate_limit": limit,
        "method": method,
        "population_count": len(valid),
        "sample_count": len(selected),
        "old_rejected_in_sample_count": sum(
            row["filter_decisions"]["old_heuristic_rejected"] for row in selected
        ),
        "selected_arc_ids": [str(row["arc_id"]) for row in selected],
        "candidates": [
            {
                "arc_id": str(row["arc_id"]),
                "source": row["source"],
                "length": row["length"],
                "utility": row["utility"],
                "old_heuristic_rejected": row["filter_decisions"][
                    "old_heuristic_rejected"
                ],
                "rejections": row["filter_decisions"]["rejections"],
            }
            for row in selected
        ],
    }
    write_json(
        Path(pool["complete_graph"]).parents[3]
        / "candidate_pools"
        / pool["model_id"]
        / "candidate_sample.json",
        sample,
    )
    return sample


def export_candidate_overlay(
    mesh: Mesh,
    pool: Mapping[str, Any],
    sample: Mapping[str, Any],
    output: Path,
) -> None:
    """Render all candidates and mark the predeclared 20-candidate sample."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    sample_ids = {str(value) for value in sample["selected_arc_ids"]}
    retained_segments: list[np.ndarray] = []
    rejected_segments: list[np.ndarray] = []
    sample_segments: list[np.ndarray] = []
    for row in pool.get("arcs", ()):
        vertices = np.asarray(row["mesh_vertices"], dtype=int)
        if len(vertices) < 2:
            continue
        segments = [
            np.vstack((mesh.vertices[left], mesh.vertices[right]))
            for left, right in zip(vertices[:-1], vertices[1:])
        ]
        if row["closed"]:
            segments.append(
                np.vstack(
                    (mesh.vertices[vertices[-1]], mesh.vertices[vertices[0]])
                )
            )
        target = (
            sample_segments
            if row["arc_id"] in sample_ids
            else (
                rejected_segments
                if row["filter_decisions"]["old_heuristic_rejected"]
                else retained_segments
            )
        )
        target.extend(segments)
    figure = plt.figure(figsize=(9, 8), dpi=160)
    axes = figure.add_subplot(111, projection="3d")
    axes.add_collection3d(
        Line3DCollection(
            retained_segments,
            colors="#35618f",
            linewidths=0.65,
            alpha=0.55,
            label="old filter retained",
        )
    )
    axes.add_collection3d(
        Line3DCollection(
            rejected_segments,
            colors="#c9442d",
            linewidths=0.9,
            alpha=0.75,
            label="old heuristic rejected",
        )
    )
    axes.add_collection3d(
        Line3DCollection(
            sample_segments,
            colors="#f0a202",
            linewidths=2.0,
            alpha=1.0,
            label="20-candidate sample",
        )
    )
    axes.scatter(
        mesh.vertices[:, 0],
        mesh.vertices[:, 1],
        mesh.vertices[:, 2],
        s=0.8,
        color="#60656b",
        alpha=0.25,
    )
    lower = mesh.vertices.min(axis=0)
    upper = mesh.vertices.max(axis=0)
    axes.set_xlim(float(lower[0]), float(upper[0]))
    axes.set_ylim(float(lower[1]), float(upper[1]))
    axes.set_zlim(float(lower[2]), float(upper[2]))
    axes.set_box_aspect(np.maximum(upper - lower, 1e-9))
    axes.set_axis_off()
    axes.legend(loc="upper left")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def candidate_lookup(pool: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["arc_id"]): dict(row)
        for row in pool.get("arcs", ())
    }


def selection_for_ids(
    pool: Mapping[str, Any],
    ids: Iterable[str],
    *,
    stage: str,
) -> dict[str, Any]:
    lookup = candidate_lookup(pool)
    ordered = sorted({str(value) for value in ids})
    missing = [value for value in ordered if value not in lookup]
    if missing:
        raise KeyError(f"unknown candidate ids: {missing[:5]}")
    selected = []
    hard_edges: set[tuple[int, int]] = set()
    for identifier in ordered:
        row = lookup[identifier]
        arc = {
            "arc_id": identifier,
            "source": row["source"],
            "constraint": row["constraint"],
            "confidence": row["confidence"],
            "closed": row["closed"],
            "mesh_vertices": row["mesh_vertices"],
            "mesh_edges": row["mesh_edges"],
        }
        selected.append(
            {
                "arc_id": identifier,
                "state": (
                    "mandatory"
                    if row["constraint"] == "hard_mandatory"
                    else "optional"
                ),
                "utility": row["utility"],
                "arc": arc,
            }
        )
        hard_edges.update(_canonical_pairs(row["mesh_edges"]))
    return {
        "schema_version": "structural-line-gain.explicit-selection.v1",
        "stage": stage,
        "selected_arc_ids": ordered,
        "selected_arc_count": len(ordered),
        "hard_edges": [list(edge) for edge in sorted(hard_edges)],
        "selected_arcs": selected,
    }


__all__ = [
    "audit_candidate_arc",
    "build_candidate_pool",
    "candidate_lookup",
    "ensure_candidate_generation",
    "ensure_forward_selection",
    "export_candidate_overlay",
    "sample_candidates",
    "selection_for_ids",
]
