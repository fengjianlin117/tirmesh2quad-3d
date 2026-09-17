"""Fixed-sample global and candidate-local evaluation for gain experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.pipeline.evaluate import evaluate_run, topology_metrics
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    SurfaceProjector,
    bbox_diagonal,
    edge_topology,
    load_obj,
    triangle_geometry,
    unique_edges,
)


@dataclass(frozen=True)
class EvaluationFrame:
    """Input sampling points and fixed neighborhoods reused by every run."""

    source: Mesh
    source_points: np.ndarray
    source_point_kinds: tuple[str, ...]
    diagonal: float
    h0: float
    local_radius: float
    candidate_segments: dict[str, tuple[np.ndarray, np.ndarray]]
    source_local_masks: dict[str, np.ndarray]


def _deduplicate(points: Iterable[np.ndarray]) -> np.ndarray:
    values = [np.asarray(part, dtype=float) for part in points if len(part)]
    if not values:
        return np.empty((0, 3), dtype=float)
    return np.unique(np.vstack(values), axis=0)


def deterministic_surface_samples(mesh: Mesh) -> tuple[np.ndarray, tuple[str, ...]]:
    """Vertices, face centroids, and unique edge midpoints in that order."""

    edges = unique_edges(mesh)
    vertices = _deduplicate([mesh.vertices])
    centroids = _deduplicate([mesh.vertices[mesh.faces].mean(axis=1)])
    midpoints = _deduplicate(
        [0.5 * (mesh.vertices[edges[:, 0]] + mesh.vertices[edges[:, 1]])]
    )
    points = np.vstack((vertices, centroids, midpoints))
    kinds = (
        ("vertex",) * len(vertices)
        + ("face_centroid",) * len(centroids)
        + ("edge_midpoint",) * len(midpoints)
    )
    return points, kinds


def _candidate_segments(
    mesh: Mesh, candidates: Iterable[Mapping[str, Any]]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row in candidates:
        vertices = [int(value) for value in row.get("mesh_vertices", ())]
        pairs = list(zip(vertices[:-1], vertices[1:]))
        if bool(row.get("closed", False)) and len(vertices) >= 2:
            pairs.append((vertices[-1], vertices[0]))
        starts = (
            np.asarray([mesh.vertices[left] for left, _ in pairs], dtype=float)
            if pairs
            else np.empty((0, 3), dtype=float)
        )
        ends = (
            np.asarray([mesh.vertices[right] for _, right in pairs], dtype=float)
            if pairs
            else np.empty((0, 3), dtype=float)
        )
        result[str(row["arc_id"])] = (starts, ends)
    return result


def distance_to_segments(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    if len(points) == 0:
        return np.empty(0, dtype=float)
    if len(starts) == 0:
        return np.full(len(points), math.inf, dtype=float)
    distances = np.full(len(points), math.inf, dtype=float)
    for start, end in zip(starts, ends):
        vector = end - start
        denominator = max(float(np.dot(vector, vector)), 1e-30)
        parameter = np.einsum(
            "ij,j->i", points - start, vector
        ) / denominator
        closest = start + np.clip(parameter, 0.0, 1.0)[:, None] * vector
        distances = np.minimum(
            distances, np.linalg.norm(points - closest, axis=1)
        )
    return distances


def build_evaluation_frame(
    mesh: Mesh,
    candidates: Iterable[Mapping[str, Any]],
    *,
    gsize: float,
    local_radius_h0: float,
) -> EvaluationFrame:
    source_points, kinds = deterministic_surface_samples(mesh)
    _, areas, _ = triangle_geometry(mesh)
    h0 = math.sqrt(float(areas.sum())) / float(gsize)
    local_radius = float(local_radius_h0) * h0
    segments = _candidate_segments(mesh, candidates)
    masks: dict[str, np.ndarray] = {}
    for identifier, (starts, ends) in segments.items():
        masks[identifier] = distance_to_segments(
            source_points, starts, ends
        ) <= local_radius
    return EvaluationFrame(
        source=mesh,
        source_points=source_points,
        source_point_kinds=kinds,
        diagonal=bbox_diagonal(mesh),
        h0=h0,
        local_radius=local_radius,
        candidate_segments=segments,
        source_local_masks=masks,
    )


def save_evaluation_frame(frame: EvaluationFrame, directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "source_samples.npz",
        points=frame.source_points,
        kinds=np.asarray(frame.source_point_kinds, dtype=object),
    )
    metadata = {
        "schema_version": "structural-line-gain.evaluation-frame.v1",
        "source_sample_count": len(frame.source_points),
        "source_sample_composition": {
            kind: frame.source_point_kinds.count(kind)
            for kind in sorted(set(frame.source_point_kinds))
        },
        "bbox_diagonal": frame.diagonal,
        "h0": frame.h0,
        "local_radius": frame.local_radius,
        "candidate_local_source_sample_counts": {
            identifier: int(mask.sum())
            for identifier, mask in sorted(frame.source_local_masks.items())
        },
        "quad_sampling": "unique vertices + face centroids + unique edge midpoints",
        "distance_definition": (
            "closest point on the opposite triangulated surface; fused quads "
            "are split consistently along the 0-2 diagonal"
        ),
    }
    return metadata


def _distance_summary(values: np.ndarray) -> dict[str, Any]:
    if len(values) == 0:
        return {
            "sample_count": 0,
            "rms": None,
            "p95": None,
            "max": None,
        }
    return {
        "sample_count": int(len(values)),
        "rms": float(np.sqrt(np.mean(values**2))),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def _boundary_loop_count(mesh: Mesh) -> int:
    incidents, _ = edge_topology(mesh)
    boundary = [edge for edge, rows in incidents.items() if len(rows) == 1]
    incident: dict[int, list[int]] = {}
    for edge in boundary:
        incident.setdefault(edge[0], []).append(edge[1])
        incident.setdefault(edge[1], []).append(edge[0])
    if not incident:
        return 0
    if any(len(neighbors) != 2 for neighbors in incident.values()):
        return -1
    remaining = set(incident)
    loops = 0
    while remaining:
        loops += 1
        start = next(iter(remaining))
        previous = -1
        current = start
        while True:
            remaining.discard(current)
            choices = [value for value in incident[current] if value != previous]
            if not choices:
                break
            previous, current = current, choices[0]
            if current == start:
                break
    return loops


def _triangulate_quads(mesh: Mesh) -> Mesh:
    if mesh.faces.shape[1] == 3:
        return mesh
    return Mesh(
        mesh.vertices,
        np.vstack((mesh.faces[:, [0, 1, 2]], mesh.faces[:, [0, 2, 3]])),
    )


def _global_distances(
    frame: EvaluationFrame, quad: Mesh
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    quad_points, _ = deterministic_surface_samples(quad)
    source_projector = SurfaceProjector(frame.source)
    quad_projector = SurfaceProjector(_triangulate_quads(quad))
    _, quad_to_source = source_projector.project(quad_points)
    _, source_to_quad = quad_projector.project(frame.source_points)
    quad_to_source = quad_to_source / frame.diagonal
    source_to_quad = source_to_quad / frame.diagonal
    symmetric = np.concatenate((quad_to_source, source_to_quad))
    return (
        {
            "quad_to_source": _distance_summary(quad_to_source),
            "source_to_quad": _distance_summary(source_to_quad),
            "symmetric": _distance_summary(symmetric),
            "normalization": "bbox_diagonal",
        },
        {
            "quad_to_source": quad_to_source,
            "source_to_quad": source_to_quad,
        },
    )


def _candidate_local_metrics(
    frame: EvaluationFrame,
    quad: Mesh,
    global_distances: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    quad_points, _ = deterministic_surface_samples(quad)
    quad_to_source_global = np.asarray(
        global_distances["quad_to_source"], dtype=float
    ) * frame.diagonal
    source_to_quad_global = np.asarray(
        global_distances["source_to_quad"], dtype=float
    ) * frame.diagonal
    result: dict[str, Any] = {}
    for identifier, (starts, ends) in sorted(frame.candidate_segments.items()):
        source_mask = frame.source_local_masks[identifier]
        quad_mask = (
            distance_to_segments(quad_points, starts, ends) <= frame.local_radius
        )
        source_values = source_to_quad_global[source_mask] / frame.diagonal
        quad_values = quad_to_source_global[quad_mask] / frame.diagonal
        symmetric = np.concatenate((source_values, quad_values))
        result[identifier] = {
            "local_radius_h0": frame.local_radius / max(frame.h0, 1e-30),
            "local_radius": frame.local_radius,
            "source_sample_count": int(source_mask.sum()),
            "quad_sample_count": int(quad_mask.sum()),
            "quad_to_source": _distance_summary(quad_values),
            "source_to_quad": _distance_summary(source_values),
            "symmetric": _distance_summary(symmetric),
        }
    return result


def verify_constraint_effect(
    *,
    mesh: Mesh,
    expected_edges: Iterable[tuple[int, int]],
    miq_directory: Path,
) -> dict[str, Any]:
    expected = {
        tuple(sorted((int(edge[0]), int(edge[1]))))
        for edge in expected_edges
    }
    incidents, _ = edge_topology(mesh)
    expected_rows = {
        (int(face), int(local))
        for edge in expected
        for face, local in incidents.get(edge, ())
    }
    resolved_path = miq_directory / "miq_resolved_structural_edges.txt"
    features_path = miq_directory / "miq_resolved_hard_features.tsv"
    resolved: set[tuple[int, int]] = set()
    if resolved_path.is_file():
        for line in resolved_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                resolved.add(
                    (
                        min(int(parts[0]), int(parts[1])),
                        max(int(parts[0]), int(parts[1])),
                    )
                )
    rows: set[tuple[int, int]] = set()
    row_count = 0
    if features_path.is_file():
        lines = features_path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 2:
                row_count += 1
                rows.add((int(parts[0]), int(parts[1])))
    missing_resolved = sorted(expected - resolved)
    extra_resolved = sorted(resolved - expected)
    missing_rows = sorted(expected_rows - rows)
    extra_rows = sorted(rows - expected_rows)
    duplicate_rows = max(0, row_count - len(rows))
    return {
        "expected_edge_count": len(expected),
        "resolved_edge_count": len(resolved),
        "expected_face_local_count": len(expected_rows),
        "resolved_face_local_count": len(rows),
        "duplicate_resolved_rows": duplicate_rows,
        "missing_resolved_edges": [list(value) for value in missing_resolved],
        "extra_resolved_edges": [list(value) for value in extra_resolved],
        "missing_face_local_rows": [list(value) for value in missing_rows],
        "extra_face_local_rows": [list(value) for value in extra_rows],
        "effective": (
            not missing_resolved
            and not extra_resolved
            and not missing_rows
            and not extra_rows
            and duplicate_rows == 0
        ),
    }


def evaluate_quad_output(
    *,
    case_mesh_path: Path,
    case_mesh: Mesh,
    quad_path: Path,
    miq_directory: Path,
    field: DirectionField,
    selection: Mapping[str, Any],
    frame: EvaluationFrame,
    h0: float,
    standard_output: Path,
    gate_profile: str = "moderate",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return evaluation, global distances, and all candidate-local metrics."""

    quad = load_obj(quad_path, require_triangles=False)
    evaluation = evaluate_run(
        case_mesh_path,
        quad_path=quad_path,
        miq_dir=miq_directory,
        field=field,
        roles=selection,
        rho=np.ones(case_mesh.face_count, dtype=float),
        size=np.full(case_mesh.face_count, h0, dtype=float),
        h0=h0,
        output=standard_output,
        gate_profile=gate_profile,
    )
    surface, distances = _global_distances(frame, quad)
    evaluation["surface"] = {
        **evaluation.get("surface", {}),
        **surface,
    }
    topology = topology_metrics(quad)
    topology["boundary_loop_count"] = _boundary_loop_count(quad)
    topology["inverted_quad"] = {
        "negative_quad_count": evaluation["quality"].get(
            "negative_quad_count"
        ),
        "nonpositive_quad_count": evaluation["quality"].get(
            "nonpositive_quad_count"
        ),
    }
    evaluation["topology"] = topology
    local = _candidate_local_metrics(frame, quad, distances)
    return evaluation, surface, local


__all__ = [
    "EvaluationFrame",
    "build_evaluation_frame",
    "deterministic_surface_samples",
    "distance_to_segments",
    "evaluate_quad_output",
    "save_evaluation_frame",
    "verify_constraint_effect",
]
