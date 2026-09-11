"""MIQ, topology, surface, quality, structure, size, and field metrics."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.direction_field.compatibility import fourfold_error
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    SurfaceProjector,
    bbox_diagonal,
    canonical_edge,
    edge_topology,
    load_obj,
    triangle_geometry,
    unique_edges,
)


def _read_matrix(path: Path, header: bool = False) -> np.ndarray:
    if not path.is_file() or path.stat().st_size == 0:
        return np.empty((0, 0))
    return np.loadtxt(path, skiprows=1 if header else 0, ndmin=2)


def miq_metrics(directory: str | Path) -> dict[str, object]:
    root = Path(directory)
    uv = _read_matrix(root / "miq_uv.txt", header=True)
    fuv = _read_matrix(root / "miq_fuv.txt", header=True).astype(int)
    signed = np.empty(0)
    if len(fuv) and len(uv):
        tri = uv[fuv]
        signed = 0.5 * (
            (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
            - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
        )
    scale = max(float(np.median(np.abs(signed))) if len(signed) else 0.0, 1e-30)
    nonzero = signed[np.abs(signed) > 1e-12 * scale]
    orientation = np.sign(np.median(nonzero)) if len(nonzero) else 1.0
    singular = _read_matrix(root / "miq_singularities_detailed.txt")
    seams = _read_matrix(root / "miq_seams.txt")
    return {
        "uv_vertex_count": len(uv),
        "fuv_face_count": len(fuv),
        "zero_uv_faces": int(np.count_nonzero(signed == 0)),
        "near_zero_uv_faces": int(np.count_nonzero(np.abs(signed) <= 1e-10 * scale)),
        "orientation_flips": int(
            np.count_nonzero(signed * orientation < -1e-12 * scale)
        ),
        "singularities": (
            int(np.count_nonzero(singular[:, 1])) if singular.shape[1] >= 2 else 0
        ),
        "seam_entries": int(np.count_nonzero(seams)) if len(seams) else 0,
    }


def topology_metrics(mesh: Mesh) -> dict[str, object]:
    incidents, adjacency = edge_topology(mesh)
    face_graph: list[list[int]] = [[] for _ in range(mesh.face_count)]
    for left, right, _ in adjacency:
        face_graph[left].append(right)
        face_graph[right].append(left)
    seen: set[int] = set()
    components = 0
    for start in range(mesh.face_count):
        if start in seen:
            continue
        components += 1
        queue = [start]
        seen.add(start)
        while queue:
            for nxt in face_graph[queue.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    duplicate = mesh.face_count - len(
        {tuple(sorted(map(int, face))) for face in mesh.faces}
    )
    degenerate = sum(len(set(map(int, face))) != len(face) for face in mesh.faces)
    nonmanifold_edges = sum(len(rows) > 2 for rows in incidents.values())
    boundary_edges = sum(len(rows) == 1 for rows in incidents.values())
    vertex_faces: dict[int, list[int]] = defaultdict(list)
    for face_id, face in enumerate(mesh.faces):
        for vertex in face:
            vertex_faces[int(vertex)].append(face_id)
    nonmanifold_vertices = 0
    for vertex, face_ids in vertex_faces.items():
        local = set(face_ids)
        if not local:
            continue
        reached = {face_ids[0]}
        queue = [face_ids[0]]
        while queue:
            for nxt in face_graph[queue.pop()]:
                if nxt in local and nxt not in reached:
                    reached.add(nxt)
                    queue.append(nxt)
        if reached != local:
            nonmanifold_vertices += 1
    return {
        "pure_quad": mesh.faces.shape[1] == 4,
        "closed": boundary_edges == 0,
        "connected": components == 1,
        "connected_components": components,
        "edge_manifold": nonmanifold_edges == 0,
        "vertex_manifold": nonmanifold_vertices == 0,
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "nonmanifold_vertices": nonmanifold_vertices,
        "degenerate_faces": degenerate,
        "duplicate_faces": duplicate,
        "euler_characteristic": mesh.vertex_count - len(incidents) + mesh.face_count,
        "quad_count": mesh.face_count,
        "vertex_count": mesh.vertex_count,
    }


def _triangulate(quads: Mesh) -> Mesh:
    if quads.faces.shape[1] == 3:
        return quads
    faces = np.vstack((quads.faces[:, [0, 1, 2]], quads.faces[:, [0, 2, 3]]))
    return Mesh(quads.vertices, faces)


def surface_metrics(source: Mesh, quad: Mesh) -> dict[str, float]:
    diagonal = bbox_diagonal(source)
    source_projector = SurfaceProjector(source)
    quad_projector = SurfaceProjector(_triangulate(quad))
    quad_points = np.vstack((quad.vertices, quad.vertices[quad.faces].mean(axis=1)))
    source_points = np.vstack(
        (source.vertices, source.vertices[source.faces].mean(axis=1))
    )
    _, q_to_s = source_projector.project(quad_points)
    _, s_to_q = quad_projector.project(source_points)
    symmetric = np.concatenate((q_to_s, s_to_q)) / diagonal
    return {
        "symmetric_p95_bbox": float(np.percentile(symmetric, 95)),
        "symmetric_max_bbox": float(symmetric.max()),
    }


def quality_metrics(quad: Mesh, source: Mesh | None = None) -> dict[str, float]:
    """Return planarity and orientation-aware corner scaled Jacobians.

    When a source surface is available, its nearest face normal defines the
    positive orientation.  This detects globally inverted faces as well as a
    negative corner in a concave/bow-tie quad.
    """
    planarity = []
    jacobians = []
    source_tree = None
    source_normals = None
    if source is not None:
        source_normals, _, source_centers = triangle_geometry(source)
        source_tree = cKDTree(source_centers)
    for face in quad.faces:
        points = quad.vertices[face]
        if len(points) != 4:
            continue
        edge_lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        scale = max(float(edge_lengths.mean()), 1e-30)
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        norm = max(float(np.linalg.norm(normal)), 1e-30)
        planarity.append(
            abs(float(np.dot(points[3] - points[0], normal / norm))) / scale
        )
        if source_tree is not None and source_normals is not None:
            reference = source_normals[int(source_tree.query(points.mean(axis=0))[1])]
        else:
            # Newell normal preserves the polygon's own declared orientation.
            reference = np.sum(np.cross(points, np.roll(points, -1, axis=0)), axis=0)
            reference /= max(float(np.linalg.norm(reference)), 1.0e-30)
        for corner in range(4):
            before = points[(corner - 1) % 4] - points[corner]
            after = points[(corner + 1) % 4] - points[corner]
            cross = np.cross(after, before)
            jacobians.append(
                float(
                    np.dot(cross, reference)
                    / max(np.linalg.norm(before) * np.linalg.norm(after), 1e-30)
                )
            )
    p = np.asarray(planarity)
    j = np.asarray(jacobians)
    if not len(p) or not len(j):
        return {
            "planarity_mean": math.inf,
            "planarity_p95": math.inf,
            "planarity_max": math.inf,
            "scaled_jacobian_min": -math.inf,
            "scaled_jacobian_p05": -math.inf,
            "scaled_jacobian_mean": -math.inf,
            "inverted_or_concave_corners": 0,
        }
    return {
        "planarity_mean": float(p.mean()),
        "planarity_p95": float(np.percentile(p, 95)),
        "planarity_max": float(p.max()),
        "scaled_jacobian_min": float(j.min()),
        "scaled_jacobian_p05": float(np.percentile(j, 5)),
        "scaled_jacobian_mean": float(j.mean()),
        "inverted_or_concave_corners": int(np.count_nonzero(j <= 0.0)),
    }


def _edge_samples(
    source: Mesh, quad: Mesh
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = unique_edges(quad)
    vectors = quad.vertices[edges[:, 1]] - quad.vertices[edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    midpoints = 0.5 * (quad.vertices[edges[:, 0]] + quad.vertices[edges[:, 1]])
    _, _, centers = triangle_geometry(source)
    face_ids = cKDTree(centers).query(midpoints)[1].astype(int)
    return vectors, lengths, face_ids


def field_alignment_metrics(
    source: Mesh, quad: Mesh, field: DirectionField
) -> dict[str, float]:
    vectors, _, face_ids = _edge_samples(source, quad)
    errors = np.asarray(
        [
            fourfold_error(vector, field.pd1[face], field.pd2[face])[0]
            for vector, face in zip(vectors, face_ids)
        ]
    )
    return {
        "mean_degrees": float(errors.mean()),
        "median_degrees": float(np.median(errors)),
        "p95_degrees": float(np.percentile(errors, 95)),
    }


def size_response_metrics(
    source: Mesh,
    quad: Mesh,
    rho: np.ndarray,
    size: np.ndarray,
    *,
    reference_rho: np.ndarray | None = None,
) -> dict[str, object]:
    """逐边长度 / 局部目标尺寸：尺寸场有没有真的传到后端输出上。

    ``reference_rho`` 用于**配对对照**：给一个 uniform / 无空间场的运行传入
    另一运行（有空间场）的 ``rho``，让两次运行在**同一批空间区域**里被度量。
    否则 uniform 运行自身的 ``rho ≡ 1``，三分位退化、spearman 恒为 ``None``，
    根本无法与空间场运行对比。

    传了 ``reference_rho`` 时：分箱与新增的 spearman 都用参考场，而 ``ratios``
    仍然用本运行**自己的** ``size``（那才是本运行的保真度）；原有的
    ``spearman_log_rho_vs_negative_log_edge_length`` 语义不变，仍按自身 ``rho``。
    """

    _, lengths, face_ids = _edge_samples(source, quad)
    ratios = lengths / size[face_ids]
    log_density = np.log(rho[face_ids])
    negative_log_length = -np.log(np.maximum(lengths, 1e-30))

    def _spearman(log_values: np.ndarray) -> float:
        if np.ptp(log_values) <= 1.0e-14 or np.ptp(negative_log_length) <= 1.0e-14:
            return math.nan
        return float(spearmanr(log_values, negative_log_length).statistic)

    correlation = _spearman(log_density)

    binned = np.asarray(rho if reference_rho is None else reference_rho, dtype=float)[
        face_ids
    ]
    bins = np.asarray(np.quantile(binned, [0, 1 / 3, 2 / 3, 1]), dtype=float)
    regions: list[dict[str, object]] = []
    for index in range(3):
        mask = (binned >= bins[index]) & (
            binned <= bins[index + 1] if index == 2 else binned < bins[index + 1]
        )
        regions.append(
            {
                "rho_range": [float(bins[index]), float(bins[index + 1])],
                "edge_count": int(mask.sum()),
                "median_edge_length": (
                    float(np.median(lengths[mask])) if mask.any() else None
                ),
            }
        )
    report = {
        "definition": "actual unique quad edge length / local target size at the nearest source face",
        "ratio_median": float(np.median(ratios)),
        "ratio_p05": float(np.percentile(ratios, 5)),
        "ratio_p95": float(np.percentile(ratios, 95)),
        "log_ratio_rmse": float(
            np.sqrt(np.mean(np.log(np.maximum(ratios, 1e-30)) ** 2))
        ),
        "spearman_log_rho_vs_negative_log_edge_length": (
            float(correlation) if np.isfinite(correlation) else None
        ),
        "density_regions": regions,
        "regions_binned_by": "own rho" if reference_rho is None else "reference_rho",
    }
    if reference_rho is not None:
        reference_correlation = _spearman(np.log(binned))
        report["spearman_reference_rho_vs_negative_log_edge_length"] = (
            float(reference_correlation) if np.isfinite(reference_correlation) else None
        )
    return report


def _nearest_polyline_segment(
    point: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    midpoint_tree: cKDTree | None = None,
    max_half_length: float | None = None,
) -> tuple[float, int]:
    candidate_ids: np.ndarray | None = None
    if midpoint_tree is not None and len(starts) > 1:
        # Start with one segment to obtain an upper bound.  A segment whose
        # midpoint is farther away than ``bound + half_length`` cannot improve
        # that bound (triangle inequality), so this radius query remains exact
        # while avoiding a full scan for ordinary, similarly sized quad edges.
        _, seed_id = midpoint_tree.query(point, k=1)
        seed_id = int(seed_id)
        seed_start = starts[seed_id]
        seed_vector = ends[seed_id] - seed_start
        seed_parameter = float(
            np.dot(point - seed_start, seed_vector)
            / max(float(np.dot(seed_vector, seed_vector)), 1.0e-30)
        )
        seed_closest = seed_start + np.clip(seed_parameter, 0.0, 1.0) * seed_vector
        bound = float(np.linalg.norm(seed_closest - point))
        radius_padding = (
            max_half_length
            if max_half_length is not None
            else 0.5 * float(np.linalg.norm(ends - starts, axis=1).max(initial=0.0))
        )
        raw_ids = midpoint_tree.query_ball_point(point, bound + radius_padding)
        candidate_values = np.asarray(raw_ids, dtype=int)
        if candidate_values.size == 0:
            candidate_values = np.asarray([seed_id], dtype=int)
        candidate_ids = candidate_values
        local_starts = starts[candidate_ids]
        local_ends = ends[candidate_ids]
    else:
        local_starts = starts
        local_ends = ends
    vectors = local_ends - local_starts
    denominator = np.maximum(np.einsum("ij,ij->i", vectors, vectors), 1.0e-30)
    parameter = np.einsum("ij,ij->i", point - local_starts, vectors) / denominator
    closest = local_starts + np.clip(parameter, 0.0, 1.0)[:, None] * vectors
    distances = np.linalg.norm(closest - point, axis=1)
    local_index = int(np.argmin(distances))
    index = (
        int(candidate_ids[local_index]) if candidate_ids is not None else local_index
    )
    return float(distances[local_index]), index


def _arc_groups(structures: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if "selected_arcs" in structures:
        selected = structures.get("selected_arcs", ())
        if not isinstance(selected, (list, tuple)):
            return {"selected": []}
        return {
            "selected": [
                dict(row.get("arc", row))
                for row in selected
                if isinstance(row, Mapping) and isinstance(row.get("arc", row), Mapping)
            ]
        }
    raw_groups = structures.get("roles", {})
    if not isinstance(raw_groups, Mapping):
        return {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for name, raw_arcs in raw_groups.items():
        if not isinstance(raw_arcs, (list, tuple)):
            continue
        groups[str(name)] = [dict(arc) for arc in raw_arcs if isinstance(arc, Mapping)]
    return groups


def structure_metrics(
    source: Mesh, quad: Mesh, roles: dict[str, object], h0: float
) -> dict[str, object]:
    quad_edges = unique_edges(quad)
    starts = quad.vertices[quad_edges[:, 0]]
    ends = quad.vertices[quad_edges[:, 1]]
    midpoint_tree = cKDTree(0.5 * (starts + ends))
    max_half_length = 0.5 * float(
        np.linalg.norm(ends - starts, axis=1).max(initial=0.0)
    )
    result: dict[str, object] = {}
    for role, arcs in _arc_groups(roles).items():
        distances: list[float] = []
        angles: list[float] = []
        for arc in arcs:
            for u, v in arc.get("mesh_edges", []):
                tangent = source.vertices[int(v)] - source.vertices[int(u)]
                for alpha in np.linspace(0.0, 1.0, 5):
                    point = (1.0 - alpha) * source.vertices[
                        int(u)
                    ] + alpha * source.vertices[int(v)]
                    distance, edge_id = _nearest_polyline_segment(
                        point, starts, ends, midpoint_tree, max_half_length
                    )
                    direction = ends[edge_id] - starts[edge_id]
                    cosine = np.clip(
                        abs(np.dot(tangent, direction))
                        / max(
                            np.linalg.norm(tangent) * np.linalg.norm(direction), 1e-30
                        ),
                        0,
                        1,
                    )
                    distances.append(float(distance))
                    angles.append(float(np.degrees(np.arccos(cosine))))
        d = np.asarray(distances)
        a = np.asarray(angles)
        result[role] = {
            "sample_count": len(d),
            "coverage_within_h0": float(np.mean(d <= h0)) if len(d) else None,
            "alignment_median_bbox": (
                float(np.median(d) / bbox_diagonal(source)) if len(d) else None
            ),
            "alignment_p95_bbox": (
                float(np.percentile(d, 95) / bbox_diagonal(source)) if len(d) else None
            ),
            "edge_flow_angle_mean_degrees": float(a.mean()) if len(a) else None,
        }
    return result


def evaluate_run(
    source_path: str | Path,
    quad_path: str | Path,
    miq_dir: str | Path,
    field: DirectionField,
    roles: dict[str, object],
    rho: np.ndarray,
    size: np.ndarray,
    h0: float,
    output: str | Path | None = None,
) -> dict[str, object]:
    source = load_obj(source_path)
    quad = load_obj(quad_path, require_triangles=False)
    report: dict[str, Any] = {
        "schema_version": "weak-layout.evaluation.v2",
        "miq": miq_metrics(miq_dir),
        "topology": topology_metrics(quad),
        "surface": surface_metrics(source, quad),
        "quality": quality_metrics(quad, source),
        "structure": structure_metrics(source, quad, roles, h0),
        "size_fidelity": size_response_metrics(source, quad, rho, size),
        "field_alignment": field_alignment_metrics(source, quad, field),
    }
    # Backward-compatible alias for legacy reports and comparison scripts.
    report["size_response"] = report["size_fidelity"]
    topology = report["topology"]
    surface = report["surface"]
    quality = report["quality"]
    uv = report["miq"]
    field_metrics = report["field_alignment"]
    structure_groups = report["structure"]
    structure_samples = sum(
        int(row.get("sample_count", 0)) for row in structure_groups.values()
    )
    structure_coverage = [
        float(row["coverage_within_h0"])
        for row in structure_groups.values()
        if row.get("coverage_within_h0") is not None
    ]
    category_gates = {
        "topology": bool(
            topology["pure_quad"]
            and topology["connected"]
            and topology["edge_manifold"]
            and topology["vertex_manifold"]
            and topology["degenerate_faces"] == 0
            and topology["duplicate_faces"] == 0
        ),
        "surface": bool(
            surface["symmetric_p95_bbox"] <= 1e-3
            and surface["symmetric_max_bbox"] <= 1e-2
        ),
        "uv": bool(uv["near_zero_uv_faces"] == 0 and uv["orientation_flips"] == 0),
        "structure": bool(
            structure_samples == 0
            or (structure_coverage and min(structure_coverage) >= 0.90)
        ),
        "field": bool(field_metrics["mean_degrees"] <= 15.0),
        "quality": bool(
            quality["scaled_jacobian_min"] > 0.0
            and quality["scaled_jacobian_p05"] >= 0.25
            and quality["planarity_p95"] <= 0.15
        ),
    }
    report["category_gates"] = category_gates
    report["failure_categories"] = [
        name for name, passed in category_gates.items() if not passed
    ]
    report["gates"] = dict(category_gates)
    report["success"] = all(category_gates.values())
    if output:
        Path(output).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report
