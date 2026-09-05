"""MIQ, topology, surface, quality, structure, size, and field metrics."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.direction_field.compatibility import fourfold_error
from weak_layout_pipeline.pipeline.mesh import Mesh, SurfaceProjector, bbox_diagonal, canonical_edge, edge_topology, load_obj, triangle_geometry, unique_edges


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
        signed = 0.5 * ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) -
                        (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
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
        "orientation_flips": int(np.count_nonzero(signed * orientation < -1e-12 * scale)),
        "singularities": int(np.count_nonzero(singular[:, 1])) if singular.shape[1] >= 2 else 0,
        "seam_entries": int(np.count_nonzero(seams)) if len(seams) else 0,
    }


def topology_metrics(mesh: Mesh) -> dict[str, object]:
    incidents, adjacency = edge_topology(mesh)
    face_graph = [[] for _ in range(mesh.face_count)]
    for left, right, _ in adjacency:
        face_graph[left].append(right); face_graph[right].append(left)
    seen = set()
    components = 0
    for start in range(mesh.face_count):
        if start in seen:
            continue
        components += 1; queue = [start]; seen.add(start)
        while queue:
            for nxt in face_graph[queue.pop()]:
                if nxt not in seen: seen.add(nxt); queue.append(nxt)
    duplicate = mesh.face_count - len({tuple(sorted(map(int, face))) for face in mesh.faces})
    degenerate = sum(len(set(map(int, face))) != len(face) for face in mesh.faces)
    nonmanifold_edges = sum(len(rows) > 2 for rows in incidents.values())
    boundary_edges = sum(len(rows) == 1 for rows in incidents.values())
    vertex_faces: dict[int, list[int]] = defaultdict(list)
    for face_id, face in enumerate(mesh.faces):
        for vertex in face: vertex_faces[int(vertex)].append(face_id)
    nonmanifold_vertices = 0
    for vertex, face_ids in vertex_faces.items():
        local = set(face_ids)
        if not local:
            continue
        reached = {face_ids[0]}; queue = [face_ids[0]]
        while queue:
            for nxt in face_graph[queue.pop()]:
                if nxt in local and nxt not in reached: reached.add(nxt); queue.append(nxt)
        if reached != local: nonmanifold_vertices += 1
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
    source_points = np.vstack((source.vertices, source.vertices[source.faces].mean(axis=1)))
    _, q_to_s = source_projector.project(quad_points)
    _, s_to_q = quad_projector.project(source_points)
    symmetric = np.concatenate((q_to_s, s_to_q)) / diagonal
    return {"symmetric_p95_bbox": float(np.percentile(symmetric, 95)), "symmetric_max_bbox": float(symmetric.max())}


def quality_metrics(quad: Mesh) -> dict[str, float]:
    planarity = []
    jacobians = []
    for face in quad.faces:
        points = quad.vertices[face]
        edge_lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        scale = max(float(edge_lengths.mean()), 1e-30)
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        norm = max(float(np.linalg.norm(normal)), 1e-30)
        planarity.append(abs(float(np.dot(points[3] - points[0], normal / norm))) / scale)
        for corner in range(4):
            before = points[(corner - 1) % 4] - points[corner]
            after = points[(corner + 1) % 4] - points[corner]
            jacobians.append(float(np.linalg.norm(np.cross(before, after)) / max(np.linalg.norm(before) * np.linalg.norm(after), 1e-30)))
    p = np.asarray(planarity); j = np.asarray(jacobians)
    return {
        "planarity_mean": float(p.mean()), "planarity_p95": float(np.percentile(p, 95)), "planarity_max": float(p.max()),
        "scaled_jacobian_min": float(j.min()), "scaled_jacobian_p05": float(np.percentile(j, 5)), "scaled_jacobian_mean": float(j.mean()),
    }


def _edge_samples(source: Mesh, quad: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = unique_edges(quad)
    vectors = quad.vertices[edges[:, 1]] - quad.vertices[edges[:, 0]]
    lengths = np.linalg.norm(vectors, axis=1)
    midpoints = 0.5 * (quad.vertices[edges[:, 0]] + quad.vertices[edges[:, 1]])
    _, _, centers = triangle_geometry(source)
    face_ids = cKDTree(centers).query(midpoints)[1].astype(int)
    return vectors, lengths, face_ids


def field_alignment_metrics(source: Mesh, quad: Mesh, field: DirectionField) -> dict[str, float]:
    vectors, _, face_ids = _edge_samples(source, quad)
    errors = np.asarray([fourfold_error(vector, field.pd1[face], field.pd2[face])[0] for vector, face in zip(vectors, face_ids)])
    return {"mean_degrees": float(errors.mean()), "median_degrees": float(np.median(errors)), "p95_degrees": float(np.percentile(errors, 95))}


def size_response_metrics(source: Mesh, quad: Mesh, rho: np.ndarray, size: np.ndarray) -> dict[str, object]:
    _, lengths, face_ids = _edge_samples(source, quad)
    ratios = lengths / size[face_ids]
    correlation = spearmanr(np.log(rho[face_ids]), -np.log(np.maximum(lengths, 1e-30))).statistic
    bins = np.quantile(rho[face_ids], [0, 1 / 3, 2 / 3, 1])
    regions = []
    for index in range(3):
        mask = (rho[face_ids] >= bins[index]) & (rho[face_ids] <= bins[index + 1] if index == 2 else rho[face_ids] < bins[index + 1])
        regions.append({"rho_range": [float(bins[index]), float(bins[index + 1])], "edge_count": int(mask.sum()), "median_edge_length": float(np.median(lengths[mask])) if mask.any() else None})
    return {
        "ratio_median": float(np.median(ratios)), "ratio_p05": float(np.percentile(ratios, 5)), "ratio_p95": float(np.percentile(ratios, 95)),
        "log_ratio_rmse": float(np.sqrt(np.mean(np.log(np.maximum(ratios, 1e-30)) ** 2))),
        "spearman_log_rho_vs_negative_log_edge_length": float(correlation) if np.isfinite(correlation) else None,
        "density_regions": regions,
    }


def structure_metrics(source: Mesh, quad: Mesh, roles: dict[str, object], h0: float) -> dict[str, object]:
    quad_edges = unique_edges(quad)
    starts = quad.vertices[quad_edges[:, 0]]; ends = quad.vertices[quad_edges[:, 1]]
    midpoints = 0.5 * (starts + ends)
    tree = cKDTree(midpoints)
    result = {}
    for role in ("hard_feature", "soft_structure", "field_guide"):
        distances = []; angles = []
        for arc in roles["roles"][role]:
            for u, v in arc.get("mesh_edges", []):
                tangent = source.vertices[int(v)] - source.vertices[int(u)]
                point = 0.5 * (source.vertices[int(u)] + source.vertices[int(v)])
                distance, edge_id = tree.query(point)
                direction = ends[int(edge_id)] - starts[int(edge_id)]
                cosine = np.clip(abs(np.dot(tangent, direction)) / max(np.linalg.norm(tangent) * np.linalg.norm(direction), 1e-30), 0, 1)
                distances.append(float(distance)); angles.append(float(np.degrees(np.arccos(cosine))))
        d = np.asarray(distances); a = np.asarray(angles)
        result[role] = {
            "sample_count": len(d),
            "coverage_within_h0": float(np.mean(d <= h0)) if len(d) else None,
            "alignment_median_bbox": float(np.median(d) / bbox_diagonal(source)) if len(d) else None,
            "alignment_p95_bbox": float(np.percentile(d, 95) / bbox_diagonal(source)) if len(d) else None,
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
    report = {
        "schema_version": "weak-layout.evaluation.v1",
        "miq": miq_metrics(miq_dir),
        "topology": topology_metrics(quad),
        "surface": surface_metrics(source, quad),
        "quality": quality_metrics(quad),
        "structure": structure_metrics(source, quad, roles, h0),
        "size_response": size_response_metrics(source, quad, rho, size),
        "field_alignment": field_alignment_metrics(source, quad, field),
    }
    topology = report["topology"]; surface = report["surface"]
    report["gates"] = {
        "pure_quad": topology["pure_quad"], "connected": topology["connected"],
        "edge_manifold": topology["edge_manifold"], "vertex_manifold": topology["vertex_manifold"],
        "no_degenerate_or_duplicate_faces": topology["degenerate_faces"] == 0 and topology["duplicate_faces"] == 0,
        "surface_p95": surface["symmetric_p95_bbox"] <= 1e-3,
        "surface_max": surface["symmetric_max_bbox"] <= 1e-2,
    }
    report["success"] = all(report["gates"].values())
    if output:
        Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
