"""Conservative surface-constrained structural fitting with rollback."""

from __future__ import annotations

import heapq
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.pipeline.mesh import (
    Mesh, SurfaceProjector, closest_points_on_segments, load_obj, polyline_segments, triangle_geometry,
    unique_edges, write_obj,
)


@dataclass(frozen=True)
class Match:
    arc_id: str
    role: str
    vertices: tuple[int, ...]
    cost: float
    confidence: float
    reason: str = "accepted"


def chain_is_continuous(chain: tuple[int, ...], edges: np.ndarray) -> bool:
    edge_set = {tuple(sorted(map(int, edge))) for edge in edges}
    return len(chain) >= 2 and all(tuple(sorted((a, b))) in edge_set for a, b in zip(chain[:-1], chain[1:]))


def _nearest_polyline(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    closest = np.empty_like(points); distance = np.full(len(points), np.inf); segment_ids = np.zeros(len(points), dtype=int)
    for segment, (start, end) in enumerate(zip(starts, ends)):
        values, errors = closest_points_on_segments(points, np.repeat(start[None, :], len(points), axis=0), np.repeat(end[None, :], len(points), axis=0))
        better = errors < distance
        closest[better] = values[better]; distance[better] = errors[better]; segment_ids[better] = segment
    return closest, distance, segment_ids


def match_arc_chain(quad: Mesh, source: Mesh, arc: dict[str, object], role: str, corridor: float) -> Match:
    ids = arc.get("mesh_vertices", arc.get("vertices", []))
    starts, ends = polyline_segments(source.vertices, ids, bool(arc.get("closed", False)))
    arc_id = str(arc.get("arc_id", arc.get("id", "unknown")))
    if len(starts) == 0:
        return Match(arc_id, role, (), float("inf"), 0.0, "arc has fewer than two vertices")
    edges = unique_edges(quad)
    midpoints = 0.5 * (quad.vertices[edges[:, 0]] + quad.vertices[edges[:, 1]])
    _, edge_distance, segment = _nearest_polyline(midpoints, starts, ends)
    directions = quad.vertices[edges[:, 1]] - quad.vertices[edges[:, 0]]
    targets = ends[segment] - starts[segment]
    tangent_cost = 1.0 - np.abs(np.einsum("ij,ij->i", directions, targets)) / np.maximum(np.linalg.norm(directions, axis=1) * np.linalg.norm(targets, axis=1), 1e-30)
    length_cost = np.abs(np.linalg.norm(directions, axis=1) - np.linalg.norm(targets, axis=1)) / np.maximum(np.linalg.norm(targets, axis=1), 1e-30)
    cost = edge_distance / max(corridor, 1e-30) + 0.35 * tangent_cost + 0.10 * np.minimum(length_cost, 5.0)
    adjacency: dict[int, list[tuple[int, float]]] = {}
    for edge_id, (u, v) in enumerate(edges):
        if edge_distance[edge_id] <= 2.0 * corridor:
            adjacency.setdefault(int(u), []).append((int(v), float(cost[edge_id])))
            adjacency.setdefault(int(v), []).append((int(u), float(cost[edge_id])))
    start = int(np.argmin(np.linalg.norm(quad.vertices - starts[0], axis=1)))
    goal = int(np.argmin(np.linalg.norm(quad.vertices - ends[-1], axis=1)))
    if start not in adjacency or goal not in adjacency or start == goal:
        return Match(arc_id, role, (), float("inf"), 0.0, "no distinct corridor endpoints")
    distance = {start: 0.0}; parent: dict[int, int] = {}; queue = [(0.0, start)]
    while queue:
        value, vertex = heapq.heappop(queue)
        if value != distance.get(vertex): continue
        if vertex == goal: break
        for neighbor, weight in adjacency.get(vertex, []):
            candidate = value + weight
            if candidate < distance.get(neighbor, float("inf")):
                distance[neighbor] = candidate; parent[neighbor] = vertex; heapq.heappush(queue, (candidate, neighbor))
    if goal not in distance:
        return Match(arc_id, role, (), float("inf"), 0.0, "no continuous corridor path")
    chain = [goal]
    while chain[-1] != start: chain.append(parent[chain[-1]])
    chain.reverse()
    normalized_cost = distance[goal] / max(len(chain) - 1, 1)
    confidence = float(np.exp(-normalized_cost))
    if confidence < 0.15:
        return Match(arc_id, role, tuple(chain), normalized_cost, confidence, "ambiguous/high-cost match")
    return Match(arc_id, role, tuple(chain), normalized_cost, confidence)


def should_rollback(before: dict[str, object], after: dict[str, object]) -> tuple[bool, list[str]]:
    reasons = []
    if not after["success"] and before["success"]: reasons.append("final topology/surface gate regressed")
    if after["surface"]["symmetric_max_bbox"] > max(before["surface"]["symmetric_max_bbox"] * 1.10, before["surface"]["symmetric_max_bbox"] + 1e-5): reasons.append("surface max error increased")
    if after["quality"]["scaled_jacobian_p05"] < before["quality"]["scaled_jacobian_p05"] - 0.05: reasons.append("scaled Jacobian P05 decreased")
    if after["quality"]["planarity_p95"] > max(before["quality"]["planarity_p95"] * 1.25, before["quality"]["planarity_p95"] + 1e-4): reasons.append("planarity P95 worsened")
    before_align = [value.get("alignment_p95_bbox") for value in before["structure"].values() if value.get("alignment_p95_bbox") is not None]
    after_align = [value.get("alignment_p95_bbox") for value in after["structure"].values() if value.get("alignment_p95_bbox") is not None]
    if before_align and after_align and float(np.mean(after_align)) >= float(np.mean(before_align)) - 1e-12: reasons.append("structural alignment did not improve")
    return bool(reasons), reasons


def fit_structures(
    *,
    source_path: str | Path,
    quad_path: str | Path,
    roles: dict[str, object],
    h0: float,
    output_dir: str | Path,
    evaluate,
    face_size: np.ndarray | None = None,
    field: DirectionField | None = None,
    iterations: int = 5,
) -> dict[str, object]:
    source = load_obj(source_path); quad = load_obj(quad_path, require_triangles=False)
    target = Path(output_dir); target.mkdir(parents=True, exist_ok=True)
    pre_fit = target / "quad_pre_fit.obj"; shutil.copyfile(quad_path, pre_fit)
    matches = []
    for role in ("hard_feature", "soft_structure"):
        for arc in roles["roles"][role]:
            matches.append(match_arc_chain(quad, source, arc, role, corridor=1.5 * h0))
    accepted = [match for match in matches if match.reason == "accepted"]
    vertices = quad.vertices.copy()
    projector = SurfaceProjector(source)
    quad_edges = unique_edges(quad)
    _, _, source_centers = triangle_geometry(source)
    source_tree = cKDTree(source_centers)
    vertex_neighbors = [set() for _ in range(quad.vertex_count)]
    for u, v in quad_edges:
        vertex_neighbors[int(u)].add(int(v)); vertex_neighbors[int(v)].add(int(u))
    arc_by_id = {str(arc["arc_id"]): arc for role in ("hard_feature", "soft_structure") for arc in roles["roles"][role]}
    for _ in range(iterations):
        sums = np.zeros_like(vertices); weights = np.zeros(len(vertices))
        # E_L: weak umbrella smoothing. Surface projection below prevents drift.
        for vertex, neighbors in enumerate(vertex_neighbors):
            if neighbors:
                sums[vertex] += 0.02 * vertices[list(neighbors)].mean(axis=0); weights[vertex] += 0.02
        # E_H and E_F: target length and nearest fourfold branch at each edge.
        midpoints = 0.5 * (vertices[quad_edges[:, 0]] + vertices[quad_edges[:, 1]])
        face_ids = source_tree.query(midpoints)[1].astype(int)
        for edge_id, (u, v) in enumerate(quad_edges):
            u, v = int(u), int(v); vector = vertices[v] - vertices[u]
            length = max(float(np.linalg.norm(vector)), 1e-30); direction = vector / length; midpoint = midpoints[edge_id]
            desired = float(face_size[face_ids[edge_id]]) if face_size is not None else h0
            size_targets = (midpoint - 0.5 * desired * direction, midpoint + 0.5 * desired * direction)
            sums[u] += 0.03 * size_targets[0]; sums[v] += 0.03 * size_targets[1]; weights[[u, v]] += 0.03
            if field is not None:
                face = face_ids[edge_id]
                branches = (field.pd1[face], field.pd2[face])
                branch = max(branches, key=lambda candidate: abs(float(np.dot(candidate, direction))))
                if np.dot(branch, direction) < 0: branch = -branch
                field_targets = (midpoint - 0.5 * length * branch, midpoint + 0.5 * length * branch)
                sums[u] += 0.02 * field_targets[0]; sums[v] += 0.02 * field_targets[1]; weights[[u, v]] += 0.02
        # E_Q: conservative best-fit plane target per quad.
        for face in quad.faces:
            ids = np.asarray(face, dtype=int); points = vertices[ids]; center = points.mean(axis=0)
            _, _, vh = np.linalg.svd(points - center, full_matrices=False); normal = vh[-1]
            planar = points - np.outer((points - center) @ normal, normal)
            sums[ids] += 0.02 * planar; weights[ids] += 0.02
        for match in accepted:
            arc = arc_by_id[match.arc_id]
            starts, ends = polyline_segments(source.vertices, arc.get("mesh_vertices", arc.get("vertices", [])), bool(arc.get("closed", False)))
            ids = np.asarray(match.vertices, dtype=int)
            closest, _, _ = _nearest_polyline(vertices[ids], starts, ends)
            strength = 2.0 if match.role == "hard_feature" else 0.35
            sums[ids] += strength * closest; weights[ids] += strength
        selected = weights > 0
        vertices[selected] = (vertices[selected] + sums[selected]) / (1.0 + weights[selected, None])
        vertices, _ = projector.project(vertices)
    candidate = target / "quad_fit_candidate.obj"; write_obj(candidate, Mesh(vertices, quad.faces))
    before = evaluate(pre_fit); after = evaluate(candidate)
    rollback, reasons = should_rollback(before, after)
    final = target / "quad_final.obj"
    shutil.copyfile(pre_fit if rollback else candidate, final)
    report = {
        "schema_version": "weak-layout.structural-fitting.v1", "iterations": iterations,
        "objective_terms": {"structure": True, "field": field is not None, "size": face_size is not None, "quality": True, "smooth": True},
        "matches": [match.__dict__ for match in matches], "accepted_match_count": len(accepted),
        "rollback": rollback, "rollback_reasons": reasons,
        "before": before, "candidate": after, "final_quad": str(final),
    }
    (target / "fitting_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
