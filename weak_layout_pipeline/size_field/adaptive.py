"""Area-budgeted adaptive scalar target size field."""

from __future__ import annotations

import csv
import heapq
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.pipeline.mesh import Mesh, bbox_diagonal, canonical_edge, edge_topology, triangle_geometry


@dataclass(frozen=True)
class SizeFieldConfig:
    alpha_geometry: float = 0.45
    alpha_structure: float = 0.55
    alpha_junction: float = 0.35
    alpha_field: float = 0.30
    smoothing_lambda: float = 0.30
    rho_min: float = 0.55
    rho_max: float = 1.80
    max_neighbor_ratio: float = 1.35
    hard_decay: float = 0.06
    soft_decay: float = 0.10
    guide_decay: float = 0.14
    minimum_layers: float = 3.0
    smoothing_iterations: int = 3


def robust_unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values, [5, 95]) if len(values) else (0.0, 0.0)
    if hi <= lo + 1e-15:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _weighted_face_graph(mesh: Mesh) -> tuple[list[list[tuple[int, float]]], list[tuple[int, int, tuple[int, int]]]]:
    _, _, centroids = triangle_geometry(mesh)
    _, adjacency = edge_topology(mesh)
    graph = [[] for _ in range(mesh.face_count)]
    for left, right, edge in adjacency:
        weight = float(np.linalg.norm(centroids[left] - centroids[right]))
        graph[left].append((right, weight))
        graph[right].append((left, weight))
    return graph, adjacency


def multi_source_distance(graph: list[list[tuple[int, float]]], seeds: set[int]) -> np.ndarray:
    distance = np.full(len(graph), np.inf)
    queue: list[tuple[float, int]] = []
    for seed in seeds:
        distance[seed] = 0.0
        heapq.heappush(queue, (0.0, seed))
    while queue:
        value, node = heapq.heappop(queue)
        if value != distance[node]:
            continue
        for neighbor, weight in graph[node]:
            candidate = value + weight
            if candidate < distance[neighbor]:
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    if not seeds:
        distance.fill(np.inf)
    return distance


def _role_face_sets(mesh: Mesh, roles: dict[str, object]) -> tuple[dict[str, set[int]], dict[str, dict[int, set[str]]]]:
    incidents, _ = edge_topology(mesh)
    seeds = {role: set() for role in ("hard_feature", "soft_structure", "field_guide")}
    arc_faces = {role: {} for role in seeds}
    for role, arcs in roles["roles"].items():
        for arc in arcs:
            arc_id = str(arc["arc_id"])
            faces: set[int] = set(map(int, arc.get("incident_faces", [])))
            for edge in arc.get("mesh_edges", []):
                faces.update(face for face, _ in incidents.get(canonical_edge(int(edge[0]), int(edge[1])), []))
            seeds[role].update(faces)
            for face in faces:
                arc_faces[role].setdefault(face, set()).add(arc_id)
    return seeds, arc_faces


def _geometry_signal(mesh: Mesh, normals: np.ndarray, adjacency: list[tuple[int, int, tuple[int, int]]]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    variation = np.zeros(mesh.face_count)
    dihedral = np.zeros(mesh.face_count)
    local_scale = np.zeros(mesh.face_count)
    counts = np.zeros(mesh.face_count)
    for left, right, edge in adjacency:
        angle = float(np.arccos(np.clip(np.dot(normals[left], normals[right]), -1.0, 1.0)))
        length = float(np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]]))
        for face in (left, right):
            variation[face] += 1.0 - abs(float(np.dot(normals[left], normals[right])))
            dihedral[face] = max(dihedral[face], angle)
            local_scale[face] += length
            counts[face] += 1
    variation /= np.maximum(counts, 1)
    local_scale /= np.maximum(counts, 1)
    local_inverse = 1.0 / np.maximum(local_scale, 1e-15)
    components = {
        "normal_variation": robust_unit(variation),
        "dihedral": robust_unit(dihedral),
        "curvature_proxy": robust_unit(variation / np.maximum(local_scale, 1e-15)),
        "local_geometry_scale": robust_unit(local_inverse),
    }
    signal = sum(components.values()) / len(components)
    return signal, components


def distinct_arc_spacing(
    mesh: Mesh,
    graph: list[list[tuple[int, float]]],
    arc_faces: dict[str, dict[int, set[str]]],
) -> np.ndarray:
    """Nearest spacing whose two labels are distinct semantic arc ids."""
    labels: dict[str, set[int]] = {}
    for mapping in arc_faces.values():
        for face, ids in mapping.items():
            for arc_id in ids:
                labels.setdefault(arc_id, set()).add(face)
    if len(labels) < 2:
        return np.full(mesh.face_count, np.inf)

    # Keep the two nearest distinct semantic labels at every face. A separate
    # Dijkstra solve per arc is exact but scales as O(number_of_arcs * graph).
    # This two-label propagation is also exact: once two labels reach a face no
    # later than a third label, that third label cannot beat either one after
    # following the same non-negative suffix path.
    nearest: list[dict[str, float]] = [dict() for _ in range(mesh.face_count)]
    queue: list[tuple[float, int, str]] = []
    for arc_id, faces in sorted(labels.items()):
        for face in sorted(faces):
            heapq.heappush(queue, (0.0, int(face), arc_id))

    while queue:
        distance, face, arc_id = heapq.heappop(queue)
        known = nearest[face]
        previous = known.get(arc_id)
        if previous is not None and distance >= previous:
            continue
        if previous is None and len(known) >= 2 and distance >= max(known.values()):
            continue
        known[arc_id] = distance
        if len(known) > 2:
            worst = max(known, key=known.get)
            del known[worst]
            if worst == arc_id:
                continue
        for neighbor, weight in graph[face]:
            candidate = distance + float(weight)
            neighbor_known = nearest[neighbor]
            neighbor_previous = neighbor_known.get(arc_id)
            if neighbor_previous is not None:
                if candidate < neighbor_previous:
                    heapq.heappush(queue, (candidate, int(neighbor), arc_id))
            elif len(neighbor_known) < 2 or candidate < max(neighbor_known.values()):
                heapq.heappush(queue, (candidate, int(neighbor), arc_id))

    spacing = np.full(mesh.face_count, np.inf)
    for face in range(mesh.face_count):
        distances = sorted(nearest[face].values())
        if len(distances) >= 2 and np.isfinite(distances[1]):
            spacing[face] = distances[0] + distances[1]
    return spacing


def _field_signal(
    field: DirectionField,
    adjacency: list[tuple[int, int, tuple[int, int]]],
    compatibility: dict[str, object] | None,
    singularity: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    change = np.zeros(len(field.pd1))
    counts = np.zeros(len(field.pd1))
    for left, right, _ in adjacency:
        dots = [abs(float(np.dot(field.pd1[left], field.pd1[right]))), abs(float(np.dot(field.pd1[left], field.pd2[right])))]
        angle = float(np.arccos(np.clip(max(dots), 0.0, 1.0)))
        change[left] += angle; change[right] += angle
        counts[left] += 1; counts[right] += 1
    change /= np.maximum(counts, 1)
    alignment_sum = np.zeros(len(field.pd1)); alignment_weight = np.zeros(len(field.pd1))
    if compatibility and compatibility.get("arcs"):
        for arc in compatibility["arcs"]:
            confidence = max(float(arc.get("confidence", 0.0)), 1e-6)
            for row in arc.get("face_error_degrees", []):
                face = int(row["face_id"])
                alignment_sum[face] += confidence * float(row["mean_degrees"]) / 45.0
                alignment_weight[face] += confidence
    alignment = np.divide(alignment_sum, alignment_weight, out=np.zeros_like(alignment_sum), where=alignment_weight > 0)
    components = {
        "transported_fourfold_change": robust_unit(change),
        "rapid_change": robust_unit(change * change),
        "graph_field_alignment": robust_unit(np.clip(alignment, 0, 1)),
        "singularity_neighborhood": singularity,
    }
    return sum(components.values()) / len(components), components


def _smooth(raw: np.ndarray, areas: np.ndarray, adjacency: list[tuple[int, int, tuple[int, int]]], strength: float) -> np.ndarray:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    diagonal = areas.copy()
    for left, right, _ in adjacency:
        weight = strength * 0.5 * (areas[left] + areas[right])
        diagonal[left] += weight; diagonal[right] += weight
        rows += [left, right]; cols += [right, left]; data += [-weight, -weight]
    rows.extend(range(len(raw))); cols.extend(range(len(raw))); data.extend(diagonal.tolist())
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(raw), len(raw)))
    return np.asarray(spsolve(matrix, areas * raw), dtype=float)


def _project_gradation(log_rho: np.ndarray, adjacency: list[tuple[int, int, tuple[int, int]]], limit: float, iterations: int = 32) -> np.ndarray:
    output = log_rho.copy()
    bound = float(np.log(limit))
    for _ in range(iterations):
        worst = 0.0
        for left, right, _ in adjacency:
            delta = output[left] - output[right]
            excess = abs(delta) - bound
            if excess > 0:
                correction = 0.5 * excess * np.sign(delta)
                output[left] -= correction
                output[right] += correction
                worst = max(worst, excess)
        if worst < 1e-10:
            break
    return output


def _budget_and_constraints(
    log_rho: np.ndarray,
    areas: np.ndarray,
    adjacency: list[tuple[int, int, tuple[int, int]]],
    config: SizeFieldConfig,
) -> np.ndarray:
    target = float(areas.sum())
    output = log_rho.copy()
    for _ in range(12):
        output = _project_gradation(output, adjacency, config.max_neighbor_ratio)
        # Monotone bisection finds the log shift satisfying the exact area budget
        # while respecting density clamps.
        low, high = -20.0, 20.0
        for _ in range(80):
            shift = 0.5 * (low + high)
            rho = np.clip(np.exp(output + shift), config.rho_min, config.rho_max)
            if float(np.dot(areas, rho * rho)) > target:
                high = shift
            else:
                low = shift
        output = np.log(np.clip(np.exp(output + 0.5 * (low + high)), config.rho_min, config.rho_max))
    return np.exp(output)


def infer_h0(mesh: Mesh, *, baseline_quad: str | Path | None = None, target_quads: int | None = None) -> tuple[float, str]:
    if baseline_quad and Path(baseline_quad).is_file():
        from weak_layout_pipeline.pipeline.mesh import load_obj, unique_edges
        quad = load_obj(baseline_quad, require_triangles=False)
        edges = unique_edges(quad)
        lengths = np.linalg.norm(quad.vertices[edges[:, 1]] - quad.vertices[edges[:, 0]], axis=1)
        good = lengths[np.isfinite(lengths) & (lengths > 1e-14)]
        if len(good):
            return float(np.median(good)), "robust median of valid uniform quad edges"
    _, areas, _ = triangle_geometry(mesh)
    count = int(target_quads or max(16, round(np.sqrt(mesh.face_count)) ** 2))
    return float(np.sqrt(areas.sum() / count)), f"sqrt(surface_area/{count} target quads) fallback"


def build_size_field(
    mesh: Mesh,
    field: DirectionField,
    roles: dict[str, object],
    *,
    mode: str,
    config: SizeFieldConfig,
    compatibility: dict[str, object] | None = None,
    h0: float | None = None,
    h0_source: str = "explicit",
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    if mode not in {"uniform", "geometry-only", "structure-only", "field-only", "full"}:
        raise ValueError(f"unknown size-field mode: {mode}")
    normals, areas, _ = triangle_geometry(mesh)
    graph, adjacency = _weighted_face_graph(mesh)
    geometry, geometry_components = _geometry_signal(mesh, normals, adjacency)
    seeds, arc_faces = _role_face_sets(mesh, roles)
    diagonal = bbox_diagonal(mesh)
    distances = {role: multi_source_distance(graph, value) / diagonal for role, value in seeds.items()}
    structure_parts = {
        "hard_distance": np.exp(-distances["hard_feature"] / config.hard_decay),
        "soft_distance": np.exp(-distances["soft_structure"] / config.soft_decay),
        "guide_distance": np.exp(-distances["field_guide"] / config.guide_decay),
    }
    for key in structure_parts:
        structure_parts[key][~np.isfinite(structure_parts[key])] = 0.0
    arc_count = np.zeros(mesh.face_count)
    for mapping in arc_faces.values():
        for face, ids in mapping.items():
            arc_count[face] += len(ids)
    junction = robust_unit(arc_count)
    structure = np.clip(0.50 * structure_parts["hard_distance"] + 0.30 * structure_parts["soft_distance"] + 0.20 * structure_parts["guide_distance"], 0, 1)
    spacing = distinct_arc_spacing(mesh, graph, arc_faces)
    finite_spacing = spacing[np.isfinite(spacing) & (spacing > 0)]
    spacing_score = np.zeros(mesh.face_count)
    base_h = float(h0 if h0 is not None else infer_h0(mesh)[0])
    valid_spacing = np.isfinite(spacing) & (spacing > 0)
    spacing_score[valid_spacing] = np.maximum(0.0, np.log(base_h * config.minimum_layers / spacing[valid_spacing]))
    spacing_score = np.minimum(spacing_score, np.log(config.rho_max))
    singular_vertices = set(map(int, roles.get("singularity_vertices", [])))
    singular_faces = {face for face, vertices in enumerate(mesh.faces) if singular_vertices.intersection(map(int, vertices))}
    singular_distance = multi_source_distance(graph, singular_faces) / diagonal
    singularity_score = np.exp(-singular_distance / 0.06)
    singularity_score[~np.isfinite(singularity_score)] = 0.0
    field_score, field_components = _field_signal(field, adjacency, compatibility, singularity_score)
    if mode == "uniform":
        raw = np.zeros(mesh.face_count)
    else:
        raw = np.zeros(mesh.face_count)
        if mode in {"geometry-only", "full"}:
            raw += config.alpha_geometry * geometry
        if mode in {"structure-only", "full"}:
            raw += config.alpha_structure * structure + config.alpha_junction * junction + spacing_score
        if mode in {"field-only", "full"}:
            raw += config.alpha_field * field_score
    smoothed = raw if mode == "uniform" else _smooth(raw, areas, adjacency, config.smoothing_lambda)
    rho = np.ones(mesh.face_count) if mode == "uniform" else _budget_and_constraints(smoothed, areas, adjacency, config)
    size = base_h / rho
    budget_ratio = float(np.dot(areas, rho * rho) / areas.sum())
    max_ratio = max((max(rho[a], rho[b]) / min(rho[a], rho[b]) for a, b, _ in adjacency), default=1.0)
    components = {
        **geometry_components,
        **{f"structure_{key}": value for key, value in structure_parts.items()},
        "structural_junction_density": junction,
        "distinct_arc_spacing_score": spacing_score,
        **{f"field_{key}": value for key, value in field_components.items()},
        "geometry_total": geometry,
        "structure_total": structure,
        "field_total": field_score,
        "raw_log_density": raw,
        "smoothed_log_density": smoothed,
        "rho": rho,
        "target_size": size,
    }
    report = {
        "schema_version": "weak-layout.size-field.v1",
        "mode": mode,
        "face_count": mesh.face_count,
        "h0": base_h,
        "h0_source": h0_source,
        "formula": "rho=exp(smooth(alpha_G*G+alpha_S*S+alpha_J*J+alpha_F*F+s_spacing)); h=h0/rho",
        "config": asdict(config),
        "budget": {"target": float(areas.sum()), "actual": float(np.dot(areas, rho * rho)), "ratio": budget_ratio},
        "rho": {"min": float(rho.min()), "median": float(np.median(rho)), "max": float(rho.max())},
        "size": {"min": float(size.min()), "median": float(np.median(size)), "max": float(size.max())},
        "maximum_realized_neighbor_ratio": float(max_ratio),
        "distinct_arc_count": len({arc for mapping in arc_faces.values() for ids in mapping.values() for arc in ids}),
        "finite_distinct_arc_spacing_faces": int(len(finite_spacing)),
    }
    if output_dir is not None:
        target = Path(output_dir); target.mkdir(parents=True, exist_ok=True)
        np.savetxt(target / "face_density.txt", rho, fmt="%.15g")
        np.savetxt(target / "face_size.txt", size, fmt="%.15g")
        (target / "size_field.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with (target / "component_scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            names = list(components)
            writer.writerow(["face_id", *names])
            for face in range(mesh.face_count):
                writer.writerow([face, *(f"{components[name][face]:.15g}" for name in names)])
        _write_ply(target / "size_field.ply", mesh, rho)
    return {"rho": rho, "size": size, "components": components, "report": report}


def _write_ply(path: Path, mesh: Mesh, rho: np.ndarray) -> None:
    normalized = robust_unit(rho)
    colors = np.column_stack((255 * normalized, 32 * np.ones_like(normalized), 255 * (1 - normalized))).astype(int)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {mesh.vertex_count}\nproperty float x\nproperty float y\nproperty float z\n")
        stream.write(f"element face {mesh.face_count}\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point in mesh.vertices:
            stream.write(f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g}\n")
        for face, color in zip(mesh.faces, colors):
            stream.write(f"3 {face[0]} {face[1]} {face[2]} {color[0]} {color[1]} {color[2]}\n")
