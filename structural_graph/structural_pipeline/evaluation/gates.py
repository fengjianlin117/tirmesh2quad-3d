"""Backend validity gates and geometry-quality measurements."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from ..core.io import ContractError, Mesh, canonical_edge
from .uv import compatibility_key


STRICT_SURFACE_THRESHOLDS = (1e-3, 1e-2)
MODERATE_SURFACE_THRESHOLDS = (2e-2, 5e-2)
SURFACE_THRESHOLDS = (
    (1e-5, 1e-4),
    (2e-5, 2e-4),
    (5e-5, 5e-4),
    (1e-4, 1e-3),
    (2e-4, 2e-3),
    (5e-4, 5e-3),
    STRICT_SURFACE_THRESHOLDS,
    MODERATE_SURFACE_THRESHOLDS,
)


@dataclass(frozen=True)
class PolygonMesh:
    path: Path
    vertices: np.ndarray
    faces: tuple[tuple[int, ...], ...]

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return len(self.faces)


def _index(token: str, count: int, line_no: int) -> int:
    text = token.split("/", 1)[0]
    try:
        raw = int(text)
    except ValueError as exc:
        raise ContractError(f"line {line_no}: invalid face index {text!r}") from exc
    if raw == 0:
        raise ContractError(f"line {line_no}: OBJ index zero is invalid")
    result = raw - 1 if raw > 0 else count + raw
    if result < 0 or result >= count:
        raise ContractError(f"line {line_no}: face index {raw} out of range")
    return result


def load_polygon_obj(path: str | Path) -> PolygonMesh:
    obj = Path(path).expanduser().resolve(strict=True)
    vertices: list[list[float]] = []
    faces: list[tuple[int, ...]] = []
    for line_no, raw_line in enumerate(obj.read_text(encoding="utf-8").splitlines(), 1):
        text = raw_line.partition("#")[0].strip()
        if not text:
            continue
        parts = text.split()
        if parts[0] == "v":
            if len(parts) < 4:
                raise ContractError(f"line {line_no}: malformed vertex")
            try:
                xyz = [float(x) for x in parts[1:4]]
            except ValueError as exc:
                raise ContractError(f"line {line_no}: malformed vertex") from exc
            if not np.isfinite(xyz).all():
                raise ContractError(f"line {line_no}: non-finite vertex")
            vertices.append(xyz)
        elif parts[0] == "f":
            if len(parts) < 4:
                raise ContractError(f"line {line_no}: face has fewer than 3 vertices")
            faces.append(tuple(_index(x, len(vertices), line_no) for x in parts[1:]))
    if not vertices or not faces:
        raise ContractError("quad OBJ must contain vertices and faces")
    return PolygonMesh(obj, np.asarray(vertices, dtype=np.float64), tuple(faces))


def _zero_face_set(diagnostics: dict[str, Any], *, label: str) -> set[int]:
    raw = diagnostics.get("zero_face_ids")
    if (
        not isinstance(raw, list)
        or any(type(value) is not int or value < 0 for value in raw)
        or len(raw) != len(set(raw))
    ):
        raise ContractError(f"{label} zero_face_ids must be unique nonnegative integers")
    declared = diagnostics.get("zero_count")
    if type(declared) is not int or declared != len(raw):
        raise ContractError(f"{label} zero_count disagrees with zero_face_ids")
    face_count = diagnostics.get("face_count")
    if face_count is not None:
        if type(face_count) is not int or face_count < 1:
            raise ContractError(f"{label} face_count must be a positive integer")
        if any(value >= face_count for value in raw):
            raise ContractError(f"{label} zero_face_ids contains an out-of-range face")
    return set(raw)


def _closest_point_on_triangle(
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab
    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denominator = 1.0 / (va + vb + vc)
    return a + vb * denominator * ab + vc * denominator * ac


def _nearest_mesh_points(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    centroids = triangles.mean(axis=1)
    radii = np.linalg.norm(
        triangles - centroids[:, None, :], axis=2
    ).max(axis=1)
    maximum_radius = float(radii.max(initial=0.0))
    tree = cKDTree(centroids)
    closest_points = np.empty_like(points)
    closest_ids = np.empty(len(points), dtype=np.int64)
    distances = np.empty(len(points), dtype=np.float64)
    for row, point in enumerate(points):
        _, seed = tree.query(point, k=1)
        seed = int(seed)
        seed_point = _closest_point_on_triangle(
            point,
            triangles[seed, 0],
            triangles[seed, 1],
            triangles[seed, 2],
        )
        upper_bound = float(np.linalg.norm(point - seed_point))
        candidates = tree.query_ball_point(
            point, upper_bound + maximum_radius + 1e-12
        )
        candidates = sorted({seed, *(int(value) for value in candidates)})
        best_distance = np.inf
        best_point = seed_point
        best_id = seed
        for triangle_id in candidates:
            triangle = triangles[triangle_id]
            candidate_point = _closest_point_on_triangle(
                point, triangle[0], triangle[1], triangle[2]
            )
            candidate_distance = float(
                np.linalg.norm(candidate_point - point)
            )
            if candidate_distance < best_distance:
                best_distance = candidate_distance
                best_point = candidate_point
                best_id = triangle_id
        closest_points[row] = best_point
        closest_ids[row] = best_id
        distances[row] = best_distance
    return closest_points, closest_ids, distances


def gate1(
    reference_uv: dict[str, Any] | None,
    candidate_uv: dict[str, Any] | None,
    *,
    miq_returncode: int,
) -> dict[str, Any]:
    candidate_key = compatibility_key(candidate_uv, miq_failed=miq_returncode != 0)
    reference_zero_ids = (
        _zero_face_set(reference_uv, label="reference UV")
        if reference_uv is not None else set()
    )
    candidate_zero_ids = (
        _zero_face_set(candidate_uv, label="candidate UV")
        if candidate_uv is not None else set()
    )
    added_zero_ids = sorted(candidate_zero_ids - reference_zero_ids)
    reasons: list[str] = []
    if reference_uv is None:
        reasons.append("reference UV diagnostics unavailable")
    if miq_returncode != 0:
        reasons.append(f"MIQ exited with status {miq_returncode}")
    if candidate_uv is None:
        reasons.append("UV diagnostics unavailable")
    else:
        if added_zero_ids:
            reasons.append("candidate adds zero-area UV faces relative to reference")
        if int(candidate_uv["flip_count"]) != 0:
            reasons.append("candidate contains UV orientation flips")
    return {
        "schema_version": "trimesh2quad.gate1.v1",
        "passed": not reasons,
        "reasons": reasons,
        "miq_returncode": int(miq_returncode),
        "reference_zero_count": len(reference_zero_ids),
        "reference_zero_face_ids": sorted(reference_zero_ids),
        "candidate_zero_face_ids": sorted(candidate_zero_ids),
        "added_zero_face_ids": added_zero_ids,
        "candidate_key": list(candidate_key),
    }


def _components(adjacency: Sequence[set[int]], active: Iterable[int] | None = None) -> int:
    unseen = set(range(len(adjacency))) if active is None else set(active)
    result = 0
    while unseen:
        result += 1
        stack = [unseen.pop()]
        while stack:
            for item in adjacency[stack.pop()]:
                if item in unseen:
                    unseen.remove(item)
                    stack.append(item)
    return result


def _boundary_loops(boundary: list[tuple[int, int]]) -> tuple[int, bool]:
    if not boundary:
        return 0, True
    vertices = sorted({x for edge in boundary for x in edge})
    adjacency: dict[int, set[int]] = {v: set() for v in vertices}
    for u, v in boundary:
        adjacency[u].add(v)
        adjacency[v].add(u)
    valid = all(len(x) == 2 for x in adjacency.values())
    unseen = set(vertices)
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            for nxt in adjacency[stack.pop()]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
    return count, valid


def _quad_normals(quad: PolygonMesh) -> tuple[np.ndarray, np.ndarray]:
    normals = np.zeros((quad.face_count, 3), dtype=np.float64)
    areas = np.zeros(quad.face_count, dtype=np.float64)
    for i, face in enumerate(quad.faces):
        if len(face) < 3:
            continue
        points = quad.vertices[np.asarray(face, dtype=np.int64)]
        # Newell normal is stable for non-planar polygons.
        nxt = np.roll(points, -1, axis=0)
        raw = np.sum(np.cross(points, nxt), axis=0)
        norm = float(np.linalg.norm(raw))
        areas[i] = 0.5 * norm
        if norm > 0.0:
            normals[i] = raw / norm
    return normals, areas


def topology_diagnostics(input_mesh: Mesh, output: PolygonMesh) -> dict[str, Any]:
    all_quad = all(len(face) == 4 for face in output.faces)
    repeated_faces = [
        i for i, face in enumerate(output.faces) if len(set(face)) != len(face)
    ]
    duplicate_faces: list[int] = []
    seen_faces: dict[tuple[int, ...], int] = {}
    for i, face in enumerate(output.faces):
        key = tuple(sorted(face))
        if key in seen_faces:
            duplicate_faces.append(i)
        else:
            seen_faces[key] = i

    incidence: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    face_adj: list[set[int]] = [set() for _ in output.faces]
    vertex_adj: list[set[int]] = [set() for _ in range(output.vertex_count)]
    vertex_faces: list[set[int]] = [set() for _ in range(output.vertex_count)]
    used_vertices: set[int] = set()
    self_edges: list[list[int]] = []
    for fid, face in enumerate(output.faces):
        used_vertices.update(face)
        for vertex in face:
            vertex_faces[vertex].add(fid)
        for i in range(len(face)):
            u, v = int(face[i]), int(face[(i + 1) % len(face)])
            if u == v:
                self_edges.append([fid, i])
                continue
            key = canonical_edge(u, v)
            incidence.setdefault(key, []).append((fid, u, v))
            vertex_adj[u].add(v)
            vertex_adj[v].add(u)
    nonmanifold = sorted([list(e) for e, uses in incidence.items() if len(uses) > 2])
    boundary = sorted([e for e, uses in incidence.items() if len(uses) == 1])
    orientation_conflicts: list[list[int]] = []
    for edge, uses in incidence.items():
        if len(uses) == 2:
            (f0, u0, v0), (f1, u1, v1) = uses
            face_adj[f0].add(f1)
            face_adj[f1].add(f0)
            if u0 != v1 or v0 != u1:
                orientation_conflicts.append(list(edge))
    boundary_loops, boundary_is_loops = _boundary_loops(boundary)
    normals, polygon_areas = _quad_normals(output)
    diag = float(np.linalg.norm(np.ptp(output.vertices, axis=0)))
    area_eps = max(np.finfo(np.float64).eps * diag * diag * 64, 1e-300)
    degenerate_geometry = np.flatnonzero(polygon_areas <= area_eps).astype(int).tolist()
    invalid_corner_orientation: list[int] = []
    for face_id, face in enumerate(output.faces):
        if len(face) != 4 or polygon_areas[face_id] <= area_eps:
            continue
        points = output.vertices[np.asarray(face, dtype=np.int64)]
        normal = normals[face_id]
        invalid = False
        for corner in range(4):
            forward = points[(corner + 1) % 4] - points[corner]
            backward = points[(corner - 1) % 4] - points[corner]
            corner_scale = float(np.linalg.norm(forward) * np.linalg.norm(backward))
            signed_corner = float(np.dot(np.cross(forward, backward), normal))
            corner_eps = max(
                np.finfo(np.float64).eps * corner_scale * 64.0,
                area_eps,
            )
            if not math.isfinite(signed_corner) or signed_corner <= corner_eps:
                invalid = True
                break
        if invalid:
            invalid_corner_orientation.append(face_id)
    nonmanifold_vertices: list[int] = []
    for vertex in sorted(used_vertices):
        incident = vertex_faces[vertex]
        local = {
            face: {neighbor for neighbor in face_adj[face] if neighbor in incident}
            for face in incident
        }
        if any(len(neighbors) != 2 for neighbors in local.values()):
            nonmanifold_vertices.append(vertex)
            continue
        unseen = set(incident)
        stack = [unseen.pop()]
        while stack:
            for neighbor in local[stack.pop()]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        if unseen:
            nonmanifold_vertices.append(vertex)
    isolated = sorted(set(range(output.vertex_count)) - used_vertices)
    face_components = _components(face_adj)
    vertex_components = _components(vertex_adj, active=used_vertices) if used_vertices else 0
    euler = int(len(used_vertices) - len(incidence) + output.face_count)
    return {
        "all_quad": all_quad,
        "vertex_count": output.vertex_count,
        "face_count": output.face_count,
        "edge_count": len(incidence),
        "used_vertex_count": len(used_vertices),
        "isolated_vertex_ids": isolated,
        "self_edges": self_edges,
        "repeated_vertex_face_ids": repeated_faces,
        "degenerate_face_ids": degenerate_geometry,
        "invalid_corner_orientation_face_ids": invalid_corner_orientation,
        "duplicate_face_ids": duplicate_faces,
        "nonmanifold_edges": nonmanifold,
        "nonmanifold_vertex_ids": nonmanifold_vertices,
        "boundary_edge_count": len(boundary),
        "boundary_loop_count": boundary_loops,
        "boundary_is_disjoint_loops": boundary_is_loops,
        "orientation_conflict_edges": orientation_conflicts,
        "face_components": face_components,
        "vertex_components": vertex_components,
        "euler_characteristic": euler,
        "input_expected": {
            "face_components": input_mesh.face_components,
            "vertex_components": input_mesh.vertex_components,
            "boundary_edge_count": 0,
            "boundary_loop_count": 0,
            "euler_characteristic": input_mesh.euler_characteristic,
        },
        "_normals": normals,
    }


def _nearest_input_normal_flips(
    input_mesh: Mesh, output: PolygonMesh, output_normals: np.ndarray
) -> list[int]:
    centers = np.asarray(
        [np.mean(output.vertices[np.asarray(face)], axis=0) for face in output.faces],
        dtype=np.float64,
    )
    _, nearest_faces, _ = _nearest_mesh_points(
        centers, input_mesh.vertices, input_mesh.faces
    )
    dots = np.sum(output_normals * input_mesh.face_normals[nearest_faces], axis=1)
    return np.flatnonzero(dots < 0.0).astype(int).tolist()


def gate2(input_mesh: Mesh, quad_path: str | Path) -> dict[str, Any]:
    reasons: list[str] = []
    try:
        output = load_polygon_obj(quad_path)
        diagnostics = topology_diagnostics(input_mesh, output)
        normals = diagnostics.pop("_normals")
        flipped = _nearest_input_normal_flips(input_mesh, output, normals)
        diagnostics["surface_orientation_flip_face_ids"] = flipped
        required_empty = (
            "isolated_vertex_ids",
            "self_edges",
            "repeated_vertex_face_ids",
            "degenerate_face_ids",
            "invalid_corner_orientation_face_ids",
            "duplicate_face_ids",
            "nonmanifold_edges",
            "nonmanifold_vertex_ids",
            "orientation_conflict_edges",
            "surface_orientation_flip_face_ids",
        )
        if not diagnostics["all_quad"]:
            reasons.append("output contains non-quad faces")
        for name in required_empty:
            if diagnostics[name]:
                reasons.append(f"{name} is non-empty")
        if diagnostics["boundary_edge_count"] != 0:
            reasons.append("output is not closed")
        if not diagnostics["boundary_is_disjoint_loops"]:
            reasons.append("boundary is not a union of loops")
        if diagnostics["face_components"] != input_mesh.face_components:
            reasons.append("face component count differs from input")
        if diagnostics["vertex_components"] != input_mesh.vertex_components:
            reasons.append("vertex component count differs from input")
        if diagnostics["euler_characteristic"] != input_mesh.euler_characteristic:
            reasons.append("Euler characteristic differs from input")
    except Exception as exc:
        diagnostics = {"exception_type": type(exc).__name__, "exception": str(exc)}
        reasons.append("quad parsing or topology audit failed")
    return {
        "schema_version": "trimesh2quad.gate2.v1",
        "passed": not reasons,
        "reasons": reasons,
        "diagnostics": diagnostics,
    }


def _quad_triangles(output: PolygonMesh) -> np.ndarray:
    triangles: list[list[int]] = []
    for face in output.faces:
        if len(face) != 4:
            raise ContractError("surface gate requires an all-quad output")
        triangles.append([face[0], face[1], face[2]])
        triangles.append([face[0], face[2], face[3]])
    return np.asarray(triangles, dtype=np.int64)


_SURFACE_MIN_AREA_SAMPLES = 8192
_SURFACE_MAX_AREA_SAMPLES = 131072
_SURFACE_AREA_SAMPLES_PER_TRIANGLE = 8


@dataclass(frozen=True)
class _SurfaceSampleSet:
    area: np.ndarray
    support: np.ndarray
    area_triangle_ids: np.ndarray
    triangle_count: int


def _radical_inverse_sequence(count: int, base: int) -> np.ndarray:
    indices = np.arange(1, count + 1, dtype=np.int64)
    values = np.zeros(count, dtype=np.float64)
    factor = 1.0 / base
    while np.any(indices):
        values += (indices % base) * factor
        indices //= base
        factor /= base
    return values


def _surface_samples(vertices: np.ndarray, triangles: np.ndarray) -> _SurfaceSampleSet:
    """Deterministically sample a fixed triangulation by surface area.

    P95 uses only the area-stratified samples.  Vertices, triangulation-edge
    midpoints, and triangle centroids are separate support samples used for the
    sampled maximum, so topology density cannot bias the percentile.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        raise ContractError("surface vertices must have shape V x 3")
    if triangles.ndim != 2 or triangles.shape[1:] != (3,) or len(triangles) == 0:
        raise ContractError("surface triangulation must have nonempty shape T x 3")
    if (
        not np.all(np.isfinite(vertices))
        or np.any(triangles < 0)
        or np.any(triangles >= len(vertices))
    ):
        raise ContractError("surface triangulation contains invalid data")
    triangle_points = vertices[triangles]
    areas = 0.5 * np.linalg.norm(
        np.cross(
            triangle_points[:, 1] - triangle_points[:, 0],
            triangle_points[:, 2] - triangle_points[:, 0],
        ),
        axis=1,
    )
    if not np.all(np.isfinite(areas)) or np.any(areas <= 0.0):
        raise ContractError("surface triangulation contains degenerate triangles")
    sample_count = min(
        _SURFACE_MAX_AREA_SAMPLES,
        max(_SURFACE_MIN_AREA_SAMPLES, _SURFACE_AREA_SAMPLES_PER_TRIANGLE * len(triangles)),
    )
    cumulative = np.cumsum(areas)
    targets = (
        np.arange(sample_count, dtype=np.float64) + 0.5
    ) * float(cumulative[-1]) / sample_count
    triangle_ids = np.searchsorted(cumulative, targets, side="left").astype(np.int64)

    first = _radical_inverse_sequence(sample_count, 2)
    second = _radical_inverse_sequence(sample_count, 3)
    root = np.sqrt(first)
    barycentric = np.column_stack((
        1.0 - root,
        root * (1.0 - second),
        root * second,
    ))
    area_samples = np.einsum(
        "ij,ijk->ik", barycentric, triangle_points[triangle_ids]
    )

    edge_set = {
        canonical_edge(int(face[index]), int(face[(index + 1) % 3]))
        for face in triangles
        for index in range(3)
    }
    used_vertices = np.asarray(sorted(set(triangles.reshape(-1).tolist())), dtype=np.int64)
    edge_midpoints = np.asarray(
        [0.5 * (vertices[u] + vertices[v]) for u, v in sorted(edge_set)],
        dtype=np.float64,
    ).reshape(-1, 3)
    centroids = np.mean(triangle_points, axis=1)
    support = np.vstack((vertices[used_vertices], edge_midpoints, centroids))
    if not (np.all(np.isfinite(area_samples)) and np.all(np.isfinite(support))):
        raise RuntimeError("deterministic surface sampling produced non-finite points")
    return _SurfaceSampleSet(
        area=np.ascontiguousarray(area_samples),
        support=np.ascontiguousarray(support),
        area_triangle_ids=np.ascontiguousarray(triangle_ids),
        triangle_count=int(len(triangles)),
    )


def _distances_to_mesh(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    try:
        import igl
    except ImportError:
        igl = None
    if igl is not None:
        squared, _, _ = igl.point_mesh_squared_distance(points, vertices, faces)
        values = np.asarray(squared, dtype=np.float64).reshape(-1)
        if values.shape != (len(points),) or not np.all(np.isfinite(values)):
            raise RuntimeError("point-to-mesh distance returned invalid values")
        if np.any(values < -np.finfo(np.float64).eps * 64.0):
            raise RuntimeError("point-to-mesh squared distance is negative")
        return np.sqrt(np.maximum(values, 0.0))
    _, _, values = _nearest_mesh_points(points, vertices, faces)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("fallback point-to-mesh distance returned invalid values")
    return values


def _directional_surface_statistics(
    samples: _SurfaceSampleSet,
    target_vertices: np.ndarray,
    target_triangles: np.ndarray,
    bbox_diagonal: float,
    *,
    label: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    query = np.vstack((samples.area, samples.support))
    distances = _distances_to_mesh(
        query, target_vertices, target_triangles
    ) / bbox_diagonal
    if (
        distances.shape != (len(query),)
        or not np.all(np.isfinite(distances))
        or np.any(distances < 0.0)
    ):
        raise RuntimeError(f"{label} surface distances are invalid")
    area_distances = distances[:len(samples.area)]
    if area_distances.size == 0:
        raise RuntimeError(f"{label} has no area-controlled samples")
    return ({
        "sample_count": int(distances.size),
        "area_sample_count": int(area_distances.size),
        "support_sample_count": int(samples.support.shape[0]),
        "triangle_count": samples.triangle_count,
        "p95": float(np.percentile(area_distances, 95)),
        "max": float(np.max(distances)),
    }, area_distances, distances)


def surface_distance_diagnostics(input_mesh: Mesh, output: PolygonMesh) -> dict[str, Any]:
    output_triangles = _quad_triangles(output)
    input_triangles = np.asarray(input_mesh.faces, dtype=np.int64)
    output_samples = _surface_samples(output.vertices, output_triangles)
    input_samples = _surface_samples(input_mesh.vertices, input_triangles)
    out_stats, out_area, out_all = _directional_surface_statistics(
        output_samples,
        input_mesh.vertices,
        input_triangles,
        input_mesh.bbox_diagonal,
        label="output_to_input",
    )
    in_stats, in_area, in_all = _directional_surface_statistics(
        input_samples,
        output.vertices,
        output_triangles,
        input_mesh.bbox_diagonal,
        label="input_to_output",
    )
    combined_area = np.concatenate((out_area, in_area))
    combined_all = np.concatenate((out_all, in_all))
    return {
        "sampling": {
            "schema_version": "trimesh2quad.surface_sampling.v1",
            "surface_representation": (
                "input OBJ triangles; output quads fixed to triangles "
                "(0,1,2) and (0,2,3)"
            ),
            "area_samples": (
                "deterministic cumulative-area strata with base-2/base-3 "
                "radical-inverse barycentric coordinates"
            ),
            "area_sample_budget": {
                "minimum": _SURFACE_MIN_AREA_SAMPLES,
                "per_triangle": _SURFACE_AREA_SAMPLES_PER_TRIANGLE,
                "maximum": _SURFACE_MAX_AREA_SAMPLES,
            },
            "p95_population": "area-controlled samples only",
            "max_population": (
                "area samples plus used vertices, triangulation-edge midpoints, "
                "and triangle centroids"
            ),
        },
        "normalization": "input_bbox_diagonal",
        "output_to_input": out_stats,
        "input_to_output": in_stats,
        "symmetric": {
            "definition": "maximum of the two directional statistics",
            "area_sample_count": int(combined_area.size),
            "support_sample_count": int(
                out_stats["support_sample_count"] + in_stats["support_sample_count"]
            ),
            "p95": max(out_stats["p95"], in_stats["p95"]),
            "max": max(out_stats["max"], in_stats["max"]),
        },
        "pooled_diagnostic": {
            "area_sample_count": int(combined_area.size),
            "sample_count": int(combined_all.size),
            "p95": float(np.percentile(combined_area, 95)),
            "max": float(np.max(combined_all)),
        },
    }


def gate3(
    input_mesh: Mesh,
    quad_path: str | Path,
    *,
    p95_threshold: float,
    max_threshold: float,
) -> dict[str, Any]:
    if (p95_threshold, max_threshold) not in SURFACE_THRESHOLDS:
        raise ContractError("surface thresholds must be one predeclared candidate pair")
    reasons: list[str] = []
    try:
        output = load_polygon_obj(quad_path)
        diagnostics = surface_distance_diagnostics(input_mesh, output)
        symmetric = diagnostics["symmetric"]
        if symmetric["p95"] > p95_threshold:
            reasons.append("symmetric surface P95 exceeds frozen threshold")
        if symmetric["max"] > max_threshold:
            reasons.append("symmetric surface max exceeds frozen threshold")
    except Exception as exc:
        diagnostics = {"exception_type": type(exc).__name__, "exception": str(exc)}
        reasons.append("surface distance audit failed")
    return {
        "schema_version": "trimesh2quad.gate3.v1",
        "passed": not reasons,
        "reasons": reasons,
        "thresholds": {
            "p95_over_bbox_diagonal": float(p95_threshold),
            "max_over_bbox_diagonal": float(max_threshold),
        },
        "diagnostics": diagnostics,
    }


def quality_metrics(quad_path: str | Path) -> dict[str, Any]:
    output = load_polygon_obj(quad_path)
    if any(len(face) != 4 for face in output.faces):
        raise ContractError("quality metrics require all-quad output")
    scaled_jacobian: list[float] = []
    planarity: list[float] = []
    invalid_corner_count = 0
    invalid_face_count = 0
    for face in output.faces:
        p = output.vertices[np.asarray(face, dtype=np.int64)]
        next_p = np.roll(p, -1, axis=0)
        mean_edge = float(np.mean(np.linalg.norm(next_p - p, axis=1)))
        raw_normal = np.sum(np.cross(p, next_p), axis=0)
        normal_norm = float(np.linalg.norm(raw_normal))
        if mean_edge <= 0.0 or normal_norm <= 0.0:
            scaled_jacobian.append(-1.0)
            planarity.append(float("inf"))
            continue
        normal = raw_normal / normal_norm
        corners: list[float] = []
        invalid_face = False
        corner_scale_epsilon = max(
            np.finfo(np.float64).eps * mean_edge * mean_edge * 64.0,
            1e-300,
        )
        for i in range(4):
            forward = p[(i + 1) % 4] - p[i]
            backward = p[(i - 1) % 4] - p[i]
            denominator = float(np.linalg.norm(forward) * np.linalg.norm(backward))
            if denominator <= corner_scale_epsilon:
                value = -1.0
                invalid_corner_count += 1
                invalid_face = True
            else:
                value = float(
                    np.dot(np.cross(forward, backward), normal) / denominator
                )
                if not math.isfinite(value):
                    value = -1.0
                    invalid_corner_count += 1
                    invalid_face = True
            corners.append(value)
        if invalid_face:
            invalid_face_count += 1
        scaled_jacobian.append(min(corners))
        centered = p - np.mean(p, axis=0)
        distances = np.abs(centered @ normal)
        planarity.append(float(np.max(distances) / mean_edge))
    sj = np.asarray(scaled_jacobian)
    pl = np.asarray(planarity)
    finite_planarity = pl[np.isfinite(pl)]
    planarity_stats = {
        "mean": None if not finite_planarity.size else float(np.mean(finite_planarity)),
        "p95": None if not finite_planarity.size else float(np.percentile(finite_planarity, 95)),
        "max": None if not finite_planarity.size else float(np.max(finite_planarity)),
        "nonfinite_face_count": int(np.count_nonzero(~np.isfinite(pl))),
    }
    return {
        "schema_version": "trimesh2quad.quad_quality.v1",
        "scaled_jacobian": {
            "min": float(np.min(sj)),
            "p05": float(np.percentile(sj, 5)),
            "mean": float(np.mean(sj)),
            "invalid_corner_count": invalid_corner_count,
            "invalid_face_count": invalid_face_count,
        },
        "planarity_normalized_by_mean_edge": planarity_stats,
    }
