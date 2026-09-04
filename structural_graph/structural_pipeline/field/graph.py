"""Direction-field audit and structural-arc completion.

The implementation is deliberately CPU-only and independent of the MIQ/QEx
executables.  It treats an arc as an atomic ordered chain of *real* mesh edges.
The public functions accept either ``TriangleMesh`` from :mod:`.mesh`, a
``{"vertices": ..., "faces": ...}`` mapping, or a mesh path.  Importing the
project mesh loader is delayed so this module can also be tested in isolation.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import heapq
import hashlib
import json
import math
import os
import shutil
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

from ..core.io import (
    ContractError,
    ensure_new_output,
    load_triangle_obj,
    validate_structural_graph,
)
from ..core.cache import PersistentCache, cache_key
from ..diagnostics.performance import OperationCounters
from .duplicates import DuplicateBuckets


QUARTER_TURN = math.pi / 2.0
HALF_QUARTER_TURN = math.pi / 4.0


class FieldCompletionError(ValueError):
    """Raised when a mesh, field, graph, or trace violates its contract."""


@dataclass(frozen=True)
class FieldTopology:
    """Validated topology needed by field transport and edge tracing."""

    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    face_areas: np.ndarray
    face_centers: np.ndarray
    edge_occurrences: Mapping[tuple[int, int], tuple[tuple[int, int, int, int], ...]]
    face_neighbors: np.ndarray
    face_transport: Mapping[tuple[int, int], np.ndarray]
    vertex_faces: tuple[tuple[int, ...], ...]
    vertex_neighbors: tuple[tuple[int, ...], ...]
    boundary_vertices: np.ndarray
    bbox_diagonal: float

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def closed(self) -> bool:
        return all(len(value) == 2 for value in self.edge_occurrences.values())


@dataclass(frozen=True)
class NormalizedCrossField:
    """Backend-effective right-handed 4-RoSy frame in OBJ face order."""

    alpha: np.ndarray
    beta: np.ndarray
    validation: Mapping[str, Any]

    def as_array(self) -> np.ndarray:
        return np.concatenate((self.alpha, self.beta), axis=1)


@dataclass(frozen=True)
class SingularityAudit:
    """Directed mismatch arrays and auditable per-vertex residues."""

    mismatch_mod4: np.ndarray
    nearest_quarters: np.ndarray
    residual_degrees: np.ndarray
    rounding_margin_degrees: np.ndarray
    singularities: tuple[Mapping[str, Any], ...]
    summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"convention": self.summary["convention"], "summary": dict(self.summary),
                "singularities": [dict(item) for item in self.singularities]}


@dataclass(frozen=True)
class TraceConfig:
    """Frozen, model-independent controls for lifted edge tracing."""

    alignment_penalties: tuple[float, float, float] = (1.0, 4.0, 16.0)
    turning_penalty: float = 0.15
    min_endpoint_agreement: int = 2
    min_edge_overlap: float = 0.50
    min_persistence: float = 0.45
    min_open_edges: int = 2
    min_loop_edges: int = 4
    max_hops: int = 512
    max_states: int = 100000
    max_geometry_overlap_fraction: float = 0.20
    rounding_margin_threshold_deg: float = 1.0e-3
    require_closed_mesh: bool = True
    trace_engine: str = "astar"
    initial_max_normalized_path_cost: float = 2.5
    progressive_widening_factor: float = 2.0
    port_prescore_threshold: float = 0.12
    nominal_quality_max_alignment_error: float = 0.80
    diagnostic_level: str = "summary"

    def __post_init__(self) -> None:
        penalties = tuple(float(x) for x in self.alignment_penalties)
        if len(penalties) != 3 or any(not math.isfinite(x) or x <= 0.0 for x in penalties):
            raise FieldCompletionError("alignment_penalties must contain three finite positive values")
        if penalties != tuple(sorted(penalties)) or len(set(penalties)) != 3:
            raise FieldCompletionError("alignment_penalties must be three distinct increasing values")
        if self.min_endpoint_agreement not in (2, 3):
            raise FieldCompletionError("min_endpoint_agreement must be 2 or 3")
        for name in ("min_edge_overlap", "min_persistence", "max_geometry_overlap_fraction"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise FieldCompletionError(f"{name} must lie in [0,1]")
        if self.min_open_edges < 1 or self.min_loop_edges < 3:
            raise FieldCompletionError("minimum arc edge counts are invalid")
        if self.max_hops < 1 or self.max_states < 1:
            raise FieldCompletionError("trace limits must be positive")
        if self.trace_engine not in {"astar", "legacy"}:
            raise FieldCompletionError("trace_engine must be 'astar' or 'legacy'")
        if self.diagnostic_level not in {"summary", "full"}:
            raise FieldCompletionError("diagnostic_level must be 'summary' or 'full'")
        if self.initial_max_normalized_path_cost <= 0.0:
            raise FieldCompletionError("initial_max_normalized_path_cost must be positive")
        if self.progressive_widening_factor <= 1.0:
            raise FieldCompletionError("progressive_widening_factor must exceed one")


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Resolve supported mesh inputs without a module-level dependency."""

    resolved = mesh
    if isinstance(mesh, (str, os.PathLike, Path)):
        try:
            from ..core.mesh import load_triangle_mesh
        except (ImportError, AttributeError) as exc:
            raise FieldCompletionError(
                "mesh paths require structural_pipeline.core.mesh.load_triangle_mesh"
            ) from exc
        resolved = load_triangle_mesh(Path(mesh))
    if isinstance(resolved, Mapping):
        if "vertices" not in resolved or "faces" not in resolved:
            raise FieldCompletionError("mesh mapping must contain vertices and faces")
        vertices, faces = resolved["vertices"], resolved["faces"]
    else:
        try:
            vertices, faces = resolved.vertices, resolved.faces
        except AttributeError as exc:
            raise FieldCompletionError("mesh must provide vertices and faces") from exc
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces), resolved


def _normal_rotation(normal_from: np.ndarray, normal_to: np.ndarray, shared_edge: np.ndarray) -> np.ndarray:
    """Proper minimal rotation mapping one face normal to the next."""

    dot = float(np.clip(np.dot(normal_from, normal_to), -1.0, 1.0))
    axis_raw = np.cross(normal_from, normal_to)
    sine = float(np.linalg.norm(axis_raw))
    if sine <= 1.0e-14:
        if dot >= 0.0:
            return np.eye(3, dtype=np.float64)
        edge_norm = float(np.linalg.norm(shared_edge))
        if edge_norm <= 0.0:
            raise FieldCompletionError("zero-length edge cannot disambiguate antiparallel normals")
        axis, sine = shared_edge / edge_norm, 0.0
    else:
        axis = axis_raw / sine
    x, y, z = (float(v) for v in axis)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return dot * np.eye(3) + sine * skew + (1.0 - dot) * np.outer(axis, axis)


def _validate_vertex_fans(faces, edge_occurrences, vertex_faces, boundary_vertices) -> None:
    failures: list[int] = []
    for vertex, incident in enumerate(vertex_faces):
        if not incident:
            continue
        incident_set = set(incident)
        adjacency: dict[int, set[int]] = {face: set() for face in incident}
        boundary_spokes = 0
        for face in incident:
            local = int(np.flatnonzero(faces[face] == vertex)[0])
            for other in (int(faces[face, (local + 1) % 3]), int(faces[face, (local - 1) % 3])):
                key = (min(vertex, other), max(vertex, other))
                occurrences = edge_occurrences[key]
                if len(occurrences) == 1:
                    boundary_spokes += 1
                elif len(occurrences) == 2:
                    first, second = int(occurrences[0][0]), int(occurrences[1][0])
                    adjacent = second if first == face else first
                    if adjacent in incident_set:
                        adjacency[face].add(adjacent)
        seen: set[int] = set()
        stack = [incident[0]]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(adjacency[current] - seen)
        degrees = sorted(len(adjacency[face]) for face in incident)
        expected = ([0] if len(incident) == 1 else [1, 1] + [2] * (len(incident) - 2)) if boundary_vertices[vertex] else [2] * len(incident)
        if len(seen) != len(incident) or boundary_spokes != (2 if boundary_vertices[vertex] else 0) or degrees != sorted(expected):
            failures.append(vertex)
            if len(failures) == 10:
                break
    if failures:
        raise FieldCompletionError(f"non-manifold vertex fans; first vertex ids: {failures}")


def build_field_topology(mesh: Any) -> FieldTopology:
    """Validate triangles/orientation/manifoldness and build transport data."""

    vertices, faces_raw, _ = _mesh_arrays(mesh)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise FieldCompletionError(f"vertices must have shape Vx3 with V>0, got {vertices.shape}")
    if not np.isfinite(vertices).all():
        raise FieldCompletionError("mesh vertices contain non-finite values")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or not len(faces_raw):
        raise FieldCompletionError(f"faces must have shape Fx3 with F>0, got {faces_raw.shape}")
    if not np.issubdtype(faces_raw.dtype, np.integer):
        if not np.isfinite(faces_raw).all() or not np.equal(faces_raw, np.floor(faces_raw)).all():
            raise FieldCompletionError("face indices must be integers")
    faces = np.asarray(faces_raw, dtype=np.int64)
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise FieldCompletionError("face indices are outside the vertex array")
    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])):
        raise FieldCompletionError("mesh contains a triangle with repeated vertex ids")
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_areas = np.linalg.norm(cross, axis=1)
    bbox_diagonal = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    area_epsilon = 64.0 * np.finfo(np.float64).eps * max(bbox_diagonal**2, np.finfo(float).tiny)
    bad_faces = np.flatnonzero(double_areas <= area_epsilon)
    if bad_faces.size:
        raise FieldCompletionError(f"degenerate triangles; first face ids: {bad_faces[:10].tolist()}")
    normals = cross / double_areas[:, None]
    edge_lists: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    incident: list[list[int]] = [[] for _ in range(len(vertices))]
    neighbors: list[set[int]] = [set() for _ in range(len(vertices))]
    for face_id, face in enumerate(faces):
        for vertex in face.tolist():
            incident[int(vertex)].append(int(face_id))
        for corner in range(3):
            start, end = int(face[corner]), int(face[(corner + 1) % 3])
            edge_lists[(min(start, end), max(start, end))].append((int(face_id), corner, start, end))
            neighbors[start].add(end); neighbors[end].add(start)
    nonmanifold = [edge for edge, value in edge_lists.items() if len(value) > 2]
    if nonmanifold:
        raise FieldCompletionError(f"non-manifold edges; first: {nonmanifold[:10]}")
    face_neighbors = np.full((len(faces), 3), -1, dtype=np.int64)
    transport: dict[tuple[int, int], np.ndarray] = {}
    boundary_vertices = np.zeros(len(vertices), dtype=bool)
    for edge in sorted(edge_lists):
        occurrences = edge_lists[edge]
        if len(occurrences) == 1:
            boundary_vertices[list(edge)] = True
            continue
        first, second = occurrences
        if (first[2], first[3]) == (second[2], second[3]):
            raise FieldCompletionError(f"inconsistent triangle orientation across edge {edge}")
        f0, c0, f1, c1 = first[0], first[1], second[0], second[1]
        face_neighbors[f0, c0] = f1; face_neighbors[f1, c1] = f0
        edge_vector = vertices[edge[1]] - vertices[edge[0]]
        r01 = _normal_rotation(normals[f0], normals[f1], edge_vector)
        transport[(f0, f1)], transport[(f1, f0)] = r01, r01.T
    frozen_edges = {edge: tuple(value) for edge, value in edge_lists.items()}
    frozen_incident = tuple(tuple(sorted(set(value))) for value in incident)
    _validate_vertex_fans(faces, frozen_edges, frozen_incident, boundary_vertices)
    return FieldTopology(
        vertices=np.ascontiguousarray(vertices), faces=np.ascontiguousarray(faces),
        normals=np.ascontiguousarray(normals), face_areas=np.ascontiguousarray(double_areas * 0.5),
        face_centers=np.ascontiguousarray(triangles.mean(axis=1)), edge_occurrences=frozen_edges,
        face_neighbors=face_neighbors, face_transport=transport, vertex_faces=frozen_incident,
        vertex_neighbors=tuple(tuple(sorted(value)) for value in neighbors),
        boundary_vertices=boundary_vertices, bbox_diagonal=bbox_diagonal)


def _ensure_topology(mesh: Any) -> FieldTopology:
    return mesh if isinstance(mesh, FieldTopology) else build_field_topology(mesh)

def parallel_transport(mesh: Any, vector: Any, source_face: int, target_face: int) -> np.ndarray:
    """Transport one 3-vector across an adjacent oriented face pair."""

    topology = _ensure_topology(mesh)
    source, target = int(source_face), int(target_face)
    if source < 0 or source >= topology.n_faces or target < 0 or target >= topology.n_faces:
        raise FieldCompletionError("parallel-transport face id is outside the mesh")
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise FieldCompletionError("parallel-transport vector must be one finite 3-vector")
    if source == target:
        return value.copy()
    rotation = topology.face_transport.get((source, target))
    if rotation is None:
        raise FieldCompletionError("parallel transport currently requires adjacent faces")
    transported = rotation @ value
    if not np.isfinite(transported).all():
        raise FieldCompletionError("parallel transport produced non-finite values")
    return transported



def _field_array(field: Any) -> np.ndarray:
    if isinstance(field, (str, os.PathLike, Path)):
        try:
            values = np.loadtxt(Path(field), dtype=np.float64)
        except (OSError, ValueError) as exc:
            raise FieldCompletionError(f"cannot parse cross field {field}: {exc}") from exc
    elif isinstance(field, NormalizedCrossField):
        return field.as_array()
    else:
        values = np.asarray(field, dtype=np.float64)
    if values.ndim == 1 and values.size == 6:
        values = values.reshape(1, 6)
    return np.asarray(values, dtype=np.float64)


def normalize_cross_field(mesh: Any, field: Any, *, epsilon: float = 1.0e-12) -> NormalizedCrossField:
    """Strictly validate an ``F x 6`` field and derive its effective frame.

    Both raw directions must be finite and non-zero.  Alpha is normalized,
    projected onto the corresponding face tangent plane, and normalized again;
    beta is deterministically rebuilt as ``normal x alpha``.  Raw beta remains
    validation evidence and cannot silently influence the effective frame.
    """

    topology = _ensure_topology(mesh)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise FieldCompletionError("epsilon must be finite and positive")
    values = _field_array(field)
    if values.ndim != 2 or values.shape != (topology.n_faces, 6):
        raise FieldCompletionError(
            f"cross field must have exact shape ({topology.n_faces}, 6) in OBJ face order; got {values.shape}")
    if not np.isfinite(values).all():
        bad = np.argwhere(~np.isfinite(values))[:10].tolist()
        raise FieldCompletionError(f"cross field contains non-finite entries; first indices: {bad}")
    raw_alpha, raw_beta = values[:, :3], values[:, 3:]
    alpha_norm = np.linalg.norm(raw_alpha, axis=1)
    beta_norm = np.linalg.norm(raw_beta, axis=1)
    tiny_alpha = np.flatnonzero(alpha_norm <= epsilon)
    tiny_beta = np.flatnonzero(beta_norm <= epsilon)
    if tiny_alpha.size or tiny_beta.size:
        raise FieldCompletionError(
            "cross field contains zero/tiny vectors: "
            f"alpha faces {tiny_alpha[:10].tolist()}, beta faces {tiny_beta[:10].tolist()}")
    alpha_unit = raw_alpha / alpha_norm[:, None]
    beta_unit = raw_beta / beta_norm[:, None]
    alpha_normal = np.einsum("ij,ij->i", alpha_unit, topology.normals)
    projected = alpha_unit - alpha_normal[:, None] * topology.normals
    projected_norm = np.linalg.norm(projected, axis=1)
    bad_projected = np.flatnonzero(projected_norm <= epsilon)
    if bad_projected.size:
        raise FieldCompletionError(
            f"alpha is parallel to its face normal after projection; faces {bad_projected[:10].tolist()}")
    alpha = projected / projected_norm[:, None]
    beta = np.cross(topology.normals, alpha)
    beta /= np.linalg.norm(beta, axis=1)[:, None]
    validation = {
        "shape": [topology.n_faces, 6],
        "face_order": "OBJ row order; zero-based face ids",
        "all_finite": True,
        "all_raw_directions_nonzero": True,
        "epsilon": float(epsilon),
        "raw_alpha_norm_min": float(alpha_norm.min()),
        "raw_alpha_norm_max": float(alpha_norm.max()),
        "raw_beta_norm_min": float(beta_norm.min()),
        "raw_beta_norm_max": float(beta_norm.max()),
        "raw_alpha_tangent_max_abs_dot": float(np.abs(alpha_normal).max()),
        "raw_beta_tangent_max_abs_dot": float(
            np.abs(np.einsum("ij,ij->i", beta_unit, topology.normals)).max()),
        "raw_frame_orthogonality_max_abs_dot": float(
            np.abs(np.einsum("ij,ij->i", alpha_unit, beta_unit)).max()),
        "raw_beta_effective_alignment_min_abs_dot": float(
            np.abs(np.einsum("ij,ij->i", beta_unit, beta)).min()),
        "effective_tangent_max_abs_dot": float(max(
            np.abs(np.einsum("ij,ij->i", alpha, topology.normals)).max(),
            np.abs(np.einsum("ij,ij->i", beta, topology.normals)).max())),
        "effective_unit_max_abs_error": float(max(
            np.abs(np.linalg.norm(alpha, axis=1) - 1.0).max(),
            np.abs(np.linalg.norm(beta, axis=1) - 1.0).max())),
    }
    return NormalizedCrossField(alpha=alpha, beta=beta, validation=validation)


def _branch_vector(field: NormalizedCrossField, face: int, branch: int) -> np.ndarray:
    branch %= 4
    if branch == 0:
        return field.alpha[face]
    if branch == 1:
        return field.beta[face]
    if branch == 2:
        return -field.alpha[face]
    return -field.beta[face]


def _nearest_branch(field: NormalizedCrossField, face: int, direction: np.ndarray) -> tuple[int, float]:
    scores = [float(np.dot(_branch_vector(field, face, branch), direction)) for branch in range(4)]
    branch = int(np.argmax(scores))
    return branch, scores[branch]


def _comb_cross_field(topology: FieldTopology, field: NormalizedCrossField) -> tuple[np.ndarray, np.ndarray]:
    """Choose deterministic representatives without changing the 4-RoSy field."""

    alpha = field.alpha.copy()
    beta = field.beta.copy()
    marked = np.zeros(topology.n_faces, dtype=bool)
    for root in range(topology.n_faces):
        if marked[root]:
            continue
        marked[root] = True
        queue: deque[int] = deque([root])
        while queue:
            source = queue.popleft()
            for corner in range(3):
                target = int(topology.face_neighbors[source, corner])
                if target < 0 or marked[target]:
                    continue
                transported = topology.face_transport[(source, target)] @ alpha[source]
                candidates = (field.alpha[target], field.beta[target], -field.alpha[target], -field.beta[target])
                scores = [float(np.dot(value, transported)) for value in candidates]
                alpha[target] = candidates[int(np.argmax(scores))]
                beta[target] = np.cross(topology.normals[target], alpha[target])
                beta[target] /= np.linalg.norm(beta[target])
                marked[target] = True
                queue.append(target)
    return alpha, beta


def _nearest_quarter(angle: float) -> int:
    """Match libigl's ``floor(x + .5)`` instead of ties-to-even rounding."""

    return int(math.floor(angle / QUARTER_TURN + 0.5))


def _directed_mismatch(topology: FieldTopology, field: NormalizedCrossField):
    combed_alpha, combed_beta = _comb_cross_field(topology, field)
    mod4 = np.zeros((topology.n_faces, 3), dtype=np.int64)
    nearest = np.zeros((topology.n_faces, 3), dtype=np.int64)
    residual_deg = np.zeros((topology.n_faces, 3), dtype=np.float64)
    margin_deg = np.full((topology.n_faces, 3), 45.0, dtype=np.float64)
    for edge in sorted(topology.edge_occurrences):
        occurrences = topology.edge_occurrences[edge]
        if len(occurrences) != 2:
            continue
        for target_occ, source_occ in ((occurrences[0], occurrences[1]), (occurrences[1], occurrences[0])):
            target, corner = int(target_occ[0]), int(target_occ[1])
            source = int(source_occ[0])
            transported = topology.face_transport[(source, target)] @ combed_alpha[source]
            x = float(np.dot(transported, combed_alpha[target]))
            y = float(np.dot(transported, combed_beta[target]))
            angle = math.atan2(y, x)
            quarter = _nearest_quarter(angle)
            residual = (angle - quarter * QUARTER_TURN + HALF_QUARTER_TURN) % QUARTER_TURN - HALF_QUARTER_TURN
            mod4[target, corner] = quarter % 4
            nearest[target, corner] = quarter
            residual_deg[target, corner] = math.degrees(residual)
            margin_deg[target, corner] = 45.0 - abs(math.degrees(residual))
    return mod4, nearest, residual_deg, margin_deg


def audit_singularities(
    mesh: Any,
    field: Any,
    *,
    rounding_margin_threshold_deg: float = 1.0e-3,
) -> SingularityAudit:
    """Compute signed quarter-turn residues with complete corner evidence.

    Residue 1 is ``+1/4`` and has three separatrix ports; residue 3 is
    ``-1/4`` and has five.  Residue 2 is intrinsically sign-ambiguous: it is
    reported, assigned no branch count, and is never traceable.
    """

    topology = _ensure_topology(mesh)
    normalized = field if isinstance(field, NormalizedCrossField) else normalize_cross_field(topology, field)
    if not math.isfinite(rounding_margin_threshold_deg) or rounding_margin_threshold_deg < 0.0:
        raise FieldCompletionError("rounding margin threshold must be finite and non-negative")
    mod4, nearest, residual, margin = _directed_mismatch(topology, normalized)
    records: list[dict[str, Any]] = []
    histogram = {str(index): 0 for index in range(4)}
    excluded_boundary = int(np.count_nonzero(topology.boundary_vertices))
    for vertex, incident_faces in enumerate(topology.vertex_faces):
        if not incident_faces or topology.boundary_vertices[vertex]:
            continue
        terms: list[dict[str, Any]] = []
        total = 0
        for face in incident_faces:
            locations = np.flatnonzero(topology.faces[face] == vertex)
            if locations.size != 1:
                raise FieldCompletionError("internal vertex/face incidence inconsistency")
            corner = int(locations[0])
            value = int(mod4[face, corner]); total += value
            terms.append({
                "face": int(face), "local_corner": corner,
                "oriented_edge": [vertex, int(topology.faces[face, (corner + 1) % 3])],
                "neighbor_face": int(topology.face_neighbors[face, corner]),
                "nearest_quarter_turn_integer": int(nearest[face, corner]),
                "mismatch_mod4": value,
                "residual_degrees": float(residual[face, corner]),
                "rounding_boundary_margin_degrees": float(margin[face, corner]),
            })
        residue = total % 4
        histogram[str(residue)] += 1
        if residue == 0:
            continue
        signed = 1 if residue == 1 else (-1 if residue == 3 else None)
        branch_count = 3 if residue == 1 else (5 if residue == 3 else None)
        min_margin = min(item["rounding_boundary_margin_degrees"] for item in terms)
        reliable = bool(min_margin >= rounding_margin_threshold_deg and residue in (1, 3))
        records.append({
            "vertex": int(vertex),
            "position": [float(x) for x in topology.vertices[vertex]],
            "incident_face_count": len(incident_faces),
            "sum_of_mod4_terms_before_final_mod": int(total),
            "index_mod4": int(residue),
            "signed_quarter_numerator": signed,
            "signed_index": None if signed is None else float(signed / 4.0),
            "sign_ambiguous": residue == 2,
            "branch_count": branch_count,
            "traceable": reliable,
            "minimum_incident_rounding_boundary_margin_degrees": float(min_margin),
            "incident_terms": terms,
        })
    records.sort(key=lambda item: item["vertex"])
    convention = {
        "indices": "all mesh and face indices are zero-based",
        "directed_mismatch": "transport neighbor representative into face; atan2(dot(t,beta),dot(t,alpha)); floor(angle/(pi/2)+0.5) mod 4",
        "vertex_residue": "sum mismatch at each incident oriented corner modulo 4; boundary vertices excluded",
        "signed_mapping": {"1": "+1/4 (3 branches)", "3": "-1/4 (5 branches)", "2": "ambiguous half-index; audit only"},
    }
    summary = {
        "convention": convention,
        "evaluated_interior_vertex_count": sum(bool(value) and not topology.boundary_vertices[i] for i, value in enumerate(topology.vertex_faces)),
        "excluded_boundary_vertex_count": excluded_boundary,
        "singularity_count": len(records),
        "traceable_singularity_count": sum(bool(item["traceable"]) for item in records),
        "ambiguous_residue_2_count": sum(item["index_mod4"] == 2 for item in records),
        "residue_histogram_all_interior_vertices": histogram,
        "rounding_margin_threshold_degrees": float(rounding_margin_threshold_deg),
        "minimum_directed_rounding_margin_degrees": float(margin[topology.face_neighbors >= 0].min()) if np.any(topology.face_neighbors >= 0) else None,
    }
    return SingularityAudit(mod4, nearest, residual, margin, tuple(records), summary)


def cross_validate_miq_singularities(audit: SingularityAudit, backend: Any) -> dict[str, Any]:
    """Compare local residues with MIQ ``*_singularities_detailed.txt`` output."""

    if isinstance(backend, (str, os.PathLike, Path)):
        rows: list[list[int]] = []
        try:
            with Path(backend).open("r", encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) != 3:
                        raise FieldCompletionError(f"invalid MIQ singularity row {number}: expected 3 columns")
                    rows.append([int(value) for value in parts])
        except (OSError, ValueError) as exc:
            if isinstance(exc, FieldCompletionError):
                raise
            raise FieldCompletionError(f"cannot parse MIQ singularities {backend}: {exc}") from exc
    else:
        try:
            array = np.asarray(backend, dtype=np.int64)
        except (TypeError, ValueError) as exc:
            raise FieldCompletionError(f"invalid MIQ singularity array: {exc}") from exc
        if array.ndim == 1 and array.size == 3:
            array = array.reshape(1, 3)
        if array.ndim != 2 or array.shape[1] != 3:
            raise FieldCompletionError("MIQ singularity array must have shape Nx3")
        rows = array.tolist()
    actual: dict[int, int] = {}
    seen: set[int] = set()
    for row in rows:
        if len(row) != 3:
            raise FieldCompletionError("MIQ singularity rows must be vertex,is_singular,index")
        vertex, is_singular, residue = (int(x) for x in row)
        if vertex in seen:
            raise FieldCompletionError(f"duplicate MIQ singularity vertex row: {vertex}")
        seen.add(vertex)
        if is_singular not in (0, 1):
            raise FieldCompletionError(f"MIQ is_singular must be 0 or 1 at vertex {vertex}")
        if is_singular:
            actual[vertex] = residue % 4
    expected = {int(item["vertex"]): int(item["index_mod4"]) for item in audit.singularities}
    common = sorted(set(expected) & set(actual))
    residue_mismatches = [
        {"vertex": vertex, "local_index_mod4": expected[vertex], "miq_index_mod4": actual[vertex]}
        for vertex in common if expected[vertex] != actual[vertex]
    ]
    return {
        "expected_vertices": sorted(expected), "actual_vertices": sorted(actual),
        "missing": sorted(set(expected) - set(actual)), "extra": sorted(set(actual) - set(expected)),
        "support_match": set(expected) == set(actual), "residue_mismatches": residue_mismatches,
        "exact_match": set(expected) == set(actual) and not residue_mismatches,
        "backend_residue_by_vertex": {str(key): value for key, value in sorted(actual.items())},
    }


def _load_graph(graph: Any) -> dict[str, Any]:
    if isinstance(graph, (str, os.PathLike, Path)):
        try:
            with Path(graph).open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise FieldCompletionError(f"cannot read geometry graph {graph}: {exc}") from exc
    elif isinstance(graph, Mapping):
        value = dict(graph)
    else:
        raise FieldCompletionError("geometry graph must be a mapping or JSON path")
    if not isinstance(value, dict):
        raise FieldCompletionError("geometry graph JSON root must be an object")
    return value


def _canonical_edge(edge: Sequence[Any]) -> tuple[int, int]:
    if len(edge) != 2:
        raise FieldCompletionError(f"mesh edge must have two endpoints, got {edge!r}")
    first, second = int(edge[0]), int(edge[1])
    if first == second:
        raise FieldCompletionError(f"self-loop mesh edge ({first},{second})")
    return (min(first, second), max(first, second))


def _geometry_contract(topology: FieldTopology, graph: Mapping[str, Any]):
    patch_values = graph.get("face_patch_ids")
    if patch_values is None:
        patch_ids = np.zeros(topology.n_faces, dtype=np.int64)
    else:
        patch_array = np.asarray(patch_values)
        if patch_array.ndim != 1 or len(patch_array) != topology.n_faces:
            raise FieldCompletionError(
                f"face_patch_ids must have one value per face ({topology.n_faces})")
        if not np.issubdtype(patch_array.dtype, np.integer):
            if not np.isfinite(patch_array).all() or not np.equal(patch_array, np.floor(patch_array)).all():
                raise FieldCompletionError("face_patch_ids must be integers")
        patch_ids = np.asarray(patch_array, dtype=np.int64)
        if np.any(patch_ids < 0):
            raise FieldCompletionError("face_patch_ids must be non-negative")
    graph_arcs = graph.get("arcs", [])
    if not isinstance(graph_arcs, list):
        raise FieldCompletionError("geometry graph arcs must be a list")
    edge_inputs: list[Any] = list(graph.get("candidate_edges", []))
    for arc in graph_arcs:
        if not isinstance(arc, Mapping):
            raise FieldCompletionError("every geometry arc must be an object")
        edge_inputs.extend(arc.get("mesh_edges", arc.get("edges", [])))
    geometry_edges: set[tuple[int, int]] = set()
    for edge_value in edge_inputs:
        edge = _canonical_edge(edge_value)
        if edge not in topology.edge_occurrences:
            raise FieldCompletionError(f"geometry graph references non-mesh edge {edge}")
        geometry_edges.add(edge)
    edge_degree: dict[int, int] = defaultdict(int)
    for first, second in geometry_edges:
        edge_degree[first] += 1
        edge_degree[second] += 1
    semantic_vertices = {
        vertex for vertex, degree in edge_degree.items() if degree != 2
    }
    for arc in graph_arcs:
        vertices = arc.get("mesh_vertices", arc.get("vertices", []))
        if not vertices:
            continue
        semantic_vertices.add(int(vertices[0]))
        semantic_vertices.add(int(vertices[-1]))
        if bool(arc.get("closed")):
            semantic_vertices.add(min(map(int, vertices)))
        for endpoint in arc.get("endpoints", []):
            if isinstance(endpoint, Mapping) and "vertex" in endpoint:
                semantic_vertices.add(int(endpoint["vertex"]))
    return patch_ids, graph_arcs, geometry_edges, semantic_vertices


def _incident_edge_faces(topology: FieldTopology, first: int, second: int) -> tuple[int, ...]:
    edge = (min(first, second), max(first, second))
    return tuple(sorted(int(item[0]) for item in topology.edge_occurrences.get(edge, ())))


def _face_path_around_vertex(
    topology: FieldTopology,
    source: int,
    target: int,
    vertex: int,
    patch_ids: np.ndarray,
) -> list[int] | None:
    if source == target:
        return [source]
    if patch_ids[source] != patch_ids[target]:
        return None
    allowed = set(topology.vertex_faces[vertex])
    parents: dict[int, int | None] = {source: None}
    queue: deque[int] = deque([source])
    while queue:
        face = queue.popleft()
        local = int(np.flatnonzero(topology.faces[face] == vertex)[0])
        # Only cross the two face edges incident on this vertex.
        corners = (local, (local - 1) % 3)
        for corner in corners:
            neighbor = int(topology.face_neighbors[face, corner])
            if neighbor < 0 or neighbor not in allowed or neighbor in parents:
                continue
            if patch_ids[neighbor] != patch_ids[source]:
                continue
            parents[neighbor] = face
            if neighbor == target:
                path = [target]
                while path[-1] != source:
                    path.append(int(parents[path[-1]]))
                path.reverse()
                return path
            queue.append(neighbor)
    return None


def _transport_branch_around_vertex(
    topology: FieldTopology,
    field: NormalizedCrossField,
    source_face: int,
    target_face: int,
    vertex: int,
    branch: int,
    patch_ids: np.ndarray,
) -> tuple[int, list[int]] | None:
    path = _face_path_around_vertex(topology, source_face, target_face, vertex, patch_ids)
    if path is None:
        return None
    current_branch = int(branch)
    for source, target in zip(path[:-1], path[1:]):
        direction = topology.face_transport[(source, target)] @ _branch_vector(field, source, current_branch)
        current_branch, _ = _nearest_branch(field, target, direction)
    return current_branch, path


def _separatrix_ports(
    topology: FieldTopology,
    field: NormalizedCrossField,
    singularity: Mapping[str, Any],
    patch_ids: np.ndarray,
) -> list[dict[str, Any]]:
    """Discretize exactly 3/5 ports, preferring distinct outgoing edges."""


    if not singularity.get("traceable") or singularity.get("branch_count") not in (3, 5):
        return []
    vertex = int(singularity["vertex"])
    candidates: list[tuple[float, int, int, int, int]] = []
    for neighbor in topology.vertex_neighbors[vertex]:
        direction = topology.vertices[neighbor] - topology.vertices[vertex]
        length = float(np.linalg.norm(direction))
        if length <= 0.0:
            continue
        direction /= length
        for face in _incident_edge_faces(topology, vertex, neighbor):
            branch, score = _nearest_branch(field, face, direction)
            candidates.append((-score, int(neighbor), int(face), branch, int(patch_ids[face])))
    candidates.sort()
    selected: list[tuple[float, int, int, int, int]] = []
    used_edges: set[tuple[int, int]] = set()
    for candidate in candidates:
        edge = (min(vertex, candidate[1]), max(vertex, candidate[1]))
        if edge in used_edges:
            continue
        selected.append(candidate); used_edges.add(edge)
        if len(selected) == int(singularity["branch_count"]):
            break
    # A low-valence triangulation can have fewer spokes than separatrices.  Keep
    # ports distinct in lifted (edge,face,branch) space instead of dropping one.
    if len(selected) < int(singularity["branch_count"]):
        for candidate in candidates:
            if candidate in selected:
                continue
            selected.append(candidate)
            if len(selected) == int(singularity["branch_count"]):
                break
    if len(selected) != int(singularity["branch_count"]):
        raise FieldCompletionError(f"vertex {vertex} has insufficient lifted halfedges for its separatrix ports")
    ports: list[dict[str, Any]] = []
    for number, candidate in enumerate(selected):
        negative_score, neighbor, face, branch, patch = candidate
        ports.append({
            "port_id": f"v{vertex}_p{number}", "source_vertex": vertex,
            "next_vertex": neighbor, "support_face": face, "branch": branch,
            "patch": patch, "initial_alignment": float(-negative_score),
            "shared_initial_mesh_edge": sum(item[1] == neighbor for item in selected) > 1,
            "singularity_index_mod4": int(singularity["index_mod4"]),
            "signed_quarter_numerator": singularity["signed_quarter_numerator"],
            "rounding_margin_degrees": float(
                singularity["minimum_incident_rounding_boundary_margin_degrees"]),
        })
    return ports


@dataclass(frozen=True)
class _Trace:
    vertices: tuple[int, ...]
    support_faces: tuple[int, ...]
    branches: tuple[int, ...]
    cost: float
    alignment_penalty: float
    alignment_errors: tuple[float, ...]


def _reconstruct_trace(
    label: int,
    states_by_label: Mapping[int, tuple[int, int, int, int]],
    parent_by_label: Mapping[int, int | None],
    cost_by_label: Mapping[int, float],
    penalty: float,
    edge_alignment_by_label: Mapping[int, float],
) -> _Trace:
    states = []
    current: int | None = label
    while current is not None:
        states.append(states_by_label[current])
        current = parent_by_label[current]
    states.reverse()
    vertices = [int(states[0][0])] + [int(item[1]) for item in states]
    faces = [int(item[2]) for item in states]
    branches = [int(item[3]) for item in states]
    labels = []
    current = label
    while current is not None:
        labels.append(current)
        current = parent_by_label[current]
    labels.reverse()
    errors = [float(edge_alignment_by_label[item]) for item in labels]
    return _Trace(
        tuple(vertices), tuple(faces), tuple(branches),
        float(cost_by_label[label]), float(penalty), tuple(errors),
    )


def _lifted_dijkstra_legacy(
    topology: FieldTopology,
    field: NormalizedCrossField,
    port: Mapping[str, Any],
    patch_ids: np.ndarray,
    target_vertices: set[int],
    geometry_edges: set[tuple[int, int]],
    penalty: float,
    config: TraceConfig,
) -> _Trace | None:
    """Trace with deterministic nondominated history labels.

    The physical lifted state alone is insufficient because the simple-path
    constraint depends on which vertices a label has already visited.  Labels
    at the same physical state are therefore merged only when one has no
    greater cost/hop count *and* a subset of the other's visited vertices.
    This retains a costlier history when it leaves a future vertex available.
    ``max_states`` bounds the total number of created labels.
    """

    start, second = int(port["source_vertex"]), int(port["next_vertex"])
    face, branch, patch = int(port["support_face"]), int(port["branch"]), int(port["patch"])
    if start == second:
        raise FieldCompletionError("a separatrix port cannot start with a self-loop")
    state = (start, second, face, branch)
    first_vector = topology.vertices[second] - topology.vertices[start]
    first_length = float(np.linalg.norm(first_vector)); first_vector /= first_length
    first_error = float(np.clip(1.0 - np.dot(first_vector, _branch_vector(field, face, branch)), 0.0, 2.0))
    first_cost = first_length * (1.0 + penalty * first_error)
    states_by_label = {0: state}
    cost_by_label = {0: first_cost}
    hops_by_label = {0: 1}
    parent_by_label: dict[int, int | None] = {0: None}
    edge_alignment_by_label = {0: first_error}
    visited_by_label = {0: frozenset((start, second))}
    labels_by_state: dict[tuple[int, int, int, int], list[int]] = {state: [0]}
    active = {0: True}
    queue: list[tuple[float, int, tuple[int, int, int, int], int]] = [
        (first_cost, 1, state, 0)
    ]
    created = 1
    while queue:
        cost, _, current, label = heapq.heappop(queue)
        if not active.get(label, False) or cost != cost_by_label[label]:
            continue
        previous, vertex, support_face, support_branch = current
        current_hops = hops_by_label[label]
        if vertex == start and current_hops >= config.min_loop_edges:
            return _reconstruct_trace(
                label, states_by_label, parent_by_label, cost_by_label,
                penalty, edge_alignment_by_label,
            )
        if vertex in target_vertices:
            if current_hops >= config.min_open_edges:
                return _reconstruct_trace(
                    label, states_by_label, parent_by_label, cost_by_label,
                    penalty, edge_alignment_by_label,
                )
            # A separatrix may not pass through a singularity/geometry target.
            continue
        if current_hops >= config.max_hops:
            continue
        incoming = topology.vertices[vertex] - topology.vertices[previous]
        incoming /= np.linalg.norm(incoming)
        visited = visited_by_label[label]
        for raw_next_vertex in topology.vertex_neighbors[vertex]:
            next_vertex = int(raw_next_vertex)
            if next_vertex == previous:
                continue
            closes_source_loop = next_vertex == start
            if closes_source_loop:
                if current_hops + 1 < config.min_loop_edges:
                    continue
            elif next_vertex in visited:
                continue
            edge = (min(vertex, next_vertex), max(vertex, next_vertex))
            # Geometry edges are termination boundaries, never a track to overlap.
            if edge in geometry_edges:
                continue
            outgoing = topology.vertices[next_vertex] - topology.vertices[vertex]
            length = float(np.linalg.norm(outgoing)); direction = outgoing / length
            for next_face in _incident_edge_faces(topology, vertex, next_vertex):
                if int(patch_ids[next_face]) != patch:
                    continue
                transported = _transport_branch_around_vertex(
                    topology, field, support_face, next_face, vertex, support_branch, patch_ids)
                if transported is None:
                    continue
                next_branch, _ = transported
                alignment_error = float(np.clip(
                    1.0 - np.dot(direction, _branch_vector(field, next_face, next_branch)), 0.0, 2.0))
                turning_error = float(np.clip(1.0 - np.dot(incoming, direction), 0.0, 2.0))
                step_cost = length * (1.0 + penalty * alignment_error + config.turning_penalty * turning_error)
                next_state = (vertex, next_vertex, int(next_face), int(next_branch))
                proposed = cost + step_cost
                next_hops = current_hops + 1
                next_visited = (
                    visited if closes_source_loop else visited | {next_vertex}
                )
                existing_labels = labels_by_state.get(next_state, [])
                dominated = any(
                    active.get(other, False)
                    and cost_by_label[other] <= proposed + 1.0e-15
                    and hops_by_label[other] <= next_hops
                    and visited_by_label[other].issubset(next_visited)
                    for other in existing_labels
                )
                if dominated:
                    continue
                if created >= config.max_states:
                    continue
                for other in existing_labels:
                    if (
                        active.get(other, False)
                        and proposed <= cost_by_label[other] + 1.0e-15
                        and next_hops <= hops_by_label[other]
                        and next_visited.issubset(visited_by_label[other])
                    ):
                        active[other] = False
                next_label = created
                created += 1
                states_by_label[next_label] = next_state
                cost_by_label[next_label] = proposed
                hops_by_label[next_label] = next_hops
                parent_by_label[next_label] = label
                edge_alignment_by_label[next_label] = alignment_error
                visited_by_label[next_label] = frozenset(next_visited)
                labels_by_state.setdefault(next_state, []).append(next_label)
                active[next_label] = True
                heapq.heappush(
                    queue, (proposed, next_hops, next_state, next_label)
                )
    return None


class _LiftedTransitionCache:
    """Field/region-local transition cache shared by all port searches."""

    def __init__(
        self,
        topology: FieldTopology,
        field: NormalizedCrossField,
        patch_ids: np.ndarray,
        geometry_edges: set[tuple[int, int]],
        turning_penalty: float,
        counters: OperationCounters,
    ) -> None:
        self.topology = topology
        self.field = field
        self.patch_ids = patch_ids
        self.geometry_edges = geometry_edges
        self.turning_penalty = float(turning_penalty)
        self.counters = counters
        self.incident_edge_faces_cache: dict[tuple[int, int], tuple[int, ...]] = {}
        self.vertex_face_transport_cache: dict[tuple[int, int, int, int], tuple[int, list[int]] | None] = {}
        self.lifted_transition_cache: dict[
            tuple[int, int, int, int],
            tuple[tuple[tuple[int, int, int, int], float, float, float], ...],
        ] = {}
        self.region_state_graph_cache: dict[int, int] = defaultdict(int)

    def transitions(
        self, state: tuple[int, int, int, int]
    ) -> tuple[tuple[tuple[int, int, int, int], float, float, float], ...]:
        if state in self.lifted_transition_cache:
            self.counters.increment("trace_cache_hits")
            return self.lifted_transition_cache[state]
        previous, vertex, support_face, support_branch = state
        patch = int(self.patch_ids[support_face])
        incoming = self.topology.vertices[vertex] - self.topology.vertices[previous]
        incoming /= max(float(np.linalg.norm(incoming)), 1.0e-30)
        result: list[tuple[tuple[int, int, int, int], float, float, float]] = []
        for raw_next in self.topology.vertex_neighbors[vertex]:
            next_vertex = int(raw_next)
            if next_vertex == previous:
                continue
            edge = (min(vertex, next_vertex), max(vertex, next_vertex))
            if edge in self.geometry_edges:
                continue
            if edge not in self.incident_edge_faces_cache:
                self.incident_edge_faces_cache[edge] = _incident_edge_faces(
                    self.topology, vertex, next_vertex
                )
            outgoing = self.topology.vertices[next_vertex] - self.topology.vertices[vertex]
            length = float(np.linalg.norm(outgoing))
            direction = outgoing / max(length, 1.0e-30)
            for next_face in self.incident_edge_faces_cache[edge]:
                if int(self.patch_ids[next_face]) != patch:
                    continue
                transport_key = (support_face, next_face, vertex, support_branch)
                if transport_key not in self.vertex_face_transport_cache:
                    self.vertex_face_transport_cache[transport_key] = _transport_branch_around_vertex(
                        self.topology,
                        self.field,
                        support_face,
                        next_face,
                        vertex,
                        support_branch,
                        self.patch_ids,
                    )
                else:
                    self.counters.increment("trace_cache_hits")
                transported = self.vertex_face_transport_cache[transport_key]
                if transported is None:
                    continue
                next_branch, _ = transported
                alignment_error = float(
                    np.clip(
                        1.0
                        - np.dot(
                            direction,
                            _branch_vector(self.field, next_face, next_branch),
                        ),
                        0.0,
                        2.0,
                    )
                )
                turning_error = float(
                    np.clip(1.0 - np.dot(incoming, direction), 0.0, 2.0)
                )
                result.append(
                    (
                        (vertex, next_vertex, int(next_face), int(next_branch)),
                        length,
                        alignment_error,
                        turning_error,
                    )
                )
        result.sort(key=lambda item: item[0])
        frozen = tuple(result)
        self.lifted_transition_cache[state] = frozen
        self.region_state_graph_cache[patch] += 1
        return frozen


class _TargetHeuristic:
    def __init__(self, topology: FieldTopology, targets: set[int]) -> None:
        self.targets = tuple(sorted(map(int, targets)))
        self.tree = (
            cKDTree(topology.vertices[list(self.targets)]) if self.targets else None
        )
        self.vertices = topology.vertices

    def __call__(self, vertex: int) -> float:
        if self.tree is None:
            return 0.0
        distance, _ = self.tree.query(self.vertices[int(vertex)], k=1)
        return float(distance)


def _reconstruct_state_trace(
    state: tuple[int, int, int, int],
    parents: Mapping[tuple[int, int, int, int], tuple[int, int, int, int] | None],
    costs: Mapping[tuple[int, int, int, int], float],
    errors: Mapping[tuple[int, int, int, int], float],
    penalty: float,
) -> _Trace:
    states = []
    current: tuple[int, int, int, int] | None = state
    while current is not None:
        states.append(current)
        current = parents[current]
    states.reverse()
    return _Trace(
        tuple([states[0][0]] + [item[1] for item in states]),
        tuple(item[2] for item in states),
        tuple(item[3] for item in states),
        float(costs[state]),
        float(penalty),
        tuple(float(errors[item]) for item in states),
    )


def _lifted_astar(
    topology: FieldTopology,
    field: NormalizedCrossField,
    port: Mapping[str, Any],
    patch_ids: np.ndarray,
    target_vertices: set[int],
    geometry_edges: set[tuple[int, int]],
    penalty: float,
    config: TraceConfig,
    *,
    transition_cache: _LiftedTransitionCache | None = None,
    heuristic: _TargetHeuristic | None = None,
    counters: OperationCounters | None = None,
    normalized_cost_bound: float | None = None,
) -> _Trace | None:
    """Standard single-label A* over physical lifted states."""

    counters = counters or OperationCounters()
    transition_cache = transition_cache or _LiftedTransitionCache(
        topology, field, patch_ids, geometry_edges, config.turning_penalty, counters
    )
    heuristic = heuristic or _TargetHeuristic(topology, target_vertices)
    start, second = int(port["source_vertex"]), int(port["next_vertex"])
    face, branch = int(port["support_face"]), int(port["branch"])
    state = (start, second, face, branch)
    vector = topology.vertices[second] - topology.vertices[start]
    length = float(np.linalg.norm(vector))
    direction = vector / max(length, 1.0e-30)
    first_error = float(
        np.clip(1.0 - np.dot(direction, _branch_vector(field, face, branch)), 0.0, 2.0)
    )
    first_cost = length * (1.0 + penalty * first_error)
    costs = {state: first_cost}
    hops = {state: 1}
    parents: dict[tuple[int, int, int, int], tuple[int, int, int, int] | None] = {state: None}
    errors = {state: first_error}
    queue = [(first_cost + heuristic(second), first_cost, 1, state)]
    finalized: set[tuple[int, int, int, int]] = set()
    cost_bound = (
        float("inf")
        if normalized_cost_bound is None
        else normalized_cost_bound * max(topology.bbox_diagonal, 1.0e-30)
    )
    expanded_this_trace = 0
    counters.increment("AStar_trace_count")

    def finish(result: _Trace | None) -> _Trace | None:
        counters.set(
            "AStar_states_expanded_max",
            max(counters.get("AStar_states_expanded_max"), expanded_this_trace),
        )
        return result

    while queue:
        counters.set("AStar_queue_peak", max(counters.get("AStar_queue_peak"), len(queue)))
        _, cost, current_hops, current = heapq.heappop(queue)
        if current in finalized or cost != costs.get(current):
            continue
        finalized.add(current)
        counters.increment("AStar_states_expanded")
        expanded_this_trace += 1
        _, vertex, _, _ = current
        if vertex == start and current_hops >= config.min_loop_edges:
            return finish(_reconstruct_state_trace(current, parents, costs, errors, penalty))
        if vertex in target_vertices:
            if current_hops >= config.min_open_edges:
                return finish(_reconstruct_state_trace(current, parents, costs, errors, penalty))
            continue
        if current_hops >= config.max_hops or len(costs) >= config.max_states:
            continue
        for next_state, edge_length, alignment_error, turning_error in transition_cache.transitions(current):
            proposed = cost + edge_length * (
                1.0 + penalty * alignment_error + config.turning_penalty * turning_error
            )
            if proposed > cost_bound or proposed >= costs.get(next_state, float("inf")):
                continue
            next_hops = current_hops + 1
            costs[next_state] = proposed
            hops[next_state] = next_hops
            parents[next_state] = current
            errors[next_state] = alignment_error
            heapq.heappush(
                queue,
                (
                    proposed + heuristic(next_state[1]),
                    proposed,
                    next_hops,
                    next_state,
                ),
            )
    return finish(None)


def _lifted_dijkstra(
    topology: FieldTopology,
    field: NormalizedCrossField,
    port: Mapping[str, Any],
    patch_ids: np.ndarray,
    target_vertices: set[int],
    geometry_edges: set[tuple[int, int]],
    penalty: float,
    config: TraceConfig,
    *,
    transition_cache: _LiftedTransitionCache | None = None,
    heuristic: _TargetHeuristic | None = None,
    counters: OperationCounters | None = None,
    normalized_cost_bound: float | None = None,
) -> _Trace | None:
    # Direct low-level callers without the production caches retain the legacy
    # regression oracle.  The complete-graph production path always supplies
    # shared caches and therefore uses A* by default.
    if config.trace_engine == "legacy" or (
        transition_cache is None
        and heuristic is None
        and counters is None
        and normalized_cost_bound is None
    ):
        return _lifted_dijkstra_legacy(
            topology,
            field,
            port,
            patch_ids,
            target_vertices,
            geometry_edges,
            penalty,
            config,
        )
    return _lifted_astar(
        topology,
        field,
        port,
        patch_ids,
        target_vertices,
        geometry_edges,
        penalty,
        config,
        transition_cache=transition_cache,
        heuristic=heuristic,
        counters=counters,
        normalized_cost_bound=normalized_cost_bound,
    )


def _trace_edges(trace: _Trace) -> tuple[tuple[int, int], ...]:
    return tuple((min(a, b), max(a, b)) for a, b in zip(trace.vertices[:-1], trace.vertices[1:]))


def _atomic_trace_signature(trace: _Trace) -> tuple[tuple[int, int], ...]:
    """Canonicalize an open chain or a cyclic closed chain as one atomic arc."""

    edges = _trace_edges(trace)
    if not edges:
        return edges
    if trace.vertices[0] != trace.vertices[-1]:
        return min(edges, tuple(reversed(edges)))
    forward = _minimal_rotation(edges)
    reverse = _minimal_rotation(tuple(reversed(edges)))
    return min(forward, reverse)


def _minimal_rotation(
    values: tuple[tuple[int, int], ...]
) -> tuple[tuple[int, int], ...]:
    """Booth's O(n) lexicographically minimal cyclic rotation."""

    count = len(values)
    if count < 2:
        return values
    doubled = values + values
    first, second, offset = 0, 1, 0
    while first < count and second < count and offset < count:
        left, right = doubled[first + offset], doubled[second + offset]
        if left == right:
            offset += 1
            continue
        if left > right:
            first = first + offset + 1
            if first <= second:
                first = second + 1
        else:
            second = second + offset + 1
            if second <= first:
                second = first + 1
        offset = 0
    start = min(first, second)
    return doubled[start : start + count]


def _edge_jaccard(first: _Trace, second: _Trace) -> float:
    a, b = set(_trace_edges(first)), set(_trace_edges(second))
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _endpoint_key(trace: _Trace) -> tuple[int, int]:
    return (min(trace.vertices[0], trace.vertices[-1]), max(trace.vertices[0], trace.vertices[-1]))


def _valid_trace(topology: FieldTopology, trace: _Trace, geometry_edges, config: TraceConfig):
    vertices = trace.vertices
    closed = len(vertices) > 1 and vertices[0] == vertices[-1]
    unique_part = vertices[:-1] if closed else vertices
    if len(unique_part) != len(set(unique_part)):
        return False, "self_intersection"
    if closed and len(vertices) - 1 < config.min_loop_edges:
        return False, "short_loop"
    if not closed and len(vertices) - 1 < config.min_open_edges:
        return False, "too_short"
    edges = _trace_edges(trace)
    if len(edges) != len(set(edges)):
        return False, "duplicate_or_backtracking_edge"
    if any(edge not in topology.edge_occurrences for edge in edges):
        return False, "non_mesh_edge"
    overlap = len(set(edges) & geometry_edges) / len(edges)
    if overlap > config.max_geometry_overlap_fraction:
        return False, "long_geometry_overlap"
    return True, None


def _persistent_trace(traces: Sequence[_Trace], config: TraceConfig):
    groups: dict[tuple[int, int], list[_Trace]] = defaultdict(list)
    for trace in traces:
        groups[_endpoint_key(trace)].append(trace)
    if not groups:
        return None, {"reason": "no_successful_penalty_trace"}
    endpoint, agreeing = min(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    if len(agreeing) < config.min_endpoint_agreement:
        return None, {"reason": "endpoint_instability", "endpoint_counts": {str(k): len(v) for k, v in sorted(groups.items())}}
    mean_overlaps = []
    for candidate in agreeing:
        values = [_edge_jaccard(candidate, other) for other in agreeing if other is not candidate]
        mean_overlaps.append(sum(values) / len(values) if values else 1.0)
    best_index = min(range(len(agreeing)), key=lambda i: (-mean_overlaps[i], agreeing[i].cost, agreeing[i].vertices))
    representative = agreeing[best_index]
    edge_overlap = mean_overlaps[best_index]
    endpoint_fraction = len(agreeing) / len(config.alignment_penalties)
    persistence = endpoint_fraction * edge_overlap
    evidence = {
        "endpoint_pair": list(endpoint), "endpoint_agreement_count": len(agreeing),
        "endpoint_agreement_fraction": endpoint_fraction, "representative_edge_overlap_mean": edge_overlap,
        "persistence": persistence,
        "penalty_traces": [
            {
                "alignment_penalty": value.alignment_penalty,
                "endpoint": [value.vertices[0], value.vertices[-1]],
                "edge_count": len(value.vertices) - 1,
                "cost": value.cost,
                "edge_chain_sha256": hashlib.sha256(
                    repr(_trace_edges(value)).encode("utf-8")
                ).hexdigest(),
                **(
                    {"edges": [list(edge) for edge in _trace_edges(value)]}
                    if config.diagnostic_level == "full"
                    else {}
                ),
            }
            for value in traces
        ],
    }
    if edge_overlap < config.min_edge_overlap:
        evidence["reason"] = "edge_overlap_instability"; return None, evidence
    if persistence < config.min_persistence:
        evidence["reason"] = "persistence_below_threshold"; return None, evidence
    return representative, evidence


def _mesh_metadata(mesh: Any, topology: FieldTopology) -> dict[str, Any]:
    _, _, resolved = _mesh_arrays(mesh) if not isinstance(mesh, FieldTopology) else (None, None, None)
    metadata = {
        "vertex_count": topology.n_vertices, "face_count": topology.n_faces,
        "edge_count": len(topology.edge_occurrences), "face_order": "OBJ row order",
        "indices": "zero-based",
    }
    if resolved is not None:
        for source, target in (("path", "path"), ("sha256", "sha256")):
            value = getattr(resolved, source, None)
            if value is not None:
                metadata[target] = str(value)
    return metadata


def _endpoint_record(vertex: int, singular_vertices: set[int], geometry_vertices: set[int]) -> dict[str, Any]:
    kinds = []
    if vertex in singular_vertices:
        kinds.append("singularity")
    if vertex in geometry_vertices:
        kinds.append("geometry_graph")
    return {"vertex": int(vertex), "kinds": kinds or ["mesh_vertex"]}


def _config_dict(config: TraceConfig) -> dict[str, Any]:
    return {
        "alignment_penalties": list(config.alignment_penalties),
        "turning_penalty": config.turning_penalty,
        "min_endpoint_agreement": config.min_endpoint_agreement,
        "min_edge_overlap": config.min_edge_overlap,
        "min_persistence": config.min_persistence,
        "min_open_edges": config.min_open_edges,
        "min_loop_edges": config.min_loop_edges,
        "max_hops": config.max_hops,
        "max_states": config.max_states,
        "max_geometry_overlap_fraction": config.max_geometry_overlap_fraction,
        "rounding_margin_threshold_deg": config.rounding_margin_threshold_deg,
        "require_closed_mesh": config.require_closed_mesh,
        "trace_engine": config.trace_engine,
        "initial_max_normalized_path_cost": config.initial_max_normalized_path_cost,
        "progressive_widening_factor": config.progressive_widening_factor,
        "port_prescore_threshold": config.port_prescore_threshold,
        "nominal_quality_max_alignment_error": config.nominal_quality_max_alignment_error,
        "diagnostic_level": config.diagnostic_level,
    }


def _validate_field_arc_layout(
    arcs: Sequence[Mapping[str, Any]], junction_vertices: set[int]
) -> None:
    edge_owner: dict[tuple[int, int], str] = {}
    vertex_owner: dict[int, str] = {}
    for arc in arcs:
        arc_id = str(arc.get("arc_id", arc.get("id", "<unknown>")))
        edges = [_canonical_edge(edge) for edge in arc.get("mesh_edges", [])]
        vertices = {
            int(vertex) for vertex in arc.get("mesh_vertices", [])
        }
        shared_edges = sorted(set(edges) & set(edge_owner))
        if shared_edges:
            raise FieldCompletionError(
                f"published field arcs share mesh edges at {shared_edges[:10]}"
            )
        illegal_vertices = sorted(
            (vertices & set(vertex_owner)) - junction_vertices
        )
        if illegal_vertices:
            raise FieldCompletionError(
                "published field arcs intersect away from a singularity/geometry "
                f"vertex: {illegal_vertices[:10]}"
            )
        for edge in edges:
            edge_owner[edge] = arc_id
        for vertex in vertices:
            vertex_owner.setdefault(vertex, arc_id)


def complete_field_graph(
    mesh: Any,
    field: Any,
    geometry_graph: Any,
    *,
    config: TraceConfig | None = None,
    backend_singularities: Any | None = None,
    counters: OperationCounters | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    code_version: str = "working-tree",
) -> dict[str, Any]:
    """Audit a field, trace persistent separatrices, and combine graph arcs.

    Field arcs are generated from traceable residue-1/3 singularities only.
    Residue-2 vertices remain termination targets and diagnostics but can never
    create ports.  The returned documents are JSON-ready; use
    :func:`write_field_outputs` for no-overwrite publication.
    """

    field_started = time.perf_counter()
    config = config or TraceConfig()
    counters = counters or OperationCounters()
    topology = _ensure_topology(mesh)
    raw_field_for_key = _field_array(field)
    graph_for_key = _load_graph(geometry_graph)
    mesh_hash = str(getattr(mesh, "sha256", "")) or hashlib.sha256(
        np.asarray(topology.vertices).tobytes()
        + np.asarray(topology.faces).tobytes()
    ).hexdigest()
    field_hash = hashlib.sha256(np.asarray(raw_field_for_key).tobytes()).hexdigest()
    graph_hash = hashlib.sha256(
        json.dumps(graph_for_key, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    persistent = PersistentCache(cache_dir) if cache_dir is not None else None
    complete_cache_key = cache_key(
        "field_completion",
        mesh_sha256=mesh_hash,
        field_sha256=field_hash,
        config={"trace": _config_dict(config), "geometry_graph_hash": graph_hash},
        code_version=code_version,
    )
    restored = (
        persistent.get("field_completion", complete_cache_key)
        if persistent is not None
        else None
    )
    if isinstance(restored, Mapping) and "field_arcs" in restored and "complete_graph" in restored:
        result = {"field_arcs": dict(restored["field_arcs"]), "complete_graph": dict(restored["complete_graph"])}
        result["field_arcs"].setdefault("cache", persistent.report())
        result["complete_graph"].setdefault("cache", persistent.report())
        return result
    if config.require_closed_mesh and not topology.closed:
        raise FieldCompletionError("field completion v1 requires a closed oriented manifold triangle mesh")
    audit_started = time.perf_counter()
    normalized = normalize_cross_field(topology, field)
    audit = audit_singularities(
        topology, normalized,
        rounding_margin_threshold_deg=config.rounding_margin_threshold_deg)
    audit_elapsed = time.perf_counter() - audit_started
    graph = graph_for_key
    contract_mesh_path: Any | None = None
    if isinstance(mesh, (str, os.PathLike, Path)):
        contract_mesh_path = mesh
    else:
        contract_mesh_path = getattr(mesh, "path", None)
    if contract_mesh_path is not None:
        try:
            graph = validate_structural_graph(
                graph,
                load_triangle_obj(contract_mesh_path),
                require_unique_global_edges=True,
            )
        except (ContractError, OSError, ValueError) as exc:
            raise FieldCompletionError(
                f"geometry graph violates the strict external contract: {exc}"
            ) from exc
    patch_ids, geometry_arcs, geometry_edges, geometry_vertices = _geometry_contract(topology, graph)
    graph_mesh = graph.get("mesh", {})
    if isinstance(graph_mesh, Mapping):
        for key, expected in (("vertex_count", topology.n_vertices), ("face_count", topology.n_faces)):
            if key in graph_mesh and int(graph_mesh[key]) != expected:
                raise FieldCompletionError(f"geometry graph mesh {key} does not match the input mesh")
    singularity_by_vertex = {int(item["vertex"]): item for item in audit.singularities}
    singular_vertices = set(singularity_by_vertex)
    counters.set("singularity_count", len(singular_vertices))
    all_ports: list[dict[str, Any]] = []
    for singularity in audit.singularities:
        all_ports.extend(_separatrix_ports(topology, normalized, singularity, patch_ids))
    all_ports.sort(key=lambda item: (item["source_vertex"], item["port_id"]))
    counters.set("port_count", len(all_ports))
    accepted: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    signatures: set[tuple[tuple[int, int], ...]] = set()
    field_edge_owner: dict[tuple[int, int], str] = {}
    field_vertex_owners: dict[int, set[str]] = defaultdict(set)
    reserved_arc_ids: set[str] = set()
    for geometry_index, geometry_arc in enumerate(geometry_arcs):
        geometry_id = str(geometry_arc.get("arc_id", geometry_arc.get("id", f"arc_{geometry_index:06d}")))
        if geometry_id in reserved_arc_ids:
            raise FieldCompletionError(f"duplicate geometry arc id: {geometry_id}")
        reserved_arc_ids.add(geometry_id)
    next_field_arc_id = 0
    transition_cache = _LiftedTransitionCache(
        topology,
        normalized,
        patch_ids,
        geometry_edges,
        config.turning_penalty,
        counters,
    )
    heuristic_cache: dict[tuple[int, ...], _TargetHeuristic] = {}
    duplicate_buckets = DuplicateBuckets(topology.bbox_diagonal, counters)

    tracing_started = time.perf_counter()
    for port in all_ports:
        targets = (singular_vertices | geometry_vertices) - {int(port["source_vertex"])}
        patch_face_count = int(np.count_nonzero(patch_ids == int(port["patch"])))
        prescore = float(
            np.clip(
                0.65 * float(port.get("initial_alignment", 0.0))
                + 0.20 * min(1.0, patch_face_count / max(topology.n_faces * 0.10, 1.0))
                + 0.15
                * min(
                    1.0,
                    float(port.get("rounding_margin_degrees", 0.0))
                    / max(config.rounding_margin_threshold_deg * 10.0, 1.0e-12),
                ),
                0.0,
                1.0,
            )
        )
        if not targets:
            counters.increment("ports_rejected_before_path_search")
            rejections.append(
                {
                    "port_id": port["port_id"],
                    "source_vertex": port["source_vertex"],
                    "reason": "no_semantic_target",
                    "port_prescore": prescore,
                }
            )
            continue
        if (
            bool(port.get("shared_initial_mesh_edge"))
            and prescore < config.port_prescore_threshold
        ):
            counters.increment("ports_rejected_before_path_search")
            rejections.append(
                {
                    "port_id": port["port_id"],
                    "source_vertex": port["source_vertex"],
                    "reason": "low_confidence_duplicate_direction",
                    "port_prescore": prescore,
                    "topology_required": True,
                }
            )
            continue
        target_key = tuple(sorted(targets))
        heuristic = heuristic_cache.setdefault(
            target_key, _TargetHeuristic(topology, targets)
        )
        penalty_traces: list[_Trace] = []
        per_penalty_failures: list[dict[str, Any]] = []

        def run_penalty(index: int) -> _Trace | None:
            penalty = float(config.alignment_penalties[index])
            counter_name = (
                "nominal_trace_count",
                "second_trace_count",
                "third_trace_count",
            )[index]
            counters.increment(counter_name)
            kwargs = {
                "transition_cache": transition_cache,
                "heuristic": heuristic,
                "counters": counters,
                "normalized_cost_bound": config.initial_max_normalized_path_cost,
            }
            try:
                trace = _lifted_dijkstra(
                    topology,
                    normalized,
                    port,
                    patch_ids,
                    targets,
                    geometry_edges,
                    penalty,
                    config,
                    **kwargs,
                )
            except TypeError as exc:
                # Preserve compatibility with research fixtures that inject an
                # eight-argument tracer callable.
                if "unexpected keyword" not in str(exc):
                    raise
                trace = _lifted_dijkstra(
                    topology, normalized, port, patch_ids, targets,
                    geometry_edges, penalty, config
                )
            if trace is None:
                # Progressive physical widening is reserved for high-value
                # unresolved ports; it is not a huge fixed-hop fallback.
                if prescore >= 0.55 and config.trace_engine == "astar":
                    counters.increment(counter_name)
                    trace = _lifted_dijkstra(
                        topology,
                        normalized,
                        port,
                        patch_ids,
                        targets,
                        geometry_edges,
                        penalty,
                        config,
                        transition_cache=transition_cache,
                        heuristic=heuristic,
                        counters=counters,
                        normalized_cost_bound=(
                            config.initial_max_normalized_path_cost
                            * config.progressive_widening_factor
                        ),
                    )
            if trace is None:
                per_penalty_failures.append(
                    {"alignment_penalty": penalty, "reason": "no_target_path"}
                )
                return None
            valid, reason = _valid_trace(topology, trace, geometry_edges, config)
            if not valid:
                per_penalty_failures.append(
                    {"alignment_penalty": penalty, "reason": reason}
                )
                return None
            return trace

        nominal = run_penalty(0)
        if nominal is None:
            counters.increment("early_rejected_port_count")
            rejections.append(
                {
                    "port_id": port["port_id"],
                    "source_vertex": port["source_vertex"],
                    "reason": "nominal_trace_failed",
                    "port_prescore": prescore,
                    "penalty_failures": per_penalty_failures,
                }
            )
            continue
        if float(np.mean(nominal.alignment_errors)) > config.nominal_quality_max_alignment_error:
            counters.increment("early_rejected_port_count")
            rejections.append(
                {
                    "port_id": port["port_id"],
                    "source_vertex": port["source_vertex"],
                    "reason": "nominal_trace_low_quality",
                    "port_prescore": prescore,
                }
            )
            continue
        penalty_traces.append(nominal)
        second = run_penalty(1)
        if second is not None:
            penalty_traces.append(second)
        needs_third = (
            config.min_endpoint_agreement == 3
            or second is None
            or _endpoint_key(nominal) != _endpoint_key(second)
            or _edge_jaccard(nominal, second) < config.min_edge_overlap + 0.10
        )
        if needs_third:
            third = run_penalty(2)
            if third is not None:
                penalty_traces.append(third)
        representative, persistence_evidence = _persistent_trace(penalty_traces, config)
        if not needs_third:
            persistence_evidence["third_trace_skipped_reason"] = (
                "first_two_penalties_agree_with_clear_overlap_margin"
            )
            persistence_evidence.setdefault("penalty_traces", []).append(
                {
                    "alignment_penalty": float(config.alignment_penalties[2]),
                    "status": "skipped",
                    "reason": persistence_evidence["third_trace_skipped_reason"],
                }
            )
        if representative is None:
            rejections.append({
                "port_id": port["port_id"], "source_vertex": port["source_vertex"],
                "reason": persistence_evidence.get("reason"),
                "penalty_failures": per_penalty_failures, "persistence": persistence_evidence})
            continue
        edges = _trace_edges(representative)
        candidate_vertices = set(representative.vertices)
        shared_edges = sorted(set(edges) & set(field_edge_owner))
        illegal_intersections = sorted(
            (candidate_vertices & set(field_vertex_owners))
            - singular_vertices - geometry_vertices
        )
        if shared_edges or illegal_intersections:
            conflicting_arc_ids = sorted(
                {
                    field_edge_owner[edge]
                    for edge in shared_edges
                }
                | {
                    owner
                    for vertex in illegal_intersections
                    for owner in field_vertex_owners[vertex]
                }
            )
            rejections.append({
                "port_id": port["port_id"],
                "source_vertex": port["source_vertex"],
                "reason": "field_arc_conflict",
                "conflict": {
                    "policy": "reject_candidate_whole_arc",
                    "shared_mesh_edges": [list(edge) for edge in shared_edges],
                    "non_junction_vertices": illegal_intersections,
                    "conflicting_arc_ids": conflicting_arc_ids,
                    "candidate_mesh_vertices": list(representative.vertices),
                    "candidate_mesh_edges": [list(edge) for edge in edges],
                },
            })
            continue
        signature = _atomic_trace_signature(representative)
        if signature in signatures:
            rejections.append({"port_id": port["port_id"], "source_vertex": port["source_vertex"],
                               "reason": "duplicate_atomic_arc"})
            continue
        length = float(sum(np.linalg.norm(topology.vertices[b] - topology.vertices[a]) for a, b in edges))
        if duplicate_buckets.is_duplicate(
            endpoint=_endpoint_key(representative),
            region=int(port["patch"]),
            edges=edges,
            length=length,
            points=topology.vertices[list(representative.vertices)],
        ):
            rejections.append(
                {
                    "port_id": port["port_id"],
                    "source_vertex": port["source_vertex"],
                    "reason": "near_duplicate_bucket_match",
                }
            )
            continue
        signatures.add(signature)
        mean_alignment_error = float(np.mean(representative.alignment_errors))
        persistence = float(persistence_evidence["persistence"])
        alignment_confidence = max(0.0, min(1.0, 1.0 - mean_alignment_error / 2.0))
        confidence = max(0.0, min(1.0, persistence * alignment_confidence * max(0.0, float(port["initial_alignment"]))))
        arc_id = f"field_{next_field_arc_id:06d}"
        while arc_id in reserved_arc_ids:
            next_field_arc_id += 1
            arc_id = f"field_{next_field_arc_id:06d}"
        reserved_arc_ids.add(arc_id)
        next_field_arc_id += 1
        start_vertex, end_vertex = representative.vertices[0], representative.vertices[-1]
        closed = start_vertex == end_vertex
        accepted_arc = {
            "arc_id": arc_id, "id": arc_id, "source": "field", "constraint": "candidate",
            "vertices": list(representative.vertices), "mesh_vertices": list(representative.vertices),
            "edges": [list(edge) for edge in edges], "mesh_edges": [list(edge) for edge in edges],
            "closed": closed, "length": length, "confidence": confidence,
            "incident_faces": sorted(set(representative.support_faces)),
            "patches": [int(port["patch"])], "adjacent_patches": [int(port["patch"])],
            "endpoints": [
                _endpoint_record(start_vertex, singular_vertices, geometry_vertices),
                _endpoint_record(end_vertex, singular_vertices, geometry_vertices)],
            "fit_error": None,
            "evidence": {
                "trace_space": "(directed mesh halfedge, support face, transported cross branch)",
                "port": dict(port), "terminal_vertex": int(end_vertex),
                "terminal_is_first_hit": True, "branch_switching": "forbidden; branch transported deterministically",
                "termination": (
                    "source_loop_closure" if closed else "first_target_hit"
                ),
                "publication_conflict_policy": "reject_candidate_whole_arc",
                "geometry_edge_overlap_fraction": len(set(edges) & geometry_edges) / len(edges),
                "mean_alignment_error": mean_alignment_error,
                "selected_alignment_penalty": representative.alignment_penalty,
                "persistence": persistence_evidence,
            },
        }
        accepted.append(accepted_arc)
        for edge in edges:
            field_edge_owner[edge] = arc_id
        for vertex in candidate_vertices:
            field_vertex_owners[vertex].add(arc_id)
    duplicate_buckets.finalize()
    counters.set("field_candidate_arc_count", len(accepted))
    tracing_elapsed = time.perf_counter() - tracing_started
    mesh_metadata = dict(graph_mesh) if isinstance(graph_mesh, Mapping) else {}
    mesh_metadata.update(_mesh_metadata(mesh, topology))
    audit_dict = audit.to_dict()
    if backend_singularities is not None:
        audit_dict["miq_cross_validation"] = cross_validate_miq_singularities(audit, backend_singularities)
    _validate_field_arc_layout(
        accepted, singular_vertices | geometry_vertices
    )
    tracing = {
        "config": _config_dict(config), "port_count": len(all_ports),
        "accepted_arc_count": len(accepted), "rejected_port_count": len(rejections),
        "semantic_target_count": len(singular_vertices | geometry_vertices),
        "transition_cache": {
            "incident_edge_faces": len(transition_cache.incident_edge_faces_cache),
            "vertex_face_transport": len(transition_cache.vertex_face_transport_cache),
            "lifted_transitions": len(transition_cache.lifted_transition_cache),
            "region_state_graph": dict(transition_cache.region_state_graph_cache),
        },
        "operation_counters": counters.to_dict(),
        "ports": all_ports, "rejections": rejections,
        "field_arc_intersection_policy": {
            "shared_mesh_edges": "forbidden",
            "non_junction_vertex_intersections": "forbidden",
            "allowed_junction_vertices": "singularity or geometry graph vertices",
            "candidate_action": "reject whole arc without clipping",
        },
        "residue_2_policy": "audit and terminate traces at the vertex; never fabricate ports/arcs",
    }
    geometry_diagnostics = graph.get("diagnostics")
    geometry_runtime = (
        geometry_diagnostics.get("runtime", {})
        if isinstance(geometry_diagnostics, Mapping)
        else graph.get("runtime", {})
    )
    runtime = dict(geometry_runtime) if isinstance(geometry_runtime, Mapping) else {}
    runtime.update({
        "field_audit_elapsed_seconds": audit_elapsed,
        "field_tracing_elapsed_seconds": tracing_elapsed,
        "field_completion_total_elapsed_seconds": time.perf_counter() - field_started,
    })
    field_document = {
        "schema_version": "trimesh2quad.field_arcs.v1", "index_base": 0,
        "mesh": mesh_metadata,
        "conventions": {"indices": "zero-based", "edges": "canonical (min(u,v),max(u,v))", "arcs": "atomic ordered real-mesh-edge chains"},
        "field_validation": dict(normalized.validation), "singularity_audit": audit_dict,
        "tracing": tracing, "arcs": accepted, "runtime": runtime,
    }
    combined_arcs = [dict(arc) for arc in geometry_arcs] + accepted
    candidate_edges = sorted(geometry_edges | {edge for arc in accepted for edge in map(tuple, arc["mesh_edges"])})
    counters.set("pre_miq_arc_count", len(combined_arcs))
    counters.set("pre_miq_edge_count", len(candidate_edges))
    tracing["operation_counters"] = counters.to_dict()
    complete_document = {
        "schema_version": "trimesh2quad.complete_structural_graph.v1",
        "index_base": 0, "mesh": mesh_metadata,
        "conventions": field_document["conventions"], "face_patch_ids": patch_ids.tolist(),
        "patches": list(graph.get("patches", [])), "singularity_audit": audit_dict,
        "field_completion": tracing, "geometry_arc_count": len(geometry_arcs),
        "field_arc_count": len(accepted), "arcs": combined_arcs,
        "candidate_edges": [list(edge) for edge in candidate_edges],
        "diagnostics": {
            "runtime": runtime,
            "operation_counters": counters.to_dict(),
            "candidate_to_selected_ratio": None,
        },
    }
    result = {"field_arcs": field_document, "complete_graph": complete_document}
    if persistent is not None:
        persistent.put("field_completion", complete_cache_key, result)
        report = persistent.report()
        field_document["cache"] = report
        complete_document["cache"] = report
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, default=_json_default) + "\n"


def _write_text_new(path: Path, payload: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush(); os.fsync(handle.fileno())


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish a directory with Linux ``RENAME_NOREPLACE``."""

    if destination.exists() or destination.is_symlink():
        raise FieldCompletionError(f"refusing to overwrite output directory: {destination}")
    if os.name == "posix":
        import ctypes
        import errno
        library = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(library, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            renameat2.restype = ctypes.c_int
            result = renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
            if result == 0:
                return
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                raise FieldCompletionError(f"refusing to overwrite output directory: {destination}")
            if error not in (errno.ENOSYS, errno.EINVAL):
                raise OSError(error, os.strerror(error), str(destination))
        raise FieldCompletionError(
            "atomic no-replace directory publication requires Linux renameat2"
        )
    if destination.exists() or destination.is_symlink():
        raise FieldCompletionError(f"refusing to overwrite output directory: {destination}")
    os.rename(source, destination)


def _validate_export_arc(topology: FieldTopology, arc: Mapping[str, Any]) -> tuple[list[int], list[tuple[int, int]]]:
    vertices = [int(value) for value in arc.get("mesh_vertices", arc.get("vertices", []))]
    edges = [_canonical_edge(value) for value in arc.get("mesh_edges", arc.get("edges", []))]
    if len(vertices) < 2 or len(edges) != len(vertices) - 1:
        raise FieldCompletionError(f"arc {arc.get('id', '<unknown>')} chain length mismatch")
    if any(vertex < 0 or vertex >= topology.n_vertices for vertex in vertices):
        raise FieldCompletionError(f"arc {arc.get('id', '<unknown>')} has invalid vertex ids")
    for index, edge in enumerate(edges):
        if edge != (min(vertices[index], vertices[index + 1]), max(vertices[index], vertices[index + 1])):
            raise FieldCompletionError(f"arc {arc.get('id', '<unknown>')} edge/vertex order mismatch")
        if edge not in topology.edge_occurrences:
            raise FieldCompletionError(f"arc {arc.get('id', '<unknown>')} contains non-mesh edge {edge}")
    if bool(arc.get("closed", False)) != (vertices[0] == vertices[-1]):
        raise FieldCompletionError(f"arc {arc.get('id', '<unknown>')} closed flag mismatch")
    return vertices, edges


def write_field_outputs(mesh: Any, result: Mapping[str, Any], output_dir: str | os.PathLike[str]) -> dict[str, str]:
    """Write all four required artifacts as one no-replace atomic directory."""

    topology = _ensure_topology(mesh)
    if "field_arcs" not in result or "complete_graph" not in result:
        raise FieldCompletionError("result must contain field_arcs and complete_graph documents")
    try:
        destination = ensure_new_output(output_dir)
    except FileExistsError as exc:
        raise FieldCompletionError(
            f"refusing to overwrite output directory: {output_dir}"
        ) from exc
    parent = destination.parent
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".tmp", dir=parent))
    try:
        field_path = temporary / "field_arcs.json"
        complete_path = temporary / "complete_structural_graph.json"
        edges_path = temporary / "complete_candidate_edges.txt"
        obj_path = temporary / "complete_graph.obj"
        _write_text_new(field_path, _json_text(result["field_arcs"]))
        _write_text_new(complete_path, _json_text(result["complete_graph"]))
        arcs = result["complete_graph"].get("arcs", [])
        all_edges: set[tuple[int, int]] = set()
        obj_lines = ["# trimesh2quad complete structural graph", "# OBJ indices below are one-based as required by OBJ"]
        for vertex in topology.vertices:
            obj_lines.append(f"v {vertex[0]:.17g} {vertex[1]:.17g} {vertex[2]:.17g}")
        seen_ids: set[str] = set()
        for number, arc in enumerate(arcs):
            vertices, edges = _validate_export_arc(topology, arc)
            all_edges.update(edges)
            arc_id = str(arc.get("arc_id", arc.get("id", f"arc_{number:06d}")))
            if arc_id in seen_ids:
                raise FieldCompletionError(f"duplicate arc id in complete graph: {arc_id}")
            seen_ids.add(arc_id)
            safe_id = "".join(character if character.isalnum() or character in "._-" else "_" for character in arc_id)
            obj_lines.append(f"o {safe_id}")
            obj_lines.append("l " + " ".join(str(vertex + 1) for vertex in vertices))
        declared = {_canonical_edge(value) for value in result["complete_graph"].get("candidate_edges", [])}
        if declared != all_edges:
            raise FieldCompletionError("complete graph candidate_edges do not exactly equal the arc edge union")
        _write_text_new(edges_path, "".join(f"{a} {b}\n" for a, b in sorted(all_edges)))
        _write_text_new(obj_path, "\n".join(obj_lines) + "\n")
        for path in (field_path, complete_path, edges_path, obj_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FieldCompletionError(f"failed to produce required artifact {path.name}")
        if os.name != "nt":
            descriptor = os.open(temporary, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        _rename_directory_no_replace(temporary, destination)
        if os.name != "nt":
            parent_descriptor = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(parent_descriptor)
            finally:
                os.close(parent_descriptor)

    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {name: str(destination / name) for name in (
        "field_arcs.json", "complete_structural_graph.json",
        "complete_candidate_edges.txt", "complete_graph.obj")}


__all__ = [
    "FieldCompletionError", "FieldTopology", "NormalizedCrossField",
    "SingularityAudit", "TraceConfig", "build_field_topology",
    "parallel_transport", "normalize_cross_field", "audit_singularities",
    "cross_validate_miq_singularities", "complete_field_graph",
    "write_field_outputs",
]
