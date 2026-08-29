"""Strict, deterministic triangle-mesh input used by the research pipeline.

The loader intentionally does not ask trimesh to process the input: OBJ face
order is part of the direction-field contract.  It also validates the v1
domain (closed, consistently oriented, edge- and vertex-manifold triangles)
before any geometry algorithm is allowed to run.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import numpy as np

Edge = tuple[int, int]
EdgeUse = tuple[int, int, int, int]  # face, local edge, directed u, directed v


class MeshContractError(ValueError):
    """Raised when an OBJ is outside the structural-pipeline v1 contract."""


def canonical_edge(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class TriangleMesh:
    """Face-order-preserving triangle mesh plus deterministic topology."""

    path: Path
    sha256: str
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray
    face_areas: np.ndarray
    face_centers: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    bbox_diagonal: float
    edge_faces: dict[Edge, tuple[EdgeUse, ...]]
    face_neighbors: np.ndarray
    face_dihedral_deg: np.ndarray
    vertex_faces: tuple[tuple[int, ...], ...]

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def edges(self) -> tuple[Edge, ...]:
        return tuple(self.edge_faces)

    def assert_face_array(self, values: np.ndarray, *, name: str = "array") -> None:
        if len(values) != self.n_faces:
            raise ValueError(
                f"{name} must preserve OBJ face order and have {self.n_faces} rows; "
                f"got {len(values)}"
            )


def _obj_index(token: str, vertex_count_at_face: int, line_no: int) -> int:
    head = token.split("/", 1)[0]
    if not head:
        raise MeshContractError(f"line {line_no}: empty OBJ vertex index")
    try:
        raw = int(head)
    except ValueError as exc:
        raise MeshContractError(
            f"line {line_no}: invalid OBJ vertex index {head!r}"
        ) from exc
    if raw == 0:
        raise MeshContractError(f"line {line_no}: OBJ indices are never zero")
    return raw - 1 if raw > 0 else vertex_count_at_face + raw


def _parse_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            fields = raw_line.split("#", 1)[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise MeshContractError(
                        f"line {line_no}: vertex needs three coordinates"
                    )
                try:
                    point = [float(fields[i]) for i in range(1, 4)]
                except ValueError as exc:
                    raise MeshContractError(
                        f"line {line_no}: non-numeric vertex"
                    ) from exc
                vertices.append(point)
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise MeshContractError(
                        f"line {line_no}: v1 accepts triangle faces only"
                    )
                faces.append(
                    [_obj_index(value, len(vertices), line_no) for value in fields[1:]]
                )

    if not vertices:
        raise MeshContractError("OBJ contains no vertices")
    if not faces:
        raise MeshContractError("OBJ contains no faces")
    vertices_array = np.asarray(vertices, dtype=np.float64)
    faces_array = np.asarray(faces, dtype=np.int64)
    if not np.all(np.isfinite(vertices_array)):
        raise MeshContractError("OBJ contains NaN or infinite vertex coordinates")
    if np.any(faces_array < 0) or np.any(faces_array >= len(vertices_array)):
        bad = np.argwhere(
            (faces_array < 0) | (faces_array >= len(vertices_array))
        )[0]
        raise MeshContractError(
            f"face {int(bad[0])} has out-of-range vertex index "
            f"{int(faces_array[tuple(bad)])}"
        )
    return vertices_array, faces_array


def _build_topology(
    faces: np.ndarray,
    face_normals: np.ndarray,
    n_vertices: int,
    *,
    require_closed: bool,
) -> tuple[
    dict[Edge, tuple[EdgeUse, ...]],
    np.ndarray,
    np.ndarray,
    tuple[tuple[int, ...], ...],
]:
    uses: dict[Edge, list[EdgeUse]] = {}
    vertex_faces_mut: list[list[int]] = [[] for _ in range(n_vertices)]
    seen_faces: dict[tuple[int, int, int], int] = {}

    for face_id, face in enumerate(faces):
        key = tuple(sorted(int(v) for v in face))
        if key in seen_faces:
            raise MeshContractError(
                f"faces {seen_faces[key]} and {face_id} duplicate one triangle"
            )
        seen_faces[key] = face_id
        for vertex in face:
            vertex_faces_mut[int(vertex)].append(face_id)
        for local_edge in range(3):
            u = int(face[local_edge])
            v = int(face[(local_edge + 1) % 3])
            uses.setdefault(canonical_edge(u, v), []).append(
                (face_id, local_edge, u, v)
            )

    edge_faces: dict[Edge, tuple[EdgeUse, ...]] = {}
    face_neighbors = np.full((len(faces), 3), -1, dtype=np.int64)
    face_dihedral = np.full((len(faces), 3), np.nan, dtype=np.float64)
    for edge in sorted(uses):
        incidences = tuple(sorted(uses[edge], key=lambda item: (item[0], item[1])))
        if len(incidences) > 2:
            raise MeshContractError(
                f"edge {edge} is non-manifold ({len(incidences)} incident faces)"
            )
        if require_closed and len(incidences) != 2:
            raise MeshContractError(
                f"edge {edge} is a boundary edge; v1 requires a closed mesh"
            )
        if len(incidences) == 2:
            a, b = incidences
            if (a[2], a[3]) != (b[3], b[2]):
                raise MeshContractError(
                    f"edge {edge} has inconsistent face orientation "
                    f"(faces {a[0]} and {b[0]})"
                )
            face_neighbors[a[0], a[1]] = b[0]
            face_neighbors[b[0], b[1]] = a[0]
            angle = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(face_normals[a[0]], face_normals[b[0]]),
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
            face_dihedral[a[0], a[1]] = angle
            face_dihedral[b[0], b[1]] = angle
        edge_faces[edge] = incidences

    vertex_faces = tuple(tuple(sorted(items)) for items in vertex_faces_mut)
    _validate_vertex_manifold(vertex_faces, edge_faces, require_closed=require_closed)
    return edge_faces, face_neighbors, face_dihedral, vertex_faces


def _validate_vertex_manifold(
    vertex_faces: tuple[tuple[int, ...], ...],
    edge_faces: dict[Edge, tuple[EdgeUse, ...]],
    *,
    require_closed: bool,
) -> None:
    """Reject bow-tie vertices that edge-manifold validation does not catch."""

    edges_by_vertex: list[list[tuple[Edge, tuple[EdgeUse, ...]]]] = [
        [] for _ in vertex_faces
    ]
    for edge, incidences in edge_faces.items():
        edges_by_vertex[edge[0]].append((edge, incidences))
        edges_by_vertex[edge[1]].append((edge, incidences))

    for vertex, incident_faces in enumerate(vertex_faces):
        if not incident_faces:
            continue
        adjacency: dict[int, set[int]] = {face: set() for face in incident_faces}
        for _, incidences in edges_by_vertex[vertex]:
            if len(incidences) == 2:
                f0, f1 = incidences[0][0], incidences[1][0]
                adjacency[f0].add(f1)
                adjacency[f1].add(f0)
        reached: set[int] = set()
        stack = [incident_faces[0]]
        while stack:
            face = stack.pop()
            if face in reached:
                continue
            reached.add(face)
            stack.extend(sorted(adjacency[face] - reached, reverse=True))
        if reached != set(incident_faces):
            raise MeshContractError(
                f"vertex {vertex} has disconnected incident-face fans"
            )
        if require_closed and any(
            len(adjacency[face]) != 2 for face in incident_faces
        ):
            raise MeshContractError(
                f"vertex {vertex} does not have a single closed manifold fan"
            )


def load_triangle_mesh(
    path: str | Path,
    *,
    require_closed: bool = True,
) -> TriangleMesh:
    """Load and validate an OBJ without reordering or repairing its faces."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    vertices, faces = _parse_obj(source)
    repeated = (
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    )
    if np.any(repeated):
        raise MeshContractError(
            f"face {int(np.flatnonzero(repeated)[0])} repeats a vertex"
        )

    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    double_area = np.linalg.norm(cross, axis=1)
    bbox_diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    area_tolerance = np.finfo(np.float64).eps * max(bbox_diagonal, 1.0) ** 2
    if np.any(double_area <= area_tolerance):
        face_id = int(np.flatnonzero(double_area <= area_tolerance)[0])
        raise MeshContractError(f"face {face_id} is geometrically degenerate")

    face_normals = cross / double_area[:, None]
    face_areas = 0.5 * double_area
    face_centers = np.mean(triangles, axis=1)
    tangent_u = triangles[:, 1] - triangles[:, 0]
    tangent_u /= np.linalg.norm(tangent_u, axis=1)[:, None]
    tangent_v = np.cross(face_normals, tangent_u)
    tangent_v /= np.linalg.norm(tangent_v, axis=1)[:, None]

    topology = _build_topology(
        faces,
        face_normals,
        len(vertices),
        require_closed=require_closed,
    )
    return TriangleMesh(
        path=source,
        sha256=sha256(source.read_bytes()).hexdigest(),
        vertices=vertices,
        faces=faces,
        face_normals=face_normals,
        face_areas=face_areas,
        face_centers=face_centers,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        bbox_diagonal=bbox_diagonal,
        edge_faces=topology[0],
        face_neighbors=topology[1],
        face_dihedral_deg=topology[2],
        vertex_faces=topology[3],
    )


load_obj_mesh = load_triangle_mesh


def mesh_edges_from_vertex_path(vertices: Iterable[int], *, closed: bool) -> list[Edge]:
    """Canonical real-edge sequence helper shared by graph implementations."""

    ordered = [int(v) for v in vertices]
    if closed and ordered and ordered[0] != ordered[-1]:
        ordered.append(ordered[0])
    return [
        canonical_edge(ordered[i], ordered[i + 1])
        for i in range(max(0, len(ordered) - 1))
    ]
