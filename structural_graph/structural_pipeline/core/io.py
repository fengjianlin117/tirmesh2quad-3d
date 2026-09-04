"""Strict, versioned data contracts and no-replace filesystem helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


GRAPH_SCHEMA = "trimesh2quad.structural_graph.v1"
PD_SCHEMA = "trimesh2quad.face_direction_field.v1"
FIELD_DIRECTION_EPSILON = 1.0e-14
# NeurCross fields are serialized from float32 tensors. This tolerance is
# deliberately looser than their observed ~1e-7 frame error while still
# rejecting a visible (0.01 degree) contract violation.
FIELD_FRAME_ATOL = 2.0e-4
Edge = tuple[int, int]
EdgeUse = tuple[int, int, int, int]  # face, local edge, directed u, directed v


class ContractError(ValueError):
    """Raised when an input violates a public pipeline contract."""


def canonical_edge(u: int, v: int) -> tuple[int, int]:
    u, v = int(u), int(v)
    return (u, v) if u < v else (v, u)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def decode_subprocess_output(value: str | bytes | None) -> str:
    """Normalize subprocess output without discarding partial timeout bytes."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    raise TypeError(
        f"subprocess output must be str, bytes, or None, got {type(value).__name__}"
    )


@dataclass(frozen=True)
class Mesh:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray
    face_areas: np.ndarray
    edges: tuple[Edge, ...]
    edge_faces: Mapping[Edge, tuple[EdgeUse, ...]]
    edge_face_ids: Mapping[Edge, tuple[int, ...]]
    face_adjacency: tuple[tuple[int, ...], ...]
    face_neighbors: np.ndarray
    face_dihedral_deg: np.ndarray
    face_centers: np.ndarray
    tangent_u: np.ndarray
    tangent_v: np.ndarray
    vertex_faces: tuple[tuple[int, ...], ...]
    bbox_diagonal: float
    sha256: str
    euler_characteristic: int
    face_components: int
    vertex_components: int

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def n_vertices(self) -> int:
        return self.vertex_count

    @property
    def n_faces(self) -> int:
        return self.face_count

    def assert_face_array(self, values: np.ndarray, *, name: str = "array") -> None:
        if len(values) != self.face_count:
            raise ValueError(
                f"{name} must preserve OBJ face order and have {self.face_count} rows; "
                f"got {len(values)}"
            )

    def audit(self) -> dict[str, Any]:
        return {
            "schema_version": "trimesh2quad.mesh_audit.v1",
            "path": str(self.path),
            "sha256": self.sha256,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "edge_count": self.edge_count,
            "triangle_only": True,
            "closed": True,
            "edge_manifold": True,
            "vertex_manifold": True,
            "orientation_consistent": True,
            "face_components": self.face_components,
            "vertex_components": self.vertex_components,
            "euler_characteristic": self.euler_characteristic,
            "bbox_diagonal": self.bbox_diagonal,
            "face_order": "obj",
            "index_base": 0,
        }


def _components(adjacency: Sequence[Sequence[int]]) -> int:
    unseen = set(range(len(adjacency)))
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        while stack:
            for nxt in adjacency[stack.pop()]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
    return count


def _parse_obj_index(token: str, n_vertices: int, line_no: int) -> int:
    head = token.split("/", 1)[0]
    if not head:
        raise ContractError(f"line {line_no}: missing OBJ vertex index")
    try:
        raw = int(head)
    except ValueError as exc:
        raise ContractError(f"line {line_no}: invalid OBJ index {head!r}") from exc
    if raw == 0:
        raise ContractError(f"line {line_no}: OBJ indices are one-based and cannot be zero")
    idx = raw - 1 if raw > 0 else n_vertices + raw
    if idx < 0 or idx >= n_vertices:
        raise ContractError(f"line {line_no}: OBJ index {raw} out of range")
    return idx


def load_triangle_obj(path: str | Path, *, require_closed: bool = True) -> Mesh:
    """Load and exhaustively validate the v1 closed oriented triangle contract."""
    obj_path = Path(path).expanduser().resolve(strict=True)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line_no, raw_line in enumerate(
        obj_path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        line = raw_line.partition("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "v":
            if len(parts) < 4:
                raise ContractError(f"line {line_no}: vertex requires three coordinates")
            try:
                xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
            except ValueError as exc:
                raise ContractError(f"line {line_no}: invalid vertex coordinate") from exc
            if not np.isfinite(xyz).all():
                raise ContractError(f"line {line_no}: non-finite vertex coordinate")
            vertices.append(xyz)
        elif parts[0] == "f":
            if len(parts) != 4:
                raise ContractError(f"line {line_no}: v1 accepts triangle faces only")
            faces.append([_parse_obj_index(token, len(vertices), line_no) for token in parts[1:]])
    if not vertices or not faces:
        raise ContractError("OBJ must contain vertices and faces")

    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if any(len(set(map(int, face))) != 3 for face in F):
        raise ContractError("OBJ contains a face with repeated vertices")
    face_keys = [tuple(sorted(map(int, face))) for face in F]
    if len(face_keys) != len(set(face_keys)):
        raise ContractError("OBJ contains duplicate triangle faces")

    cross = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    twice_areas = np.linalg.norm(cross, axis=1)
    diag = float(np.linalg.norm(np.max(V, axis=0) - np.min(V, axis=0)))
    if not math.isfinite(diag) or diag <= 0.0:
        raise ContractError("mesh bounding-box diagonal must be finite and positive")
    area_eps = max(np.finfo(np.float64).eps * diag * diag * 64.0, 1e-30)
    if np.any(0.5 * twice_areas <= area_eps):
        ids = np.flatnonzero(0.5 * twice_areas <= area_eps)[:10].tolist()
        raise ContractError(f"OBJ contains degenerate triangles: {ids}")
    normals = cross / twice_areas[:, None]

    incidences: dict[Edge, list[EdgeUse]] = {}
    for face_id, face in enumerate(F):
        for local in range(3):
            u, v = int(face[local]), int(face[(local + 1) % 3])
            incidences.setdefault(canonical_edge(u, v), []).append(
                (face_id, local, u, v)
            )
    if require_closed:
        bad = {edge: len(items) for edge, items in incidences.items() if len(items) != 2}
        if bad:
            sample = list(sorted(bad.items()))[:10]
            raise ContractError(
                f"mesh has a boundary or non-manifold edge; incidences {sample}"
            )
    elif any(len(items) > 2 for items in incidences.values()):
        raise ContractError("mesh contains non-manifold edges")

    edge_faces: dict[Edge, tuple[int, ...]] = {}
    face_adj: list[set[int]] = [set() for _ in range(len(F))]
    face_neighbors = np.full((len(F), 3), -1, dtype=np.int64)
    face_dihedral_deg = np.full((len(F), 3), np.nan, dtype=np.float64)
    for edge, items in incidences.items():
        if len(items) == 2:
            (f0, local0, u0, v0), (f1, local1, u1, v1) = items
            if u0 != v1 or v0 != u1:
                raise ContractError(f"inconsistent orientation across edge {edge}")
            edge_faces[edge] = (f0, f1)
            face_adj[f0].add(f1)
            face_adj[f1].add(f0)
            face_neighbors[f0, local0] = f1
            face_neighbors[f1, local1] = f0
            angle = float(
                np.degrees(np.arccos(np.clip(np.dot(normals[f0], normals[f1]), -1.0, 1.0)))
            )
            face_dihedral_deg[f0, local0] = angle
            face_dihedral_deg[f1, local1] = angle

    vertex_faces: list[list[int]] = [[] for _ in range(len(V))]
    for fid, face in enumerate(F):
        for vid in face:
            vertex_faces[int(vid)].append(fid)
    for vid, incident in enumerate(vertex_faces):
        if not incident:
            raise ContractError(f"isolated vertex {vid}")
        incident_set = set(incident)
        local_adj = {fid: {n for n in face_adj[fid] if n in incident_set} for fid in incident}
        if require_closed and any(len(nbrs) != 2 for nbrs in local_adj.values()):
            raise ContractError(f"non-manifold vertex fan at vertex {vid}")
        seen = {incident[0]}
        stack = [incident[0]]
        while stack:
            for nbr in local_adj[stack.pop()]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        if seen != incident_set:
            raise ContractError(f"disconnected vertex fan at vertex {vid}")

    vertex_adj: list[set[int]] = [set() for _ in range(len(V))]
    for u, v in incidences:
        vertex_adj[u].add(v)
        vertex_adj[v].add(u)
    edges = tuple(sorted(incidences))
    face_centers = np.mean(V[F], axis=1)
    tangent_u = V[F[:, 1]] - V[F[:, 0]]
    tangent_u /= np.linalg.norm(tangent_u, axis=1)[:, None]
    tangent_v = np.cross(normals, tangent_u)
    tangent_v /= np.linalg.norm(tangent_v, axis=1)[:, None]
    return Mesh(
        path=obj_path,
        vertices=V,
        faces=F,
        face_normals=normals,
        face_areas=0.5 * twice_areas,
        edges=edges,
        edge_faces={edge: tuple(items) for edge, items in incidences.items()},
        edge_face_ids=edge_faces,
        face_adjacency=tuple(tuple(sorted(x)) for x in face_adj),
        face_neighbors=face_neighbors,
        face_dihedral_deg=face_dihedral_deg,
        face_centers=face_centers,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        vertex_faces=tuple(tuple(sorted(items)) for items in vertex_faces),
        bbox_diagonal=diag,
        sha256=sha256_file(obj_path),
        euler_characteristic=int(len(V) - len(edges) + len(F)),
        face_components=_components(face_adj),
        vertex_components=_components(vertex_adj),
    )


def ensure_new_output(path: str | Path) -> Path:
    """Resolve only the parent after rejecting the literal final directory entry."""
    expanded = Path(path).expanduser()
    lexical = Path(os.path.abspath(os.fspath(expanded)))
    if os.path.lexists(lexical):
        raise FileExistsError(f"refusing to replace existing output: {lexical}")
    lexical.parent.mkdir(parents=True, exist_ok=True)
    parent = lexical.parent.resolve(strict=True)
    result = parent / lexical.name
    if os.path.lexists(result):
        raise FileExistsError(f"refusing to replace existing output: {result}")
    return result


def rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing a concurrent target."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to replace existing output: {destination}")
    if os.name == "posix":
        import ctypes
        import errno

        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [
                ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renameat2.restype = ctypes.c_int
            if renameat2(
                -100, os.fsencode(source), -100, os.fsencode(destination), 1
            ) == 0:
                return
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                raise FileExistsError(
                    f"refusing to replace existing output: {destination}"
                )
            if error not in (errno.ENOSYS, errno.EINVAL):
                raise OSError(error, os.strerror(error), str(destination))
        raise RuntimeError(
            "atomic no-replace directory publication requires Linux renameat2"
        )
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to replace existing output: {destination}")
    os.rename(source, destination)


@contextlib.contextmanager
def atomic_output_dir(path: str | Path) -> Iterator[Path]:
    """Build a directory privately and publish it atomically without replacement."""
    target = ensure_new_output(path)
    parent = target.parent.resolve(strict=True)
    tmp = parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
    if tmp.parent.resolve() != parent or not tmp.name.startswith(f".{target.name}.tmp-"):
        raise RuntimeError("unsafe temporary output path")
    tmp.mkdir(mode=0o755)
    published = False
    try:
        yield tmp
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"output appeared during run: {target}")
        rename_directory_noreplace(tmp, target)
        published = True
    finally:
        if not published and tmp.exists():
            if tmp.parent.resolve() != parent or not tmp.name.startswith(f".{target.name}.tmp-"):
                raise RuntimeError("refusing unsafe temporary cleanup")
            shutil.rmtree(tmp)


def write_json(path: str | Path, value: Any) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    Path(path).write_text(payload, encoding="utf-8")


def read_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(
            source.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ContractError(f"non-standard JSON constant {value!r}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON in {source}: {exc}") from exc


def _validate_json_value(value: Any, label: str = "graph") -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ContractError(f"{label} contains a non-finite number")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_json_value(item, f"{label}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{label} contains a non-string object key")
            _validate_json_value(item, f"{label}.{key}")
        return
    raise ContractError(
        f"{label} contains non-JSON value of type {type(value).__name__}"
    )


_GRAPH_SCHEMAS = {
    "trimesh2quad.structural_graph.v1",
    "trimesh2quad.geometry_structural_graph.v1",
    "trimesh2quad.complete_structural_graph.v1",
    "trimesh2quad.selected_structural_graph.v1",
}


def _strict_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise ContractError(f"{label} must be a JSON integer")
    return value


def _strict_number(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ContractError(f"{label} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _alias_value(
    value: Mapping[str, Any],
    primary: str,
    alias: str,
    *,
    label: str,
) -> Any:
    has_primary = primary in value
    has_alias = alias in value
    if not has_primary and not has_alias:
        raise ContractError(f"{label} missing required field {primary!r}")
    if has_primary and has_alias and value[primary] != value[alias]:
        raise ContractError(
            f"{label} has conflicting {primary!r}/{alias!r} aliases"
        )
    return value[primary] if has_primary else value[alias]


def _strict_canonical_edge(value: Any, label: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ContractError(f"{label} must contain exactly two integer endpoints")
    u = _strict_int(value[0], f"{label}[0]")
    v = _strict_int(value[1], f"{label}[1]")
    if u >= v:
        raise ContractError(f"{label} must be canonical with u < v")
    return u, v


def validate_structural_graph(
    graph: Mapping[str, Any],
    mesh: Mesh,
    *,
    require_unique_global_edges: bool = True,
) -> dict[str, Any]:
    """Fail-closed validation of the versioned zero-based Structural Graph."""
    if not isinstance(graph, Mapping):
        raise ContractError("structural graph root must be a JSON object")
    _validate_json_value(graph)
    schema = graph.get("schema_version")
    if schema not in _GRAPH_SCHEMAS:
        raise ContractError(f"unsupported or missing graph schema_version: {schema!r}")
    if type(graph.get("index_base")) is not int or graph["index_base"] != 0:
        raise ContractError("graph.index_base must be the JSON integer zero")
    if schema == "trimesh2quad.selected_structural_graph.v1":
        selection = graph.get("selection")
        if (
            not isinstance(selection, Mapping)
            or type(selection.get("success")) is not bool
            or not selection["success"]
        ):
            raise ContractError(
                "selected structural graph does not record successful selection"
            )

    metadata = graph.get("mesh")
    if not isinstance(metadata, Mapping):
        raise ContractError("graph.mesh must be an object")
    if metadata.get("sha256") != mesh.sha256:
        raise ContractError("graph mesh SHA256 does not match input OBJ")
    for key, expected in (
        ("vertex_count", mesh.vertex_count),
        ("face_count", mesh.face_count),
        ("edge_count", mesh.edge_count),
    ):
        actual = _strict_int(metadata.get(key), f"graph.mesh.{key}")
        if actual != expected:
            raise ContractError(f"graph mesh {key} does not match input OBJ")
    face_order = metadata.get("face_order")
    if not isinstance(face_order, str) or face_order.lower() not in {
        "obj", "obj row order",
    }:
        raise ContractError("graph.mesh.face_order must declare OBJ row order")

    raw_patches = graph.get("patches")
    if not isinstance(raw_patches, list) or not raw_patches:
        raise ContractError("graph.patches must be a nonempty list")
    patch_ids: set[int] = set()
    for ordinal, patch in enumerate(raw_patches):
        if not isinstance(patch, Mapping):
            raise ContractError(f"patch {ordinal} must be an object")
        patch_id = _strict_int(patch.get("patch_id"), f"patch {ordinal}.patch_id")
        if patch_id < 0 or patch_id in patch_ids:
            raise ContractError(f"patch {ordinal} has an invalid or duplicate patch_id")
        patch_ids.add(patch_id)

    face_patch_ids = graph.get("face_patch_ids")
    if not isinstance(face_patch_ids, list) or len(face_patch_ids) != mesh.face_count:
        raise ContractError("graph.face_patch_ids must have one entry per OBJ face")
    normalized_face_patches = [
        _strict_int(value, f"graph.face_patch_ids[{index}]")
        for index, value in enumerate(face_patch_ids)
    ]
    if any(value not in patch_ids for value in normalized_face_patches):
        raise ContractError("graph.face_patch_ids references an unknown patch")

    raw_arcs = graph.get("arcs")
    if not isinstance(raw_arcs, list):
        raise ContractError("graph.arcs must be a list")
    real_edges = set(mesh.edges)
    arc_ids: set[str] = set()
    global_edges: dict[tuple[int, int], str] = {}
    normalized: list[dict[str, Any]] = []
    for ordinal, raw in enumerate(raw_arcs):
        if not isinstance(raw, Mapping):
            raise ContractError(f"arc {ordinal} must be an object")
        arc_id_value = _alias_value(
            raw, "arc_id", "id", label=f"arc {ordinal}"
        )
        if not isinstance(arc_id_value, str) or not arc_id_value:
            raise ContractError(f"arc {ordinal} id must be a nonempty string")
        arc_id = arc_id_value
        if arc_id in arc_ids:
            raise ContractError(f"duplicate arc id {arc_id!r}")
        arc_ids.add(arc_id)
        source = raw.get("source")
        if source not in {"geometry", "field"}:
            raise ContractError(f"arc {arc_id}: invalid source {source!r}")

        raw_vertices = _alias_value(
            raw, "vertices", "mesh_vertices", label=f"arc {arc_id}"
        )
        if not isinstance(raw_vertices, list):
            raise ContractError(f"arc {arc_id}: vertices must be a list")
        vertices = [
            _strict_int(value, f"arc {arc_id}.vertices[{index}]")
            for index, value in enumerate(raw_vertices)
        ]
        raw_edges = _alias_value(
            raw, "edges", "mesh_edges", label=f"arc {arc_id}"
        )
        if not isinstance(raw_edges, list):
            raise ContractError(f"arc {arc_id}: edges must be a list")
        edges = [
            _strict_canonical_edge(value, f"arc {arc_id}.edges[{index}]")
            for index, value in enumerate(raw_edges)
        ]
        if "closed" not in raw or type(raw["closed"]) is not bool:
            raise ContractError(f"arc {arc_id}: closed must be a JSON boolean")
        closed = raw["closed"]
        if len(vertices) < (4 if closed else 2):
            raise ContractError(f"arc {arc_id}: too few ordered vertices")
        if len(edges) != len(vertices) - 1:
            raise ContractError(f"arc {arc_id}: edge/vertex chain length mismatch")
        if closed != (vertices[0] == vertices[-1]):
            raise ContractError(f"arc {arc_id}: closed flag and endpoint disagree")
        unique_vertices = vertices[:-1] if closed else vertices
        if len(unique_vertices) != len(set(unique_vertices)):
            raise ContractError(f"arc {arc_id}: self-intersection/revisited vertex")
        if any(vertex < 0 or vertex >= mesh.vertex_count for vertex in vertices):
            raise ContractError(f"arc {arc_id}: vertex index out of range")

        seen_local: set[tuple[int, int]] = set()
        for index, edge in enumerate(edges):
            expected = canonical_edge(vertices[index], vertices[index + 1])
            if edge != expected:
                raise ContractError(
                    f"arc {arc_id}: ordered step {index} does not match edge"
                )
            if edge not in real_edges:
                raise ContractError(f"arc {arc_id}: edge {edge} is not a real OBJ edge")
            if edge in seen_local:
                raise ContractError(f"arc {arc_id}: repeated/backtracking edge {edge}")
            seen_local.add(edge)
            if require_unique_global_edges and edge in global_edges:
                raise ContractError(
                    f"edge {edge} appears in arcs {global_edges[edge]} and {arc_id}"
                )
            global_edges[edge] = arc_id

        actual_length = float(sum(
            np.linalg.norm(mesh.vertices[v] - mesh.vertices[u]) for u, v in edges
        ))
        length = _strict_number(raw.get("length"), f"arc {arc_id}.length")
        if length <= 0.0:
            raise ContractError(f"arc {arc_id}: length must be positive")
        if not math.isclose(length, actual_length, rel_tol=1e-9, abs_tol=1e-12):
            raise ContractError(
                f"arc {arc_id}: declared length does not match ordered mesh edges"
            )
        confidence = _strict_number(
            raw.get("confidence"), f"arc {arc_id}.confidence"
        )
        if not 0.0 <= confidence <= 1.0:
            raise ContractError(f"arc {arc_id}: confidence must be in [0,1]")

        raw_incident = raw.get("incident_faces")
        if not isinstance(raw_incident, list) or not raw_incident:
            raise ContractError(f"arc {arc_id}: incident_faces must be nonempty")
        declared_incident = [
            _strict_int(value, f"arc {arc_id}.incident_faces[{index}]")
            for index, value in enumerate(raw_incident)
        ]
        if len(declared_incident) != len(set(declared_incident)):
            raise ContractError(f"arc {arc_id}: duplicate incident face")
        exact_incident = sorted({
            face for edge in edges for face in mesh.edge_face_ids.get(edge, ())
        })
        if any(face < 0 or face >= mesh.face_count for face in declared_incident):
            raise ContractError(f"arc {arc_id}: incident face index out of range")
        if not set(declared_incident).issubset(exact_incident):
            raise ContractError(
                f"arc {arc_id}: trace support is not incident to its mesh edges"
            )

        raw_arc_patches = raw.get("patches")
        if not isinstance(raw_arc_patches, list) or not raw_arc_patches:
            raise ContractError(f"arc {arc_id}: patches must be nonempty")
        arc_patches = [
            _strict_int(value, f"arc {arc_id}.patches[{index}]")
            for index, value in enumerate(raw_arc_patches)
        ]
        if len(arc_patches) != len(set(arc_patches)):
            raise ContractError(f"arc {arc_id}: duplicate patch id")
        if any(value not in patch_ids for value in arc_patches):
            raise ContractError(f"arc {arc_id}: references an unknown patch")
        evidence = raw.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ContractError(f"arc {arc_id}: evidence must be a nonempty object")
        if "fit_error" not in raw:
            raise ContractError(f"arc {arc_id}: fit_error is required")
        fit_error = raw["fit_error"]
        if source == "geometry":
            if not isinstance(fit_error, Mapping):
                raise ContractError(f"arc {arc_id}: geometry fit_error must be an object")
            for key in ("rms_normalized", "normal_p95_deg", "bic"):
                value = _strict_number(
                    fit_error.get(key), f"arc {arc_id}.fit_error.{key}"
                )
                if key != "bic" and value < 0.0:
                    raise ContractError(
                        f"arc {arc_id}.fit_error.{key} cannot be negative"
                    )
        elif fit_error is not None:
            raise ContractError(f"arc {arc_id}: field fit_error must be null in v1")

        item = dict(raw)
        if sorted(declared_incident) != exact_incident:
            item["trace_support_faces"] = sorted(declared_incident)
        item.update({
            "arc_id": arc_id,
            "id": arc_id,
            "source": source,
            "vertices": vertices,
            "mesh_vertices": vertices,
            "edges": [list(edge) for edge in edges],
            "mesh_edges": [list(edge) for edge in edges],
            "closed": closed,
            "length": length,
            "confidence": confidence,
            "incident_faces": exact_incident,
            "patches": arc_patches,
        })
        normalized.append(item)

    raw_candidates = graph.get("candidate_edges")
    if not isinstance(raw_candidates, list):
        raise ContractError("graph.candidate_edges must be a list")
    candidates = [
        _strict_canonical_edge(value, f"graph.candidate_edges[{index}]")
        for index, value in enumerate(raw_candidates)
    ]
    if len(candidates) != len(set(candidates)):
        raise ContractError("graph.candidate_edges contains duplicates")
    if set(candidates) != set(global_edges):
        raise ContractError("graph.candidate_edges must equal the complete arc edge union")

    source_counts = {
        "geometry": sum(item["source"] == "geometry" for item in normalized),
        "field": sum(item["source"] == "field" for item in normalized),
    }
    for key, source in (
        ("geometry_arc_count", "geometry"),
        ("field_arc_count", "field"),
    ):
        if key in graph:
            declared = _strict_int(graph[key], f"graph.{key}")
            if declared != source_counts[source]:
                raise ContractError(
                    f"graph.{key}={declared} does not match the actual "
                    f"{source} arc count {source_counts[source]}"
                )
    for key, source in (
        ("input_geometry_arc_count", "geometry"),
        ("input_field_arc_count", "field"),
    ):
        if key in graph:
            declared = _strict_int(graph[key], f"graph.{key}")
            if declared < source_counts[source]:
                raise ContractError(
                    f"graph.{key} cannot be smaller than the retained "
                    f"{source} arc count"
                )

    if schema == "trimesh2quad.selected_structural_graph.v1":
        required_counts = (
            "geometry_arc_count",
            "field_arc_count",
            "input_geometry_arc_count",
            "input_field_arc_count",
        )
        missing_counts = [key for key in required_counts if key not in graph]
        if missing_counts:
            raise ContractError(
                f"selected graph is missing count fields {missing_counts}"
            )
        selection = graph.get("selection")
        if not isinstance(selection, Mapping):
            raise ContractError("selected graph.selection must be an object")
        expected_selection_counts = {
            "input_geometry_arc_count": graph["input_geometry_arc_count"],
            "input_field_arc_count": graph["input_field_arc_count"],
            "selected_geometry_arc_count": source_counts["geometry"],
            "selected_field_arc_count": source_counts["field"],
        }
        for key, expected in expected_selection_counts.items():
            declared = _strict_int(
                selection.get(key), f"graph.selection.{key}"
            )
            if declared != expected:
                raise ContractError(
                    f"graph.selection.{key}={declared} does not match {expected}"
                )

    result = dict(graph)
    result["index_base"] = 0
    result["mesh"] = dict(metadata)
    result["face_patch_ids"] = normalized_face_patches
    result["arcs"] = normalized
    result["candidate_edges"] = [list(edge) for edge in sorted(candidates)]
    return result

def load_structural_graph(
    path: str | Path,
    mesh: Mesh,
    *,
    require_unique_global_edges: bool = True,
) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise ContractError("structural graph root must be a JSON object")
    return validate_structural_graph(
        value, mesh, require_unique_global_edges=require_unique_global_edges
    )


def graph_edges(graph: Mapping[str, Any], selected_arc_ids: set[str] | None = None) -> list[tuple[int, int]]:
    result: set[tuple[int, int]] = set()
    for arc in graph.get("arcs", []):
        arc_id = str(arc.get("arc_id", arc.get("id")))
        if selected_arc_ids is not None and arc_id not in selected_arc_ids:
            continue
        for edge in arc.get("edges", arc.get("mesh_edges", [])):
            result.add(canonical_edge(*edge))
    return sorted(result)


def write_edges(path: str | Path, edges: Sequence[tuple[int, int]]) -> None:
    canonical = sorted({canonical_edge(*edge) for edge in edges})
    Path(path).write_text("".join(f"{u} {v}\n" for u, v in canonical), encoding="utf-8")


def read_edges(path: str | Path, mesh: Mesh) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    real = set(mesh.edges)
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.partition("#")[0].strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) != 2:
            raise ContractError(f"edge line {line_no}: expected exactly two columns")
        try:
            edge = canonical_edge(int(parts[0]), int(parts[1]))
        except ValueError as exc:
            raise ContractError(f"edge line {line_no}: invalid integer") from exc
        if edge[0] == edge[1] or edge[0] < 0 or edge[1] >= mesh.vertex_count:
            raise ContractError(f"edge line {line_no}: invalid endpoint")
        if edge not in real:
            raise ContractError(f"edge line {line_no}: not a real OBJ edge {edge}")
        if edge in seen:
            raise ContractError(f"edge line {line_no}: duplicate edge {edge}")
        seen.add(edge)
        result.append(edge)
    return sorted(result)


def load_field_array(path: str | Path) -> np.ndarray:
    field_path = Path(path)
    if field_path.suffix.lower() == ".npy":
        return np.asarray(np.load(field_path, allow_pickle=False), dtype=np.float64)
    if field_path.suffix.lower() == ".npz":
        with np.load(field_path, allow_pickle=False) as archive:
            if "field" not in archive:
                raise ContractError("NPZ field input is missing the 'field' array")
            return np.asarray(archive["field"], dtype=np.float64)
    return np.asarray(np.loadtxt(field_path, dtype=np.float64), dtype=np.float64)


def field_to_pd(mesh: Mesh, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strict F x 6 adapter that validates and preserves both directions."""
    raw = np.asarray(field, dtype=np.float64)
    if raw.shape != (mesh.face_count, 6):
        raise ContractError(
            f"field must have shape ({mesh.face_count}, 6), got {raw.shape}"
        )
    if not np.isfinite(raw).all():
        raise ContractError("field contains non-finite values")
    first_norm = np.linalg.norm(raw[:, :3], axis=1)
    second_norm = np.linalg.norm(raw[:, 3:], axis=1)
    bad = np.flatnonzero(
        (first_norm <= FIELD_DIRECTION_EPSILON)
        | (second_norm <= FIELD_DIRECTION_EPSILON)
    )
    if bad.size:
        raise ContractError(f"field contains zero directions at faces {bad[:10].tolist()}")
    alpha = raw[:, :3] / first_norm[:, None]
    beta = raw[:, 3:] / second_norm[:, None]

    alpha_normal = np.abs(np.einsum("ij,ij->i", alpha, mesh.face_normals))
    bad = np.flatnonzero(alpha_normal > FIELD_FRAME_ATOL)
    if bad.size:
        raise ContractError(
            f"field alpha is not tangent within tolerance at faces {bad[:10].tolist()}"
        )
    beta_normal = np.abs(np.einsum("ij,ij->i", beta, mesh.face_normals))
    bad = np.flatnonzero(beta_normal > FIELD_FRAME_ATOL)
    if bad.size:
        raise ContractError(
            f"field beta is not tangent within tolerance at faces {bad[:10].tolist()}"
        )
    orthogonality = np.abs(np.einsum("ij,ij->i", alpha, beta))
    bad = np.flatnonzero(orthogonality > FIELD_FRAME_ATOL)
    if bad.size:
        raise ContractError(
            f"field directions are not orthogonal within tolerance at faces "
            f"{bad[:10].tolist()}"
        )
    expected_beta = np.cross(mesh.face_normals, alpha)
    expected_norm = np.linalg.norm(expected_beta, axis=1)
    bad = np.flatnonzero(expected_norm <= FIELD_DIRECTION_EPSILON)
    if bad.size:
        raise ContractError(
            f"field alpha cannot define an oriented tangent frame at faces "
            f"{bad[:10].tolist()}"
        )
    expected_beta /= expected_norm[:, None]
    orientation_error = np.linalg.norm(beta - expected_beta, axis=1)
    bad = np.flatnonzero(orientation_error > FIELD_FRAME_ATOL)
    if bad.size:
        raise ContractError(
            f"field beta is not face_normal cross alpha within tolerance at faces "
            f"{bad[:10].tolist()}"
        )
    ids = np.arange(mesh.face_count, dtype=np.float64)[:, None]
    return np.hstack([ids, alpha]), np.hstack([ids, beta])


def write_pd_files(
    mesh: Mesh,
    field: np.ndarray,
    pd1_path: str | Path,
    pd2_path: str | Path,
) -> dict[str, Any]:
    pd1, pd2 = field_to_pd(mesh, field)
    for path, matrix in ((Path(pd1_path), pd1), (Path(pd2_path), pd2)):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite PD output: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            for row in matrix:
                stream.write(
                    f"{int(row[0])} {row[1]:.17g} {row[2]:.17g} {row[3]:.17g}\n"
                )
    return {
        "schema_version": PD_SCHEMA,
        "face_count": mesh.face_count,
        "face_order": "obj",
        "index_base": 0,
        "validation": {
            "direction_zero_epsilon": FIELD_DIRECTION_EPSILON,
            "frame_absolute_tolerance": FIELD_FRAME_ATOL,
            "unitization": "each input direction normalized independently",
            "frame_policy": (
                "both normalized input directions must be tangent and orthogonal; "
                "beta must equal face_normal cross alpha; neither direction is "
                "projected, reconstructed, or silently replaced"
            ),
        },
        "pd1_sha256": sha256_file(pd1_path),
        "pd2_sha256": sha256_file(pd2_path),
    }


def read_pd_file(path: str | Path, face_count: int) -> np.ndarray:
    rows: dict[int, list[float]] = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.partition("#")[0].strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) != 4:
            raise ContractError(f"PD line {line_no}: expected exactly 4 columns")
        try:
            face_id = int(parts[0])
            xyz = [float(x) for x in parts[1:]]
        except ValueError as exc:
            raise ContractError(f"PD line {line_no}: invalid numeric value") from exc
        if face_id in rows:
            raise ContractError(f"PD line {line_no}: duplicate face id {face_id}")
        if face_id < 0 or face_id >= face_count:
            raise ContractError(f"PD line {line_no}: face id {face_id} out of range")
        if not np.isfinite(xyz).all() or np.linalg.norm(xyz) <= 1e-14:
            raise ContractError(f"PD line {line_no}: direction must be finite and nonzero")
        rows[face_id] = xyz
    missing = sorted(set(range(face_count)) - set(rows))
    if missing:
        raise ContractError(f"PD file is missing face ids {missing[:10]}")
    return np.asarray([rows[i] for i in range(face_count)], dtype=np.float64)
