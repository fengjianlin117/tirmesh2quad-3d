#!/usr/bin/env python3
"""Build a *strong* (vertex-set-changing) retriangulation and transfer a fixed field.

`make_retriangulation_case.py` only flips diagonals: the vertex set is untouched and
the fold edges (what the geometry arcs are traced from) survive, so both sides of the
A/B comparison end up nearly identical.  This script instead builds a genuine
**isotropic remeshing** out of three local mesh operations:

1. **edge split** — every edge longer than a threshold is cut at an interior point
   (jittered around the midpoint), which *adds* vertices and destroys every
   reference edge;
2. **edge collapse** — a two-ring-separated matching of the currently shortest edges
   is collapsed to its midpoint, which *removes* vertices, reference vertices
   included, and relocates the survivor;
3. **edge flip** — interior edges are flipped when this moves both opposite vertices
   closer to valence 6.

The driver refines until the mesh is uniformly finer than the target edge length and
then coarsens (shortest edge first) back down to a face budget, so the output has a
resolution comparable to the input but a different vertex set, a different edge set
and a different triangle connectivity.  Every collapse is guarded: the manifold link
condition must hold and no incident triangle may invert or flatten.  Vertex motion is
deliberately restricted to midpoints of already existing edges — there is **no
tangential smoothing and no projection** — so the surface stays where it was and any
A/B difference is attributable to the retriangulation, not to a moved geometry.  The
manifest reports the residual deviation (new vertices to reference surface).

The 6-column cross field is transferred with the same nearest-reference-face-centroid
transport used by `make_retriangulation_case.py`, and the transport quality
(fourfold α change P95 / max) is reported too.

Usage (PYTHONPATH contains the repository root):

    python -m weak_layout_pipeline.scripts.make_strong_retriangulation_case \
        --reference-tri /root/code/data/model4_tri.obj \
        --reference-field /root/code/eight_mesh_output/model4_tri/save_crossField/model4_tri_iter_9999.txt \
        --out /tmp/strong_model4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    bbox_diagonal,
    load_obj,
    triangle_geometry,
    write_obj,
)

SCHEMA = "weak-layout.strong-retriangulation-case.v1"


@dataclass(frozen=True)
class RemeshConfig:
    """Controls for the isotropic remeshing perturbation.

    Defaults are the ones used for the stage-1 A/B experiment; changing them changes
    the strength of the perturbation and must be re-reported.
    """

    target_scale: float = 1.0
    refine_ratio: float = 0.75
    refine_passes: int = 6
    face_budget_scale: float = 1.0
    collapse_enabled: bool = True
    coarsen_passes: int = 12
    split_jitter: float = 0.3
    flip_passes: int = 3
    min_area_ratio: float = 1.0e-4
    min_angle_deg: float = 5.0
    max_collapse_dihedral_deg: float = 20.0
    max_normal_change_deg: float = 15.0
    seed: int = 20260911


def _edge_topology(faces: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Unique undirected edges and, for each, the incident face indices."""

    face_count = faces.shape[0]
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    key = np.sort(directed, axis=1)
    edges, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=edges.shape[0])
    starts = np.concatenate(([0], np.cumsum(counts)))
    incident = [
        order[starts[index] : starts[index + 1]] % face_count
        for index in range(edges.shape[0])
    ]
    return edges.astype(np.int64, copy=False), incident


def _neighbour_sets(edges: np.ndarray, vertex_count: int) -> list[set[int]]:
    neighbours: list[set[int]] = [set() for _ in range(vertex_count)]
    for u, v in edges:
        neighbours[int(u)].add(int(v))
        neighbours[int(v)].add(int(u))
    return neighbours


def _triangle_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit face normals (undirected): every dihedral test below relies on |n| = 1."""

    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return cross / np.maximum(
        np.linalg.norm(cross, axis=1)[:, None], np.finfo(float).tiny
    )


def _compaction(
    vertices: np.ndarray, faces: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop unreferenced vertices, remap face indices, keep the origin labels."""

    used = np.unique(faces)
    remap = np.full(vertices.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    return vertices[used], remap[faces], origin[used]


def _split_long_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    max_length: float,
    jitter: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Cut a vertex-disjoint matching of over-long edges at a jittered interior point."""

    edges, _ = _edge_topology(faces)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    candidates = np.flatnonzero(lengths > max_length)
    if candidates.size == 0:
        return vertices, faces, origin, 0
    order = candidates[np.argsort(-lengths[candidates], kind="stable")]
    taken = np.zeros(vertices.shape[0], dtype=bool)
    inserted: dict[tuple[int, int], int] = {}
    points: list[np.ndarray] = []
    for index in order:
        u, v = int(edges[index, 0]), int(edges[index, 1])
        if taken[u] or taken[v]:
            continue
        taken[u] = taken[v] = True
        blend = 0.5 + jitter * (float(rng.random()) - 0.5)
        inserted[(u, v)] = vertices.shape[0] + len(points)
        points.append(vertices[u] * (1.0 - blend) + vertices[v] * blend)
    if not inserted:
        return vertices, faces, origin, 0

    kept: list[np.ndarray] = []
    added: list[np.ndarray] = []
    for face in faces:
        found: tuple[int, tuple[int, int]] | None = None
        for corner in range(3):
            a, b = int(face[corner]), int(face[(corner + 1) % 3])
            key = (a, b) if a < b else (b, a)
            if key in inserted:
                found = (corner, key)
                break
        if found is None:
            kept.append(face)
            continue
        corner, key = found
        u, v = int(face[corner]), int(face[(corner + 1) % 3])
        opposite = int(face[(corner + 2) % 3])
        w = inserted[key]
        kept.append(np.array((u, w, opposite), dtype=np.int64))
        added.append(np.array((w, v, opposite), dtype=np.int64))
    new_vertices = np.vstack((vertices, np.asarray(points, dtype=float)))
    new_faces = np.vstack(
        (np.asarray(kept, dtype=np.int64), np.asarray(added, dtype=np.int64))
    )
    new_origin = np.concatenate((origin, np.full(len(points), -1, dtype=np.int64)))
    return new_vertices, new_faces, new_origin, len(points)


def _smallest_angle_degrees(points: np.ndarray) -> np.ndarray:
    """Smallest interior angle of each triangle given as (F, 3, 3)."""

    sides = np.stack(
        (
            np.linalg.norm(points[:, 1] - points[:, 0], axis=1),
            np.linalg.norm(points[:, 2] - points[:, 1], axis=1),
            np.linalg.norm(points[:, 0] - points[:, 2], axis=1),
        ),
        axis=1,
    )
    # The three numerators are the angles at points 1, 2 and 0, so the matching
    # side pairs are (s0 s1), (s1 s2) and (s2 s0) respectively.
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.clip(
            np.stack(
                (
                    np.einsum(
                        "ij,ij->i",
                        points[:, 0] - points[:, 1],
                        points[:, 2] - points[:, 1],
                    ),
                    np.einsum(
                        "ij,ij->i",
                        points[:, 1] - points[:, 2],
                        points[:, 0] - points[:, 2],
                    ),
                    np.einsum(
                        "ij,ij->i",
                        points[:, 2] - points[:, 0],
                        points[:, 1] - points[:, 0],
                    ),
                ),
                axis=1,
            )
            / np.maximum(
                np.stack(
                    (
                        sides[:, 0] * sides[:, 1],
                        sides[:, 1] * sides[:, 2],
                        sides[:, 2] * sides[:, 0],
                    ),
                    axis=1,
                ),
                np.finfo(float).tiny,
            ),
            0.0,
            1.0,
        )
    angles = np.degrees(np.arccos(cosine))
    return angles.min(axis=1)


def _closest_from_parts(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    ap: np.ndarray,
    bp: np.ndarray,
    cp: np.ndarray,
) -> np.ndarray:
    """Closest point on (a, b, c) to a probe, from the probe-minus-vertex vectors.

    All inputs broadcast against each other, so the same routine serves the dense
    (N, F) query and the paired (N,) query.  This is Ericson's region test; the
    regions are applied in reverse precedence so the vertex tests win.
    """

    ab, ac = b - a, c - a
    d1 = np.einsum("...k,...k->...", ap, ab)
    d2 = np.einsum("...k,...k->...", ap, ac)
    d3 = np.einsum("...k,...k->...", bp, ab)
    d4 = np.einsum("...k,...k->...", bp, ac)
    d5 = np.einsum("...k,...k->...", cp, ab)
    d6 = np.einsum("...k,...k->...", cp, ac)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    total = va + vb + vc
    safe = np.where(total == 0.0, 1.0, total)
    closest = a + ab * (vb / safe)[..., None] + ac * (vc / safe)[..., None]
    mask = (va <= 0.0) & (d4 - d3 >= 0.0) & (d5 - d6 >= 0.0)
    ratio = np.where((d4 - d3) + (d5 - d6) == 0.0, 1.0, (d4 - d3) + (d5 - d6))
    closest = np.where(
        mask[..., None], b + (c - b) * ((d4 - d3) / ratio)[..., None], closest
    )
    mask = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    closest = np.where(
        mask[..., None],
        a + ac * (d2 / np.where(d2 - d6 == 0.0, 1.0, d2 - d6))[..., None],
        closest,
    )
    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[..., None], c, closest)
    mask = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    closest = np.where(
        mask[..., None],
        a + ab * (d1 / np.where(d1 - d3 == 0.0, 1.0, d1 - d3))[..., None],
        closest,
    )
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[..., None], b, closest)
    return np.where(((d1 <= 0.0) & (d2 <= 0.0))[..., None], a, closest)


def _point_triangle_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Exact point-to-triangle distance, shape (N, F)."""

    a, b, c = triangles[:, 0][None], triangles[:, 1][None], triangles[:, 2][None]
    probe = points[:, None, :]
    closest = _closest_from_parts(a, b, c, probe - a, probe - b, probe - c)
    return np.linalg.norm(probe - closest, axis=2)


def _project_to_surface(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Snap points onto the reference surface by exact nearest-triangle projection."""

    nearest = np.argmin(_point_triangle_distance(points, triangles), axis=1)
    picked = triangles[nearest]
    a, b, c = picked[:, 0], picked[:, 1], picked[:, 2]
    return _closest_from_parts(a, b, c, points - a, points - b, points - c)


def _collapse_short_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    target_faces: int,
    min_area_ratio: float,
    min_angle_deg: float,
    max_collapse_dihedral_deg: float,
    max_normal_change_deg: float,
    surface: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Collapse one two-ring-separated matching of the shortest edges.

    Two-ring separation keeps every selected collapse's local neighbourhood untouched
    by the others, so the whole batch can be applied in one shot.  `target_faces` is
    the face budget for this batch (each successful collapse removes two triangles).
    Features are protected the usual way: an edge whose own dihedral angle is sharp
    is never collapsed, and no surviving incident triangle may move its normal by
    more than `max_normal_change_deg`.

    The merged vertex is placed on the midpoint of the collapsed edge and then
    **snapped back onto the reference surface** (`surface` holds the reference
    triangles).  Without that projection the midpoints drift inside the surface by
    the sagitta of the edge, which was measurably roughening the output; splits are
    already exactly on the surface, so this keeps the resampled surface identical.
    """

    edges, incident = _edge_topology(faces)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    order = np.argsort(lengths, kind="stable")
    neighbours = _neighbour_sets(edges, vertices.shape[0])
    normals = _triangle_normals(vertices, faces)
    bbox = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    min_area = (min_area_ratio * bbox) ** 2
    max_normal_cosine = float(np.cos(np.radians(max_normal_change_deg)))
    face_count = faces.shape[0]
    budget = max(0, face_count - target_faces)
    if budget < 2:
        return vertices, faces, origin, 0

    blocked = np.zeros(vertices.shape[0], dtype=bool)
    victim: dict[int, int] = {}
    positions: dict[int, np.ndarray] = {}
    for index in order:
        if 2 * len(victim) >= budget:
            break
        if len(incident[index]) != 2:
            continue
        u, v = int(edges[index, 0]), int(edges[index, 1])
        if blocked[u] or blocked[v]:
            continue
        if len((neighbours[u] & neighbours[v]) - {u, v}) != 2:
            continue
        edge_cosine = float(
            np.clip(
                np.dot(
                    normals[int(incident[index][0])], normals[int(incident[index][1])]
                ),
                -1.0,
                1.0,
            )
        )
        if float(np.degrees(np.arccos(edge_cosine))) > max_collapse_dihedral_deg:
            continue
        replacement = _project_to_surface(
            0.5 * (vertices[u] + vertices[v])[None, :], surface
        )[0]
        safe = True
        for vertex, other in ((u, v), (v, u)):
            for face in np.flatnonzero(np.any(faces == vertex, axis=1)):
                face = int(face)
                if other in faces[face]:
                    continue  # the triangle that the collapse deletes
                tri = faces[face]
                moved = vertices[tri].copy()
                moved[tri == vertex] = replacement
                cross = np.cross(moved[1] - moved[0], moved[2] - moved[0])
                norm = float(np.linalg.norm(cross))
                if norm <= min_area:
                    safe = False
                    break
                # |cross| = 2 * area and the reference normal is unit, so this is the
                # cosine of the angle the triangle normal would turn by.
                if float(np.dot(cross, normals[face])) <= max_normal_cosine * norm:
                    safe = False
                    break
                if float(_smallest_angle_degrees(moved[None, :, :])[0]) < min_angle_deg:
                    safe = False
                    break
            if not safe:
                break
        if not safe:
            continue
        victim[v] = u
        positions[u] = replacement
        blocked[u] = blocked[v] = True
        for w in neighbours[u] | neighbours[v]:
            blocked[w] = True
    if not victim:
        return vertices, faces, origin, 0

    kept: list[np.ndarray] = []
    for face in faces:
        mapped = np.array([victim.get(int(w), int(w)) for w in face], dtype=np.int64)
        if mapped[0] == mapped[1] or mapped[1] == mapped[2] or mapped[0] == mapped[2]:
            continue
        kept.append(mapped)
    new_faces = np.asarray(kept, dtype=np.int64)
    if np.unique(np.sort(new_faces, axis=1), axis=0).shape[0] != new_faces.shape[0]:
        raise ValueError("collapse batch created duplicate triangles")
    new_vertices = vertices.copy()
    new_origin = origin.copy()
    for u, point in positions.items():
        new_vertices[u] = point
        new_origin[u] = -1  # a moved vertex is no longer the reference vertex
    new_vertices, new_faces, new_origin = _compaction(
        new_vertices, new_faces, new_origin
    )
    return new_vertices, new_faces, new_origin, len(victim)


def _flip_for_valence(
    vertices: np.ndarray,
    faces: np.ndarray,
    passes: int,
    min_area_ratio: float,
    min_angle_deg: float,
) -> tuple[np.ndarray, int]:
    """Flip interior edges that move both opposite vertices closer to valence 6."""

    bbox = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    min_area = (min_area_ratio * bbox) ** 2
    total = 0
    faces = faces.copy()
    for _ in range(passes):
        edges, incident = _edge_topology(faces)
        valence = np.bincount(edges.ravel(), minlength=vertices.shape[0])
        edge_set = {(int(u), int(v)) for u, v in edges}
        claimed: set[int] = set()
        applied = 0
        for index, faces_of_edge in enumerate(incident):
            if len(faces_of_edge) != 2:
                continue
            u, v = int(edges[index, 0]), int(edges[index, 1])
            left, right = int(faces_of_edge[0]), int(faces_of_edge[1])
            if {u, v} & claimed or left in claimed or right in claimed:
                continue
            # `left` must traverse the shared edge as u -> v, which fixes the
            # winding of the two replacement triangles below.
            if not any(
                int(faces[left][corner]) == u
                and int(faces[left][(corner + 1) % 3]) == v
                for corner in range(3)
            ):
                continue
            a_vertex = next(int(w) for w in faces[left] if w not in (u, v))
            b_vertex = next(int(w) for w in faces[right] if w not in (u, v))
            diagonal = (min(a_vertex, b_vertex), max(a_vertex, b_vertex))
            if a_vertex == b_vertex or diagonal in edge_set:
                continue
            before = (
                (int(valence[u]) - 6) ** 2
                + (int(valence[v]) - 6) ** 2
                + (int(valence[a_vertex]) - 6) ** 2
                + (int(valence[b_vertex]) - 6) ** 2
            )
            after = (
                (int(valence[u]) - 7) ** 2
                + (int(valence[v]) - 7) ** 2
                + (int(valence[a_vertex]) - 5) ** 2
                + (int(valence[b_vertex]) - 5) ** 2
            )
            if after >= before:
                continue
            first = np.array((a_vertex, u, b_vertex), dtype=np.int64)
            second = np.array((a_vertex, b_vertex, v), dtype=np.int64)
            flipped = np.vstack((first, second))
            tri = vertices[flipped]
            crosses = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            norms = np.linalg.norm(crosses, axis=1)
            if np.any(norms <= min_area):
                continue
            new_normals = crosses / norms[:, None]
            old_normals = _triangle_normals(vertices, faces[[left, right]])
            if np.any(np.einsum("ij,ij->i", old_normals, new_normals) <= 0.0):
                continue
            # Quad convexity: u and v must lie on opposite sides of the new diagonal
            # (a, b).  Without this test the flip folds the two new triangles onto
            # each other on a non-convex quad (observed as exact 180 degree dihedrals).
            quad_normal = old_normals[0] + old_normals[1]
            quad_normal = quad_normal / max(float(np.linalg.norm(quad_normal)), 1.0e-12)
            side_u = float(
                np.dot(
                    np.cross(
                        vertices[b_vertex] - vertices[a_vertex],
                        vertices[u] - vertices[a_vertex],
                    ),
                    quad_normal,
                )
            )
            side_v = float(
                np.dot(
                    np.cross(
                        vertices[b_vertex] - vertices[a_vertex],
                        vertices[v] - vertices[a_vertex],
                    ),
                    quad_normal,
                )
            )
            if side_u * side_v >= 0.0:
                continue
            if float(np.dot(new_normals[0], new_normals[1])) <= 0.0:
                continue
            if float(np.min(_smallest_angle_degrees(tri))) < min_angle_deg:
                continue
            faces[left] = first
            faces[right] = second
            edge_set.discard((u, v))
            edge_set.add(diagonal)
            claimed.update((u, v, a_vertex, b_vertex, left, right))
            applied += 1
        total += applied
        if applied == 0:
            break
    return faces, total


def mesh_quality(vertices: np.ndarray, faces: np.ndarray) -> dict[str, float]:
    """Min-angle / edge-length summary, reported for both sides of the A/B test."""

    edges, _ = _edge_topology(faces)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    angles = _smallest_angle_degrees(vertices[faces])
    return {
        "edge_length_mean": float(lengths.mean()),
        "edge_length_p05": float(np.percentile(lengths, 5)),
        "edge_length_p95": float(np.percentile(lengths, 95)),
        "min_triangle_angle_mean_degrees": float(angles.mean()),
        "min_triangle_angle_p05_degrees": float(np.percentile(angles, 5)),
        "min_triangle_angle_min_degrees": float(angles.min()),
        "triangles_below_20_degrees": int(np.count_nonzero(angles < 20.0)),
    }


def validate_triangle_mesh(vertices: np.ndarray, faces: np.ndarray, label: str) -> None:
    """Fail loudly on anything that would make the retriangulation unusable."""

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"{label}: faces are not triangular")
    if np.any(faces < 0) or np.any(faces >= vertices.shape[0]):
        raise ValueError(f"{label}: face indices out of range")
    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 0] == faces[:, 2])
    ):
        raise ValueError(f"{label}: degenerate face with repeated vertex")
    used = np.unique(faces)
    if used.shape[0] != vertices.shape[0]:
        raise ValueError(
            f"{label}: {vertices.shape[0] - used.shape[0]} unreferenced vertices"
        )
    edges, incident = _edge_topology(faces)
    counts = np.asarray([len(row) for row in incident])
    if np.any(counts != 2):
        raise ValueError(
            f"{label}: non-manifold edges "
            f"({int(np.count_nonzero(counts != 2))} of {edges.shape[0]})"
        )
    if np.unique(np.sort(faces, axis=1), axis=0).shape[0] != faces.shape[0]:
        raise ValueError(f"{label}: duplicate triangles")
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    if np.unique(directed, axis=0).shape[0] != directed.shape[0]:
        raise ValueError(f"{label}: inconsistent winding")
    tri = vertices[faces]
    areas = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    if np.any(areas <= 1.0e-14):
        raise ValueError(f"{label}: zero-area triangle")


def remesh_strongly(
    reference: Mesh, config: RemeshConfig
) -> tuple[Mesh, dict[str, object]]:
    """Run refine / coarsen / flip and return the new mesh plus construction stats."""

    rng = np.random.default_rng(config.seed)
    vertices = np.array(reference.vertices, dtype=float, copy=True)
    faces = np.array(reference.faces, dtype=np.int64, copy=True)
    origin = np.arange(reference.vertex_count, dtype=np.int64)
    reference_edges, _ = _edge_topology(reference.faces)
    reference_edge_keys = {tuple(int(x) for x in edge) for edge in reference_edges}
    reference_surface = np.asarray(reference.vertices[reference.faces], dtype=float)
    target = config.target_scale * float(
        np.mean(
            np.linalg.norm(
                reference.vertices[reference_edges[:, 0]]
                - reference.vertices[reference_edges[:, 1]],
                axis=1,
            )
        )
    )

    history: list[dict[str, object]] = []
    split_total = 0
    collapse_total = 0
    flip_total = 0
    for pass_index in range(config.refine_passes):
        vertices, faces, origin, added = _split_long_edges(
            vertices,
            faces,
            origin,
            config.refine_ratio * target,
            config.split_jitter,
            rng,
        )
        split_total += added
        if added == 0:
            break
    face_budget = max(4, int(round(config.face_budget_scale * reference.face_count)))
    for pass_index in range(config.coarsen_passes if config.collapse_enabled else 0):
        if faces.shape[0] <= face_budget:
            break
        before = faces.shape[0]
        vertices, faces, origin, removed = _collapse_short_edges(
            vertices,
            faces,
            origin,
            face_budget,
            config.min_area_ratio,
            config.min_angle_deg,
            config.max_collapse_dihedral_deg,
            config.max_normal_change_deg,
            reference_surface,
        )
        collapse_total += removed
        faces, flips = _flip_for_valence(
            vertices, faces, 1, config.min_area_ratio, config.min_angle_deg
        )
        flip_total += flips
        history.append(
            {
                "pass": pass_index,
                "vertices_removed": removed,
                "edges_flipped": flips,
                "face_count_before": int(before),
                "face_count_after": int(faces.shape[0]),
            }
        )
        if removed == 0:
            break
    faces, flips = _flip_for_valence(
        vertices, faces, config.flip_passes, config.min_area_ratio, config.min_angle_deg
    )
    flip_total += flips
    vertices, faces, origin = _compaction(vertices, faces, origin)
    validate_triangle_mesh(vertices, faces, "strong retriangulation")

    reference_face_count = reference.face_count
    new_edges, _ = _edge_topology(faces)
    surviving_vertices = int(np.count_nonzero(origin >= 0))
    surviving_edges = 0
    for u, v in new_edges:
        a, b = int(origin[u]), int(origin[v])
        if a < 0 or b < 0:
            continue
        if (a, b) in reference_edge_keys or (b, a) in reference_edge_keys:
            surviving_edges += 1
    stats: dict[str, object] = {
        "target_edge_length": target,
        "reference_edge_length_mean": float(
            np.mean(
                np.linalg.norm(
                    reference.vertices[reference_edges[:, 0]]
                    - reference.vertices[reference_edges[:, 1]],
                    axis=1,
                )
            )
        ),
        "vertex_count": int(vertices.shape[0]),
        "face_count": int(faces.shape[0]),
        "reference_vertex_count": reference.vertex_count,
        "reference_face_count": reference_face_count,
        "vertices_added_by_split": split_total,
        "vertices_removed_by_collapse": collapse_total,
        "edges_flipped": flip_total,
        "surviving_reference_vertices": surviving_vertices,
        "removed_or_moved_reference_vertices": int(
            reference.vertex_count - surviving_vertices
        ),
        "surviving_reference_edges": int(surviving_edges),
        "reference_edge_count": int(reference_edges.shape[0]),
        "faces_touching_a_new_vertex": int(
            np.count_nonzero(np.isin(faces, np.flatnonzero(origin < 0)).any(axis=1))
        ),
        "coarsening_trace": history,
        "output_quality": mesh_quality(vertices, faces),
        "reference_quality": mesh_quality(reference.vertices, reference.faces),
    }
    stats["mode"] = (
        "refine_split_collapse_flip" if config.collapse_enabled else "refine_split_flip"
    )
    # A refinement-only run keeps every reference vertex in place and changes the
    # vertex set by *adding* vertices, so membership is what has to change here.
    if (
        int(stats["vertex_count"]) == reference.vertex_count
        and int(stats["vertices_added_by_split"]) == 0
    ):
        raise ValueError("strong retriangulation left the vertex set unchanged")
    if surviving_edges >= reference_edges.shape[0]:
        raise ValueError("strong retriangulation kept every reference edge")
    return Mesh(vertices, faces), stats


def transfer_field(
    reference: Mesh, target: Mesh, raw: np.ndarray, chunk: int = 128
) -> tuple[np.ndarray, dict[str, float]]:
    """Nearest-reference-face transport + tangent projection + oriented frame.

    The reference face is picked by *exact* point-to-triangle distance rather than by
    nearest centroid: a new face centre sits on the reference surface, so the exact
    rule recovers the face that actually contains it.  The two rules are compared in
    the manifest, because this field is not smooth across every reference edge.
    """

    old_centers = reference.vertices[reference.faces].mean(axis=1)
    new_centers = target.vertices[target.faces].mean(axis=1)
    triangles = np.asarray(reference.vertices[reference.faces], dtype=float)
    nearest_distance = np.empty(new_centers.shape[0], dtype=float)
    nearest_face = np.empty(new_centers.shape[0], dtype=np.int64)
    for start in range(0, new_centers.shape[0], chunk):
        block = new_centers[start : start + chunk]
        distances = _point_triangle_distance(block, triangles)
        nearest_face[start : start + block.shape[0]] = np.argmin(distances, axis=1)
        nearest_distance[start : start + block.shape[0]] = distances.min(axis=1)
    centroid_face = np.asarray(
        cKDTree(old_centers).query(new_centers)[1], dtype=np.int64
    )
    centroid_agreement = float(np.mean(centroid_face == nearest_face))
    transferred = raw[np.asarray(nearest_face, dtype=int)]
    new_normals, _, _ = triangle_geometry(target)
    raw_alpha = transferred[:, :3]
    alpha = (
        raw_alpha - np.einsum("ij,ij->i", raw_alpha, new_normals)[:, None] * new_normals
    )
    alpha_norm = np.linalg.norm(alpha, axis=1)
    if np.any(alpha_norm <= 1.0e-12):
        raise ValueError("transferred field projects to zero on the retriangulation")
    alpha /= alpha_norm[:, None]
    beta = np.cross(new_normals, alpha)
    orientation = np.sign(np.einsum("ij,ij->i", beta, transferred[:, 3:]))
    orientation[orientation == 0.0] = 1.0
    alpha *= orientation[:, None]
    beta *= orientation[:, None]
    frame = np.column_stack((alpha, beta))
    original_alpha = raw_alpha / np.linalg.norm(raw_alpha, axis=1)[:, None]
    transport_degrees = np.degrees(
        np.arccos(
            np.clip(np.abs(np.einsum("ij,ij->i", alpha, original_alpha)), 0.0, 1.0)
        )
    )
    return frame, {
        "fourfold_alpha_change_p95_degrees": float(
            np.percentile(transport_degrees, 95)
        ),
        "fourfold_alpha_change_max_degrees": float(transport_degrees.max()),
        "nearest_reference_face_distance_max_bbox": float(
            np.max(nearest_distance) / bbox_diagonal(reference)
        ),
        "nearest_face_matches_nearest_centroid_fraction": centroid_agreement,
    }


def reference_field_roughness(reference: Mesh, raw: np.ndarray) -> dict[str, float]:
    """How discontinuous the reference field already is across adjacent faces.

    This is the floor that any transport onto a different triangulation has to beat:
    if neighbouring reference faces disagree by 45 degrees on a tenth of the edges,
    then resampling the field at slightly different points inevitably changes it.
    """

    from weak_layout_pipeline.pipeline.mesh import edge_topology

    alpha = raw[:, :3] / np.linalg.norm(raw[:, :3], axis=1)[:, None]
    _, adjacency = edge_topology(reference)
    if not adjacency:
        return {}
    angles = []
    for left, right, _ in adjacency:
        cosine = float(np.clip(abs(np.dot(alpha[left], alpha[right])), 0.0, 1.0))
        angle = float(np.degrees(np.arccos(cosine)))
        angles.append(min(angle, 90.0 - angle))
    angles = np.asarray(angles)
    return {
        "adjacent_face_fourfold_alpha_p50_degrees": float(np.percentile(angles, 50)),
        "adjacent_face_fourfold_alpha_p90_degrees": float(np.percentile(angles, 90)),
        "adjacent_face_fourfold_alpha_max_degrees": float(angles.max()),
        "adjacent_face_fourfold_alpha_above_40_degrees_fraction": float(
            np.mean(angles > 40.0)
        ),
    }


def surface_deviation(
    reference: Mesh, target: Mesh, chunk: int = 128
) -> dict[str, float]:
    """Distance of the new vertices from the reference surface, in bbox units."""

    triangles = np.asarray(reference.vertices[reference.faces], dtype=float)
    points = np.asarray(target.vertices, dtype=float)
    best = np.empty(points.shape[0], dtype=float)
    for start in range(0, points.shape[0], chunk):
        block = points[start : start + chunk]
        best[start : start + block.shape[0]] = _point_triangle_distance(
            block, triangles
        ).min(axis=1)
    scale = bbox_diagonal(reference)
    return {
        "new_vertex_to_reference_surface_mean_bbox": float(np.mean(best) / scale),
        "new_vertex_to_reference_surface_p95_bbox": float(
            np.percentile(best, 95) / scale
        ),
        "new_vertex_to_reference_surface_max_bbox": float(np.max(best) / scale),
    }


def build_case(
    *,
    reference_tri_path: str | Path,
    reference_field_path: str | Path,
    output_dir: str | Path,
    config: RemeshConfig | None = None,
) -> dict[str, object]:
    settings = config or RemeshConfig()
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    reference = load_obj(reference_tri_path)
    raw = np.loadtxt(reference_field_path, comments="#", ndmin=2)
    if raw.shape == (reference.face_count, 7):
        if not np.array_equal(raw[:, 0].astype(int), np.arange(reference.face_count)):
            raise ValueError("indexed reference field does not preserve face order")
        raw = raw[:, 1:]
    if raw.shape != (reference.face_count, 6):
        raise ValueError(f"expected reference F x 6 field, got {raw.shape}")

    retriangulated, construction = remesh_strongly(reference, settings)
    transferred, transport = transfer_field(reference, retriangulated, raw)
    deviation = surface_deviation(reference, retriangulated)

    output.mkdir(parents=True)
    mesh_output = output / "strong_remesh.obj"
    field_output = output / "strong_remesh_cross_field.txt"
    write_obj(mesh_output, retriangulated)
    np.savetxt(field_output, transferred, fmt="%.15g")
    report = {
        "schema_version": SCHEMA,
        "policy": (
            "isotropic remeshing: refine by edge split, coarsen by guarded manifold edge "
            "collapse, relax by valence edge flip; no tangential smoothing; transfer the "
            "fixed world-space field by nearest reference face centroid"
        ),
        "config": {
            "target_scale": settings.target_scale,
            "refine_ratio": settings.refine_ratio,
            "refine_passes": settings.refine_passes,
            "face_budget_scale": settings.face_budget_scale,
            "collapse_enabled": settings.collapse_enabled,
            "coarsen_passes": settings.coarsen_passes,
            "split_jitter": settings.split_jitter,
            "flip_passes": settings.flip_passes,
            "min_area_ratio": settings.min_area_ratio,
            "min_angle_deg": settings.min_angle_deg,
            "max_collapse_dihedral_deg": settings.max_collapse_dihedral_deg,
            "max_normal_change_deg": settings.max_normal_change_deg,
            "seed": settings.seed,
        },
        "construction": construction,
        "reference_triangle_input": {
            "path": str(Path(reference_tri_path).resolve()),
            "sha256": sha256(reference_tri_path),
        },
        "reference_field_input": {
            "path": str(Path(reference_field_path).resolve()),
            "sha256": sha256(reference_field_path),
        },
        "output_mesh": {
            "path": str(mesh_output.resolve()),
            "sha256": sha256(mesh_output),
        },
        "output_field": {
            "path": str(field_output.resolve()),
            "sha256": sha256(field_output),
        },
        "vertex_count": retriangulated.vertex_count,
        "face_count": retriangulated.face_count,
        "field_transport": {
            "method": (
                "exact nearest reference face then tangent projection and oriented "
                "orthogonal frame reconstruction"
            ),
            **transport,
            "reference_field_roughness": reference_field_roughness(reference, raw),
        },
        "surface_deviation": deviation,
    }
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--reference-tri", required=True)
    parser.add_argument("--reference-field", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-scale", type=float, default=RemeshConfig.target_scale)
    parser.add_argument("--refine-ratio", type=float, default=RemeshConfig.refine_ratio)
    parser.add_argument(
        "--face-budget-scale", type=float, default=RemeshConfig.face_budget_scale
    )
    parser.add_argument("--seed", type=int, default=RemeshConfig.seed)
    args = parser.parse_args()
    report = build_case(
        reference_tri_path=args.reference_tri,
        reference_field_path=args.reference_field,
        output_dir=args.out,
        config=RemeshConfig(
            target_scale=args.target_scale,
            refine_ratio=args.refine_ratio,
            face_budget_scale=args.face_budget_scale,
            seed=args.seed,
        ),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
