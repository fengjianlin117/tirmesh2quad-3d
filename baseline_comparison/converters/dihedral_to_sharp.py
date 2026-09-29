#!/usr/bin/env python3
"""Generate QuadWild's ``.sharp`` file from a dihedral-angle threshold.

Why this is needed at all: QuadWild only computes sharp features inside
``MeshPrepocess::BatchProcess``, and that call is skipped entirely when an
external ``.rosy`` is supplied (``quadwild/functions.cpp`` ``remeshAndField``:
``if (!parameters.hasField) { BatchProcess(...) } else { LoadField(...) }``).
``UpdateSharp`` is dead on that branch.  So a ``.rosy``-only run silently
degrades to an unfeatured cross-field layout -- and it loses not just interior
creases but also the "border edges are sharp" invariant that ``InitSharpFeatures``
would have installed.

Format, from ``components/field_computation/triangle_mesh_type.h:367-384``
(``LoadSharpFeatures``), whose ``assert``s are live in the CLI build:

* line 1  : ``N``, the number of sharp edges
* then    : ``N`` lines of ``type,faceIdx,edgeIdx`` -- **comma separated**
* ``type``    : 0 = concave, 1 = convex (asserted to be one of the two)
* ``faceIdx`` : face index, asserted ``< face.size()``
* ``edgeIdx`` : local edge index in ``{0,1,2}`` (asserted); vcg convention is
  edge ``j`` between ``V(j)`` and ``V(j+1)``

Two things worth knowing:

* **Pass this file on the command line**, not just written next to the mesh.
  ``FieldTriMesh::LoadSharpFeatures`` mirrors every entry to the opposite
  half-edge for you (lines 386-393); the tracer's own reader
  (``tracing/mesh_type.h:455-478``) does *not* mirror, so entries reaching it
  must already be paired.  Going through the command line gets that for free.
  This writer therefore emits each edge **once**.
* The concavity column is parsed but the tracer ignores it -- convex/concave is
  re-derived geometrically at runtime.  We still emit it, because the loader
  asserts on it.

Usage::

    python dihedral_to_sharp.py --mesh model.obj --out model.sharp [--threshold 35]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from field6_to_rosy import face_normals, read_obj_vertices_faces

# QuadWild's own default (``basic_setup.txt``: ``sharp_feature_thr 35``).
# Keeping the same number makes this arm comparable with a stock QuadWild run.
DEFAULT_THRESHOLD_DEGREES = 35.0


def edge_faces(faces: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Map each undirected edge to its (face, local edge index) incidences.

    vcg convention: local edge ``j`` of a triangle runs from ``V(j)`` to
    ``V(j+1 mod 3)``.
    """
    incidences: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for face_id, corners in enumerate(faces):
        for j in range(3):
            a, b = int(corners[j]), int(corners[(j + 1) % 3])
            incidences[(min(a, b), max(a, b))].append((face_id, j))
    return incidences


def classify(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, incidences):
    """Yield one sharp-edge record per edge above the threshold.

    Convexity: take the vertex of the neighbouring face opposite the shared
    edge.  On a convex ridge (a cube edge) that vertex sits *below* this face's
    plane, so ``dot(normal, opposite - corner) < 0``.
    """
    for (a, b), incident in incidences.items():
        if len(incident) != 2:
            continue  # border or non-manifold: handled separately below
        (face_a, edge_a), (face_b, _) = incident
        cosine = float(np.clip(np.dot(normals[face_a], normals[face_b]), -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cosine)))
        opposite = next(int(v) for v in faces[face_b] if int(v) not in (a, b))
        height = float(np.dot(normals[face_a], vertices[opposite] - vertices[a]))
        yield face_a, edge_a, angle, 1 if height < 0.0 else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, type=Path, help="source triangle OBJ")
    parser.add_argument("--out", required=True, type=Path, help="destination .sharp file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD_DEGREES,
        help=f"angle between face normals, in degrees (default {DEFAULT_THRESHOLD_DEGREES})",
    )
    args = parser.parse_args(argv)

    vertices, faces = read_obj_vertices_faces(args.mesh)
    normals = face_normals(vertices, faces)
    incidences = edge_faces(faces)

    sharp: list[tuple[int, int, float, int]] = []
    for face_id, edge_id, angle, kind in classify(vertices, faces, normals, incidences):
        if angle >= args.threshold:
            sharp.append((face_id, edge_id, angle, kind))
    sharp.sort()

    # Border/non-manifold edges: ``InitSharpFeatures`` would have marked these
    # sharp by default, and that path is skipped on the external-field branch.
    # The closed meshes in this comparison have none, but leaving them out would
    # silently change behaviour on an open mesh.
    border = [
        (face_id, edge_id)
        for (a, b), incident in incidences.items()
        if len(incident) == 1
        for face_id, edge_id in incident
    ]
    border.sort()

    with args.out.open("w", encoding="utf-8") as stream:
        stream.write(f"{len(sharp) + len(border)}\n")
        for face_id, edge_id, _angle, kind in sharp:
            stream.write(f"{kind},{face_id},{edge_id}\n")
        for face_id, edge_id in border:
            stream.write(f"1,{face_id},{edge_id}\n")

    convex = sum(1 for *_rest, kind in sharp if kind == 1)
    print(
        f"{args.mesh.name}: {len(faces)} faces, {len(incidences)} edges -> "
        f"{len(sharp)} sharp at >= {args.threshold:g} deg "
        f"({convex} convex, {len(sharp) - convex} concave)"
        + (f", plus {len(border)} border half-edges" if border else "")
        + f" -> {args.out}"
    )
    if not sharp and not border:
        print(
            "NOTE: no sharp edges found; tracing will run without feature constraints",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
