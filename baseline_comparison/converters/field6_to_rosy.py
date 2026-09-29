#!/usr/bin/env python3
"""Convert a NeurCross F x 6 cross field into QuadWild's ``.rosy`` format.

QuadWild consumes **one vector per face** (PD1) in object coordinates and
recomputes PD2 as ``PD1 x faceNormal``.  It never reads a second vector, and
when it re-exports the field it writes PD1 only, at ``%f`` (six decimals).
So anything this writer emits beyond one in-plane unit vector per face is
either ignored or silently truncated -- see the contract below.

Contract, verified against quadwild sources rather than the README
(``quadwild/functions.cpp`` -> vcglib ``wrap/io_trimesh/import_field.h:222-246``
``Load4ROSY``):

* line 1        : face count as an integer.  ``assert(num == mesh.fn)`` and
                  ``NDEBUG`` is not defined by ``quadwild.pro``, so a mismatch
                  is a *live* abort, not a warning.
* line 2        : ``4`` -- the cross-field symmetry.  Also asserted.
* then          : one ``x y z`` triple per face, **exactly three floats**.
                  A fourth token desynchronises every later row.
* coordinates   : the mesh's own object/global frame, not a per-face 2D basis.
* length        : not required (QuadWild normalises on load), but we emit unit
                  vectors anyway so the file is self-describing.
* tangency      : **not enforced by QuadWild** -- PD1 is stored raw and never
                  projected onto the face plane.  A tilted input vector is
                  therefore silently kept.  We project onto the face plane
                  ourselves and report how much tilt we removed, because the
                  field otherwise means different things to the two backends
                  (our own MIQ adapter rejects non-tangent input outright).

The ``.rosy`` suffix is mandatory: ``quadwild.cpp`` only sets ``hasField``
when the argv string contains ``.rosy``, and ``LoadField`` only accepts a
path containing it.  A mis-named file makes QuadWild silently run its own
full remeshing + field computation instead.

Usage::

    python field6_to_rosy.py --mesh model.obj --field crossfield.txt --out model.rosy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# QuadWild mixes the field with the face normal; a tilt above this is reported
# as a warning rather than silently absorbed.
TILT_WARN_DEGREES = 1.0


def read_obj_vertices_faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an OBJ, returning (vertices, faces) as float64 / int64 arrays.

    Only ``v`` and ``f`` records are used.  Face records may carry ``v/vt/vn``
    triples; only the vertex index is kept.  OBJ indices are 1-based and may be
    negative (relative to the end), both of which are normalised here.
    """
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line or line[0] == "#":
                continue
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"{path}:{lineno}: malformed vertex record")
                vertices.append((float(fields[1]), float(fields[2]), float(fields[3])))
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError(
                        f"{path}:{lineno}: expected a triangle, got {len(fields) - 1} corners"
                    )
                corners = []
                for token in fields[1:]:
                    index = int(token.split("/")[0])
                    if index == 0:
                        raise ValueError(f"{path}:{lineno}: OBJ indices are 1-based")
                    corners.append(index - 1 if index > 0 else len(vertices) + index)
                faces.append((corners[0], corners[1], corners[2]))
    if not vertices or not faces:
        raise ValueError(f"{path}: no vertices or no triangles found")
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if face_array.min() < 0 or face_array.max() >= len(vertex_array):
        raise ValueError(f"{path}: face index out of range")
    return vertex_array, face_array


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals from the triangle cross product (right-hand rule)."""
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    degenerate = lengths <= 0.0
    if degenerate.any():
        raise ValueError(
            f"{int(degenerate.sum())} degenerate (zero-area) faces: normals undefined"
        )
    return normals / lengths[:, None]


def load_field6(path: Path, face_count: int) -> np.ndarray:
    """Load an F x 6 per-face frame field; one row per face, no index column."""
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for lineno, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped or stripped[0] == "#":
                continue
            tokens = stripped.split()
            if len(tokens) != 6:
                raise ValueError(
                    f"{path}:{lineno}: expected 6 columns (a_x a_y a_z b_x b_y b_z), "
                    f"got {len(tokens)}"
                )
            rows.append([float(token) for token in tokens])
    field = np.asarray(rows, dtype=np.float64)
    if len(field) != face_count:
        raise ValueError(
            f"{path}: has {len(field)} rows but the mesh has {face_count} faces; "
            "QuadWild asserts these are equal, so this is fatal"
        )
    if not np.isfinite(field).all():
        raise ValueError(f"{path}: contains non-finite values")
    return field


def project_to_plane(vector: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project each row onto the plane orthogonal to its normal, then normalise.

    Returns the projected unit vectors and the per-face tilt angle in degrees
    between the original and the projected direction.
    """
    tangent = vector - normal * np.einsum("ij,ij->i", vector, normal)[:, None]
    lengths = np.linalg.norm(tangent, axis=1)
    if (lengths <= 1e-12).any():
        raise ValueError(
            f"{int((lengths <= 1e-12).sum())} field vectors are parallel to their face "
            "normal, so they have no in-plane direction"
        )
    tangent = tangent / lengths[:, None]
    original = vector / np.maximum(np.linalg.norm(vector, axis=1), 1e-30)[:, None]
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", original, tangent), -1.0, 1.0)))
    return tangent, tilt


def write_rosy(path: Path, field: np.ndarray, normals: np.ndarray) -> dict[str, object]:
    """Write the ``.rosy`` file and return a summary of what was emitted."""
    if path.suffix != ".rosy":
        raise ValueError(
            f"output must end in .rosy (got {path.name!r}); QuadWild only enables its "
            "external-field path when the argument contains '.rosy' and would otherwise "
            "silently run its own remeshing instead"
        )
    alpha = field[:, 0:3]
    beta = field[:, 3:6]

    alpha_tangent, alpha_tilt = project_to_plane(alpha, normals)
    # The second vector is informational: QuadWild discards it and rebuilds
    # PD2 = PD1 x N.  Report the deviation so a malformed input is visible.
    beta_expected = np.cross(alpha_tangent, normals)
    beta_agreement = np.abs(np.einsum("ij,ij->i", beta_expected, beta / np.linalg.norm(beta, axis=1)[:, None]))

    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{len(alpha_tangent)}\n")
        stream.write("4\n")
        for row in alpha_tangent:
            stream.write(f"{row[0]:.9f} {row[1]:.9f} {row[2]:.9f}\n")
    return {
        "faces": int(len(alpha_tangent)),
        "alpha_tilt_degrees_max": float(alpha_tilt.max()),
        "alpha_tilt_degrees_mean": float(alpha_tilt.mean()),
        "beta_agreement_min": float(beta_agreement.min()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, type=Path, help="source triangle OBJ")
    parser.add_argument(
        "--field", required=True, type=Path, help="F x 6 cross field, one row per face"
    )
    parser.add_argument("--out", required=True, type=Path, help="destination .rosy file")
    args = parser.parse_args(argv)

    vertices, faces = read_obj_vertices_faces(args.mesh)
    normals = face_normals(vertices, faces)
    field = load_field6(args.field, len(faces))
    summary = write_rosy(args.out, field, normals)

    print(
        f"{args.mesh.name}: {len(faces)} faces -> {args.out}  "
        f"| alpha tilt max {summary['alpha_tilt_degrees_max']:.4f} deg "
        f"(mean {summary['alpha_tilt_degrees_mean']:.4f}), "
        f"beta agreement min {summary['beta_agreement_min']:.4f}"
    )
    if summary["alpha_tilt_degrees_max"] > TILT_WARN_DEGREES:
        print(
            f"WARNING: largest projection was {summary['alpha_tilt_degrees_max']:.3f} deg; "
            "QuadWild would have kept that tilt silently, our MIQ adapter would reject it",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
