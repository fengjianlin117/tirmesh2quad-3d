#!/usr/bin/env python3
"""Convert a per-face PD1 direction file into QuadWild's ``.rosy`` format.

The NeurCross ``PD1.txt`` files shipped with the 12 B* meshes have four
columns per row: ``face_idx dirx diry dirz`` (a unit in-plane direction per
face).  QuadWild's ``.rosy`` wants no index column -- just ``x y z`` per face,
prefixed by two header lines (face count, then ``4``).

This is a strict subset of what ``field6_to_rosy.py`` does for the 6-column
fields: we read the OBJ for face count + normals, project each direction onto
its face plane (reporting any tilt), and emit the QuadWild contract.

Usage::

    python pd1_to_rosy.py --mesh model.obj --field PD1.txt --out model.rosy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Reuse the OBJ reader and helpers from the existing 6-column converter.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from field6_to_rosy import (  # noqa: E402
    read_obj_vertices_faces,
    face_normals,
    project_to_plane,
)


def load_pd1(path: Path, face_count: int) -> np.ndarray:
    """Load a ``face_idx dirx diry dirz`` per-face direction file.

    Returns an F x 3 array ordered by face index (the index column is dropped).
    """
    rows: dict[int, tuple[float, float, float]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for lineno, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped or stripped[0] == "#":
                continue
            tokens = stripped.split()
            if len(tokens) != 4:
                raise ValueError(
                    f"{path}:{lineno}: expected 4 columns (face_idx dx dy dz), "
                    f"got {len(tokens)}"
                )
            fidx = int(tokens[0])
            if fidx in rows:
                raise ValueError(f"{path}:{lineno}: duplicate face index {fidx}")
            rows[fidx] = (float(tokens[1]), float(tokens[2]), float(tokens[3]))

    if len(rows) != face_count:
        raise ValueError(
            f"{path}: has {len(rows)} directions but the mesh has {face_count} faces"
        )
    missing = sorted(set(range(face_count)) - set(rows.keys()))
    if missing:
        raise ValueError(f"{path}: missing face indices, e.g. {missing[:5]}")

    field = np.asarray([rows[i] for i in range(face_count)], dtype=np.float64)
    if not np.isfinite(field).all():
        raise ValueError(f"{path}: contains non-finite values")
    return field


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", required=True, type=Path)
    ap.add_argument("--field", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    vertices, faces = read_obj_vertices_faces(args.mesh)
    normals = face_normals(vertices, faces)
    field = load_pd1(args.field, len(faces))

    projected, tilt_deg = project_to_plane(field, normals)
    max_tilt = float(tilt_deg.max())
    if max_tilt > 1.0:
        print(
            f"WARNING: max tilt {max_tilt:.4f} deg exceeds 1 deg -- "
            f"the field may not be tangent",
            file=sys.stderr,
        )

    if args.out.suffix != ".rosy":
        raise ValueError("output must end in .rosy")
    with args.out.open("w", encoding="utf-8") as stream:
        stream.write(f"{len(projected)}\n")
        stream.write("4\n")
        for row in projected:
            stream.write(f"{row[0]:.9f} {row[1]:.9f} {row[2]:.9f}\n")

    print(
        f"{args.mesh}: {len(faces)} faces -> {args.out} | "
        f"tilt max {max_tilt:.4f} deg (mean {float(tilt_deg.mean()):.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
