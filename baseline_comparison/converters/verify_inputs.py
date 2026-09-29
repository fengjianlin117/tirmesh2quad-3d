#!/usr/bin/env python3
"""Check a (mesh, .rosy, .sharp) triple against QuadWild's actual parser rules.

Every rule below is enforced by ``assert`` or by an unchecked ``fscanf`` in
QuadWild, and the CLI build does **not** define ``NDEBUG`` -- so a violation is
either an abort or a silently desynchronised field.  Running this before a long
batch catches both without spending backend time.

Checks:

``.rosy``  (vcglib ``import_field.h:222-246``)
  * first token is an integer equal to the mesh's face count, and the second is
    ``4`` -- both asserted
  * exactly one ``x y z`` triple per face, and no extra token on any row
  * every vector is finite and non-zero (it is normalised on load)
  * every vector lies in its face's plane; QuadWild does *not* project, so a
    tilted vector is silently kept
  * the file name ends in ``.rosy`` -- otherwise QuadWild silently takes its
    own full remeshing path

``.sharp``  (``triangle_mesh_type.h:367-384``)
  * first token is the entry count
  * each row is three comma-separated integers: ``type,face,edge``
  * ``type`` in {0,1}; ``face`` in range; ``edge`` in {0,1,2} -- all asserted
  * the referenced edge is a real edge of that triangle and its dihedral angle
    actually reaches the requested threshold

Usage::

    python verify_inputs.py --mesh model.obj --rosy model.rosy [--sharp model.sharp]
                            [--threshold 35]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dihedral_to_sharp import edge_faces
from field6_to_rosy import face_normals, read_obj_vertices_faces

TANGENT_TOLERANCE = 1e-4  # |cos| between vector and face normal


def check_rosy(path: Path, normals: np.ndarray) -> list[str]:
    problems: list[str] = []
    if path.suffix != ".rosy":
        problems.append(f"{path.name}: name does not end in .rosy; QuadWild would ignore it")
    tokens: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            tokens.extend(line.split())
    if len(tokens) < 2:
        return problems + [f"{path}: too short to hold even the two header integers"]

    try:
        declared_faces = int(tokens[0])
        symmetry = int(tokens[1])
    except ValueError:
        return problems + [f"{path}: first two tokens must be integers"]

    if declared_faces != len(normals):
        problems.append(
            f"{path}: declares {declared_faces} faces, mesh has {len(normals)} "
            "(QuadWild asserts these are equal)"
        )
    if symmetry != 4:
        problems.append(f"{path}: symmetry is {symmetry}, QuadWild asserts 4")

    payload = tokens[2:]
    if len(payload) != 3 * declared_faces:
        problems.append(
            f"{path}: {len(payload)} numbers after the header, expected "
            f"{3 * declared_faces}; a stray token desynchronises every later row"
        )
        return problems

    vectors = np.asarray(payload, dtype=np.float64).reshape(declared_faces, 3)
    if not np.isfinite(vectors).all():
        problems.append(f"{path}: contains non-finite values")
        return problems

    lengths = np.linalg.norm(vectors, axis=1)
    if (lengths <= 1e-12).any():
        problems.append(f"{path}: {int((lengths <= 1e-12).sum())} zero-length vectors")

    usable = lengths > 1e-12
    if usable.any() and usable.sum() == len(normals):
        cosine = np.abs(np.einsum("ij,ij->i", vectors[usable], normals))
        worst = float(cosine.max())
        if worst > TANGENT_TOLERANCE:
            face = int(np.argmax(cosine))
            problems.append(
                f"{path}: face {face} vector is {np.degrees(np.arccos(min(worst, 1.0))):.3f} deg "
                "out of plane; QuadWild does not project and would keep the tilt"
            )
    return problems


def check_sharp(path: Path, vertices: np.ndarray, faces: np.ndarray,
                normals: np.ndarray, threshold: float) -> list[str]:
    problems: list[str] = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return [f"{path}: empty"]

    try:
        declared = int(lines[0])
    except ValueError:
        return [f"{path}: first line must be the entry count"]

    if declared != len(lines) - 1:
        problems.append(f"{path}: declares {declared} entries, has {len(lines) - 1}")
    if "," not in (lines[1] if len(lines) > 1 else ""):
        problems.append(
            f"{path}: rows must be comma-separated 'type,face,edge'; a space-separated file "
            "would make the loader read a single integer and fail its asserts"
        )

    incidences = edge_faces(faces)
    for offset, line in enumerate(lines[1:], start=2):
        parts = line.split(",")
        if len(parts) != 3:
            problems.append(f"{path}:{offset}: expected 3 comma-separated fields")
            continue
        try:
            kind, face_id, edge_id = (int(part) for part in parts)
        except ValueError:
            problems.append(f"{path}:{offset}: non-integer field")
            continue
        if kind not in (0, 1):
            problems.append(f"{path}:{offset}: type {kind} not in {{0,1}} (asserted)")
        if not 0 <= face_id < len(faces):
            problems.append(f"{path}:{offset}: face {face_id} out of range (asserted)")
            continue
        if not 0 <= edge_id < 3:
            problems.append(f"{path}:{offset}: edge {edge_id} not in {{0,1,2}} (asserted)")
            continue

        corners = faces[face_id]
        a, b = int(corners[edge_id]), int(corners[(edge_id + 1) % 3])
        incident = incidences.get((min(a, b), max(a, b)), [])
        if len(incident) != 2:
            continue  # border edge: written by design, no dihedral to check
        other_face = incident[0][0] if incident[1][0] == face_id else incident[1][0]
        cosine = float(np.clip(np.dot(normals[face_id], normals[other_face]), -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cosine)))
        if angle < threshold:
            problems.append(
                f"{path}:{offset}: face {face_id} edge {edge_id} dihedral is only "
                f"{angle:.2f} deg, below the {threshold:g} deg threshold"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--rosy", required=True, type=Path)
    parser.add_argument("--sharp", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=35.0)
    args = parser.parse_args(argv)

    vertices, faces = read_obj_vertices_faces(args.mesh)
    normals = face_normals(vertices, faces)

    problems = check_rosy(args.rosy, normals)
    if args.sharp is not None:
        problems += check_sharp(args.sharp, vertices, faces, normals, args.threshold)

    for problem in problems:
        print(f"FAIL  {problem}")
    if problems:
        print(f"\n{len(problems)} problem(s); QuadWild would abort or silently mis-read this input")
        return 1
    print(
        f"OK  {args.mesh.name}: {len(faces)} faces; "
        f"{args.rosy.name} matches the .rosy contract"
        + (f"; {args.sharp.name} matches the .sharp contract" if args.sharp else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
