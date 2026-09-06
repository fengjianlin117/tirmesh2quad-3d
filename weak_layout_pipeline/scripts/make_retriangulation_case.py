#!/usr/bin/env python3
"""Build a reproducible opposite-diagonal triangulation and transfer a fixed field."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    bbox_diagonal,
    canonical_edge,
    edge_topology,
    load_obj,
    triangle_geometry,
    write_obj,
)

MAX_RETRIANGULATION_DIHEDRAL_DEGREES = 5.0


def _flip_reference_edges(reference: Mesh) -> tuple[Mesh, dict[str, object]]:
    """Flip a deterministic matching of the lowest-dihedral internal edges."""

    incidents, adjacency = edge_topology(reference)
    normals, _, _ = triangle_geometry(reference)
    candidates = sorted(
        adjacency,
        key=lambda row: (
            float(
                np.arccos(np.clip(np.dot(normals[row[0]], normals[row[1]]), -1.0, 1.0))
            ),
            row[2],
        ),
    )
    faces = reference.faces.copy()
    claimed_faces: set[int] = set()
    new_diagonals: set[tuple[int, int]] = set()
    flipped_dihedrals: list[float] = []
    for left, right, shared in candidates:
        dihedral_degrees = float(
            np.degrees(
                np.arccos(np.clip(np.dot(normals[left], normals[right]), -1.0, 1.0))
            )
        )
        if dihedral_degrees > MAX_RETRIANGULATION_DIHEDRAL_DEGREES:
            continue
        if left in claimed_faces or right in claimed_faces:
            continue
        left_face = reference.faces[left]
        oriented: tuple[int, int] | None = None
        for corner in range(3):
            start = int(left_face[corner])
            end = int(left_face[(corner + 1) % 3])
            if canonical_edge(start, end) == shared:
                oriented = (start, end)
                break
        if oriented is None:
            continue
        u, v = oriented
        a = next(int(vertex) for vertex in left_face if int(vertex) not in shared)
        right_face = reference.faces[right]
        b = next(int(vertex) for vertex in right_face if int(vertex) not in shared)
        diagonal = canonical_edge(a, b)
        if diagonal in incidents or diagonal in new_diagonals or a == b:
            continue
        first = np.asarray((a, u, b), dtype=np.int64)
        second = np.asarray((a, b, v), dtype=np.int64)
        first_cross = np.cross(
            reference.vertices[first[1]] - reference.vertices[first[0]],
            reference.vertices[first[2]] - reference.vertices[first[0]],
        )
        second_cross = np.cross(
            reference.vertices[second[1]] - reference.vertices[second[0]],
            reference.vertices[second[2]] - reference.vertices[second[0]],
        )
        if (
            min(float(np.linalg.norm(first_cross)), float(np.linalg.norm(second_cross)))
            <= 1.0e-14
        ):
            continue
        reference_normal = normals[left] + normals[right]
        if (
            np.dot(first_cross, reference_normal) <= 0.0
            or np.dot(second_cross, reference_normal) <= 0.0
        ):
            continue
        faces[left] = first
        faces[right] = second
        claimed_faces.update((left, right))
        new_diagonals.add(diagonal)
        flipped_dihedrals.append(dihedral_degrees)
    if not new_diagonals:
        raise ValueError("reference mesh has no safe internal edge flip")
    return Mesh(reference.vertices.copy(), faces), {
        "source": "deterministic_lowest_dihedral_dual_matching",
        "flipped_edge_count": len(new_diagonals),
        "unchanged_face_count": reference.face_count - 2 * len(new_diagonals),
        "maximum_source_dihedral_degrees": MAX_RETRIANGULATION_DIHEDRAL_DEGREES,
        "flipped_dihedral_p95_degrees": float(np.percentile(flipped_dihedrals, 95)),
        "flipped_dihedral_max_degrees": float(max(flipped_dihedrals)),
    }


def build_case(
    *,
    quad_path: str | Path | None,
    reference_tri_path: str | Path,
    reference_field_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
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

    if quad_path is None:
        retriangulated, construction = _flip_reference_edges(reference)
        quad = None
    else:
        quad = load_obj(quad_path, require_triangles=False)
        if quad.faces.shape[1] != 4:
            raise ValueError("quad_path must contain only quads")
        if quad.vertices.shape != reference.vertices.shape or not np.allclose(
            quad.vertices, reference.vertices, atol=1.0e-12, rtol=0.0
        ):
            raise ValueError("quad and reference triangle meshes must share vertices")
        faces: list[tuple[int, int, int]] = []
        for a, b, c, d in quad.faces:
            faces.extend(((int(a), int(b), int(d)), (int(b), int(c), int(d))))
        retriangulated = Mesh(quad.vertices.copy(), np.asarray(faces, dtype=np.int64))
        construction = {
            "source": "flip_every_supplied_quad_diagonal",
            "flipped_edge_count": len(quad.faces),
            "unchanged_face_count": 0,
        }
    old_centers = reference.vertices[reference.faces].mean(axis=1)
    new_centers = retriangulated.vertices[retriangulated.faces].mean(axis=1)
    nearest_distance, nearest_face = cKDTree(old_centers).query(new_centers)
    transferred = raw[np.asarray(nearest_face, dtype=int)]
    new_normals, _, _ = triangle_geometry(retriangulated)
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
    transferred = np.column_stack((alpha, beta))
    original_alpha = raw_alpha / np.linalg.norm(raw_alpha, axis=1)[:, None]
    transport_degrees = np.degrees(
        np.arccos(
            np.clip(np.abs(np.einsum("ij,ij->i", alpha, original_alpha)), 0.0, 1.0)
        )
    )

    output.mkdir(parents=True)
    mesh_output = output / "opposite_diagonal.obj"
    field_output = output / "opposite_diagonal_cross_field.txt"
    write_obj(mesh_output, retriangulated)
    np.savetxt(field_output, transferred, fmt="%.15g")
    planarity_max: float | None = None
    if quad is not None:
        points = quad.vertices[quad.faces]
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1.0e-30)
        planarity = np.abs(np.einsum("ij,ij->i", points[:, 3] - points[:, 0], normal))
        planarity_max = float(planarity.max() / bbox_diagonal(quad))
    report = {
        "schema_version": "weak-layout.retriangulation-case.v1",
        "policy": (
            f"{construction['source']}; transfer the same fixed world-space field "
            "by nearest reference face centroid"
        ),
        "quad_input": (
            {
                "path": str(Path(quad_path).resolve()),
                "sha256": sha256(quad_path),
            }
            if quad_path is not None
            else None
        ),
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
        "nearest_reference_centroid_distance_max_bbox": float(
            np.max(nearest_distance) / bbox_diagonal(reference)
        ),
        "field_transport": {
            "method": "nearest reference face then tangent projection and oriented orthogonal frame reconstruction",
            "fourfold_alpha_change_p95_degrees": float(
                np.percentile(transport_degrees, 95)
            ),
            "fourfold_alpha_change_max_degrees": float(transport_degrees.max()),
        },
        "quad_support_planarity_max_bbox": planarity_max,
    }
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quad")
    parser.add_argument("--reference-tri", required=True)
    parser.add_argument("--reference-field", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = build_case(
        quad_path=args.quad,
        reference_tri_path=args.reference_tri,
        reference_field_path=args.reference_field,
        output_dir=args.out,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
