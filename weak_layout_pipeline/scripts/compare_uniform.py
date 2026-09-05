#!/usr/bin/env python3
"""Compare frozen all-hard MIQ/QEx against rho=1 adaptive backend output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from weak_layout_pipeline.pipeline.evaluate import topology_metrics
from weak_layout_pipeline.pipeline.mesh import load_obj


def matrix(path: Path, header: bool = False) -> np.ndarray:
    return np.loadtxt(path, skiprows=1 if header else 0, ndmin=2)


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--legacy", type=Path, required=True); parser.add_argument("--adaptive", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); comparisons = {}
    for suffix, header in (("_mismatch.txt", False), ("_seams.txt", False), ("_singularities_detailed.txt", False), ("_fuv.txt", True), ("_uv.txt", True)):
        left = matrix(args.legacy / f"miq{suffix}", header); right = matrix(args.adaptive / f"miq{suffix}", header)
        comparisons[suffix] = {
            "same_shape": left.shape == right.shape,
            "exact": bool(left.shape == right.shape and np.array_equal(left, right)),
            "max_abs_difference": float(np.max(np.abs(left - right))) if left.shape == right.shape and left.size else None,
        }
    legacy_quad = load_obj(args.legacy / "quad.obj", require_triangles=False)
    adaptive_quad = load_obj(args.adaptive / "quad.obj", require_triangles=False)
    legacy_topology = topology_metrics(legacy_quad); adaptive_topology = topology_metrics(adaptive_quad)
    topology_keys = ("pure_quad", "closed", "connected", "edge_manifold", "vertex_manifold", "degenerate_faces", "duplicate_faces", "euler_characteristic", "quad_count", "vertex_count")
    density = np.loadtxt(args.adaptive.parent / "size_field/face_density.txt")
    nearest_distance, nearest_id = cKDTree(legacy_quad.vertices).query(adaptive_quad.vertices)
    canonical_legacy_faces = {tuple(sorted(map(int, face))) for face in legacy_quad.faces}
    canonical_mapped_faces = {tuple(sorted(int(nearest_id[index]) for index in face)) for face in adaptive_quad.faces}
    geometric_connectivity_exact = (
        len(set(map(int, nearest_id))) == adaptive_quad.vertex_count
        and canonical_legacy_faces == canonical_mapped_faces
    )
    payload = {
        "schema_version": "weak-layout.uniform-equivalence.v1",
        "density_exactly_one": bool(np.array_equal(density, np.ones_like(density))),
        "miq": comparisons,
        "qex": {
            "legacy_topology": {key: legacy_topology[key] for key in topology_keys},
            "adaptive_topology": {key: adaptive_topology[key] for key in topology_keys},
            "topology_exact": all(legacy_topology[key] == adaptive_topology[key] for key in topology_keys),
            "raw_index_connectivity_exact": bool(np.array_equal(legacy_quad.faces, adaptive_quad.faces)),
            "geometric_connectivity_exact": geometric_connectivity_exact,
            "vertex_nearest_max_distance": float(nearest_distance.max()),
        },
    }
    payload["passed"] = (
        payload["density_exactly_one"] and all(row["same_shape"] and row["max_abs_difference"] <= 1e-11 for row in comparisons.values())
        and payload["qex"]["topology_exact"] and payload["qex"]["geometric_connectivity_exact"]
        and payload["qex"]["vertex_nearest_max_distance"] <= 1e-10
    )
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
