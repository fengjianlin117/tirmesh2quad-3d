#!/usr/bin/env python3
"""Post-smooth a quad mesh to close the planarity gap vs QuadWild.

QuadWild's ILP + Laplacian smoothing explicitly pushes quads toward planar;
MIQ/QEx extracts vertices straight from the UV layout and never optimizes 3D
planarity, which is why Ours trails on ``planarity_p95`` even at matched density.

This script adds exactly that missing step, reusing the project's own
``SurfaceProjector`` (point -> source triangle closest point) so vertices stay
on the surface while a per-quad best-fit-plane term flattens each quad.

    E_Q  (per quad):  move each corner toward the quad's best-fit plane
    E_L  (umbrella):  weak neighbor averaging to keep the quad regular
    project:          snap back onto the source surface every iteration

A strength scan (--scan) finds the setting that minimizes planarity while
keeping scaled Jacobian from regressing, which is the honest trade-off.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE / ".." / "tirmesh2quad-3d"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "structural_graph") not in sys.path:
    sys.path.insert(0, str(REPO / "structural_graph"))

from weak_layout_pipeline.pipeline.mesh import (  # noqa: E402
    Mesh,
    SurfaceProjector,
    load_obj,
    unique_edges,
    write_obj,
)
from weak_layout_pipeline.pipeline import quad_quality  # noqa: E402


def neighbors_of(quad: Mesh) -> list[set[int]]:
    edges = unique_edges(quad)
    nbrs: list[set[int]] = [set() for _ in range(quad.vertex_count)]
    for u, v in edges:
        nbrs[int(u)].add(int(v))
        nbrs[int(v)].add(int(u))
    return nbrs


def smooth(quad: Mesh, source: Mesh, *, strength: float, umbrella: float,
           iterations: int, projector: SurfaceProjector) -> np.ndarray:
    vertices = quad.vertices.copy().astype(float)
    nbrs = neighbors_of(quad)
    faces = quad.faces
    for _ in range(iterations):
        sums = np.zeros_like(vertices)
        weights = np.zeros(len(vertices))
        # E_Q: best-fit plane target per quad (flattens planarity).
        for face in faces:
            ids = np.asarray(face, dtype=int)
            points = vertices[ids]
            center = points.mean(axis=0)
            _, _, vh = np.linalg.svd(points - center, full_matrices=False)
            normal = vh[-1]
            planar = points - np.outer((points - center) @ normal, normal)
            sums[ids] += strength * planar
            weights[ids] += strength
        # E_L: weak umbrella smoothing (keeps quads regular, no drift).
        for v, neigh in enumerate(nbrs):
            if neigh:
                sums[v] += umbrella * vertices[list(neigh)].mean(axis=0)
                weights[v] += umbrella
        selected = weights > 0
        vertices[selected] = (vertices[selected] + sums[selected]) / (
            1.0 + weights[selected, None]
        )
        vertices, _ = projector.project(vertices)
    return vertices


def metrics(vertices: np.ndarray, quad: Mesh, source: Mesh) -> dict:
    return quad_quality.quality_metrics(
        vertices, quad.faces, (source.vertices, source.faces)
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", required=True, type=Path)
    ap.add_argument("--quad", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--strength", type=float, default=0.2)
    ap.add_argument("--umbrella", type=float, default=0.02)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--scan", action="store_true",
                    help="scan strengths and print a trade-off table")
    args = ap.parse_args(argv)

    source = load_obj(args.mesh)
    quad = load_obj(args.quad, require_triangles=False)
    projector = SurfaceProjector(source)
    base = metrics(quad.vertices, quad, source)

    if args.scan:
        print("strength  plan_p95  plan_mean  sj_min  sj_mean")
        print(f"{'base':>8}  {base['planarity_p95']:.4f}  {base['planarity_mean']:.4f}  "
              f"{base['scaled_jacobian_min']:.4f}  {base['scaled_jacobian_mean']:.4f}")
        for s in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]:
            v = smooth(quad, source, strength=s, umbrella=args.umbrella,
                       iterations=args.iterations, projector=projector)
            m = metrics(v, quad, source)
            print(f"{s:>8.2f}  {m['planarity_p95']:.4f}  {m['planarity_mean']:.4f}  "
                  f"{m['scaled_jacobian_min']:.4f}  {m['scaled_jacobian_mean']:.4f}")
        return 0

    vertices = smooth(quad, source, strength=args.strength, umbrella=args.umbrella,
                      iterations=args.iterations, projector=projector)
    after = metrics(vertices, quad, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_obj(args.out, Mesh(vertices, quad.faces))
    report = {"strength": args.strength, "umbrella": args.umbrella,
              "iterations": args.iterations, "before": base, "after": after}
    (args.out.with_suffix(".smooth_report.json")).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
