#!/usr/bin/env python3
"""3D-aware quality report for triangle-input / quad-output meshes.

Metrics here target the 3D backend where the existing evaluator (XY projection)
is not a faithful shape-quality oracle:

  - quad planarity relative to a centroid-aligned Newell plane and mean edge
  - 3D scaled Jacobian
  - sharp feature edge detection and quad-edge alignment
  - manifold / boundary topology
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_obj(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f":
                idx = [int(p.split("/")[0]) - 1 for p in parts[1:] if p]
                if len(idx) >= 3:
                    faces.append(idx)
    V = np.asarray(vertices, dtype=np.float64)
    return V, faces


def edge_map(faces: list[list[int]]) -> dict[tuple[int, int], list[int]]:
    out: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, fc in enumerate(faces):
        n = len(fc)
        for j in range(n):
            a, b = fc[j], fc[(j + 1) % n]
            if a > b:
                a, b = b, a
            out[(a, b)].append(fi)
    return out


def topology_report(
    vertices: np.ndarray,
    faces: list[list[int]],
) -> dict[str, int | bool | list[list[int]]]:
    ef = edge_map(faces)
    boundary_edges: list[tuple[int, int]] = []
    non_manifold_edges: list[tuple[int, int]] = []
    for edge, fids in ef.items():
        if len(fids) == 1:
            boundary_edges.append(edge)
        elif len(fids) > 2:
            non_manifold_edges.append(edge)

    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in boundary_edges:
        adj[u].append(v)
        adj[v].append(u)
    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        cur = start
        while True:
            nbrs = [n for n in adj[cur] if n not in visited]
            if not nbrs:
                break
            nxt = nbrs[0]
            loop.append(nxt)
            visited.add(nxt)
            cur = nxt
            if cur == start:
                break
        if len(loop) > 2:
            loops.append(loop)

    return {
        "boundary_edge_count": len(boundary_edges),
        "non_manifold_edge_count": len(non_manifold_edges),
        "boundary_loop_count": len(loops),
        "hole_count": max(0, len(loops) - 1),
        "closed": len(boundary_edges) == 0,
        "loops": loops,
    }


def triangle_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    pts = vertices[faces]
    n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    norms = np.linalg.norm(n, axis=1)
    norms[norms == 0] = 1.0
    return n / norms[:, None]


def sharp_feature_edges(
    vertices: np.ndarray,
    faces: np.ndarray,
    angle_deg: float,
) -> list[tuple[int, int]]:
    """Dihedral feature detection matching libigl's sharp_edges convention."""
    tri = np.asarray(faces, dtype=np.int64)
    normals = triangle_normals(vertices, tri)
    ef: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    for fi, fc in enumerate(tri):
        for k in range(3):
            a, b = int(fc[k]), int(fc[(k + 1) % 3])
            u, v = (a, b) if a < b else (b, a)
            ef[(u, v)].append((fi, k, a, b))

    threshold = math.radians(angle_deg)
    out: list[tuple[int, int]] = []
    for (u, v), sides in ef.items():
        if len(sides) < 2:
            continue
        f0, _, a0, b0 = sides[0]
        f1, _, _, _ = sides[1]
        ev = vertices[v] - vertices[u]
        ev /= np.linalg.norm(ev)
        n0, n1 = normals[f0], normals[f1]
        angle = abs(math.atan2(np.dot(np.cross(n0, n1), ev), np.dot(n0, n1)))
        if angle > threshold:
            out.append((u, v))
    return out


def quad_metrics(
    vertices: np.ndarray,
    quads: np.ndarray,
) -> dict[str, float | int]:
    if len(quads) == 0:
        return {}

    pts = vertices[quads]
    edges = np.diff(np.concatenate([pts, pts[:, :1]], axis=1), axis=1)
    edge_lengths = np.linalg.norm(edges, axis=2)
    mean_edge = float(edge_lengths.mean())

    # Planarity: maximum vertex distance to the centroid-aligned Newell
    # plane, normalized by the quad's mean edge length. This definition is
    # order-independent and matches the repository's structural evaluator.
    dists = []
    for q in pts:
        normal = np.sum(np.cross(q, np.roll(q, -1, axis=0)), axis=0)
        normal_norm = np.linalg.norm(normal)
        if normal_norm < 1e-14:
            dists.append(float("inf"))
            continue
        normal /= normal_norm
        centered = q - np.mean(q, axis=0)
        dists.append(float(np.max(np.abs(centered @ normal))))
    dists = np.asarray(dists)
    planarity = dists / max(mean_edge, 1e-14)

    # 3D scaled Jacobian: signed sine of each corner angle against the
    # intrinsic Newell normal, bounded to [-1, 1].
    sj_min = np.empty(len(quads))
    for qi, q in enumerate(pts):
        normal = np.sum(np.cross(q, np.roll(q, -1, axis=0)), axis=0)
        nlen = np.linalg.norm(normal)
        if nlen < 1e-14:
            sj_min[qi] = 0.0
            continue
        normal /= nlen
        vals = []
        for i in range(4):
            e1 = q[(i + 1) % 4] - q[i]
            e2 = q[(i - 1) % 4] - q[i]
            l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
            if l1 * l2 < 1e-14:
                vals.append(0.0)
            else:
                vals.append(np.dot(np.cross(e1, e2), normal) / (l1 * l2))
        sj_min[qi] = min(vals)
    sj_min = np.clip(sj_min, -1.0, 1.0)

    return {
        "quad_count": int(len(quads)),
        "mean_edge_length": float(mean_edge),
        "planarity_mean": float(np.mean(planarity)),
        "planarity_p95": float(np.percentile(planarity, 95)),
        "planarity_max": float(np.max(planarity)),
        "planarity_gt_0_05_count": int(np.count_nonzero(planarity > 0.05)),
        "planarity_gt_0_05_ratio": float(np.mean(planarity > 0.05)),
        "sj_min": float(np.min(sj_min)),
        "sj_mean": float(np.mean(sj_min)),
        "sj_median": float(np.median(sj_min)),
        "sj_gt_0_25_count": int(np.count_nonzero(sj_min > 0.25)),
        "sj_gt_0_25_ratio": float(np.mean(sj_min > 0.25)),
        "sj_le_0_count": int(np.count_nonzero(sj_min <= 0.0)),
        "sj_le_0_25_count": int(np.count_nonzero(sj_min <= 0.25)),
    }


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-20:
        return float(np.linalg.norm(p - a))
    t = np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def point_triangle_distance(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> float:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(p - a))

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(p - b))

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(p - c))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / (d1 - d3)
        return float(np.linalg.norm(p - (a + t * ab)))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / (d2 - d6)
        return float(np.linalg.norm(p - (a + t * ac)))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + t * (c - b))))

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    closest = a + ab * v + ac * w
    return float(np.linalg.norm(p - closest))


def surface_deviation(
    input_vertices: np.ndarray,
    input_triangles: np.ndarray,
    output_vertices: np.ndarray,
) -> dict[str, float | int]:
    if len(output_vertices) == 0 or len(input_triangles) == 0:
        return {}
    tri_pts = input_vertices[input_triangles]
    dists = np.empty(len(output_vertices))
    for i, p in enumerate(output_vertices):
        best = float("inf")
        for a, b, c in tri_pts:
            d = point_triangle_distance(p, a, b, c)
            if d < best:
                best = d
        dists[i] = best
    bbox = float(np.max(np.ptp(input_vertices, axis=0)))
    return {
        "surface_deviation_mean": float(np.mean(dists)),
        "surface_deviation_p95": float(np.percentile(dists, 95)),
        "surface_deviation_max": float(np.max(dists)),
        "surface_deviation_relative_max": float(np.max(dists) / max(bbox, 1e-12)),
        "surface_deviation_vertex_count": int(len(dists)),
    }


def feature_alignment(
    input_vertices: np.ndarray,
    input_triangles: np.ndarray,
    output_vertices: np.ndarray,
    output_quads: np.ndarray,
    feature_angle_deg: float,
    angle_tolerance_deg: float = 8.0,
) -> dict[str, float | int]:
    features = sharp_feature_edges(input_vertices, input_triangles, feature_angle_deg)
    if not features:
        return {
            "feature_edge_count": 0,
            "feature_aligned_count": 0,
            "feature_aligned_ratio": 1.0,
            "matched_quad_edge_count": 0,
        }

    bbox = float(np.max(np.ptp(input_vertices, axis=0)))
    qpts = output_vertices[output_quads]
    quad_edges: list[tuple[np.ndarray, np.ndarray]] = []
    for q in qpts:
        for i in range(4):
            quad_edges.append((q[i], q[(i + 1) % 4]))

    aligned = 0
    matched_edges = 0
    for u, v in features:
        a = input_vertices[u]
        b = input_vertices[v]
        feat_len = float(np.linalg.norm(b - a))
        if feat_len < 1e-12:
            continue
        feat_dir = (b - a) / feat_len
        best_dist = float("inf")
        best_angle = 180.0
        for c, d in quad_edges:
            qdir = d - c
            qlen = float(np.linalg.norm(qdir))
            if qlen < 1e-12:
                continue
            qdir /= qlen
            dot = abs(float(np.dot(qdir, feat_dir)))
            ang = math.degrees(math.acos(min(1.0, max(-1.0, dot))))
            mid = (c + d) * 0.5
            dist = point_segment_distance(mid, a, b)
            if dist < best_dist:
                best_dist = dist
                best_angle = ang
        mean_edge = 0.0
        if len(output_quads):
            sample = output_quads[:200]
            mean_edge = float(np.mean([
                np.linalg.norm(output_vertices[f[0]] - output_vertices[f[1]]) for f in sample
            ]))
        tol = max(0.005 * bbox, 0.05 * mean_edge)
        if best_dist <= tol and best_angle <= angle_tolerance_deg:
            aligned += 1
            matched_edges += 1

    return {
        "feature_edge_count": len(features),
        "feature_aligned_count": aligned,
        "feature_aligned_ratio": aligned / len(features),
        "matched_quad_edge_count": matched_edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_obj")
    parser.add_argument("quad_obj")
    parser.add_argument("output_json")
    parser.add_argument("--feature-angle", type=float, default=30.0)
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="skip surface deviation and feature matching for large meshes",
    )
    args = parser.parse_args()

    Vin, fin = load_obj(args.input_obj)
    Vq, fq = load_obj(args.quad_obj)

    in_tri = np.asarray([f for f in fin if len(f) == 3], dtype=np.int64)
    quads = np.asarray([f for f in fq if len(f) == 4], dtype=np.int64)
    triangles = np.asarray([f for f in fq if len(f) == 3], dtype=np.int64)

    topo = topology_report(Vq, fq)
    qm = quad_metrics(Vq, quads)
    if args.skip_slow:
        feature_count = len(sharp_feature_edges(Vin, in_tri, args.feature_angle))
        fa = {
            "feature_edge_count": feature_count,
            "feature_aligned_count": None,
            "feature_aligned_ratio": None,
            "matched_quad_edge_count": None,
        }
        surf = {}
    else:
        fa = feature_alignment(Vin, in_tri, Vq, quads, args.feature_angle)
        surf = surface_deviation(Vin, in_tri, Vq)

    # Count exact duplicate output positions (cut seams remain duplicated).
    tol = 1e-9 * max(1.0, float(np.max(np.ptp(Vq, axis=0))))
    if len(Vq) > 2000:
        from scipy.spatial import cKDTree

        pairs = cKDTree(Vq).query_pairs(tol, output_type="ndarray")
        dup_count = int(len(pairs))
    else:
        dup_count = 0
        seen: set[int] = set()
        for i in range(len(Vq)):
            if i in seen:
                continue
            for j in range(i + 1, len(Vq)):
                if j in seen:
                    continue
                if np.linalg.norm(Vq[i] - Vq[j]) <= tol:
                    dup_count += 1
                    seen.add(j)

    report = {
        "input_vertices": int(len(Vin)),
        "input_triangles": int(len(in_tri)),
        "output_vertices": int(len(Vq)),
        "output_faces": int(len(fq)),
        "output_quad_count": int(len(quads)),
        "output_triangle_count": int(len(triangles)),
        "output_all_quads": len(triangles) == 0,
        "topology": topo,
        "exact_duplicate_vertex_count": dup_count,
        "feature": fa,
        "surface": surf,
        "quality": qm,
    }

    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Input: {len(Vin)}V {len(in_tri)}F")
    print(f"Output: {len(Vq)}V {len(quads)}Q {len(triangles)}T")
    print(f"Topology: boundaries={topo['boundary_edge_count']} "
          f"nonmanifold={topo['non_manifold_edge_count']} closed={topo['closed']}")
    if qm:
        print(f"Planarity: mean={qm['planarity_mean']:.4f} "
              f"p95={qm['planarity_p95']:.4f} max={qm['planarity_max']:.4f} "
              f">5%={qm['planarity_gt_0_05_count']}/{qm['quad_count']}")
        print(f"SJ: min={qm['sj_min']:.4f} mean={qm['sj_mean']:.4f} "
              f"<=0.25={qm['sj_le_0_25_count']}")
    if fa.get("feature_aligned_ratio") is None:
        print(f"Features: {fa['feature_edge_count']} (matching skipped)")
    else:
        print(f"Features: {fa['feature_edge_count']} aligned={fa['feature_aligned_count']} "
              f"({fa['feature_aligned_ratio']:.2%})")
    if surf:
        print(f"Surface deviation: mean={surf['surface_deviation_mean']:.2e} "
              f"max={surf['surface_deviation_max']:.2e}")
    print(f"Saved: {args.output_json}")


if __name__ == "__main__":
    main()
