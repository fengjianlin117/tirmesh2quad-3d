#!/usr/bin/env python3
"""Benchmark metrics enrichment: adds quantities used by TopGen/NeuFrameQ/SQuadGen
comparisons (singularity count I, chamfer distance CD, valence stats) on top of the
existing evaluate_3d JSON, so QuadWild-300 results can be compared on the same axes.

Usage:
    python3 bench_metrics.py input.obj quad.obj eval.json out.json \
        [--chamfer-samples 30000] [--seed 0]

Output = eval.json contents + "singularity" + "chamfer" sections.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_3d as ev3  # reuse load_obj/topology conventions


def valence_stats(vertices, faces):
    """Irregular (valence!=4) interior vertices of a closed all-quad mesh."""
    deg = defaultdict(set)
    for f in faces:
        n = len(f)
        for j in range(n):
            a, b = f[j], f[(j + 1) % n]
            if a != b:
                deg[a].add(b)
                deg[b].add(a)
    val = {v: len(s) for v, s in deg.items()}
    nv = len(vertices)
    irregular = {v: k for v, k in val.items() if k != 4}
    hist = defaultdict(int)
    for k in val.values():
        hist[k] += 1
    return {
        "n_vertices": int(nv),
        "n_regular_valence4": int(sum(1 for k in val.values() if k == 4)),
        "n_irregular": int(len(irregular)),          # I (TopGen/NeuFrameQ口径)
        "valence_histogram": {int(k): int(v) for k, v in sorted(hist.items())},
        "min_valence": int(min(val.values())) if val else None,
        "max_valence": int(max(val.values())) if val else None,
        "closed_all_quads_assumed": all(len(f) == 4 for f in faces) and len(faces) > 0,
    }


def triangulate_quads(V, quads):
    tris = []
    for q in quads:
        a, b, c, d = q
        tris.append((a, b, c))
        tris.append((a, c, d))
    return np.asarray(tris, dtype=np.int64)


def chamfer(input_vertices, input_tri, output_vertices, output_quads,
            n_samples=30000, seed=0):
    import trimesh
    import trimesh.sample as ts
    import trimesh.proximity as tp
    in_m = trimesh.Trimesh(vertices=np.asarray(input_vertices, np.float64),
                           faces=np.asarray(input_tri, np.int64), process=False)
    out_tris = triangulate_quads(output_vertices, output_quads)
    out_m = trimesh.Trimesh(vertices=np.asarray(output_vertices, np.float64),
                            faces=out_tris, process=False)
    rng = np.random.default_rng(seed)
    pa = ts.sample_surface(in_m, n_samples, seed=seed)[0]
    pb = ts.sample_surface(out_m, n_samples, seed=seed + 1)[0]
    d_ab = tp.closest_point(out_m, pa)[1]
    d_ba = tp.closest_point(in_m, pb)[1]
    mean = float(0.5 * (np.mean(d_ab) + np.mean(d_ba)))
    bbox = float(np.max(np.ptp(np.asarray(input_vertices), axis=0)))
    return {
        "chamfer_mean": mean,                      # mean of one-sided means (symmetric)
        "chamfer_sym_mean": float(np.mean(np.concatenate([d_ab, d_ba]))),
        "chamfer_max": float(np.max(np.concatenate([d_ab, d_ba]))),
        "chamfer_relative_mean": float(mean / max(bbox, 1e-12)),
        "n_samples": int(n_samples),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_obj")
    ap.add_argument("quad_obj")
    ap.add_argument("eval_json")
    ap.add_argument("out_json")
    ap.add_argument("--chamfer-samples", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    Vin, fin = ev3.load_obj(args.input_obj)
    Vq, fq = ev3.load_obj(args.quad_obj)
    in_tri = np.asarray([f for f in fin if len(f) == 3], dtype=np.int64)
    quads = [f for f in fq if len(f) == 4]

    out = {}
    if Path(args.eval_json).exists():
        out = json.load(open(args.eval_json))
    out["singularity"] = valence_stats(Vq, fq)
    if len(quads) and len(in_tri) and len(quads) < 2_000_000:
        out["chamfer"] = chamfer(Vin, in_tri, Vq, quads,
                                 n_samples=args.chamfer_samples, seed=args.seed)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out.get(k) for k in ("singularity", "chamfer")}, default=str))


if __name__ == "__main__":
    main()
