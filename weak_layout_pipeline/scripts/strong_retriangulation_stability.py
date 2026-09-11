#!/usr/bin/env python3
"""强扰动重三角化下 atomic / macro 弧的稳定性复核（待办 §阶段1 验收项）。

`retriangulation_stability.py` 用的是对角翻转扰动（顶点集合不变），
本脚本换用 `make_strong_retriangulation_case.py` 的各向同性重网格化
（边分裂 + 边坍缩 + 边翻转，顶点集合与边集合都被改写），对 A（参考网格）
与 B（重三角化网格）各自跑 `generate_structural_graph`（同一 preset），
再各自聚合 macro arc，然后比较两边的稳定性。

指标（全部对 A 的弧点云做最近邻）：

1. **代理一致率**（`proxy_*`）：与 `retriangulation_stability.py` 完全同定义 ——
   对 B 的每条弧取所有边中点，看是否一致（邻近率 > 0.5 且众数占比 > 0.8）
   映射到 A 的同一条弧。它衡量的是"弧级别的身份是否保住"。
2. **空间距离**（`spatial_*`）：对 B 的每条弧，统计其边中点到 A **全部**弧点云的
   最近距离（中位数 / P95），反过来对 A 再做一次。它直接衡量"空间位置"，
   不依赖 ID 映射是否成立，是代理指标失配时的补充证据。
3. **互相匹配率**（`matched_*`）：B 弧 -> 众数 A 弧，且该 A 弧 -> 众数 B 弧
   必须互相成立，才算一对匹配。比代理指标更严。

用法（PYTHONPATH 含仓库根；cwd 为仓库根）：

    python -m weak_layout_pipeline.scripts.strong_retriangulation_stability
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "structural_graph"))

from weak_layout_pipeline.direction_field.adapter import (
    load_direction_field,
)  # noqa: E402
from weak_layout_pipeline.pipeline.generated import (
    generate_structural_graph,
)  # noqa: E402
from weak_layout_pipeline.pipeline.mesh import bbox_diagonal, load_obj  # noqa: E402
from weak_layout_pipeline.scripts.make_strong_retriangulation_case import (  # noqa: E402
    RemeshConfig,
    build_case,
)
from weak_layout_pipeline.structural_lines.macro_candidates import (  # noqa: E402
    MacroConfig,
    aggregate_macro_arcs,
)

DEFAULT_CASES = {
    "model4": (
        "/root/code/data/model4_tri.obj",
        "/root/code/eight_mesh_output/model4_tri/save_crossField/model4_tri_iter_9999.txt",
    ),
    "model_tri": (
        "/root/code/data/model_tri.obj",
        "/root/code/eight_mesh_output/model_tri/save_crossField/model_tri_iter_9999.txt",
    ),
}


def arc_points(mesh, arcs):
    """Edge midpoints of every arc plus the index of the arc that owns them."""

    points, owner = [], []
    vertices = np.asarray(mesh.vertices, dtype=float)
    for index, arc in enumerate(arcs):
        for edge in arc.get("mesh_edges", ()):
            u, v = int(edge[0]), int(edge[1])
            points.append(0.5 * (vertices[u] + vertices[v]))
            owner.append(index)
    if not points:
        return np.zeros((0, 3)), np.zeros(0, dtype=int)
    return np.asarray(points, dtype=float), np.asarray(owner, dtype=int)


def arc_edges(arcs):
    """The set of mesh edges an arc collection covers."""

    return {
        tuple(sorted((int(edge[0]), int(edge[1]))))
        for arc in arcs
        for edge in arc.get("mesh_edges", ())
    }


def _mode(values):
    if len(values) == 0:
        return -1, 0.0
    labels, counts = np.unique(values, return_counts=True)
    return int(labels[int(np.argmax(counts))]), float(counts.max() / len(values))


def proxy_metric(mesh_a, arcs_a, mesh_b, arcs_b, tol):
    """Faithful reproduction of the proxy from `retriangulation_stability.py`."""

    points_a, owner_a = arc_points(mesh_a, arcs_a)
    points_b, owner_b = arc_points(mesh_b, arcs_b)
    if len(points_a) == 0 or len(points_b) == 0:
        return None
    distance, index = cKDTree(points_a).query(points_b)
    near = distance <= tol
    consistent = used = 0
    for arc_index in range(len(arcs_b)):
        selected = owner_b == arc_index
        if not selected.any():
            continue
        used += 1
        _, share = _mode(owner_a[index[selected]])
        if near[selected].mean() > 0.5 and share > 0.8:
            consistent += 1
    return {
        "arc_count_b": int(used),
        "near_rate": float(near.mean()),
        "consistent_fraction": float(consistent / max(used, 1)),
        "median_nearest_distance_bbox": float(np.median(distance)),
    }


def _spatial(mesh, arcs_from, mesh_other, arcs_other, scale, tol):
    """Symmetric nearest-point distance and mutual-mode matching between two arc sets."""

    points_from, owner_from = arc_points(mesh, arcs_from)
    points_other, owner_other = arc_points(mesh_other, arcs_other)
    if len(points_from) == 0 or len(points_other) == 0:
        return None
    forward_distance, forward_index = cKDTree(points_other).query(points_from)
    _, backward_index = cKDTree(points_from).query(points_other)

    per_arc_median, per_arc_p95 = [], []
    mode_of_from: dict[int, int] = {}
    covered_from: set[int] = set()
    for arc_index in range(len(arcs_from)):
        selected = owner_from == arc_index
        if not selected.any():
            continue
        per_arc_median.append(float(np.median(forward_distance[selected]) / scale))
        per_arc_p95.append(float(np.percentile(forward_distance[selected], 95) / scale))
        mode_of_from[arc_index], _ = _mode(owner_other[forward_index[selected]])
        if forward_distance[selected].max() <= tol:
            covered_from.add(arc_index)
    mode_of_other: dict[int, int] = {}
    covered_other: set[int] = set()
    for arc_index in range(len(arcs_other)):
        selected = owner_other == arc_index
        if not selected.any():
            continue
        mode_of_other[arc_index], _ = _mode(owner_from[backward_index[selected]])
        back = backward_index[selected]
        if (
            np.linalg.norm(points_from[back] - points_other[selected], axis=1).max()
            <= tol
        ):
            covered_other.add(arc_index)
    mutual = 0
    for arc_index, partner in mode_of_from.items():
        if (
            partner in mode_of_other
            and mode_of_other[partner] == arc_index
            and arc_index in covered_from
            and partner in covered_other
        ):
            mutual += 1
    return {
        "arcs": int(len(per_arc_median)),
        "per_arc_median_distance_bbox": float(np.median(per_arc_median)),
        "per_arc_p95_distance_bbox": float(np.percentile(per_arc_p95, 95)),
        "worst_arc_median_distance_bbox": float(np.max(per_arc_median)),
        "mutual_match_fraction": float(mutual / max(len(per_arc_median), 1)),
    }


def build_graph(mesh_path, field_path, output_dir, preset):
    generation = generate_structural_graph(
        mesh_path=mesh_path,
        raw_field_path=field_path,
        output_dir=output_dir,
        geometry_preset=preset,
        arc_evidence_mode="per-arc-v2",
        preserve_mandatory=True,
    )
    return json.loads(Path(generation["sparse_graph"]).read_text(encoding="utf-8"))


def macro_graph(mesh_path, field_path, graph, config):
    mesh = load_obj(mesh_path)
    field = load_direction_field(mesh, field_path)
    return aggregate_macro_arcs(
        np.asarray(mesh.vertices, dtype=float),
        np.asarray(mesh.faces, dtype=np.int64),
        graph,
        field=field,
        config=config,
    )


def run_case(name, mode, mesh_path, field_path, workdir, preset, config, remesh):
    workdir = Path(workdir)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)

    case_dir = workdir / "case"
    manifest = build_case(
        reference_tri_path=mesh_path,
        reference_field_path=field_path,
        output_dir=case_dir,
        config=remesh,
    )
    strong_mesh = str(case_dir / "strong_remesh.obj")
    strong_field = str(case_dir / "strong_remesh_cross_field.txt")

    graph_a = build_graph(mesh_path, field_path, workdir / "graph_a", preset)
    graph_b = build_graph(strong_mesh, strong_field, workdir / "graph_b", preset)
    macro_a = macro_graph(mesh_path, field_path, graph_a, config)
    macro_b = macro_graph(strong_mesh, strong_field, graph_b, config)

    mesh_a = load_obj(mesh_path)
    mesh_b = load_obj(strong_mesh)
    scale = bbox_diagonal(mesh_a)
    tol = 0.05 * scale

    # Macro arcs are unions of atomic arcs, so both levels cover the same mesh
    # edges.  Recording that here keeps the "spatial position" half of the
    # acceptance criterion honestly testable: it can only differ through the
    # partition into arcs, never through the point set itself.
    coverage = {}
    for label, graph, macro in (("a", graph_a, macro_a), ("b", graph_b, macro_b)):
        atomic_edges = arc_edges(graph["arcs"])
        macro_edges = arc_edges(macro["arcs"])
        coverage[label] = {
            "atomic_edge_count": len(atomic_edges),
            "macro_edge_count": len(macro_edges),
            "macro_union_equals_atomic_union": macro_edges == atomic_edges,
            "edges_dropped_from_macro": len(atomic_edges - macro_edges),
        }
    result = {
        "reference": {"mesh": mesh_path, "field": field_path},
        "strong_retriangulation": manifest,
        "arc_edge_coverage": coverage,
        "faces": [mesh_a.face_count, mesh_b.face_count],
        "atomic": {
            "arc_counts": [len(graph_a["arcs"]), len(graph_b["arcs"])],
            "proxy": proxy_metric(
                mesh_a, graph_a["arcs"], mesh_b, graph_b["arcs"], tol
            ),
            "b_to_a": _spatial(
                mesh_b, graph_b["arcs"], mesh_a, graph_a["arcs"], scale, tol
            ),
            "a_to_b": _spatial(
                mesh_a, graph_a["arcs"], mesh_b, graph_b["arcs"], scale, tol
            ),
        },
        "macro": {
            "arc_counts": [macro_a["macro_arc_count"], macro_b["macro_arc_count"]],
            "proxy": proxy_metric(
                mesh_a, macro_a["arcs"], mesh_b, macro_b["arcs"], tol
            ),
            "b_to_a": _spatial(
                mesh_b, macro_b["arcs"], mesh_a, macro_a["arcs"], scale, tol
            ),
            "a_to_b": _spatial(
                mesh_a, macro_a["arcs"], mesh_b, macro_b["arcs"], scale, tol
            ),
        },
    }
    quality = manifest["construction"]["output_quality"]
    print(
        f"[{name}/{mode}] faces A={mesh_a.face_count} B={mesh_b.face_count} "
        f"(dev={manifest['surface_deviation']['new_vertex_to_reference_surface_max_bbox']:.1e}, "
        f"min_angle_p05={quality['min_triangle_angle_p05_degrees']:.1f}) | "
        f"atomic {len(graph_a['arcs'])}->{len(graph_b['arcs'])} "
        f"proxy={result['atomic']['proxy']['consistent_fraction']:.3f} | "
        f"macro {macro_a['macro_arc_count']}->{macro_b['macro_arc_count']} "
        f"proxy={result['macro']['proxy']['consistent_fraction']:.3f}"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="NAME=MESH,FIELD; defaults to model4 and model_tri",
    )
    parser.add_argument("--workdir", default="/tmp/strong_retriangulation")
    parser.add_argument(
        "--out",
        default=str(
            REPO.parent / "research_runs" / "pilot" / "strong_retriangulation.json"
        ),
    )
    parser.add_argument("--preset", default="permissive")
    parser.add_argument("--target-scale", type=float, default=RemeshConfig.target_scale)
    parser.add_argument(
        "--face-budget-scale", type=float, default=RemeshConfig.face_budget_scale
    )
    parser.add_argument(
        "--max-turn-deg",
        type=float,
        default=50.0,
        help="must match retriangulation_stability.py / 阶段1 报告 §7 (50 degrees)",
    )
    parser.add_argument("--candidate-cap", type=int, default=10**6)
    args = parser.parse_args()

    cases = {}
    if args.case:
        for entry in args.case:
            name, _, rest = entry.partition("=")
            mesh, _, field = rest.partition(",")
            cases[name] = (mesh, field)
    else:
        cases = dict(DEFAULT_CASES)

    modes = {
        "remesh": RemeshConfig(
            target_scale=args.target_scale,
            face_budget_scale=args.face_budget_scale,
            collapse_enabled=True,
        ),
        "refine": RemeshConfig(
            target_scale=args.target_scale,
            face_budget_scale=args.face_budget_scale,
            collapse_enabled=False,
        ),
    }
    config = MacroConfig(
        candidate_cap=args.candidate_cap, max_turn_deg=args.max_turn_deg
    )
    payload = {
        "schema_version": "weak-layout.strong-retriangulation-stability.v1",
        "metric_definition": {
            "proxy": (
                "for every arc of B, take all its mesh-edge midpoints, find the nearest "
                "A midpoint; the arc counts as consistently mapped when more than half "
                "of its points are within 0.05 * bbox diagonal and more than 80% of the "
                "owners of those nearest points are the same A arc"
            ),
            "spatial": (
                "per B arc, median / P95 distance from its edge midpoints to the nearest "
                "point of the whole A arc cloud, in bbox-diagonal units"
            ),
            "mutual": (
                "an arc pair counts as matched when each arc is the mode owner of the "
                "other's nearest-point cloud and both arc point sets are fully within "
                "the tolerance of the other arc"
            ),
            "tolerance": "0.05 * bbox diagonal of the reference mesh",
        },
        "modes": {
            "remesh": (
                "resolution-matched isotropic remeshing: jittered split, guarded manifold "
                "collapse with projection back onto the reference surface, valence flip"
            ),
            "refine": (
                "jittered split + valence flip only, no collapse: the surface is preserved "
                "exactly but the face count roughly quadruples, so A and B differ in "
                "resolution as well as in connectivity"
            ),
        },
        "preset": args.preset,
        "macro_config": {
            "max_turn_deg": config.max_turn_deg,
            "candidate_cap": config.candidate_cap,
        },
        "remesh_config": {name: mode.__dict__ for name, mode in modes.items()},
        "cases": {},
    }
    for name, (mesh_path, field_path) in cases.items():
        payload["cases"][name] = {}
        for mode, remesh in modes.items():
            payload["cases"][name][mode] = run_case(
                name,
                mode,
                mesh_path,
                field_path,
                Path(args.workdir) / name / mode,
                args.preset,
                config,
                remesh,
            )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
