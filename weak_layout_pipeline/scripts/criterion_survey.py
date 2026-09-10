"""判据的跨网格统计复核（待办 §阶段6 的验证脚本）。

对每个网格：生成结构图 -> 取前 K 条最长弧 -> 跑 baseline + K 次单弧试跑，
统计 delta = sj_min(单弧) − sj_min(baseline)，按准入口径（min_margin）判退化。
用途：检验「判据的区分度」是否跨网格稳定，以及余量 0.01 是否仍在间隙里。
结论见 research_runs/pilot/判据跨网格复核.md。

用法（需 PYTHONPATH 含仓库根与 structural_graph）：
    python -m weak_layout_pipeline.scripts.criterion_survey
"""

import json, sys, shutil, math
from pathlib import Path
import numpy as np

sys.path.insert(0, "/root/code/tirmesh2quad-3d")
from weak_layout_pipeline.pipeline.mesh import load_obj, triangle_geometry
from weak_layout_pipeline.pipeline.attempts import run_attempt
from weak_layout_pipeline.pipeline.generated import generate_structural_graph
from weak_layout_pipeline.pipeline.miq_safe import affordable_pool_cap, MiqSafeConfig
from weak_layout_pipeline.direction_field.adapter import load_direction_field

OUT = Path("/tmp/crit_survey")
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
K = 12
MARGIN = MiqSafeConfig().oracle_admission.min_margin

MESHES = ["model4_tri", "model_tri6", "model_tri", "model2_tri", "model5_tri", "model7_tri"]
FIELD_DIR = {"model_tri": "model_tri", "model2_tri": "model2_tri", "model3_tri": "model3_tri",
             "model4_tri": "model4_tri", "model5_tri": "model5_tri",
             "model7_tri": "model_tri2_test", "model_tri6": "model_tri_test",
             "model8_tri": "model_tri3_test"}
GSIZE = {"model4_tri": 30.0, "model_tri6": 30.0, "model_tri": 40.0,
         "model2_tri": 40.0, "model5_tri": 40.0, "model7_tri": 40.0}

summary = []
for name in MESHES:
    mesh_p = f"/root/code/data/{name}.obj"
    fielddir = Path(f"/tmp/fields/{name}")
    if not (fielddir / "PD1.txt").is_file():
        print(f"[{name}] 无 PD1/PD2，跳过", flush=True)
        continue
    mesh = load_obj(mesh_p)
    field = load_direction_field(mesh, fielddir / "PD1.txt", fielddir / "PD2.txt")
    raw_field = (f"/root/code/eight_mesh_output/{FIELD_DIR[name]}/save_crossField/"
                 f"{FIELD_DIR[name]}_iter_9999.txt")
    try:
        gen = generate_structural_graph(
            mesh_path=mesh_p, raw_field_path=raw_field,
            output_dir=OUT / name / "graph", geometry_preset="permissive",
            arc_evidence_mode="per-arc-v2", preserve_mandatory=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] 图生成失败: {exc}", flush=True)
        continue
    graph = json.loads(Path(gen["sparse_graph"]).read_text())
    pool = sorted(
        (a for a in graph["arcs"] if a.get("mesh_edges")),
        key=lambda a: (-len(a["mesh_edges"]), -float(a.get("confidence", 0.0)), a["arc_id"]),
    )[:K]
    _, areas, _ = triangle_geometry(mesh)
    h0 = math.sqrt(float(areas.sum()) / float(GSIZE[name] ** 2))

    def trial(edges, tag):
        edges = [tuple(map(int, e)) for e in edges]
        sel = {
            "schema_version": "x", "stage": "survey", "whole_arc_only": True,
            "backend_semantics": "x", "selected_arc_count": 1 if edges else 0,
            "selected_arc_ids": ["a"] if edges else [],
            "selected_arcs": ([{"arc": {"arc_id": "a", "mesh_edges": [list(e) for e in edges]},
                                "state": "optional"}] if edges else []),
            "hard_edges": [list(e) for e in edges], "rejected": [], "warnings": [],
        }
        rho = np.ones(mesh.face_count)
        ddir = OUT / name / "density"
        ddir.mkdir(parents=True, exist_ok=True)
        np.savetxt(ddir / "face_density.txt", rho, fmt="%.17g")
        a = run_attempt(
            name=tag, output=OUT / name / "trials", mesh_path=Path(mesh_p),
            pd1_path=fielddir / "PD1.txt", pd2_path=fielddir / "PD2.txt",
            field=field, selection=sel,
            size_result={"directory": ddir, "rho": rho, "size": rho * h0},
            h0=h0, gsize=GSIZE[name],
            miq_executable="weak_layout_pipeline/backend/run_weak_layout_miq",
            qex_executable="backend/src/backend/full_miq/run_qex_from_miq",
            timeout_seconds=1800,
        )
        e = a["evaluation"] or {}
        q = e.get("quality") or {}
        return {
            "miq": a["backend"]["miq"]["returncode"],
            "qex": a["backend"]["qex"].get("returncode"),
            "sj": q.get("scaled_jacobian_min"),
            "plan": q.get("planarity_p95"),
            "fails": list(e.get("failure_categories", ())),
        }

    base = trial([], "base")
    if base["sj"] is None:
        print(f"[{name}] baseline 无质量指标 (miq={base['miq']} qex={base['qex']})，跳过", flush=True)
        continue
    deltas = []
    for arc in pool:
        t = trial(arc["mesh_edges"], f"a_{arc['arc_id']}")
        deltas.append((arc["arc_id"], len(arc["mesh_edges"]),
                       None if t["sj"] is None else t["sj"] - base["sj"]))
    vals = sorted(d for _, _, d in deltas if d is not None)
    regress = [d for d in vals if d < -MARGIN]
    # 成本控制视角：baseline 耗时决定 cap（用 affordable 的粗判）
    print(f"\n[{name}] faces={mesh.face_count} 弧数={len(graph['arcs'])} 试跑 {len(pool)+1} 次", flush=True)
    print(f"  baseline: sj_min={base['sj']:+.4f} plan_p95={base['plan']:.4f} 挂门={base['fails']}")
    print(f"  delta: min={vals[0]:+.4f} 中位={np.median(vals):+.4f} max={vals[-1]:+.4f}")
    print(f"  退化(> {MARGIN}): {len(regress)}/{len(vals)}   不退化: {len(vals)-len(regress)}")
    print(f"  间隙检查: 最大负 delta={max((d for d in vals if d<0), default=None)}  "
          f"最小非负 delta={min((d for d in vals if d>=0), default=None)}")
    summary.append({
        "mesh": name, "faces": mesh.face_count, "arcs_in_graph": len(graph["arcs"]),
        "trials": len(pool) + 1, "baseline_sj": base["sj"], "baseline_plan": base["plan"],
        "baseline_fails": base["fails"], "delta_min": vals[0], "delta_median": float(np.median(vals)),
        "delta_max": vals[-1], "regressed": len(regress), "non_regressed": len(vals) - len(regress),
        "deltas": deltas,
    })

json.dump(summary, open("/root/code/research_runs/pilot/criterion_survey.json", "w"), indent=2)
print("\n=== 汇总 ===")
print(f"{'mesh':12s} {'faces':>7s} {'base_sj':>9s} {'中位delta':>10s} {'退化':>8s} {'判据区分度'}")
for s in summary:
    ratio = s["regressed"] / max(1, s["regressed"] + s["non_regressed"])
    print(f"{s['mesh']:12s} {s['faces']:>7d} {s['baseline_sj']:>+9.4f} {s['delta_median']:>+10.4f} "
          f"{s['regressed']:>3d}/{s['regressed']+s['non_regressed']:<4d} {'强' if 0.2 < ratio < 0.8 else '弱（一侧压倒）'}")
print("\nDONE")
