"""重三角化稳定性复核（待办 §阶段1 的验收项）。

对角翻转重三角化后，比较 atomic 与 macro 弧的空间稳定性：对 B 的每条弧，
取其边中点到 A 的最近邻，看是否一致地映射到 A 的同一条弧。
结论见 research_runs/pilot/阶段1_报告.md §7：**两个网格上 macro 都未更稳定**。
重要限定：对角翻转是温和扰动（顶点集合不变、折痕边基本保留），
要真正区分需要一个改变顶点集合的更强扰动。

用法（PYTHONPATH 含仓库根与 structural_graph，cwd 为仓库根）：
    python weak_layout_pipeline/scripts/retriangulation_stability.py
"""

"""重三角化稳定性复核（model_tri）：macro 是否比 atomic 更稳定。"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/root/code/tirmesh2quad-3d")
from weak_layout_pipeline.pipeline.mesh import load_obj
from weak_layout_pipeline.pipeline.generated import generate_structural_graph
from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.structural_lines.macro_candidates import (
    aggregate_macro_arcs, MacroConfig)
from scipy.spatial import cKDTree

OUT = Path("/tmp/retri_mt")
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

A_MESH = "/root/code/data/model_tri.obj"
A_FIELD = "/root/code/eight_mesh_output/model_tri/save_crossField/model_tri_iter_9999.txt"

r = subprocess.run([sys.executable, "weak_layout_pipeline/scripts/make_retriangulation_case.py",
                    "--reference-tri", A_MESH, "--reference-field", A_FIELD,
                    "--out", str(OUT / "case")],
                   cwd="/root/code/tirmesh2quad-3d", capture_output=True, text=True)
if r.returncode != 0:
    print("重三角化失败:", r.stderr[-800:]); raise SystemExit(1)
B_MESH = str(OUT / "case" / "opposite_diagonal.obj")
B_FIELD = str(OUT / "case" / "opposite_diagonal_cross_field.txt")
print("重三角化用例已生成")


def build(mesh_p, field_p, out):
    gen = generate_structural_graph(mesh_path=mesh_p, raw_field_path=field_p,
                                    output_dir=out, geometry_preset="permissive",
                                    arc_evidence_mode="per-arc-v2", preserve_mandatory=True)
    return json.loads(Path(gen["sparse_graph"]).read_text())


gA = build(A_MESH, A_FIELD, OUT / "gA")
gB = build(B_MESH, B_FIELD, OUT / "gB")
meshA, meshB = load_obj(A_MESH), load_obj(B_MESH)
cfg = MacroConfig(candidate_cap=10**6, max_turn_deg=50)
mA = aggregate_macro_arcs(np.asarray(meshA.vertices, float), np.asarray(meshA.faces, np.int64),
                          gA, field=load_direction_field(meshA, f"/tmp/fields/model_tri/PD1.txt",
                                                         f"/tmp/fields/model_tri/PD2.txt"), config=cfg)
mB = aggregate_macro_arcs(np.asarray(meshB.vertices, float), np.asarray(meshB.faces, np.int64),
                          gB, field=load_direction_field(meshB, f"/tmp/fields/model_tri/PD1.txt",
                                                         f"/tmp/fields/model_tri/PD2.txt"), config=cfg)
print(f"faces A={meshA.face_count} B={meshB.face_count}")
print(f"atomic: A={len(gA['arcs'])} B={len(gB['arcs'])}")
print(f"macro : A={mA['macro_arc_count']} B={mB['macro_arc_count']}")


def pts(mesh, arcs):
    mv = mesh.vertices
    out, owner = [], []
    for i, a in enumerate(arcs):
        for e in a.get("mesh_edges", ()):
            u, v = int(e[0]), int(e[1])
            out.append(0.5 * (mv[u] + mv[v])); owner.append(i)
    return np.array(out), np.array(owner)


def stability(arcsA, arcsB, tag, tol=0.05):
    pA, oA = pts(meshA, arcsA)
    pB, oB = pts(meshB, arcsB)
    if not len(pA) or not len(pB):
        print(f"{tag}: 空"); return None
    tree = cKDTree(pA)
    d, idx = tree.query(pB)
    scale = float(np.linalg.norm(meshA.vertices.max(0) - meshA.vertices.min(0)))
    near = d <= tol * scale
    consistent = used = 0
    for j in range(len(arcsB)):
        sel = oB == j
        if not sel.any():
            continue
        used += 1
        mapped = oA[idx[sel]]
        _, counts = np.unique(mapped, return_counts=True)
        if near[sel].mean() > 0.5 and counts.max() / len(mapped) > 0.8:
            consistent += 1
    ratio = consistent / max(used, 1)
    print(f"{tag}: B 弧数={used} 空间邻近率={near.mean():.3f} 一致映射比例={ratio:.3f} "
          f"中位最近距离={np.median(d):.5f}")
    return ratio


ra = stability(gA["arcs"], gB["arcs"], "atomic")
rm = stability(mA["arcs"], mB["arcs"], "macro ")
print()
if ra is not None and rm is not None:
    verdict = "macro 更稳定 ✓" if rm > ra else "macro **没有**更稳定 ✗"
    print(f"结论: atomic={ra:.3f} macro={rm:.3f} -> {verdict}")
json.dump({"faces": [meshA.face_count, meshB.face_count],
           "atomic": [len(gA["arcs"]), len(gB["arcs"])],
           "macro": [mA["macro_arc_count"], mB["macro_arc_count"]],
           "atomic_ratio": ra, "macro_ratio": rm},
          open("/root/code/research_runs/pilot/retriangulation_modeltri.json", "w"), indent=2)
