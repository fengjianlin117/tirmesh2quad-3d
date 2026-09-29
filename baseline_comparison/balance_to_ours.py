#!/usr/bin/env python3
"""Balance QuadWild and Instant Meshes to Ours' target quad count, then score.

Both backends respond monotonically to a single density knob:
  - QuadWild:  basic_setup.txt `scaleFact`  (scaleFact up  -> quads down)
  - Instant:   `--scale`                     (--scale  up   -> quads down)

For each of the 12 meshes we binary-search the knob so the output quad count
lands within ~2% of Ours' baseline quad count, then score the balanced output
with evaluate.py (the same ruler used for Ours and the earlier two-arm run).
"""
from __future__ import annotations

import os
import subprocess
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = os.environ.get("PY", "/usr/local/anaconda3/envs/neurcross/bin/python")
QW = HERE / "quadwild-highs-src" / "quadwild" / "quadwild"
INSTANT = HERE / "instant-meshes-src" / "Instant Meshes"
EVAL = HERE / "evaluate.py"
REPO = HERE / ".." / "tirmesh2quad-3d"
OUT = HERE / "runs" / "12mesh_quadwild_vs_instant"

IDS = ["B31", "B32", "B33", "B34", "B43", "B49", "B53", "B61", "B65", "B68", "B70", "B73"]

# id -> (mesh dir, field dir)
MESH_DIR: dict[str, Path] = {}
FIELD_DIR: dict[str, Path] = {}
for base in ("2026-09-20_cad_decision_v2", "2026-09-20_cad_geometry_budget_v1"):
    inputs = Path("/mnt/data2/trimesh2quad/research_runs") / base / "benchmark_v1" / "inputs"
    fields = Path("/mnt/data2/trimesh2quad/research_runs") / base / "neurcross_cad_v1"
    if not inputs.is_dir():
        continue
    for m in inputs.glob("B*.obj"):
        mid = m.stem
        MESH_DIR[mid] = inputs
        FIELD_DIR[mid] = fields / mid

os.environ["PYTHONPATH"] = f"{REPO}:{REPO}/structural_graph"
os.environ["LD_LIBRARY_PATH"] = f"/usr/lib/x86_64-linux-gnu:{HERE}/highs-src/install/lib"


def count_faces(obj: Path) -> int:
    if not obj.is_file():
        return 0
    n = 0
    with obj.open() as f:
        for line in f:
            if line.startswith("f "):
                n += 1
    return n


def run_quadwild(mid: str, sf: float, workdir: Path) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    src = OUT / mid / "quadwild"
    for name in (f"{mid}.obj", f"{mid}.rosy", f"{mid}.sharp"):
        dst = workdir / name
        if not dst.exists():
            dst.write_bytes((src / name).read_bytes())
    (workdir / "setup.txt").write_text(
        f"do_remesh 1\nsharp_feature_thr 35\nalpha 0.01\nscaleFact {sf}\n"
    )
    subprocess.run(
        [str(QW), f"{mid}.obj", "setup.txt", f"{mid}.rosy", f"{mid}.sharp"],
        cwd=workdir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return count_faces(workdir / f"{mid}_quadrangulation_smooth.obj")


def run_instant(mid: str, scale: float, workdir: Path) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    mesh = workdir / f"{mid}.obj"
    if not mesh.exists():
        mesh.write_bytes((MESH_DIR[mid] / f"{mid}.obj").read_bytes())
    pd1 = FIELD_DIR[mid] / "PD1.txt"
    out = workdir / "scan.obj"
    subprocess.run(
        [str(INSTANT), "-o", str(out), "--field", str(pd1), "--rosy", "4",
         "--scale", str(scale), str(mesh)],
        cwd=workdir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return count_faces(out)


def bisect(fn, target: int, lo: float, hi: float, iters: int = 9):
    """fn(param) -> quads, monotone decreasing. Return best (param, quads)."""
    best_param, best_quads, best_diff = lo, 0, 10 ** 9
    for _ in range(iters):
        mid = (lo + hi) / 2
        q = fn(mid)
        if q <= 0:
            # likely failed; nudge and continue
            lo = mid
            continue
        diff = abs(q - target)
        if diff < best_diff:
            best_param, best_quads, best_diff = mid, q, diff
        if q > target:
            lo = mid          # need fewer quads -> larger knob
        else:
            hi = mid
    return best_param, best_quads


def score(mid: str, quad: Path, mesh: Path, out_json: Path) -> None:
    subprocess.run(
        [PY, str(EVAL), "--mesh", str(mesh), "--quad", str(quad),
         "--repo", str(REPO), "--out", str(out_json)],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def main(argv: list[str]) -> int:
    only = argv[1:] if len(argv) > 1 else IDS
    for mid in only:
        target = json.loads((OUT / mid / "ours" / f"{mid}_quality.json").read_text())["quad_count"]
        mesh = MESH_DIR[mid] / f"{mid}.obj"

        # --- QuadWild ---
        qw_dir = OUT / mid / "quadwild_balanced"
        qw_work = HERE / "tmp_bal" / mid / "quadwild"
        qw_work.mkdir(parents=True, exist_ok=True)
        sf, q_qw = bisect(lambda s: run_quadwild(mid, s, qw_work), target, 1.0, 4.0)
        # final clean run at best scaleFact, then score
        run_quadwild(mid, sf, qw_work)
        qw_dir.mkdir(parents=True, exist_ok=True)
        qw_out = qw_work / f"{mid}_quadrangulation_smooth.obj"
        score(mid, qw_out, mesh, qw_dir / f"{mid}_quality.json")

        # --- Instant Meshes ---
        im_dir = OUT / mid / "instant_balanced"
        im_work = HERE / "tmp_bal" / mid / "instant"
        im_work.mkdir(parents=True, exist_ok=True)
        sc, q_im = bisect(lambda s: run_instant(mid, s, im_work), target, 0.05, 4.0)
        run_instant(mid, sc, im_work)
        im_dir.mkdir(parents=True, exist_ok=True)
        im_out = im_work / "scan.obj"
        (im_dir / f"{mid}_instant.obj").write_bytes(im_out.read_bytes())
        score(mid, im_dir / f"{mid}_instant.obj", mesh, im_dir / f"{mid}_quality.json")

        print(f"{mid}: target={target}  QW sf={sf:.3f}->{q_qw}  IM scale={sc:.3f}->{q_im}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
