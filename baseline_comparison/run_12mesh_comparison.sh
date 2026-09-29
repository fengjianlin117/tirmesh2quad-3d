#!/usr/bin/env bash
#
# QuadWild vs Instant Meshes on the 12 B* meshes, both driven by the same
# NeurCross per-face direction field (PD1.txt).
#
#   quadwild_neurcross : PD1 -> .rosy -> QuadWild (HiGHS ILP)
#   instant_neurcross  : PD1        -> Instant Meshes (--field injection)
#
# Both produce a pure-quad OBJ; quality is scored with evaluate.py
# (scaled Jacobian / planarity / flipped count), matching the existing
# comparison's metric.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/usr/local/anaconda3/envs/neurcross/bin/python}"
QUADWILD="$HERE/quadwild-highs-src/quadwild/quadwild"
INSTANT="$HERE/instant-meshes-src/Instant Meshes"
EVAL="$HERE/evaluate.py"
REPO="$HERE/../tirmesh2quad-3d"
OUT="$HERE/runs/12mesh_quadwild_vs_instant"
SETUP="$HERE/quadwild-highs-src/quadwild/basic_setup.txt"

export PYTHONPATH="$REPO:$REPO/structural_graph"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$HERE/highs-src/install/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUT"

# Map each mesh id -> (mesh.obj dir, field dir)
declare -A MESH_DIR FIELD_DIR
for base in 2026-09-20_cad_decision_v2 2026-09-20_cad_geometry_budget_v1; do
  for m in /mnt/data2/trimesh2quad/research_runs/$base/benchmark_v1/inputs/B*.obj; do
    id="$(basename "$m" .obj)"
    MESH_DIR[$id]="$(dirname "$m")"
    FIELD_DIR[$id]="/mnt/data2/trimesh2quad/research_runs/$base/neurcross_cad_v1/$id"
  done
done

run_quadwild() {
  local id="$1"
  local dir="$OUT/$id/quadwild"
  mkdir -p "$dir"
  local mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  local pd1="${FIELD_DIR[$id]}/PD1.txt"

  # PD1 -> .rosy + .sharp
  "$PY" "$HERE/converters/pd1_to_rosy.py" --mesh "$mesh" --field "$pd1" --out "$dir/$id.rosy" >/dev/null
  "$PY" "$HERE/converters/dihedral_to_sharp.py" --mesh "$mesh" --out "$dir/$id.sharp" --threshold 35 >/dev/null

  ( cd "$dir" && "$QUADWILD" "$id.obj" "$SETUP" "$id.rosy" "$id.sharp" > quadwild.log 2>&1 )

  # QuadWild writes <mesh>_quadrangulation_smooth.obj next to the input mesh.
  local q="$dir/${id}_quadrangulation_smooth.obj"
  if [ -f "$q" ]; then
    "$PY" "$EVAL" --mesh "$mesh" --quad "$q" --repo "$REPO" > "$dir/quadwild_quality.json"
  else
    echo "{\"error\":\"no quad output\"}" > "$dir/quadwild_quality.json"
  fi
}

run_instant() {
  local id="$1"
  local dir="$OUT/$id/instant"
  mkdir -p "$dir"
  local mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  local pd1="${FIELD_DIR[$id]}/PD1.txt"
  # Face-count target: ~1/2 the source face count, matching the 4-RoSy posy=4 default.
  local nfaces; nfaces="$(grep -c '^f ' "$mesh")"
  local target=$((nfaces / 2))

  ( cd "$dir" && "$INSTANT" -o "$dir/${id}_instant.obj" --field "$pd1" --rosy 4 --faces "$target" "$mesh" > instant.log 2>&1 )

  if [ -f "$dir/${id}_instant.obj" ]; then
    "$PY" "$EVAL" --mesh "$mesh" --quad "$dir/${id}_instant.obj" --repo "$REPO" > "$dir/instant_quality.json"
  else
    echo "{\"error\":\"no quad output\"}" > "$dir/instant_quality.json"
  fi
}

for id in B31 B32 B33 B34 B43 B49 B53 B61 B65 B68 B70 B73; do
  echo "=== $id ==="
  run_quadwild "$id"
  run_instant "$id"
  echo "  quadwild : $(head -c 120 "$OUT/$id/quadwild/quadwild_quality.json" 2>/dev/null)"
  echo "  instant  : $(head -c 120 "$OUT/$id/instant/instant_quality.json" 2>/dev/null)"
done

echo ""
echo "results under $OUT"
