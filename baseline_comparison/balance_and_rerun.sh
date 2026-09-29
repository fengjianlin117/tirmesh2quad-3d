#!/usr/bin/env bash
#
# Per-mesh density balancing: for each mesh, binary-search Instant Meshes'
# --scale so its quad count lands as close as possible to the QuadWild arm's
# quad count.  scale -> quad count is monotone decreasing, so bisection works.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/usr/local/anaconda3/envs/neurcross/bin/python}"
INSTANT="$HERE/instant-meshes-src/Instant Meshes"
EVAL="$HERE/evaluate.py"
REPO="$HERE/../tirmesh2quad-3d"
OUT="$HERE/runs/12mesh_quadwild_vs_instant"
export PYTHONPATH="$REPO:$REPO/structural_graph"

declare -A MESH_DIR FIELD_DIR
for base in 2026-09-20_cad_decision_v2 2026-09-20_cad_geometry_budget_v1; do
  for m in /mnt/data2/trimesh2quad/research_runs/$base/benchmark_v1/inputs/B*.obj; do
    id="$(basename "$m" .obj)"
    MESH_DIR[$id]="$(dirname "$m")"
    FIELD_DIR[$id]="/mnt/data2/trimesh2quad/research_runs/$base/neurcross_cad_v1/$id"
  done
done

quad_count() { grep -c '^f ' "$1" 2>/dev/null || echo 0; }

for id in B31 B32 B33 B34 B43 B49 B53 B61 B65 B68 B70 B73; do
  dir="$OUT/$id/instant"
  mkdir -p "$dir"
  mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  pd1="${FIELD_DIR[$id]}/PD1.txt"
  qw=$( "$PY" -c "import json; print(json.load(open('$OUT/$id/quadwild/quadwild_quality.json'))['quad_count'])" )

  lo=0.02; hi=4.0
  best_s=""; best_q=0; best_diff=999999
  for it in $(seq 1 10); do
    s=$( "$PY" -c "print(($lo+$hi)/2)" )
    ( cd "$dir" && "$INSTANT" -o "$dir/scan.obj" --field "$pd1" --rosy 4 --scale "$s" "$mesh" > /dev/null 2>&1 ) || true
    q=$( quad_count "$dir/scan.obj" )
    diff=$(( q - qw )); [ "$diff" -lt 0 ] && diff=$(( -diff ))
    if [ "$diff" -lt "$best_diff" ]; then
      best_s="$s"; best_q="$q"; best_diff="$diff"
    fi
    if [ "$q" -gt "$qw" ]; then lo="$s"; else hi="$s"; fi
  done

  echo "=== $id: target=$qw -> scale=$best_s -> $best_q quads (diff=$best_diff) ==="

  # Final run + eval at the best scale.
  ( cd "$dir" && "$INSTANT" -o "$dir/${id}_instant.obj" --field "$pd1" --rosy 4 --scale "$best_s" "$mesh" > instant.log 2>&1 ) || true
  "$PY" "$EVAL" --mesh "$mesh" --quad "$dir/${id}_instant.obj" --repo "$REPO" > "$dir/instant_quality.json"
done

echo "done"
