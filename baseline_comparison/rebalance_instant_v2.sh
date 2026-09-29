#!/usr/bin/env bash
#
# Re-run Instant Meshes with per-mesh --scale bisection to match each mesh's
# QuadWild arm quad count (within ~5%).  This makes the density of the two
# arms comparable so scaled-Jacobian / planarity are meaningful.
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

quad_count() {
  grep -c '^f ' "$1" 2>/dev/null || echo 0
}

for id in B31 B32 B33 B34 B43 B49 B53 B61 B65 B68 B70 B73; do
  dir="$OUT/$id/instant"
  mkdir -p "$dir"
  mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  pd1="${FIELD_DIR[$id]}/PD1.txt"

  qw=$( "$PY" -c "import json; print(json.load(open('$OUT/$id/quadwild/quadwild_quality.json'))['quad_count'])" )

  # Bisection over --scale to hit qw quads.  Instant Meshes quad count is
  # monotone decreasing in scale, so we binary-search.
  lo=0.05; hi=2.0
  best_s=""; best_q=0
  for it in $(seq 1 8); do
    s=$( "$PY" -c "print(($lo+$hi)/2)" )
    out="$dir/${id}_instant.obj"
    ( cd "$dir" && "$INSTANT" -o "$out" --field "$pd1" --rosy 4 --scale "$s" "$mesh" > instant.log 2>&1 ) || true
    q=$( quad_count "$out" )
    # track closest
    if [ "$best_s" = "" ] || [ $(( q - qw )) -lt $(( best_q - qw )) ] 2>/dev/null; then
      best_s="$s"; best_q="$q"
    fi
    if [ "$q" -gt "$qw" ]; then lo="$s"; else hi="$s"; fi
  done

  echo "$id: QuadWild=$qw -> Instant scale=$best_s -> $best_q quads"

  # Final eval at best scale
  ( cd "$dir" && "$INSTANT" -o "$dir/${id}_instant.obj" --field "$pd1" --rosy 4 --scale "$best_s" "$mesh" > instant.log 2>&1 ) || true
  "$PY" "$EVAL" --mesh "$mesh" --quad "$dir/${id}_instant.obj" --repo "$REPO" > "$dir/instant_quality.json"
done

echo "done"
