#!/usr/bin/env bash
#
# Re-run Instant Meshes with a single global --scale, using the fixed field
# injection (field propagates correctly through subdivision).  This produces
# the *correct* data; per-mesh density balancing is a separate follow-up.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/usr/local/anaconda3/envs/neurcross/bin/python}"
INSTANT="$HERE/instant-meshes-src/Instant Meshes"
EVAL="$HERE/evaluate.py"
REPO="$HERE/../tirmesh2quad-3d"
OUT="$HERE/runs/12mesh_quadwild_vs_instant"
SCALE="${SCALE:-0.4}"
export PYTHONPATH="$REPO:$REPO/structural_graph"

declare -A MESH_DIR FIELD_DIR
for base in 2026-09-20_cad_decision_v2 2026-09-20_cad_geometry_budget_v1; do
  for m in /mnt/data2/trimesh2quad/research_runs/$base/benchmark_v1/inputs/B*.obj; do
    id="$(basename "$m" .obj)"
    MESH_DIR[$id]="$(dirname "$m")"
    FIELD_DIR[$id]="/mnt/data2/trimesh2quad/research_runs/$base/neurcross_cad_v1/$id"
  done
done

for id in B31 B32 B33 B34 B43 B49 B53 B61 B65 B68 B70 B73; do
  dir="$OUT/$id/instant"
  mkdir -p "$dir"
  mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  pd1="${FIELD_DIR[$id]}/PD1.txt"

  echo "=== $id (--scale $SCALE) ==="
  ( cd "$dir" && "$INSTANT" -o "$dir/${id}_instant.obj" --field "$pd1" --rosy 4 --scale "$SCALE" "$mesh" > instant.log 2>&1 ) || true

  if [ -f "$dir/${id}_instant.obj" ]; then
    "$PY" "$EVAL" --mesh "$mesh" --quad "$dir/${id}_instant.obj" --repo "$REPO" > "$dir/instant_quality.json"
    q=$( "$PY" -c "import json; print(json.load(open('$dir/instant_quality.json'))['quad_count'])" )
    echo "  -> $q quads"
  else
    echo "{\"error\":\"no quad output\"}" > "$dir/instant_quality.json"
    echo "  -> FAILED"
  fi
done

echo "done"
