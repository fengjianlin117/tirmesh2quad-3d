#!/usr/bin/env bash
#
# Re-run the Instant Meshes arm with the face count balanced against the
# QuadWild arm's actual quad count.  From a parameter scan on B31:
#
#   quad_count ~= 3.9 * (--faces) + 65
#
# so to hit a target N quads we pass --faces ~= N / 3.9.  This keeps the two
# arms at comparable density so the scaled-Jacobian / planarity metrics are
# meaningful.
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

for id in B31 B32 B33 B34 B43 B49 B53 B61 B65 B68 B70 B73; do
  dir="$OUT/$id/instant"
  mkdir -p "$dir"
  mesh="$dir/$id.obj"
  cp "${MESH_DIR[$id]}/$id.obj" "$mesh"
  pd1="${FIELD_DIR[$id]}/PD1.txt"

  # Target quad count = the QuadWild arm's actual output for this mesh.
  qw_quad=$( "$PY" -c "import json; print(json.load(open('$OUT/$id/quadwild/quadwild_quality.json'))['quad_count'])" )
  # Invert the scan: quads ~= 3.9 * faces -> faces ~= quads / 3.9.
  target_faces=$(( qw_quad / 4 ))
  [ "$target_faces" -lt 100 ] && target_faces=100

  echo "=== $id: QuadWild=$qw_quad quads -> Instant --faces $target_faces ==="
  ( cd "$dir" && "$INSTANT" -o "$dir/${id}_instant.obj" --field "$pd1" --rosy 4 --faces "$target_faces" "$mesh" > instant.log 2>&1 )

  if [ -f "$dir/${id}_instant.obj" ]; then
    "$PY" "$EVAL" --mesh "$mesh" --quad "$dir/${id}_instant.obj" --repo "$REPO" > "$dir/instant_quality.json"
    got=$( "$PY" -c "import json; print(json.load(open('$dir/instant_quality.json'))['quad_count'])" )
    echo "  -> $got quads"
  else
    echo "{\"error\":\"no quad output\"}" > "$dir/instant_quality.json"
    echo "  -> FAILED"
  fi
done

echo ""
echo "rebalanced results under $OUT"
