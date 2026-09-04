#!/usr/bin/env bash
# Unified triangle mesh + direction field -> validated quad mesh backend.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MIQ="$ROOT/src/backend/full_miq/run_miq_from_field_full"
QEX="$ROOT/src/backend/full_miq/run_qex_from_miq"
VALIDATOR="$ROOT/scripts/validate_and_export_structural_graph.py"
EVALUATOR="$ROOT/src/eval/evaluate_3d.py"

usage() {
    cat >&2 <<'EOF'
Usage: run_backend.sh --mesh OBJ --pd1 FILE --pd2 FILE --out DIR --gsize N [options]

Required:
  --mesh OBJ                 triangle mesh
  --pd1 FILE                 first per-face direction field
  --pd2 FILE                 second per-face direction field
  --out DIR                  new output directory
  --gsize N                  model-adaptive positive MIQ grid size

Optional:
  --edges FILE               0-based structural mesh edges; omitted means field only
  --policy POLICY            edge validation policy (default: combined-v0)
  --expected-singularities S comma-separated vertex ids used by validation
  --skip-slow-eval           skip slow surface-distance evaluation
EOF
    exit 2
}

MESH=""
PD1=""
PD2=""
OUT=""
GSIZE=""
EDGES=""
POLICY="combined-v0"
EXPECTED_SINGULARITIES=""
SKIP_SLOW_EVAL=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --mesh) MESH="${2:-}"; shift 2 ;;
        --pd1) PD1="${2:-}"; shift 2 ;;
        --pd2) PD2="${2:-}"; shift 2 ;;
        --out) OUT="${2:-}"; shift 2 ;;
        --gsize) GSIZE="${2:-}"; shift 2 ;;
        --edges) EDGES="${2:-}"; shift 2 ;;
        --policy) POLICY="${2:-}"; shift 2 ;;
        --expected-singularities) EXPECTED_SINGULARITIES="${2:-}"; shift 2 ;;
        --skip-slow-eval) SKIP_SLOW_EVAL=1; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

[ -n "$MESH" ] && [ -n "$PD1" ] && [ -n "$PD2" ] && [ -n "$OUT" ] && [ -n "$GSIZE" ] || usage
[ -f "$MESH" ] || { echo "Mesh does not exist: $MESH" >&2; exit 2; }
[ -f "$PD1" ] || { echo "PD1 does not exist: $PD1" >&2; exit 2; }
[ -f "$PD2" ] || { echo "PD2 does not exist: $PD2" >&2; exit 2; }
if [ -n "$EDGES" ]; then
    [ -f "$EDGES" ] || { echo "Structural edge file does not exist: $EDGES" >&2; exit 2; }
fi
awk -v value="$GSIZE" 'BEGIN { exit !(value ~ /^[0-9]+([.][0-9]+)?$/ && value + 0 > 0) }' || {
    echo "gsize must be a positive number: $GSIZE" >&2
    exit 2
}
[ ! -e "$OUT" ] || { echo "Output path already exists: $OUT" >&2; exit 2; }

mkdir -p "$OUT"
prefix="$OUT/miq"
miq_args=("$MESH" "$PD1" "$PD2" "$prefix" "$GSIZE")

if [ -n "$EDGES" ]; then
    resolved_edges="$OUT/resolved_structural_edges.txt"
    validation_report="$OUT/structural_graph_validation.json"
    validation_args=(
        --mesh "$MESH"
        --edges "$EDGES"
        --policy "$POLICY"
        --output "$resolved_edges"
        --report "$validation_report"
    )
    if [ -n "$EXPECTED_SINGULARITIES" ]; then
        validation_args+=(--expected-singularities "$EXPECTED_SINGULARITIES")
    fi
    python3 "$VALIDATOR" "${validation_args[@]}"
    miq_args+=("$resolved_edges")
fi

printf 'Backend: gsize=%s structural_edges=%s\n' "$GSIZE" "${EDGES:-none}"
"$MIQ" "${miq_args[@]}" 2>&1 | tee "$OUT/miq.log"

if [ -n "$EDGES" ] && [ -n "$EXPECTED_SINGULARITIES" ]; then
    python3 "$VALIDATOR" \
        --mesh "$MESH" \
        --edges "$EDGES" \
        --policy "$POLICY" \
        --output "$OUT/resolved_structural_edges.txt" \
        --report "$OUT/structural_graph_validation.json" \
        --expected-singularities "$EXPECTED_SINGULARITIES" \
        --backend-singularities "${prefix}_singularities_detailed.txt"
fi

"$QEX" "$MESH" "$prefix" "$OUT/quad.obj" 0 0.02 50 2>&1 | tee "$OUT/qex.log"

evaluation_args=("$MESH" "$OUT/quad.obj" "$OUT/eval3d.json" --feature-angle 30)
if [ "$SKIP_SLOW_EVAL" -eq 1 ]; then
    evaluation_args+=(--skip-slow)
fi
python3 "$EVALUATOR" "${evaluation_args[@]}" | tee "$OUT/eval.log"

echo "Backend complete: $OUT"
