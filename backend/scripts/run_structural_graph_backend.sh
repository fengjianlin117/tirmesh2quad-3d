#!/usr/bin/env bash
# Structural Graph -> validated edges -> MIQ hard features -> QEx -> eval.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MIQ="$ROOT/src/backend/full_miq/run_miq_from_field_full"
QEX="$ROOT/src/backend/full_miq/run_qex_from_miq"
VALIDATOR="$ROOT/scripts/validate_and_export_structural_graph.py"
EVAL="$ROOT/src/eval/evaluate_3d.py"

usage() {
    echo "Usage: $0 --mesh OBJ --pd1 PD1 --pd2 PD2 --out DIR [options]" >&2
    echo "  --edges FILE              external resolved structural edges (u v)"
    echo "  --policy {geometry-only,combined-v0} (default combined-v0)"
    echo "  --gsize N (default 16) --mode N (default 3) --feature-angle DEG (default 41)"
    echo "  --miq-iter N (default 0) --expected-singularities '2,5,...'"
    echo "  --skip-slow-eval          use evaluate_3d.py --skip-slow"
    exit 1
}

MESH=""; PD1=""; PD2=""; OUT=""; EDGES=""; POLICY="combined-v0"
GSIZE=16; MODE=3; FEATURE_ANGLE=41; MIQ_ITER=0
EXPECTED_SING=""; SKIP_SLOW=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --mesh) MESH="$2"; shift 2;;
        --pd1) PD1="$2"; shift 2;;
        --pd2) PD2="$2"; shift 2;;
        --out) OUT="$2"; shift 2;;
        --edges) EDGES="$2"; shift 2;;
        --policy) POLICY="$2"; shift 2;;
        --gsize) GSIZE="$2"; shift 2;;
        --mode) MODE="$2"; shift 2;;
        --feature-angle) FEATURE_ANGLE="$2"; shift 2;;
        --miq-iter) MIQ_ITER="$2"; shift 2;;
        --expected-singularities) EXPECTED_SING="$2"; shift 2;;
        --skip-slow-eval) SKIP_SLOW=1; shift;;
        *) usage;;
    esac
done

[ -n "$MESH" ] && [ -n "$PD1" ] && [ -n "$PD2" ] && [ -n "$OUT" ] || usage
mkdir -p "$OUT"

STRUCT_EDGES="-"
if [ -n "$EDGES" ]; then
    resolved="$OUT/resolved_structural_edges.txt"
    report="$OUT/structural_graph_validation.json"
    args=(--mesh "$MESH" --edges "$EDGES" --policy "$POLICY" --output "$resolved" --report "$report")
    if [ -n "$EXPECTED_SING" ]; then
        args+=(--expected-singularities "$EXPECTED_SING")
    fi
    python3 "$VALIDATOR" "${args[@]}"
    STRUCT_EDGES="$resolved"
fi

prefix="$OUT/miq"
MIQ_ARGS=("$MESH" "$PD1" "$PD2" "$prefix" "$GSIZE" "$MODE" "$FEATURE_ANGLE" "$MIQ_ITER" "0")
if [ "$STRUCT_EDGES" != "-" ]; then
    MIQ_ARGS+=("$STRUCT_EDGES")
fi
"$MIQ" "${MIQ_ARGS[@]}" 2>&1 | tee "$OUT/miq.log"

if [ -n "$EDGES" ] && [ -n "$EXPECTED_SING" ]; then
    python3 "$VALIDATOR" \
        --mesh "$MESH" --edges "$EDGES" --policy "$POLICY" \
        --output "$OUT/resolved_structural_edges.txt" \
        --report "$OUT/structural_graph_validation.json" \
        --expected-singularities "$EXPECTED_SING" \
        --backend-singularities "$prefix"_singularities_detailed.txt
fi

"$QEX" "$MESH" "$prefix" "$OUT/quad.obj" 0 0.02 50 2>&1 | tee "$OUT/qex.log"

eval_args=("$MESH" "$OUT/quad.obj" "$OUT/eval3d.json" --feature-angle 30)
if [ "$SKIP_SLOW" -eq 1 ]; then
    eval_args+=(--skip-slow)
fi
python3 "$EVAL" "${eval_args[@]}" | tee "$OUT/eval.log"

echo "=== structural backend done: $OUT ==="
