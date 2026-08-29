#!/usr/bin/env bash
# One-shot backend: triangle mesh + per-face direction field -> quad mesh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MIQ="$ROOT/src/backend/full_miq/run_miq_from_field_full"
QEX="$ROOT/src/backend/full_miq/run_qex_from_miq"

usage() {
    echo "Usage: $0 input.obj PD1.txt PD2.txt out_dir gsize [mode=3] [feature_angle_deg=41] [miq_iter=0] [direct_round=0] [planarize=0] [planarize_threshold=0.02] [planarize_iter=50]" >&2
    echo "  mode 0=simple 1=std_full 2=recomp_full 3=hard_features 4=hard_features+feature_seams 5=feature_seams" >&2
    exit 1
}

if [ "$#" -lt 5 ]; then
    usage
fi

input="$1"
pd1="$2"
pd2="$3"
out_dir="$4"
gsize="$5"
mode="${6:-3}"
feature_angle="${7:-41}"
miq_iter="${8:-0}"
direct_round="${9:-0}"
planarize="${10:-0}"
planarize_threshold="${11:-0.02}"
planarize_iter="${12:-50}"

mkdir -p "$out_dir"
prefix="$out_dir/miq"
quad="$out_dir/quad.obj"

echo "Backend: mode=$mode feature_angle=$feature_angle miq_iter=$miq_iter direct_round=$direct_round planarize=$planarize"
"$MIQ" "$input" "$pd1" "$pd2" "$prefix" "$gsize" "$mode" "$feature_angle" "$miq_iter" "$direct_round"
"$QEX" "$input" "$prefix" "$quad" "$planarize" "$planarize_threshold" "$planarize_iter"

quad_count="$(awk 'BEGIN { n = 0 } /^f / { n++ } END { print n }' "$quad")"
echo "Quad mesh: $quad ($quad_count quads)"
