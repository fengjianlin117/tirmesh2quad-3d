#!/usr/bin/env bash
#
# 30-second sanity check that the MIQ+QEx arm works on THIS machine.
#
# Run this first on a new server.  It skips the freeze/run machinery and just
# pushes one mesh through adapt-field -> MIQ -> QEx -> evaluation, so a broken
# binary or a missing dependency shows up immediately instead of in the middle
# of a 24-run matrix.
#
# Usage:
#   ./smoke_ours.sh --mesh M.obj --field F6.txt --repo /path/to/tirmesh2quad-3d \
#                   --gsize 30 [--out DIR]
#
# The MIQ/QEx binaries default to the usual paths inside the repo.

set -euo pipefail

MESH=""; FIELD=""; REPO=""; GSIZE="30"; OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mesh)  MESH="$2";  shift 2 ;;
        --field) FIELD="$2"; shift 2 ;;
        --repo)  REPO="$2";  shift 2 ;;
        --gsize) GSIZE="$2"; shift 2 ;;
        --out)   OUT="$2";   shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$MESH" && -n "$FIELD" && -n "$REPO" ]] || {
    echo "usage: $0 --mesh M.obj --field F6.txt --repo REPO [--gsize 30] [--out DIR]" >&2
    exit 2
}
[[ -f "$MESH" && -f "$FIELD" ]] || { echo "mesh or field not found" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIQ="$REPO/backend/src/backend/full_miq/run_miq_from_field_full"
QEX="$REPO/backend/src/backend/full_miq/run_qex_from_miq"
PYTHON="${PYTHON:-$(command -v python3)}"
OUT="${OUT:-/tmp/smoke_ours_$$}"

# The repo's own docs use this PYTHONPATH; adapt-field lives under structural_graph.
export PYTHONPATH="$REPO:$REPO/structural_graph"
# Single-threaded, matching the frozen runs.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for binary in "$MIQ" "$QEX"; do
    [[ -x "$binary" ]] || { echo "not executable: $binary" >&2; exit 2; }
done

echo "output: $OUT"
mkdir -p "$OUT"
cp "$MESH" "$OUT/mesh.obj"

echo "[1/4] adapt-field"
"$PYTHON" -m structural_pipeline adapt-field \
    --mesh "$OUT/mesh.obj" --field "$FIELD" --output "$OUT/adapted"

echo "[2/4] MIQ"
"$MIQ" "$OUT/mesh.obj" "$OUT/adapted/PD1.txt" "$OUT/adapted/PD2.txt" "$OUT/miq" "$GSIZE"

echo "[3/4] QEx"
"$QEX" "$OUT/mesh.obj" "$OUT/miq" "$OUT/quad.obj" 0 0.02 50

echo "[4/4] evaluate"
"$PYTHON" "$HERE/evaluate.py" --mesh "$OUT/mesh.obj" --quad "$OUT/quad.obj" --repo "$REPO"

echo
echo "smoke test passed; the backend works on this host"
