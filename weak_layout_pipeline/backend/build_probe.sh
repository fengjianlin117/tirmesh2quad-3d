#!/usr/bin/env bash
# Build the analytic MIQ probe (dumps H / A / c / ids_to_round; optionally solves).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"
LIBIGL_ROOT="${LIBIGL_ROOT:-$PROJECT_ROOT/third_party/libigl}"
COMISO_ROOT="${COMISO_ROOT:-$PROJECT_ROOT/third_party/CoMISo}"

for required in \
    "$LIBIGL_ROOT/include/igl/copyleft/comiso/miq.h" \
    "$COMISO_ROOT/Solver/MISolver.cc" \
    "$COMISO_ROOT/ext/gmm-4.2/include"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing build dependency: $required" >&2
    echo "Set LIBIGL_ROOT / COMISO_ROOT to the dependency roots." >&2
    exit 2
  fi
done

g++ -std=c++17 -O2 "$HERE/run_miq_probe.cpp" \
  "$COMISO_ROOT/Solver/MISolver.cc" \
  "$COMISO_ROOT/Solver/ConstrainedSolver.cc" \
  "$COMISO_ROOT/Solver/GMM_Tools.cc" \
  "$COMISO_ROOT/Solver/IterativeSolverT.cc" \
  "$COMISO_ROOT/Solver/EigenLDLTSolver.cc" \
  -I /usr/include/eigen3 -I /usr/include \
  -I "$LIBIGL_ROOT/include" -I "$PROJECT_ROOT" \
  -I "$(dirname "$COMISO_ROOT")" \
  -I "$COMISO_ROOT/ext/gmm-4.2/include" \
  -DINCLUDE_TEMPLATES \
  -o "$HERE/run_miq_probe" \
  -lblas -llapack -lgomp

chmod +x "$HERE/run_miq_probe"
sha256sum "$HERE/run_miq_probe"
