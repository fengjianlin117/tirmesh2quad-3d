#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"
FULL_LIBIGL_DEFAULT="$PROJECT_ROOT/archive/development_worktrees/research_worktrees/codex_structural_20260826_202414/miq_performance_canary_v1_attempt03/libigl"
LIBIGL_ROOT="${LIBIGL_ROOT:-$FULL_LIBIGL_DEFAULT}"
COMISO_ROOT="${COMISO_ROOT:-$PROJECT_ROOT/CoMISo}"

for required in \
    "$LIBIGL_ROOT/include/igl/copyleft/comiso/miq.h" \
    "$COMISO_ROOT/Solver/MISolver.cc" \
    "$COMISO_ROOT/ext/gmm-4.2/include"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing build dependency: $required" >&2
    exit 2
  fi
done

g++ -std=c++17 -O2 "$HERE/run_weak_layout_miq.cpp" \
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
  -o "$HERE/run_weak_layout_miq" \
  -lblas -llapack -lgomp

chmod +x "$HERE/run_weak_layout_miq"
sha256sum "$HERE/run_weak_layout_miq"
