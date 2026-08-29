#!/usr/bin/env bash
# Rebuild the MIQ/QEx backend: direction field (PD1/PD2) -> quad mesh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT/src/backend/full_miq"
BACKEND_ROOT="${MIQ_BACKEND_ROOT:-/mnt/d/trimesh2quad_backend_validation_linux}"
EIGEN_ROOT="${EIGEN_ROOT:-/usr}"
OPENMESH_ROOT="${OPENMESH_ROOT:-/usr}"

LIBIGL="$BACKEND_ROOT/libs/libigl"
LIBQEX="$BACKEND_ROOT/libs/libQEx"
COMISO="$BACKEND_ROOT/libs/CoMISo"
LIBQEX_BUILD="$BACKEND_ROOT/build/libqex"

for p in \
    "$LIBIGL/include/igl" \
    "$LIBQEX/interfaces/c/qex.h" \
    "$COMISO/Solver/MISolver.cc"; do
    if [ ! -e "$p" ]; then
        echo "Missing backend dependency: $p" >&2
        echo "Set MIQ_BACKEND_ROOT to the directory containing libigl/libQEx/CoMISo." >&2
        exit 1
    fi
done

if [ ! -f "$LIBQEX_BUILD/libQExStatic.a" ]; then
    cmake -S "$LIBQEX" -B "$LIBQEX_BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DOPENMESH_INCLUDE_DIR="$OPENMESH_ROOT/include" \
        -DOPENMESH_LIBRARY_DIR="$OPENMESH_ROOT/lib"
    cmake --build "$LIBQEX_BUILD" --target QExStatic
fi

g++ -std=c++17 -O2 "$SRC_DIR/run_miq_from_field_full.cpp" \
    "$COMISO/Solver/MISolver.cc" \
    "$COMISO/Solver/ConstrainedSolver.cc" \
    "$COMISO/Solver/GMM_Tools.cc" \
    "$COMISO/Solver/IterativeSolverT.cc" \
    "$COMISO/Solver/EigenLDLTSolver.cc" \
    -I "$EIGEN_ROOT/include/eigen3" -I/usr/include \
    -I "$LIBIGL/include" -I "$BACKEND_ROOT/libs" \
    -I "$COMISO/ext/gmm-4.2/include" \
    -DINCLUDE_TEMPLATES \
    -o "$SRC_DIR/run_miq_from_field_full" \
    -lblas -llapack -lgomp

g++ -std=c++17 -O2 "$SRC_DIR/run_qex_from_miq.cpp" \
    -I "$LIBQEX/interfaces/c" \
    -I "$OPENMESH_ROOT/include" \
    -I "$EIGEN_ROOT/include/eigen3" \
    -I "$LIBIGL/include" \
    -L "$OPENMESH_ROOT/lib" \
    "$LIBQEX_BUILD/libQExStatic.a" \
    -lOpenMeshCore -lOpenMeshTools \
    -Wl,-rpath,"$OPENMESH_ROOT/lib" \
    -o "$SRC_DIR/run_qex_from_miq"

chmod +x "$SRC_DIR/run_miq_from_field_full" "$SRC_DIR/run_qex_from_miq"
echo "Built: $SRC_DIR/run_miq_from_field_full"
echo "Built: $SRC_DIR/run_qex_from_miq"
