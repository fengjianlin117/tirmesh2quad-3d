#!/usr/bin/env bash
#
# Build QuadWild on a Linux host.  Untested on the target server -- every step
# that can fail loudly does, so run it once by hand before batching.
#
# Two things about this build that are easy to get wrong:
#
#  1. Gurobi is REQUIRED and cannot be avoided.  The README suggests dropping
#     the COMISO_FIELD define if you do not want CoMISo, but quadwild.pro links
#     Gurobi *outside* that condition (quadwild.pro:104-106):
#         INCLUDEPATH += $$GUROBI_PATH/include
#         LIBS += -L$$GUROBI_PATH/lib -l$$GUROBI_COMPILER -l$$GUROBI_LIB
#         DEFINES += GUROBI_DEFINED
#     Dropping CoMISo only drops CoMISo.  Get a (free) academic Gurobi licence
#     and set GUROBI_PATH / GUROBI_COMPILER / GUROBI_LIB below; the defaults in
#     libs.pri assume Gurobi 9.5 and will not match a newer install.
#
#  2. The stock release build defines NDEBUG, which switches OFF the asserts in
#     QuadWild's own field loader.  `assert(num == mesh.fn)` in Load4ROSY is
#     then compiled out, and a .rosy with the wrong face count stops aborting
#     and starts writing past the end of the face array instead.  We remove the
#     FINAL_RELEASE line so those asserts stay live -- the run is a few percent
#     slower and a corrupt input is a crash rather than silent corruption.
#
# Usage:
#   GUROBI_PATH=/opt/gurobi1102/linux64 ./build_quadwild.sh [--no-comiso]

set -euo pipefail

QUADWILD_DIR="${QUADWILD_DIR:-$PWD/quadwild-src}"
BOOST_PATH="${BOOST_PATH:-/usr/include/boost/}"
GUROBI_PATH="${GUROBI_PATH:-/opt/gurobi/linux64}"
JOBS="${JOBS:-$(nproc)}"
USE_COMISO=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-comiso) USE_COMISO=0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# ---------------------------------------------------------------- dependencies

missing=()
command -v qmake >/dev/null || missing+=("qt5-qmake qtbase5-dev")
[[ -f "$BOOST_PATH/boost/version.hpp" ]] || missing+=(libboost-dev)
[[ -d "$GUROBI_PATH/lib" ]] || missing+=("gurobi (set GUROBI_PATH)")
[[ -d /usr/include/eigen3 ]] || missing+=(libeigen3-dev)
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "missing prerequisites:" >&2
    printf '  - %s\n' "${missing[@]}" >&2
    echo >&2
    echo "Gurobi needs a licence (free for academic use) placed via GRB_LICENSE_FILE;" >&2
    echo "the build only needs its headers and libs." >&2
    exit 2
fi

# ------------------------------------------------------------------- detection

# libs.pri defaults to gurobi95 / gurobi_g++5.2, which only ever existed for
# Gurobi 9.5.  From Gurobi 10 the C++ interface ships as a *static* archive
# (libgurobi_c++.a, plus libgurobi_g++<ver>.a as an alias) instead of the old
# libgurobi_g++5.2.so, so the compiler-library name has to be derived from what
# is actually on disk.
shopt -s nullglob
gurobi_libs=("$GUROBI_PATH"/lib/libgurobi[0-9]*.so)
cpp_static=("$GUROBI_PATH"/lib/libgurobi_c++.a)
cpp_gxx=("$GUROBI_PATH"/lib/libgurobi_g++*.a "$GUROBI_PATH"/lib/libgurobi_g++*.so)
shopt -u nullglob

if [[ ${#gurobi_libs[@]} -eq 0 ]]; then
    echo "no Gurobi shared library (libgurobi<ver>.so) under $GUROBI_PATH/lib" >&2
    exit 2
fi
GUROBI_LIB="${GUROBI_LIB:-$(basename "${gurobi_libs[0]}" | sed 's/^lib//; s/\.so.*$//')}"

if [[ -n "${GUROBI_COMPILER:-}" ]]; then
    :
elif [[ ${#cpp_static[@]} -gt 0 ]]; then
    GUROBI_COMPILER="$(basename "${cpp_static[0]}" | sed 's/^lib//; s/\.a$//')"
elif [[ ${#cpp_gxx[@]} -gt 0 ]]; then
    GUROBI_COMPILER="$(basename "${cpp_gxx[0]}" | sed 's/^lib//; s/\.\(a\|so\).*$//')"
else
    echo "no Gurobi C++ interface (libgurobi_c++.a or libgurobi_g++*) under $GUROBI_PATH/lib" >&2
    exit 2
fi

# The C++ interface is static from Gurobi 10 on, so it must come *after* the
# shared core library on the link line; the .pri emits them in the order
# GUROBI_COMPILER then GUROBI_LIB, which is what we want.
echo "Gurobi: path=$GUROBI_PATH lib=$GUROBI_LIB compiler=$GUROBI_COMPILER"

# A pip-installed gurobipy carries a free restricted licence, but it is
# Python-only: the C++ runtime rejects it with
#   GRB ERROR 10009: PIP license can only be used from gurobipy interface
# Compiling works without any licence; *running* needs one of the free
# registered licences (academic, or the size-limited named-user one).
if [[ ! -f "${GRB_LICENSE_FILE:-/nonexistent}" && ! -f "$HOME/gurobi.lic" \
      && ! -f "$GUROBI_PATH/gurobi.lic" ]]; then
    for candidate in "$GUROBI_PATH"/../gurobi.lic /opt/gurobi/gurobi.lic; do
        [[ -f "$candidate" ]] && break
    done
    echo "note: no Gurobi licence found (GRB_LICENSE_FILE, ~/gurobi.lic, $GUROBI_PATH/gurobi.lic)." >&2
    echo "      the build will succeed; running quadwild will not." >&2
fi

# ----------------------------------------------------------------------- fetch

if [[ ! -d "$QUADWILD_DIR" ]]; then
    git clone --recursive https://github.com/nicopietroni/quadwild "$QUADWILD_DIR"
fi
cd "$QUADWILD_DIR"
git submodule update --init --recursive

# --------------------------------------------------------------- patch libs.pri

sed -i \
    -e "s|^BOOST_PATH *=.*|BOOST_PATH          = ${BOOST_PATH%/}/|" \
    -e "s|^GUROBI_PATH *=.*|GUROBI_PATH         = ${GUROBI_PATH%/}/|" \
    -e "s|^GUROBI_COMPILER *=.*|GUROBI_COMPILER     = ${GUROBI_COMPILER}|" \
    -e "s|^GUROBI_LIB *=.*|GUROBI_LIB          = ${GUROBI_LIB}|" \
    libs/libs.pri

if [[ "$USE_COMISO" -eq 0 ]]; then
    sed -i 's|^DEFINES += COMISO_FIELD|#DEFINES += COMISO_FIELD|' libs/libs.pri
    echo "CoMISo disabled (Gurobi is still linked -- see the header of this script)"
fi

# -------------------------------------------------------- keep the asserts live

if grep -qE '^[[:space:]]*CONFIG \+= FINAL_RELEASE' quadwild/quadwild.pro; then
    sed -i 's|^\([[:space:]]*\)CONFIG += FINAL_RELEASE|\1# CONFIG += FINAL_RELEASE  # removed: it adds -DNDEBUG, which disables the .rosy face-count assert|' \
        quadwild/quadwild.pro
    echo "removed FINAL_RELEASE: NDEBUG stays undefined, QuadWild's asserts stay live"
fi

# ------------------------------------------------------------------- CoMISo

if [[ "$USE_COMISO" -eq 1 ]]; then
    if [[ ! -f libs/CoMISo/build/Build/lib/CoMISo/libCoMISo.a ]]; then
        echo "building CoMISo (needs libblas-dev / liblapack-dev)"
        ( cd libs/CoMISo && mkdir -p build && cd build && cmake .. && make -j"$JOBS" )
    fi
fi

# --------------------------------------------------------------------- build

( cd quadwild && qmake quadwild.pro && make -j"$JOBS" )

BINARY="$QUADWILD_DIR/quadwild/quadwild"
if [[ ! -x "$BINARY" ]]; then
    echo "build finished but $BINARY is missing" >&2
    exit 1
fi
echo
echo "built: $BINARY"
sha256sum "$BINARY"
echo
echo "Record that hash in the run's protocol; a rebuilt binary is a different"
echo "backend and its results are not interchangeable with an older run."
