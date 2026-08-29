"""Build a project-local QEx runner against the pinned OpenMesh 11 installation."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

from ..core.io import (
    ContractError,
    atomic_output_dir,
    ensure_new_output,
    load_triangle_obj,
    sha256_file,
    write_json,
)
from ..evaluation.gates import gate2


def _run(argv: Sequence[str], log: Path, *, expected: set[int] = {0}) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log.write_text(
        "$ " + " ".join(argv) + "\n\n[stdout]\n" + completed.stdout
        + "\n[stderr]\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode not in expected:
        raise RuntimeError(
            f"command failed with {completed.returncode}; see {log}"
        )
    return completed


def build_qex(
    *,
    backend_root: Path,
    libqex_source: Path,
    openmesh_root: Path,
    libigl_root: Path,
    eigen_include: Path,
    output_dir: Path,
    smoke_mesh: Path | None = None,
    smoke_miq_prefix: Path | None = None,
) -> dict[str, Any]:
    roots = [
        backend_root.resolve(strict=True),
        libqex_source.resolve(strict=True),
        openmesh_root.resolve(strict=True),
        libigl_root.resolve(strict=True),
        eigen_include.resolve(strict=True),
    ]
    backend_root, libqex_source, openmesh_root, libigl_root, eigen_include = roots
    if (smoke_mesh is None) != (smoke_miq_prefix is None):
        raise ContractError(
            "QEx end-to-end smoke requires both mesh and MIQ prefix"
        )
    resolved_smoke_mesh: Path | None = None
    resolved_smoke_prefix: Path | None = None
    smoke_inputs: list[Path] = []
    if smoke_mesh is not None and smoke_miq_prefix is not None:
        resolved_smoke_mesh = smoke_mesh.expanduser().resolve(strict=True)
        resolved_smoke_prefix = smoke_miq_prefix.expanduser().resolve()
        smoke_inputs = [
            Path(f"{resolved_smoke_prefix}_uv.txt"),
            Path(f"{resolved_smoke_prefix}_fuv.txt"),
            Path(f"{resolved_smoke_prefix}_seams.txt"),
        ]
        missing_smoke = [str(path) for path in smoke_inputs if not path.is_file()]
        if missing_smoke:
            raise ContractError(f"QEx smoke MIQ prefix is incomplete: {missing_smoke}")
    source = backend_root / "src/backend/full_miq/run_qex_from_miq.cpp"
    required = [
        source,
        libqex_source / "CMakeLists.txt",
        libqex_source / "interfaces/c/qex.h",
        openmesh_root / "include/OpenMesh/Core/Mesh/PolyMeshT.hh",
        openmesh_root / "lib/libOpenMeshCore.so.11.0",
        openmesh_root / "lib/libOpenMeshTools.so.11.0",
        libigl_root / "include/igl/planarize_quad_mesh.h",
        eigen_include / "Eigen/Core",
    ]
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        raise ContractError(f"QEx build dependencies are missing: {missing}")
    allowed_root = Path("/mnt/data2/trimesh2quad").resolve(strict=True)
    lexical_output = Path(
        os.path.abspath(os.fspath(output_dir.expanduser()))
    )
    if allowed_root not in lexical_output.parents:
        raise ContractError("QEx build output must stay under /mnt/data2/trimesh2quad")
    output_resolved = ensure_new_output(lexical_output)
    if allowed_root not in output_resolved.parents:
        raise ContractError("QEx build output resolves outside /mnt/data2/trimesh2quad")

    with atomic_output_dir(output_resolved) as work:
        cmake_build = work / "libqex-build"
        configure = [
            "cmake",
            "-S", str(libqex_source),
            "-B", str(cmake_build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DOPENMESH_INCLUDE_DIR={openmesh_root / 'include'}",
            f"-DOPENMESH_LIBRARY_DIR={openmesh_root / 'lib'}",
            f"-DCMAKE_INSTALL_RPATH={openmesh_root / 'lib'}",
        ]
        _run(configure, work / "cmake-configure.log")
        build_argv = [
            "cmake", "--build", str(cmake_build), "--target", "QExStatic",
            "-j", "4",
        ]
        _run(build_argv, work / "cmake-build.log")
        static_library = cmake_build / "libQExStatic.a"
        if not static_library.is_file():
            raise RuntimeError("QExStatic build completed without libQExStatic.a")
        executable = work / "run_qex_from_miq"
        compile_argv = [
            "g++", "-std=c++17", "-O2", str(source),
            "-I", str(libqex_source / "interfaces/c"),
            "-I", str(openmesh_root / "include"),
            "-I", str(eigen_include),
            "-I", str(libigl_root / "include"),
            str(static_library),
            "-L", str(openmesh_root / "lib"),
            "-lOpenMeshCore", "-lOpenMeshTools",
            f"-Wl,-rpath,{openmesh_root / 'lib'}",
            "-o", str(executable),
        ]
        _run(compile_argv, work / "runner-build.log")
        os.chmod(executable, 0o755)
        ldd = _run(["ldd", str(executable)], work / "ldd.log")
        if "not found" in ldd.stdout or "not found" in ldd.stderr:
            raise RuntimeError("QEx runner has unresolved dynamic libraries")
        usage_argv = [str(executable)]
        usage = _run(usage_argv, work / "usage.log", expected={1})
        if "Usage:" not in usage.stderr:
            raise RuntimeError("QEx usage smoke did not emit the expected contract")

        def replay(argv: Sequence[str]) -> list[str]:
            return [
                str(value).replace(str(work), str(output_resolved))
                for value in argv
            ]

        smoke_record: dict[str, Any] | None = None
        smoke_argv: list[str] | None = None
        if resolved_smoke_mesh is not None and resolved_smoke_prefix is not None:
            smoke_quad = work / "end_to_end_smoke_quad.obj"
            smoke_argv = [
                str(executable),
                str(resolved_smoke_mesh),
                str(resolved_smoke_prefix),
                str(smoke_quad),
                "0",
                "0.02",
                "50",
            ]
            _run(smoke_argv, work / "end-to-end-smoke.log")
            if not smoke_quad.is_file() or smoke_quad.stat().st_size == 0:
                raise RuntimeError("QEx smoke returned success without a quad OBJ")
            smoke_gate2 = gate2(load_triangle_obj(resolved_smoke_mesh), smoke_quad)
            if not smoke_gate2["passed"]:
                raise RuntimeError(
                    f"QEx smoke output failed Gate 2: {smoke_gate2['reasons']}"
                )
            smoke_record = {
                "mesh": str(resolved_smoke_mesh),
                "mesh_sha256": sha256_file(resolved_smoke_mesh),
                "miq_prefix": str(resolved_smoke_prefix),
                "miq_input_sha256": {
                    path.name: sha256_file(path) for path in smoke_inputs
                },
                "quad_obj": str(output_resolved / smoke_quad.name),
                "quad_obj_sha256": sha256_file(smoke_quad),
                "executed_argv": smoke_argv,
                "replay_argv": replay(smoke_argv),
                "gate2": smoke_gate2,
            }
        commands = {
            "cmake_configure": {
                "executed_argv": configure,
                "replay_argv": replay(configure),
            },
            "cmake_build": {
                "executed_argv": build_argv,
                "replay_argv": replay(build_argv),
            },
            "runner_compile": {
                "executed_argv": compile_argv,
                "replay_argv": replay(compile_argv),
            },
            "ldd": {
                "executed_argv": ["ldd", str(executable)],
                "replay_argv": replay(["ldd", str(executable)]),
            },
            "usage": {
                "executed_argv": usage_argv,
                "replay_argv": replay(usage_argv),
            },
        }
        if smoke_argv is not None:
            commands["end_to_end_smoke"] = {
                "executed_argv": smoke_argv,
                "replay_argv": replay(smoke_argv),
            }
        manifest = {
            "schema_version": "trimesh2quad.qex_local_build.v2",
            "source": str(source),
            "source_sha256": sha256_file(source),
            "libqex_source": str(libqex_source),
            "libqex_static": str(
                output_resolved / "libqex-build/libQExStatic.a"
            ),
            "libqex_static_sha256": sha256_file(static_library),
            "openmesh_root": str(openmesh_root),
            "openmesh_core_sha256": sha256_file(
                openmesh_root / "lib/libOpenMeshCore.so.11.0"
            ),
            "executable": str(output_resolved / executable.name),
            "executable_sha256": sha256_file(executable),
            "rpath": str(openmesh_root / "lib"),
            "commands": commands,
            "ldd_verified": True,
            "usage_verified": True,
            "end_to_end_smoke_verified": smoke_record is not None,
            "end_to_end_smoke": smoke_record,
        }
        write_json(work / "build_manifest.json", manifest)
        # CMake intermediates are retained as provenance, inside the isolated build only.
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-root", required=True, type=Path)
    parser.add_argument("--libqex-source", required=True, type=Path)
    parser.add_argument("--openmesh-root", required=True, type=Path)
    parser.add_argument("--libigl-root", required=True, type=Path)
    parser.add_argument("--eigen-include", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke-mesh", type=Path)
    parser.add_argument("--smoke-miq-prefix", type=Path)
    args = parser.parse_args()
    build_qex(
        backend_root=args.backend_root,
        libqex_source=args.libqex_source,
        openmesh_root=args.openmesh_root,
        libigl_root=args.libigl_root,
        eigen_include=args.eigen_include,
        output_dir=args.output,
        smoke_mesh=args.smoke_mesh,
        smoke_miq_prefix=args.smoke_miq_prefix,
    )


if __name__ == "__main__":
    main()
