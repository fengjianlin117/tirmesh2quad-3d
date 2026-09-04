from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from structural_pipeline.core.io import write_pd_files
from structural_pipeline.workflows.backend import QExConfig, run_qex_only
from structural_pipeline.workflows.selection import MIQConfig, run_miq_only


def _runnable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o700)
    return path


def _field(mesh) -> np.ndarray:
    result = np.empty((mesh.face_count, 6), dtype=np.float64)
    for face_id, normal in enumerate(mesh.face_normals):
        axis = np.asarray([1.0, 0.0, 0.0])
        if abs(float(normal @ axis)) > 0.9:
            axis = np.asarray([0.0, 1.0, 0.0])
        first = np.cross(normal, axis)
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        result[face_id] = np.r_[first, second]
    return result


def _raise_timeout(*args, **kwargs):
    raise subprocess.TimeoutExpired(
        cmd=args[0],
        timeout=kwargs["timeout"],
        output=b"partial-stdout-\xff",
        stderr=b"partial-stderr-\xfe",
    )


def test_miq_timeout_preserves_partial_byte_logs(tetra_mesh, tmp_path, monkeypatch):
    pd1 = tmp_path / "PD1.txt"
    pd2 = tmp_path / "PD2.txt"
    write_pd_files(tetra_mesh, _field(tetra_mesh), pd1, pd2)
    executable = _runnable(tmp_path / "miq")
    monkeypatch.setattr("structural_pipeline.workflows.selection.subprocess.run", _raise_timeout)

    output = tmp_path / "miq-timeout"
    evaluation = run_miq_only(
        tetra_mesh,
        pd1,
        pd2,
        output,
        MIQConfig(executable=executable, timeout_seconds=1),
        edges=None,
    )
    assert evaluation.returncode == 124
    assert evaluation.run_record["timed_out"]
    assert evaluation.run_record["replay_argv"][:5] == [
        "${MIQ_EXECUTABLE}", "${INPUT_MESH}",
        "${FIELD_ADAPTER_DIR}/PD1.txt", "${FIELD_ADAPTER_DIR}/PD2.txt",
        "${MIQ_ATTEMPT_DIR}/miq",
    ]
    assert len(evaluation.run_record["executed_argv"]) == 6
    assert evaluation.run_record["executed_argv"][2] == str(pd1.resolve())
    assert evaluation.run_record["input_artifacts"]["pd1"]["sha256"]
    assert (output / "stdout.log").read_text(encoding="utf-8") == "partial-stdout-\ufffd"
    stderr = (output / "stderr.log").read_text(encoding="utf-8")
    assert stderr.startswith("partial-stderr-\ufffd")
    assert "TIMEOUT after 1s" in stderr


def test_miq_optional_edges_are_the_only_optional_argument(
    tetra_mesh, tmp_path, monkeypatch
):
    pd1 = tmp_path / "PD1-edges.txt"
    pd2 = tmp_path / "PD2-edges.txt"
    write_pd_files(tetra_mesh, _field(tetra_mesh), pd1, pd2)
    executable = _runnable(tmp_path / "miq-edges")
    monkeypatch.setattr(
        "structural_pipeline.workflows.selection.subprocess.run", _raise_timeout
    )

    output = tmp_path / "miq-edges-timeout"
    evaluation = run_miq_only(
        tetra_mesh,
        pd1,
        pd2,
        output,
        MIQConfig(executable=executable, gsize=30, timeout_seconds=1),
        edges=[tetra_mesh.edges[0]],
    )

    argv = evaluation.run_record["executed_argv"]
    assert len(argv) == 7
    assert argv[5] == "30"
    assert argv[6].endswith("hard_edges.txt")
    assert (output / "hard_edges.txt").read_text(encoding="utf-8").strip()


def test_qex_timeout_preserves_partial_byte_logs(tetra_mesh, tmp_path, monkeypatch):
    prefix = tmp_path / "miq"
    for suffix in ("_uv.txt", "_fuv.txt", "_seams.txt"):
        Path(f"{prefix}{suffix}").write_text("fixture\n", encoding="utf-8")
    executable = _runnable(tmp_path / "qex")
    monkeypatch.setattr("structural_pipeline.workflows.backend.subprocess.run", _raise_timeout)

    output = tmp_path / "qex-timeout"
    evaluation = run_qex_only(
        tetra_mesh,
        prefix,
        output,
        QExConfig(executable=executable, timeout_seconds=1),
    )
    assert evaluation.returncode == 124
    assert evaluation.run_record["timed_out"]
    assert evaluation.run_record["replay_argv"][:4] == [
        "${QEX_EXECUTABLE}", "${INPUT_MESH}",
        "${MIQ_ATTEMPT_DIR}/miq", "${QEX_ATTEMPT_DIR}/quad.obj",
    ]
    assert evaluation.run_record["input_artifacts"]["miq_uv.txt"]["sha256"]
    assert (output / "stdout.log").read_text(encoding="utf-8") == "partial-stdout-\ufffd"
    stderr = (output / "stderr.log").read_text(encoding="utf-8")
    assert stderr.startswith("partial-stderr-\ufffd")
    assert "TIMEOUT after 1s" in stderr


def test_miq_overflow_uv_publishes_rc65_diagnostic_attempt(
    tetra_mesh, tmp_path, monkeypatch
):
    pd1 = tmp_path / "overflow-PD1.txt"
    pd2 = tmp_path / "overflow-PD2.txt"
    write_pd_files(tetra_mesh, _field(tetra_mesh), pd1, pd2)
    executable = _runnable(tmp_path / "miq-overflow")

    def produce_overflow(argv, **kwargs):
        prefix = Path(argv[4])
        Path(f"{prefix}_uv.txt").write_text(
            "3 2\n"
            "1e308 1e308\n"
            "-1e308 1e308\n"
            "1e308 -1e308\n",
            encoding="utf-8",
        )
        Path(f"{prefix}_fuv.txt").write_text(
            "4 3\n0 1 2\n0 1 2\n0 1 2\n0 1 2\n",
            encoding="utf-8",
        )
        Path(f"{prefix}_seams.txt").write_text("fixture\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "backend stdout\n", "")

    monkeypatch.setattr(
        "structural_pipeline.workflows.selection.subprocess.run", produce_overflow
    )
    output = tmp_path / "miq-overflow-attempt"
    evaluation = run_miq_only(
        tetra_mesh,
        pd1,
        pd2,
        output,
        MIQConfig(executable=executable, timeout_seconds=1),
        edges=None,
    )
    assert evaluation.returncode == 65
    assert evaluation.diagnostics is None
    assert evaluation.run_record["returncode"] == 65
    assert "ContractError" in evaluation.run_record["uv_diagnostic_error"]
    assert "signed-area" in evaluation.run_record["uv_diagnostic_error"]
    assert (output / "run.json").is_file()
    assert (output / "miq_uv.txt").is_file()
