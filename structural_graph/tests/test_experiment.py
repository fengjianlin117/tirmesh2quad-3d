from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

import structural_pipeline.experiments.runner as experiment_module
from structural_pipeline.core.io import ContractError
from structural_pipeline.experiments.runner import run_experiment_matrix, source_snapshot


def _git_source(path: Path, name: str) -> dict:
    path.mkdir()
    source = path / "source.txt"
    source.write_text(name + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "source.txt"], check=True)
    subprocess.run(
        [
            "git", "-C", str(path),
            "-c", "user.name=Structural Tests",
            "-c", "user.email=structural-tests@example.invalid",
            "commit", "-q", "-m", "fixture",
        ],
        check=True,
    )
    return {"name": name, "path": str(path), "files": ["source.txt"]}


def _matrix_context(tmp_path: Path, monkeypatch):
    runs = tmp_path / "research_runs"
    worktrees = tmp_path / "research_worktrees"
    run_name = "codex_structural_test"
    run_root = runs / run_name
    worktree_root = worktrees / run_name
    matrices = run_root / "matrices"
    matrices.mkdir(parents=True)
    worktree_root.mkdir(parents=True)
    monkeypatch.setattr(
        "structural_pipeline.experiments.runner._RESEARCH_RUNS_ROOT", runs
    )
    monkeypatch.setattr(
        "structural_pipeline.experiments.runner._RESEARCH_WORKTREES_ROOT", worktrees
    )
    frozen = run_root / "frozen_config.json"
    frozen.write_text('{"fixture":true}\n', encoding="utf-8")
    input_path = run_root / "input.obj"
    input_path.write_text("fixture input\n", encoding="utf-8")
    sources = [
        _git_source(worktree_root / "NeurCross", "neurcross"),
        _git_source(worktree_root / "backend", "backend"),
    ]
    return run_root, worktree_root, matrices, frozen, input_path, sources


def _spec(frozen: Path, input_path: Path, sources: list[dict], job: dict) -> dict:
    return {
        "schema_version": "trimesh2quad.experiment_matrix.v1",
        "frozen_config": str(frozen),
        "inputs": [str(input_path)],
        "sources": sources,
        "jobs": [job],
    }


def test_source_snapshot_name_cannot_escape(tmp_path):
    provenance = tmp_path / "provenance"
    provenance.mkdir()
    with pytest.raises(ContractError, match="snapshot name"):
        source_snapshot({"name": "../escape", "path": str(tmp_path)}, provenance)
    assert not (tmp_path / "escape.diff").exists()


def test_matrix_output_must_stay_in_registered_run(tmp_path, monkeypatch):
    runs = tmp_path / "research_runs"
    worktrees = tmp_path / "research_worktrees"
    runs.mkdir()
    worktrees.mkdir()
    monkeypatch.setattr(
        "structural_pipeline.experiments.runner._RESEARCH_RUNS_ROOT", runs
    )
    monkeypatch.setattr(
        "structural_pipeline.experiments.runner._RESEARCH_WORKTREES_ROOT", worktrees
    )
    with pytest.raises(ContractError, match="stay under"):
        run_experiment_matrix({}, tmp_path / "outside", max_parallel=1)


def test_success_records_replay_paths_inventory_and_source_hashes(
    tmp_path, monkeypatch
):
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    code = (
        "from pathlib import Path; import sys; "
        "p=Path(sys.argv[1]); (p/'result.txt').write_text('ok',encoding='utf-8')"
    )
    job = {
        "id": "success",
        "argv": [sys.executable, "-c", code, "{attempt_dir}"],
        "cwd": str(worktree / "backend"),
        "requires_gpu": False,
        "environment": {"PYTHONDONTWRITEBYTECODE": "1"},
        "expected_outputs": ["{attempt_dir}/result.txt"],
        "timeout_seconds": 30,
    }
    output = matrices / "success"
    report = run_experiment_matrix(
        _spec(frozen, input_path, sources, job), output, max_parallel=1
    )
    assert report["execution_success_count"] == 1
    attempt_path = output / "jobs/success/attempt_00/attempt.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    assert attempt["execution_success"]
    assert str(output) in attempt["replay_argv"][-1]
    assert ".tmp-" in attempt["executed_argv"][-1]
    artifacts = {item["path"]: item for item in attempt["artifacts"]}
    assert artifacts["result.txt"]["sha256"]
    assert artifacts["stdout.log"]["sha256"]
    for source in report["sources"]:
        assert source["git_status_porcelain"] == []
        assert source["git_tree"]
        assert source["diff_sha256"]
        assert source["files_sha256"]["source.txt"]


def test_infrastructure_retry_preserves_every_attempt(tmp_path, monkeypatch):
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    code = (
        "from pathlib import Path; import sys; p=Path(sys.argv[1]); "
        "first=p.name.endswith('00'); "
        "(p/'result.txt').write_text('ok',encoding='utf-8') if not first else None; "
        "sys.exit(75 if first else 0)"
    )
    job = {
        "id": "retry",
        "argv": [sys.executable, "-c", code, "{attempt_dir}"],
        "cwd": str(worktree / "backend"),
        "requires_gpu": False,
        "environment": {},
        "expected_outputs": ["{attempt_dir}/result.txt"],
        "timeout_seconds": 30,
        "infrastructure_retries": 1,
        "infrastructure_returncodes": [75],
    }
    output = matrices / "retry"
    report = run_experiment_matrix(
        _spec(frozen, input_path, sources, job), output, max_parallel=1
    )
    assert report["execution_success_count"] == 1
    first = json.loads(
        (output / "jobs/retry/attempt_00/attempt.json").read_text(encoding="utf-8")
    )
    second = json.loads(
        (output / "jobs/retry/attempt_01/attempt.json").read_text(encoding="utf-8")
    )
    assert first["failure_class"] == "infrastructure"
    assert not first["execution_success"]
    assert second["execution_success"]
    assert (output / "jobs/retry/attempt_00/stdout.log").is_file()
    assert (output / "jobs/retry/attempt_01/result.txt").read_text() == "ok"


def test_malformed_job_is_rejected_before_output_creation(tmp_path, monkeypatch):
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    job = {
        "id": "bad",
        "argv": ["true"],
        "cwd": str(worktree / "backend"),
        "requires_gpu": "yes",
        "gpu_id": 0,
        "expected_outputs": ["{attempt_dir}/result.txt"],
    }
    output = matrices / "bad"
    with pytest.raises(ContractError, match="requires_gpu"):
        run_experiment_matrix(
            _spec(frozen, input_path, sources, job), output, max_parallel=1
        )
    assert not output.exists()


def test_gpu_snapshot_reports_na_as_recordable_runtime_error(monkeypatch):
    monkeypatch.setattr(
        experiment_module,
        "_run_text",
        lambda argv, cwd=None: (0, "0, GPU-fixture, N/A, 0\n", ""),
    )
    with pytest.raises(RuntimeError, match=r"memory\.used.*N/A"):
        experiment_module._gpu_snapshot()


def test_gpu_snapshot_records_required_compute_process_fields(monkeypatch):
    def fake_run(argv, cwd=None):
        query = next((value for value in argv if value.startswith("--query-")), "")
        if query.startswith("--query-gpu="):
            return 0, "0, GPU-fixture, 5, 0\n", ""
        assert query == (
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory"
        )
        return 0, "GPU-fixture, 1234, python, 2048\n", ""

    monkeypatch.setattr(experiment_module, "_run_text", fake_run)
    snapshot = experiment_module._gpu_snapshot()
    assert snapshot["compute_processes"] == [{
        "gpu_uuid": "GPU-fixture",
        "pid": 1234,
        "process_name": "python",
        "used_memory_mib": 2048,
    }]
    assert snapshot["compute_process_argv"][1].endswith(
        "gpu_uuid,pid,process_name,used_memory")


def test_gpu_preflight_error_preserves_attempt_provenance_and_retries(
    tmp_path, monkeypatch
):
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )

    def reject_na(*args, **kwargs):
        raise RuntimeError(
            "nvidia-smi GPU memory.used is not an integer in row "
            "'0, GPU-fixture, N/A, 0': 'N/A'"
        )

    monkeypatch.setattr(experiment_module, "preflight_gpu", reject_na)
    job = {
        "id": "gpu-na",
        "argv": [sys.executable, "-c", "raise AssertionError('must not launch')"],
        "cwd": str(worktree / "backend"),
        "requires_gpu": True,
        "gpu_id": 0,
        "environment": {},
        "expected_outputs": ["{attempt_dir}/never.txt"],
        "timeout_seconds": 30,
        "infrastructure_retries": 1,
        "infrastructure_returncodes": [75],
    }
    output = matrices / "gpu-na"
    report = run_experiment_matrix(
        _spec(frozen, input_path, sources, job), output, max_parallel=1
    )
    assert report["infrastructure_failure_count"] == 1
    for attempt_index in range(2):
        attempt_dir = output / f"jobs/gpu-na/attempt_{attempt_index:02d}"
        attempt = json.loads(
            (attempt_dir / "attempt.json").read_text(encoding="utf-8")
        )
        assert attempt["returncode"] == 75
        assert attempt["failure_class"] == "infrastructure"
        assert attempt["gpu_preflight"] is None
        assert attempt["infrastructure_error"] == {
            "exception_type": "RuntimeError",
            "message": (
                "nvidia-smi GPU memory.used is not an integer in row "
                "'0, GPU-fixture, N/A, 0': 'N/A'"
            ),
        }
        assert "N/A" in (attempt_dir / "stderr.log").read_text(encoding="utf-8")
    assert not (output / "jobs/gpu-na/attempt_00/never.txt").exists()
    assert not (output / "jobs/gpu-na/attempt_01/never.txt").exists()


def test_matrix_timeout_preserves_partial_byte_logs(tmp_path, monkeypatch):
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    code = (
        "import sys,time; "
        "sys.stdout.buffer.write(b'partial-stdout-\\xff'); sys.stdout.flush(); "
        "sys.stderr.buffer.write(b'partial-stderr-\\xfe'); sys.stderr.flush(); "
        "time.sleep(3)"
    )
    job = {
        "id": "timeout-bytes",
        "argv": [sys.executable, "-c", code],
        "cwd": str(worktree / "backend"),
        "requires_gpu": False,
        "environment": {},
        "expected_outputs": ["{attempt_dir}/never.txt"],
        "timeout_seconds": 1,
    }
    output = matrices / "timeout-bytes"
    report = run_experiment_matrix(
        _spec(frozen, input_path, sources, job), output, max_parallel=1
    )
    assert report["execution_failure_count"] == 1
    attempt_dir = output / "jobs/timeout-bytes/attempt_00"
    attempt = json.loads(
        (attempt_dir / "attempt.json").read_text(encoding="utf-8")
    )
    assert attempt["returncode"] == 124
    assert attempt["timed_out"]
    assert attempt["failure_class"] == "execution"
    assert attempt["infrastructure_error"] is None
    assert (
        attempt_dir / "stdout.log"
    ).read_text(encoding="utf-8") == "partial-stdout-\ufffd"
    stderr = (attempt_dir / "stderr.log").read_text(encoding="utf-8")
    assert stderr.startswith("partial-stderr-\ufffd")
    assert "TIMEOUT" in stderr
    assert attempt["timeout_termination"]["strategy"] == "posix_process_group"


def test_timeout_kills_entire_posix_process_group(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("POSIX process-group semantics are required")
    _, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        experiment_module, "_PROCESS_TERM_GRACE_SECONDS", 0.1
    )
    child_code = (
        "import signal,time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(60)"
    )
    code = (
        "import signal,subprocess,sys,time; from pathlib import Path; "
        f"child=subprocess.Popen([sys.executable,'-c',{child_code!r}]); "
        "attempt=Path(sys.argv[1]); "
        "(attempt/'child.pid').write_text(str(child.pid),encoding='utf-8'); "
        "print(f'CHILD_PID={child.pid}',flush=True); "
        "time.sleep(60)"
    )
    job = {
        "id": "timeout-process-group",
        "argv": [sys.executable, "-c", code, "{attempt_dir}"],
        "cwd": str(worktree / "backend"),
        "requires_gpu": False,
        "environment": {},
        "expected_outputs": ["{attempt_dir}/child.pid"],
        "timeout_seconds": 1,
    }
    output = matrices / "timeout-process-group"
    child_pid = None
    try:
        report = run_experiment_matrix(
            _spec(frozen, input_path, sources, job), output, max_parallel=1
        )
        assert report["execution_failure_count"] == 1
        attempt_dir = output / "jobs/timeout-process-group/attempt_00"
        child_pid = int(
            (attempt_dir / "child.pid").read_text(encoding="utf-8")
        )
        attempt = json.loads(
            (attempt_dir / "attempt.json").read_text(encoding="utf-8")
        )
        assert attempt["returncode"] == 124
        assert attempt["timed_out"]
        termination = attempt["timeout_termination"]
        assert termination["strategy"] == "posix_process_group"
        assert termination["sigterm_sent"]
        assert termination["sigkill_sent"]
        assert termination["term_grace_expired"]
        assert f"CHILD_PID={child_pid}" in (
            attempt_dir / "stdout.log"
        ).read_text(encoding="utf-8")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            stat_path = Path(f"/proc/{child_pid}/stat")
            if not stat_path.exists():
                break
            if stat_path.read_text(encoding="utf-8").split()[2] == "Z":
                break
            time.sleep(0.02)
        else:
            pytest.fail(f"child process {child_pid} survived timeout cleanup")
    finally:
        if child_pid is not None:
            stat_path = Path(f"/proc/{child_pid}/stat")
            if stat_path.exists():
                try:
                    if stat_path.read_text(encoding="utf-8").split()[2] != "Z":
                        os.kill(child_pid, signal.SIGKILL)
                except (FileNotFoundError, ProcessLookupError):
                    pass


def test_expected_output_symlinks_fail_closed_and_inventory_does_not_follow(
    tmp_path, monkeypatch
):
    run_root, worktree, matrices, frozen, input_path, sources = _matrix_context(
        tmp_path, monkeypatch
    )
    external_directory = run_root / "external"
    external_directory.mkdir()
    external_file = external_directory / "result.txt"
    external_file.write_text("outside\n", encoding="utf-8")
    code = (
        "from pathlib import Path; import sys; "
        "attempt=Path(sys.argv[1]); target=Path(sys.argv[2]); directory=Path(sys.argv[3]); "
        "(attempt/'direct.txt').symlink_to(target); "
        "(attempt/'linked').symlink_to(directory,target_is_directory=True)"
    )
    job = {
        "id": "symlink-output",
        "argv": [
            sys.executable, "-c", code, "{attempt_dir}",
            str(external_file), str(external_directory),
        ],
        "cwd": str(worktree / "backend"),
        "requires_gpu": False,
        "environment": {},
        "expected_outputs": [
            "{attempt_dir}/direct.txt",
            "{attempt_dir}/linked/result.txt",
        ],
        "timeout_seconds": 30,
    }
    output = matrices / "symlink-output"
    report = run_experiment_matrix(
        _spec(frozen, input_path, sources, job), output, max_parallel=1
    )
    assert report["execution_failure_count"] == 1
    attempt = json.loads(
        (output / "jobs/symlink-output/attempt_00/attempt.json")
        .read_text(encoding="utf-8")
    )
    assert attempt["returncode"] == 0
    assert attempt["failure_class"] == "execution"
    assert len(attempt["expected_output_errors"]) == 2
    assert all(
        "symlink component" in reason
        for reason in attempt["expected_output_errors"].values()
    )
    artifacts = {item["path"]: item for item in attempt["artifacts"]}
    assert artifacts["direct.txt"]["kind"] == "symlink"
    assert artifacts["linked"]["kind"] == "symlink"
    assert "linked/result.txt" not in artifacts
    assert artifacts["direct.txt"]["sha256"] is None
