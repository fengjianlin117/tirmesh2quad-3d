"""Declarative, immutable experiment-matrix runner with GPU launch guards."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..core.io import (
    ContractError,
    atomic_output_dir,
    decode_subprocess_output,
    ensure_new_output,
    sha256_file,
    write_json,
)


_PROJECT_ROOT = Path("/mnt/data2/trimesh2quad")
_RESEARCH_RUNS_ROOT = _PROJECT_ROOT / "research_runs"
_RESEARCH_WORKTREES_ROOT = _PROJECT_ROOT / "research_worktrees"
_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_RUN_NAME = re.compile(r"^codex_structural_[A-Za-z0-9_.-]+$")
_REQUIRED_SOURCE_NAMES = {"neurcross", "backend"}
_PROCESS_TERM_GRACE_SECONDS = 2.0


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _canonical_sha(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _run_text(argv: Sequence[str], cwd: Path | None = None) -> tuple[int, str, str]:
    result = subprocess.run(
        list(argv), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", check=False,
    )
    return int(result.returncode), result.stdout, result.stderr


@dataclass(frozen=True)
class _AttemptProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    timeout_termination: dict[str, Any] | None


def _merge_process_output(partial: str, completed: str | bytes | None) -> str:
    final = decode_subprocess_output(completed)
    if not partial or final.startswith(partial):
        return final
    if partial.startswith(final):
        return partial
    return partial + final


def _signal_process_group(process: subprocess.Popen, sig: int) -> bool:
    try:
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig == getattr(signal, "SIGTERM", None):
            process.terminate()
        else:
            process.kill()
        return True
    except ProcessLookupError:
        return False


def _run_attempt_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: int,
) -> _AttemptProcessResult:
    use_process_group = os.name == "posix"
    process = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=use_process_group,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return _AttemptProcessResult(
            int(process.returncode), stdout, stderr, False, None
        )
    except subprocess.TimeoutExpired as first_timeout:
        stdout = decode_subprocess_output(first_timeout.stdout)
        stderr = decode_subprocess_output(first_timeout.stderr)
        term_signal = signal.SIGTERM
        kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
        term_sent = _signal_process_group(process, term_signal)
        grace_timed_out = False
        try:
            term_stdout, term_stderr = process.communicate(
                timeout=_PROCESS_TERM_GRACE_SECONDS
            )
            stdout = _merge_process_output(stdout, term_stdout)
            stderr = _merge_process_output(stderr, term_stderr)
        except subprocess.TimeoutExpired as term_timeout:
            grace_timed_out = True
            stdout = _merge_process_output(stdout, term_timeout.stdout)
            stderr = _merge_process_output(stderr, term_timeout.stderr)
        kill_sent = _signal_process_group(process, kill_signal)
        if grace_timed_out or process.poll() is None:
            final_stdout, final_stderr = process.communicate()
            stdout = _merge_process_output(stdout, final_stdout)
            stderr = _merge_process_output(stderr, final_stderr)
        stderr += f"\nTIMEOUT after {timeout_seconds}s\n"
        return _AttemptProcessResult(
            124,
            stdout,
            stderr,
            True,
            {
                "strategy": (
                    "posix_process_group" if use_process_group else "direct_process"
                ),
                "process_group_id": process.pid if use_process_group else None,
                "sigterm_sent": term_sent,
                "sigkill_sent": kill_sent,
                "term_grace_seconds": _PROCESS_TERM_GRACE_SECONDS,
                "term_grace_expired": grace_timed_out,
            },
        )


def source_snapshot(source: Mapping[str, Any], output: Path) -> dict[str, Any]:
    name = str(source["name"])
    if not _JOB_ID.fullmatch(name):
        raise ContractError(f"invalid source snapshot name {name!r}")
    output_root = output.resolve(strict=True)
    diff_path = (output_root / f"{name}.diff").resolve()
    if diff_path.parent != output_root:
        raise ContractError(f"source snapshot path escapes provenance: {name!r}")
    root = Path(source["path"]).expanduser().resolve(strict=True)
    files = [Path(item) for item in source.get("files", [])]
    code, head, head_error = _run_text(["git", "-C", str(root), "rev-parse", "HEAD"])
    tree_code, tree, tree_error = _run_text(
        ["git", "-C", str(root), "rev-parse", "HEAD^{tree}"]
    )
    code_status, status, status_error = _run_text(
        ["git", "-C", str(root), "status", "--porcelain=v1"]
    )
    code_diff, diff, diff_error = _run_text(
        ["git", "-C", str(root), "diff", "--no-ext-diff", "--binary", "HEAD", "--"]
    )
    if code or tree_code or code_status or code_diff:
        raise ContractError(
            f"cannot snapshot Git source {name}: "
            f"{head_error}{tree_error}{status_error}{diff_error}"
        )
    if status.strip():
        raise ContractError(
            f"source {name} must be a clean committed worktree; status={status!r}"
        )
    with diff_path.open("x", encoding="utf-8") as stream:
        stream.write(diff)
    hashes: dict[str, str] = {}
    for relative in files:
        candidate = (root / relative).resolve(strict=True)
        if root != candidate and root not in candidate.parents:
            raise ContractError(f"source file escapes root: {relative}")
        hashes[relative.as_posix()] = sha256_file(candidate)
    return {
        "name": name,
        "path": str(root),
        "git_head": head.strip(),
        "git_tree": tree.strip(),
        "git_status_porcelain": [],
        "diff_file": f"{name}.diff",
        "diff_sha256": sha256_file(diff_path),
        "files_sha256": hashes,
    }


def _nvidia_int(value: str, *, field: str, row: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(
            f"nvidia-smi {field} is not an integer in row {row!r}: {value!r}"
        ) from exc


def _gpu_snapshot() -> dict[str, Any]:
    gpu_argv = [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    code, stdout, stderr = _run_text(gpu_argv)
    if code:
        raise RuntimeError(f"GPU inventory failed: {stderr.strip()}")
    gpus: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            raise RuntimeError(f"unexpected nvidia-smi GPU row: {line!r}")
        gpus.append({
            "index": _nvidia_int(parts[0], field="GPU index", row=line),
            "uuid": parts[1],
            "memory_used_mib": _nvidia_int(
                parts[2], field="GPU memory.used", row=line
            ),
            "utilization_percent": _nvidia_int(
                parts[3], field="GPU utilization", row=line
            ),
        })
    process_argv = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    process_code, process_stdout, process_stderr = _run_text(process_argv)
    if process_code:
        raise RuntimeError(f"GPU process inventory failed: {process_stderr.strip()}")
    processes: list[dict[str, Any]] = []
    for line in process_stdout.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            raise RuntimeError(f"unexpected nvidia-smi process row: {line!r}")
        processes.append({
            "gpu_uuid": parts[0],
            "pid": _nvidia_int(parts[1], field="compute PID", row=line),
            "process_name": parts[2],
            "used_memory_mib": _nvidia_int(
                parts[3], field="compute used_memory", row=line
            ),
        })
    return {
        "captured_at_utc": _utc(), "gpu_argv": gpu_argv,
        "compute_process_argv": process_argv, "gpus": gpus,
        "compute_processes": processes,
    }


def preflight_gpu(gpu_id: int, *, max_idle_memory_mib: int = 10) -> dict[str, Any]:
    snapshot = _gpu_snapshot()
    matches = [row for row in snapshot["gpus"] if row["index"] == gpu_id]
    if len(matches) != 1:
        raise RuntimeError(f"GPU {gpu_id} is not uniquely present")
    gpu = matches[0]
    reasons: list[str] = []
    if gpu["memory_used_mib"] > max_idle_memory_mib:
        reasons.append(f"memory.used={gpu['memory_used_mib']} MiB > {max_idle_memory_mib}")
    if gpu["utilization_percent"] != 0:
        reasons.append(f"utilization={gpu['utilization_percent']}%")
    if any(x["gpu_uuid"] == gpu["uuid"] for x in snapshot["compute_processes"]):
        reasons.append("GPU has a compute process")
    snapshot["requested_gpu"] = gpu_id
    snapshot["idle_conditions"] = {
        "max_memory_used_mib": max_idle_memory_mib,
        "utilization_must_equal_percent": 0,
        "compute_process_count_must_equal": 0,
    }
    snapshot["passed"] = not reasons
    snapshot["reasons"] = reasons
    return snapshot


def _substitute(value: str, *, job_dir: Path, attempt_dir: Path) -> str:
    return value.replace("{job_dir}", str(job_dir)).replace(
        "{attempt_dir}", str(attempt_dir)
    )


def _inside(root: Path, path: Path) -> bool:
    return path == root or root in path.parents


def _expected_output_error(attempt_dir: Path, path: Path) -> str | None:
    root = attempt_dir.resolve(strict=True)
    if not _inside(root, path):
        return f"expected output is lexically outside attempt directory: {path}"
    current = root
    final_stat: os.stat_result | None = None
    for component in path.relative_to(root).parts:
        current = current / component
        try:
            final_stat = os.lstat(current)
        except FileNotFoundError:
            return f"expected output is missing: {path}"
        if stat.S_ISLNK(final_stat.st_mode):
            relative = current.relative_to(root).as_posix()
            return f"expected output contains symlink component: {relative}"
    if final_stat is None:
        return "expected output cannot be the pre-existing attempt directory"
    if not (stat.S_ISREG(final_stat.st_mode) or stat.S_ISDIR(final_stat.st_mode)):
        return f"expected output has unsupported filesystem type: {path}"
    try:
        resolved = path.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as exc:
        return f"expected output cannot be strictly resolved: {type(exc).__name__}: {exc}"
    if not _inside(root, resolved):
        return f"expected output resolves outside attempt directory: {resolved}"
    return None


def _inventory(root: Path) -> list[dict[str, Any]]:
    root = root.resolve(strict=True)
    result: list[dict[str, Any]] = []
    for directory, directory_names, file_names in os.walk(
        root, topdown=True, followlinks=False
    ):
        current = Path(directory)
        retained_directories: list[str] = []
        for name in sorted(directory_names):
            path = current / name
            metadata = os.lstat(path)
            relative = path.relative_to(root).as_posix()
            if stat.S_ISLNK(metadata.st_mode):
                result.append({
                    "path": relative,
                    "kind": "symlink",
                    "bytes": metadata.st_size,
                    "target": os.readlink(path),
                    "sha256": None,
                })
            elif stat.S_ISDIR(metadata.st_mode):
                retained_directories.append(name)
            else:
                result.append({
                    "path": relative,
                    "kind": "special",
                    "bytes": metadata.st_size,
                    "sha256": None,
                })
        directory_names[:] = retained_directories
        for name in sorted(file_names):
            path = current / name
            if path == root / "attempt.json":
                continue
            metadata = os.lstat(path)
            relative = path.relative_to(root).as_posix()
            if stat.S_ISLNK(metadata.st_mode):
                result.append({
                    "path": relative,
                    "kind": "symlink",
                    "bytes": metadata.st_size,
                    "target": os.readlink(path),
                    "sha256": None,
                })
            elif stat.S_ISREG(metadata.st_mode):
                result.append({
                    "path": relative,
                    "kind": "file",
                    "bytes": metadata.st_size,
                    "sha256": sha256_file(path),
                })
            else:
                result.append({
                    "path": relative,
                    "kind": "special",
                    "bytes": metadata.st_size,
                    "sha256": None,
                })
    result.sort(key=lambda item: item["path"])
    return result


def _validate_source_spec(source: Mapping[str, Any], allowed_root: Path) -> None:
    name = source.get("name")
    if not isinstance(name, str) or not _JOB_ID.fullmatch(name):
        raise ContractError(f"invalid source snapshot name {name!r}")
    path_value = source.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise ContractError(f"source {name}: path must be a nonempty string")
    root = Path(path_value).expanduser().resolve(strict=True)
    if root != allowed_root and allowed_root not in root.parents:
        raise ContractError(f"source {name}: path must stay under {allowed_root}")
    files = source.get("files")
    if (
        not isinstance(files, list)
        or not files
        or not all(isinstance(item, str) and item for item in files)
        or len(files) != len(set(files))
    ):
        raise ContractError(
            f"source {name}: files must be a nonempty unique string list"
        )


def _validate_job(job: Mapping[str, Any], allowed_cwd_root: Path) -> None:
    if not isinstance(job, Mapping):
        raise ContractError("every experiment job must be an object")
    job_id = job.get("id")
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ContractError(f"invalid experiment job id {job_id!r}")
    argv = job.get("argv")
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(value, str) and value for value in argv)
    ):
        raise ContractError(f"job {job_id}: argv must be a nonempty string list")
    cwd_value = job.get("cwd")
    if not isinstance(cwd_value, str) or not cwd_value:
        raise ContractError(f"job {job_id}: cwd must be a nonempty path")
    cwd = Path(cwd_value).expanduser().resolve(strict=True)
    if cwd != allowed_cwd_root and allowed_cwd_root not in cwd.parents:
        raise ContractError(
            f"job {job_id}: cwd must remain under {allowed_cwd_root}"
        )
    requires_gpu = job.get("requires_gpu", False)
    if type(requires_gpu) is not bool:
        raise ContractError(f"job {job_id}: requires_gpu must be a JSON boolean")
    if requires_gpu:
        if type(job.get("gpu_id")) is not int or job["gpu_id"] < 0:
            raise ContractError(
                f"job {job_id}: GPU jobs require a nonnegative integer gpu_id"
            )
    elif "gpu_id" in job:
        raise ContractError(f"job {job_id}: CPU job must not assign gpu_id")
    environment = job.get("environment", {})
    if not isinstance(environment, Mapping) or not all(
        isinstance(key, str) and key
        and isinstance(value, str)
        for key, value in environment.items()
    ):
        raise ContractError(
            f"job {job_id}: environment must map nonempty strings to strings"
        )
    if "CUDA_VISIBLE_DEVICES" in environment:
        raise ContractError(f"job {job_id}: runner owns CUDA_VISIBLE_DEVICES")
    expected = job.get("expected_outputs")
    if (
        not isinstance(expected, list)
        or not expected
        or not all(
            isinstance(value, str)
            and value
            and "{attempt_dir}" in value
            for value in expected
        )
    ):
        raise ContractError(
            f"job {job_id}: expected_outputs must be nonempty paths under attempt_dir"
        )
    for name, default, minimum in (
        ("timeout_seconds", 86400, 1),
        ("infrastructure_retries", 0, 0),
        ("max_idle_memory_mib", 10, 0),
    ):
        value = job.get(name, default)
        if type(value) is not int or value < minimum:
            raise ContractError(
                f"job {job_id}: {name} must be an integer >= {minimum}"
            )
    for name, default in (
        ("infrastructure_returncodes", [75]),
        ("scientific_failure_returncodes", [3, 4]),
    ):
        values = job.get(name, default)
        if (
            not isinstance(values, list)
            or not values
            or any(type(value) is not int for value in values)
            or len(values) != len(set(values))
        ):
            raise ContractError(
                f"job {job_id}: {name} must be a nonempty unique integer list"
            )


def run_experiment_matrix(
    spec: Mapping[str, Any],
    output_dir: str | Path,
    *,
    max_parallel: int,
) -> dict[str, Any]:
    """Execute explicit argv jobs, keeping every attempt and provenance record."""
    if type(max_parallel) is not int or max_parallel < 1 or max_parallel > 3:
        raise ContractError("max_parallel must be an integer between 1 and 3")
    if not isinstance(spec, Mapping):
        raise ContractError("experiment matrix root must be an object")

    runs_root = _RESEARCH_RUNS_ROOT.resolve(strict=True)
    worktrees_root = _RESEARCH_WORKTREES_ROOT.resolve(strict=True)
    lexical_output = Path(os.path.abspath(os.fspath(Path(output_dir).expanduser())))
    if os.path.lexists(lexical_output):
        raise FileExistsError(f"experiment output already exists: {lexical_output}")
    if not lexical_output.parent.is_dir():
        raise ContractError("experiment output parent must already exist")
    output_resolved = lexical_output.parent.resolve(strict=True) / lexical_output.name
    if os.path.lexists(output_resolved):
        raise FileExistsError(f"experiment output already exists: {output_resolved}")
    if runs_root not in output_resolved.parents:
        raise ContractError(
            f"experiment output must stay under {runs_root}"
        )
    relative_output = output_resolved.relative_to(runs_root)
    if len(relative_output.parts) < 2 or not _RUN_NAME.fullmatch(
        relative_output.parts[0]
    ):
        raise ContractError(
            "experiment output must be inside a codex_structural_* run"
        )
    run_name = relative_output.parts[0]
    run_root = (runs_root / run_name).resolve(strict=True)
    if run_root not in output_resolved.parents:
        raise ContractError("experiment output escapes its registered run")
    worktree_run_root = (worktrees_root / run_name).resolve(strict=True)

    if spec.get("schema_version") != "trimesh2quad.experiment_matrix.v1":
        raise ContractError("unsupported experiment matrix schema")
    frozen_config_value = spec.get("frozen_config")
    if not isinstance(frozen_config_value, str) or not frozen_config_value:
        raise ContractError("experiment matrix requires a frozen_config path")
    frozen_config = Path(frozen_config_value).expanduser().resolve(strict=True)
    if not frozen_config.is_file() or (
        frozen_config != run_root and run_root not in frozen_config.parents
    ):
        raise ContractError("experiment frozen_config must be a file in this run")
    input_specs = spec.get("inputs")
    if (
        not isinstance(input_specs, list)
        or not input_specs
        or not all(isinstance(item, str) and item for item in input_specs)
        or len(input_specs) != len(set(input_specs))
    ):
        raise ContractError("matrix inputs must be a nonempty unique path list")
    resolved_inputs = [
        Path(item).expanduser().resolve(strict=True) for item in input_specs
    ]
    if any(not path.is_file() for path in resolved_inputs):
        raise ContractError("every matrix input must be a file")

    jobs = spec.get("jobs")
    if (
        not isinstance(jobs, list)
        or not jobs
        or not all(isinstance(job, Mapping) for job in jobs)
    ):
        raise ContractError("experiment matrix must contain object jobs")
    source_specs = spec.get("sources")
    if (
        not isinstance(source_specs, list)
        or not all(isinstance(source, Mapping) for source in source_specs)
    ):
        raise ContractError("matrix sources must be a list of mappings")
    source_names = [source.get("name") for source in source_specs]
    if set(source_names) != _REQUIRED_SOURCE_NAMES or len(source_names) != 2:
        raise ContractError(
            "matrix sources must be exactly 'neurcross' and 'backend'"
        )
    for source in source_specs:
        _validate_source_spec(source, worktree_run_root)
    for job in jobs:
        _validate_job(job, worktree_run_root)
    ids = [job["id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ContractError("experiment matrix contains duplicate job ids")
    gpu_locks = {
        job["gpu_id"]: threading.Lock()
        for job in jobs if job.get("requires_gpu")
    }

    with atomic_output_dir(output_resolved) as work:
        published_root = output_resolved
        provenance_dir = work / "provenance"
        provenance_dir.mkdir()
        sources = [
            source_snapshot(source, provenance_dir)
            for source in source_specs
        ]
        frozen_config_sha = sha256_file(frozen_config)
        input_hashes = {
            str(path): sha256_file(path) for path in resolved_inputs
        }
        matrix_meta = {
            "schema_version": "trimesh2quad.experiment_run.v1",
            "spec_sha256": _canonical_sha(spec),
            "frozen_config": str(frozen_config),
            "frozen_config_sha256": frozen_config_sha,
            "sources": sources,
            "inputs_sha256": input_hashes,
            "max_parallel": max_parallel,
            "started_at_utc": _utc(),
        }
        write_json(work / "matrix_start.json", matrix_meta)
        job_root = work / "jobs"
        job_root.mkdir()

        def execute(job: Mapping[str, Any]) -> dict[str, Any]:
            job_id = str(job["id"])
            job_dir = job_root / job_id
            job_dir.mkdir()
            retries = job.get("infrastructure_retries", 0)
            infra_codes = set(job.get("infrastructure_returncodes", [75]))
            scientific_codes = set(
                job.get("scientific_failure_returncodes", [3, 4])
            )
            final: dict[str, Any] | None = None
            lock = gpu_locks.get(job["gpu_id"]) if job.get("requires_gpu") else None
            for attempt in range(retries + 1):
                attempt_dir = job_dir / f"attempt_{attempt:02d}"
                attempt_dir.mkdir()
                argv = [
                    _substitute(x, job_dir=job_dir, attempt_dir=attempt_dir)
                    for x in job["argv"]
                ]
                replay_argv = [
                    value.replace(str(work), str(published_root))
                    for value in argv
                ]
                expected = [
                    Path(os.path.abspath(os.fspath(Path(
                        _substitute(x, job_dir=job_dir, attempt_dir=attempt_dir)
                    ).expanduser())))
                    for x in job.get("expected_outputs", [])
                ]
                attempt_root = attempt_dir.resolve(strict=True)
                for path in expected:
                    if os.path.lexists(path):
                        raise FileExistsError(f"job output already exists: {path}")
                    if not _inside(attempt_root, path):
                        raise ContractError(
                            f"job {job_id}: expected output must stay inside its attempt"
                        )
                environment = os.environ.copy()
                explicit_environment = {
                    str(k): str(v) for k, v in job.get("environment", {}).items()
                }
                if "CUDA_VISIBLE_DEVICES" in explicit_environment:
                    raise ContractError(
                        f"job {job_id}: runner owns CUDA_VISIBLE_DEVICES"
                    )
                environment.update(explicit_environment)
                gpu_snapshot: dict[str, Any] | None = None
                infrastructure_error: dict[str, str] | None = None
                timeout_termination: dict[str, Any] | None = None
                started = _utc()
                start = time.monotonic()
                acquired = False
                try:
                    if lock is not None:
                        lock.acquire()
                        acquired = True
                        gpu_id = int(job["gpu_id"])
                        gpu_snapshot = preflight_gpu(
                            gpu_id,
                            max_idle_memory_mib=int(job.get("max_idle_memory_mib", 10)),
                        )
                        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                    if gpu_snapshot is not None and not gpu_snapshot["passed"]:
                        returncode = 75
                        stdout = ""
                        stderr = (
                            "GPU preflight rejected launch: "
                            + "; ".join(gpu_snapshot["reasons"]) + "\n"
                        )
                        timed_out = False
                    else:
                        completed = _run_attempt_process(
                            argv,
                            cwd=Path(job["cwd"]).resolve(),
                            environment=environment,
                            timeout_seconds=int(job.get("timeout_seconds", 86400)),
                        )
                        returncode = completed.returncode
                        stdout, stderr = completed.stdout, completed.stderr
                        timed_out = completed.timed_out
                        timeout_termination = completed.timeout_termination
                except (OSError, RuntimeError) as exc:
                    returncode = 75
                    stdout = ""
                    stderr = f"{type(exc).__name__}: {exc}\n"
                    timed_out = False
                    infrastructure_error = {
                        "exception_type": type(exc).__name__,
                        "message": str(exc),
                    }
                finally:
                    if acquired:
                        lock.release()
                elapsed = time.monotonic() - start
                (attempt_dir / "stdout.log").write_text(stdout, encoding="utf-8")
                (attempt_dir / "stderr.log").write_text(stderr, encoding="utf-8")
                expected_errors_executed = {
                    str(path): error
                    for path in expected
                    if (error := _expected_output_error(attempt_dir, path)) is not None
                }
                missing_executed = list(expected_errors_executed)
                missing_replay = [
                    value.replace(str(work), str(published_root))
                    for value in missing_executed
                ]
                expected_errors_replay = {
                    path.replace(str(work), str(published_root)): error
                    for path, error in expected_errors_executed.items()
                }
                execution_success = returncode == 0 and not missing_executed
                if execution_success:
                    failure_class = None
                elif returncode in scientific_codes:
                    failure_class = "scientific"
                elif returncode in infra_codes:
                    failure_class = "infrastructure"
                else:
                    failure_class = "execution"
                record = {
                    "schema_version": "trimesh2quad.experiment_attempt.v1",
                    "job_id": job_id,
                    "attempt": attempt,
                    "argv": replay_argv,
                    "executed_argv": argv,
                    "replay_argv": replay_argv,
                    "publication_path_mapping": {
                        "executed_staging_root": str(work),
                        "published_root": str(published_root),
                    },
                    "cwd": str(Path(job["cwd"]).resolve()),
                    "environment_overrides": {
                        **explicit_environment,
                        **({"CUDA_VISIBLE_DEVICES": str(job["gpu_id"])}
                           if job.get("requires_gpu") else {}),
                    },
                    "started_at_utc": started, "elapsed_seconds": elapsed,
                    "returncode": returncode, "timed_out": timed_out,
                    "timeout_termination": timeout_termination,
                    "success": execution_success,
                    "execution_success": execution_success,
                    "failure_class": failure_class,
                    "scientific_failure": failure_class == "scientific",
                    "missing_expected_outputs": missing_replay,
                    "missing_expected_outputs_executed": missing_executed,
                    "expected_output_errors": expected_errors_replay,
                    "expected_output_errors_executed": expected_errors_executed,
                    "gpu_preflight": gpu_snapshot,
                    "infrastructure_error": infrastructure_error,
                }
                write_json(attempt_dir / "attempt.json", record)
                record["artifacts"] = _inventory(attempt_dir)
                write_json(attempt_dir / "attempt.json", record)
                final = record
                if execution_success or returncode not in infra_codes:
                    break
            assert final is not None
            write_json(job_dir / "job_result.json", final)
            return final

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel) as pool:
            future_by_id = {pool.submit(execute, job): str(job["id"]) for job in jobs}
            results: dict[str, dict[str, Any]] = {}
            for future in concurrent.futures.as_completed(future_by_id):
                job_id = future_by_id[future]
                try:
                    results[job_id] = future.result()
                except Exception as exc:
                    results[job_id] = {
                        "job_id": job_id,
                        "success": False,
                        "execution_success": False,
                        "failure_class": "runner",
                        "scientific_failure": False,
                        "runner_exception_type": type(exc).__name__,
                        "runner_exception": str(exc),
                    }
                    write_json(job_root / job_id / "job_result.json", results[job_id])
        report = {
            **matrix_meta,
            "finished_at_utc": _utc(),
            "job_count": len(jobs),
            "success_count": sum(
                bool(x.get("execution_success")) for x in results.values()
            ),
            "failure_count": sum(
                not bool(x.get("execution_success")) for x in results.values()
            ),
            "execution_success_count": sum(
                bool(x.get("execution_success")) for x in results.values()
            ),
            "execution_failure_count": sum(
                not bool(x.get("execution_success")) for x in results.values()
            ),
            "scientific_failure_count": sum(
                x.get("failure_class") == "scientific" for x in results.values()
            ),
            "infrastructure_failure_count": sum(
                x.get("failure_class") == "infrastructure" for x in results.values()
            ),
            "jobs": [results[job_id] for job_id in ids],
        }
        write_json(work / "matrix_report.json", report)
    return report
