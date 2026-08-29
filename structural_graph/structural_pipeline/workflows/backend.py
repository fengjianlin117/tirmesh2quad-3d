"""MIQ/QEx orchestration with staged gates and immutable attempt evidence."""

from __future__ import annotations

import datetime as dt
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..core.io import (
    ContractError,
    Mesh,
    atomic_output_dir,
    decode_subprocess_output,
    read_pd_file,
    sha256_file,
    write_json,
)
from ..evaluation.gates import gate1, gate2, gate3, quality_metrics
from .selection import MIQConfig, MIQEvaluation, run_miq_only


@dataclass(frozen=True)
class QExConfig:
    executable: Path
    planarize: int = 0
    planarize_threshold: float = 0.02
    planarize_iterations: int = 50
    timeout_seconds: int = 7200

    def validate(self) -> None:
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise ContractError(f"QEx executable is not runnable: {self.executable}")
        if self.planarize != 0:
            raise ContractError("v1 experiments freeze QEx planarize=0")
        if (
            not math.isfinite(self.planarize_threshold)
            or self.planarize_threshold <= 0.0
        ):
            raise ContractError("QEx planarize_threshold must be finite and positive")
        if (
            type(self.planarize_iterations) is not int
            or self.planarize_iterations <= 0
        ):
            raise ContractError("QEx planarize_iterations must be a positive integer")
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise ContractError("QEx timeout_seconds must be a positive integer")


@dataclass
class QExEvaluation:
    returncode: int
    quad_path: Path | None
    directory: Path
    run_record: dict[str, Any]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run_qex_only(
    mesh: Mesh,
    miq_prefix: str | Path,
    output_dir: str | Path,
    config: QExConfig,
) -> QExEvaluation:
    config.validate()
    executable_path = config.executable.expanduser().resolve(strict=True)
    mesh_path = mesh.path.expanduser().resolve(strict=True)
    mesh_sha256 = sha256_file(mesh_path)
    if mesh_sha256 != mesh.sha256:
        raise ContractError("mesh changed after it was loaded")
    prefix = Path(miq_prefix).resolve()
    required = [
        Path(f"{prefix}_uv.txt"),
        Path(f"{prefix}_fuv.txt"),
        Path(f"{prefix}_seams.txt"),
    ]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise ContractError(f"QEx input prefix is incomplete: {missing}")
    with atomic_output_dir(output_dir) as work:
        quad = work / "quad.obj"
        argv = [
            str(executable_path),
            str(mesh_path),
            str(prefix),
            str(quad),
            str(config.planarize),
            f"{config.planarize_threshold:g}",
            str(config.planarize_iterations),
        ]
        replay_argv = list(argv)
        replay_argv[0] = "${QEX_EXECUTABLE}"
        replay_argv[1] = "${INPUT_MESH}"
        replay_argv[2] = "${MIQ_ATTEMPT_DIR}/miq"
        replay_argv[3] = "${QEX_ATTEMPT_DIR}/quad.obj"
        started_at = _utc_now()
        start = time.monotonic()
        timed_out = False
        try:
            completed = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=config.timeout_seconds,
                check=False,
            )
            returncode = int(completed.returncode)
            stdout, stderr = completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout = decode_subprocess_output(exc.stdout)
            stderr = decode_subprocess_output(exc.stderr)
            stderr += f"\nTIMEOUT after {config.timeout_seconds}s\n"
        elapsed = time.monotonic() - start
        (work / "stdout.log").write_text(stdout, encoding="utf-8")
        (work / "stderr.log").write_text(stderr, encoding="utf-8")
        if returncode == 0 and not quad.is_file():
            returncode = 66
            stderr += "\nQEx returned success without producing quad.obj\n"
            (work / "stderr.log").write_text(stderr, encoding="utf-8")
        record = {
            "schema_version": "trimesh2quad.qex_attempt.v1",
            "argv": replay_argv,
            "executed_argv": argv,
            "replay_argv": replay_argv,
            "artifact_path_bases": {
                "QEX_EXECUTABLE": "the recorded QEx executable with the recorded SHA256",
                "INPUT_MESH": "the recorded input OBJ with the recorded SHA256",
                "MIQ_ATTEMPT_DIR": "directory containing miq_uv.txt/miq_fuv.txt/miq_seams.txt",
                "QEX_ATTEMPT_DIR": "directory containing this run.json",
            },
            "input_artifacts": {
                "qex_executable": {
                    "executed_path": str(executable_path),
                    "replay_path": "${QEX_EXECUTABLE}",
                    "sha256": sha256_file(executable_path),
                },
                "mesh": {
                    "executed_path": str(mesh_path),
                    "replay_path": "${INPUT_MESH}",
                    "sha256": mesh_sha256,
                },
                **{
                    path.name: {
                        "executed_path": str(path.resolve(strict=True)),
                        "replay_path": f"${{MIQ_ATTEMPT_DIR}}/{path.name}",
                        "sha256": sha256_file(path),
                    }
                    for path in required
                },
            },
            "started_at_utc": started_at,
            "elapsed_seconds": elapsed,
            "returncode": returncode,
            "timed_out": timed_out,
            "planarize": config.planarize,
        }
        write_json(work / "run.json", record)
    published = Path(output_dir).resolve()
    quad_path = published / "quad.obj" if (published / "quad.obj").is_file() else None
    return QExEvaluation(returncode, quad_path, published, record)


def _failed_gate(schema: str, reason: str) -> dict[str, Any]:
    return {"schema_version": schema, "passed": False, "reasons": [reason]}


def evaluate_backend(
    mesh: Mesh,
    pd1_path: str | Path,
    pd2_path: str | Path,
    output_dir: str | Path,
    miq_config: MIQConfig,
    qex_config: QExConfig,
    *,
    structural_edges: Sequence[tuple[int, int]] | None,
    p95_threshold: float,
    max_threshold: float,
) -> dict[str, Any]:
    """Reference MIQ -> candidate MIQ -> Gate1 -> QEx -> Gate2 -> Gate3."""
    read_pd_file(pd1_path, mesh.face_count)
    read_pd_file(pd2_path, mesh.face_count)
    with atomic_output_dir(output_dir) as work:
        reference = run_miq_only(
            mesh,
            pd1_path,
            pd2_path,
            work / "reference_no_external_graph",
            miq_config,
            edges=None,
        )
        if structural_edges is None:
            candidate: MIQEvaluation = reference
        else:
            candidate = run_miq_only(
                mesh,
                pd1_path,
                pd2_path,
                work / "candidate_external_graph",
                miq_config,
                edges=structural_edges,
            )

        first_gate = gate1(
            reference.diagnostics,
            candidate.diagnostics,
            miq_returncode=candidate.returncode,
        )
        write_json(work / "gate1.json", first_gate)
        qex: QExEvaluation | None = None
        qex_error: str | None = None
        if first_gate["passed"]:
            try:
                qex = run_qex_only(
                    mesh,
                    candidate.directory / "miq",
                    work / "qex",
                    qex_config,
                )
            except Exception as exc:
                qex_error = f"{type(exc).__name__}: {exc}"
        if qex_error is not None:
            second_gate = _failed_gate(
                "trimesh2quad.gate2.v1",
                f"QEx launch/input validation failed: {qex_error}",
            )
        elif qex is None:
            second_gate = _failed_gate(
                "trimesh2quad.gate2.v1", "Gate 1 did not authorize QEx"
            )
        elif qex.returncode != 0 or qex.quad_path is None:
            second_gate = _failed_gate(
                "trimesh2quad.gate2.v1", f"QEx exited with status {qex.returncode}"
            )
        else:
            second_gate = gate2(mesh, qex.quad_path)
        write_json(work / "gate2.json", second_gate)

        if not second_gate["passed"] or qex is None or qex.quad_path is None:
            third_gate = _failed_gate(
                "trimesh2quad.gate3.v1", "Gate 2 did not authorize surface Gate 3"
            )
        else:
            third_gate = gate3(
                mesh,
                qex.quad_path,
                p95_threshold=p95_threshold,
                max_threshold=max_threshold,
            )
        write_json(work / "gate3.json", third_gate)

        quality: dict[str, Any] | None = None
        quality_error: str | None = None
        if qex is not None and qex.quad_path is not None:
            try:
                quality = quality_metrics(qex.quad_path)
            except Exception as exc:
                quality_error = f"{type(exc).__name__}: {exc}"
        all_passed = bool(
            first_gate["passed"] and second_gate["passed"] and third_gate["passed"]
        )
        report = {
            "schema_version": "trimesh2quad.backend_evaluation.v1",
            "mesh": mesh.audit(),
            "artifact_layout": {
                "reference_miq_directory": "reference_no_external_graph",
                "candidate_miq_directory": (
                    "reference_no_external_graph"
                    if structural_edges is None
                    else "candidate_external_graph"
                ),
                "qex_directory": None if qex is None else "qex",
            },
            "reference_miq": reference.run_record,
            "candidate_miq": candidate.run_record,
            "qex": None if qex is None else qex.run_record,
            "qex_error": qex_error,
            "gate1": first_gate,
            "gate2": second_gate,
            "gate3": third_gate,
            "all_gates_passed": all_passed,
            "quality_eligible_for_claim": all_passed,
            "quality": quality,
            "quality_error": quality_error,
        }
        write_json(work / "evaluation.json", report)
    return report
