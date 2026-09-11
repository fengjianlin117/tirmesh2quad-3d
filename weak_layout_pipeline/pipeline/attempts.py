"""One auditable MIQ/QEx attempt and its signed evaluation."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.backend.runner import run_backend
from weak_layout_pipeline.pipeline.evaluate import evaluate_run
from weak_layout_pipeline.pipeline.reporting import write_json
from weak_layout_pipeline.structural_lines.selection import write_hard_edges


def attempt_failures(
    backend: Mapping[str, Any], evaluation: Mapping[str, Any] | None
) -> list[str]:
    """Map backend and evaluation results to stable failure categories."""

    if int(backend["miq"]["returncode"]) != 0:
        return ["backend_miq"]
    if backend["qex"].get("returncode") != 0:
        return ["backend_qex"]
    if evaluation is None:
        return ["missing_evaluation"]
    return list(evaluation.get("failure_categories", ()))


def run_attempt(
    *,
    name: str,
    output: Path,
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    field: Any,
    selection: Mapping[str, Any],
    size_result: Mapping[str, Any],
    h0: float,
    gsize: float,
    miq_executable: str | Path,
    qex_executable: str | Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Write hard edges, invoke MIQ/QEx once, and evaluate its quad output."""

    hard_edges = output / "structural_graph" / f"{name}_hard_edges.txt"
    write_hard_edges(hard_edges, selection)
    backend_dir = output / "backend" / name
    backend = run_backend(
        mesh=mesh_path,
        pd1=pd1_path,
        pd2=pd2_path,
        density=Path(str(size_result["directory"])) / "face_density.txt",
        gsize=gsize,
        output_dir=backend_dir,
        miq_executable=miq_executable,
        qex_executable=qex_executable,
        hard_edges=hard_edges,
        timeout_seconds=timeout_seconds,
    )
    evaluation = None
    if backend["success"]:
        try:
            evaluation = evaluate_run(
                mesh_path,
                backend_dir / "quad.obj",
                backend_dir,
                field,
                dict(selection),
                np.asarray(size_result["rho"]),
                np.asarray(size_result["size"]),
                h0,
                backend_dir / "evaluation.json",
            )
        except Exception as exc:  # Preserve malformed backend output as evidence.
            evaluation = {
                "schema_version": "weak-layout.evaluation-error.v1",
                "success": False,
                "failure_categories": ["evaluation_exception"],
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            }
            write_json(backend_dir / "evaluation.json", evaluation)
    failures = attempt_failures(backend, evaluation)
    return {
        "name": name,
        "hard_edges": str(hard_edges.resolve()),
        # 后端输出目录一并返回：调用方需要读 miq_mismatch.txt 之类的侧车文件，
        # 靠拼接 "<output>/backend/<name>" 太脆（name 里带计数器）。
        "backend_dir": str(backend_dir.resolve()),
        "backend": backend,
        "evaluation": evaluation,
        "failure_categories": failures,
        "success": not failures,
    }


# Compatibility aliases retained for tests and frozen imports.
_attempt_failure = attempt_failures
_run_attempt = run_attempt

__all__ = ["attempt_failures", "run_attempt"]
