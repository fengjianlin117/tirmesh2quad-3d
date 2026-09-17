"""Immutable run metadata, environment capture, and experiment indexing.

This module owns experiment bookkeeping only.  Keeping it separate from the
joint algorithm makes the orchestration path easier to read and lets baseline
scripts reuse the exact same artifact contract.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy

from weak_layout_pipeline.backend.runner import sha256


def write_json(path: Path, value: Any) -> None:
    """Write stable, finite JSON with the repository's standard formatting."""

    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def command_version(argv: list[str]) -> str | None:
    """Return the first version line for an optional system command."""

    try:
        result = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0] if lines else None


def git_state() -> dict[str, Any]:
    """Capture the source revision used to create an experiment."""

    root = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            text=True,
        )
        return result.stdout.strip()

    status = git("status", "--short")
    return {
        "repository": str(root),
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(status),
        "status_short": status.splitlines(),
    }


def environment() -> dict[str, Any]:
    """Capture reproducibility metadata without recording environment values."""

    gpu = command_version(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "compiler": command_version(["c++", "--version"]),
        "gpu": gpu.splitlines() if gpu else [],
    }


def input_record(path: str | Path) -> dict[str, Any]:
    """Return the canonical path, hash, and size of one immutable input."""

    resolved = Path(path).resolve(strict=True)
    return {
        "path": str(resolved),
        "sha256": sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def append_experiment_index(
    output: Path,
    *,
    report: Mapping[str, Any],
    source_state: Mapping[str, Any],
    target_quads: int,
) -> None:
    """Append a compact row when a run is directly under ``research_runs``."""

    if output.parent.name != "research_runs":
        return
    index = output.parent / "EXPERIMENT_INDEX.csv"
    evaluation = report.get("evaluation") or {}
    quality = evaluation.get("quality", {})
    surface = evaluation.get("surface", {})
    topology = evaluation.get("topology", {})
    row = {
        "run_id": output.name,
        "model": Path(str(report["inputs"]["mesh"]["path"])).stem,
        "method": report.get("method", "joint_graph_constrained_size"),
        "target_quads": target_quads,
        "selected_arcs": report["selection"]["selected_arc_count"],
        "quad_count": topology.get("quad_count"),
        "surface_p95_bbox": surface.get("symmetric_p95_bbox"),
        "signed_scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "gate_profile": evaluation.get("gate_profile"),
        "success": report["success"],
        "strict_success": evaluation.get("strict_success"),
        "failure_category": ";".join(report.get("failure_categories", ())),
        "output_dir": str(output.resolve()),
        "commit": source_state.get("commit"),
    }
    columns = list(row)
    exists = index.exists()
    with index.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# Compatibility aliases for older scripts and frozen experiment commands.
_write_json = write_json
_command_output = command_version
_git_state = git_state
_environment = environment
_input_record = input_record


def _append_experiment_index(
    output: Path,
    *,
    report: Mapping[str, Any],
    git_state: Mapping[str, Any],
    target_quads: int,
) -> None:
    append_experiment_index(
        output,
        report=report,
        source_state=git_state,
        target_quads=target_quads,
    )


__all__ = [
    "append_experiment_index",
    "command_version",
    "environment",
    "git_state",
    "input_record",
    "write_json",
]
