"""Two-pass joint weak-layout graph selection and constrained size solve."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy

from weak_layout_pipeline.backend.runner import run_backend, sha256
from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.pipeline.evaluate import evaluate_run
from weak_layout_pipeline.pipeline.generated import generate_structural_graph
from weak_layout_pipeline.pipeline.mesh import load_obj, triangle_geometry
from weak_layout_pipeline.size_field.constrained import solve_constrained_size_field
from weak_layout_pipeline.structural_lines.evidence import compute_arc_evidence
from weak_layout_pipeline.structural_lines.selection import (
    arc_utility,
    remove_fallback_arc,
    select_arcs,
    write_hard_edges,
)


@dataclass(frozen=True)
class JointConfig:
    """The six exposed numerical controls of the joint method."""

    lambda_persistence: float = 0.35
    lambda_field: float = 0.75
    lambda_realizability: float = 0.85
    lambda_smoothness: float = 0.25
    lambda_integer: float = 1.25
    density_constraints: tuple[float, float, float] = (0.55, 1.80, 1.35)

    def validate(self) -> None:
        scalar = (
            self.lambda_persistence,
            self.lambda_field,
            self.lambda_realizability,
            self.lambda_smoothness,
            self.lambda_integer,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in scalar):
            raise ValueError("joint lambda values must be finite and non-negative")
        if len(self.density_constraints) != 3:
            raise ValueError(
                "density_constraints must be (rho_min, rho_max, neighbor_ratio)"
            )
        rho_min, rho_max, neighbor_ratio = self.density_constraints
        if not (0.0 < rho_min <= 1.0 <= rho_max and neighbor_ratio >= 1.0):
            raise ValueError("invalid density constraints")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _command_output(argv: list[str]) -> str | None:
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
    first = result.stdout.strip().splitlines()
    return first[0] if first else None


def _git_state() -> dict[str, Any]:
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


def _environment() -> dict[str, Any]:
    gpu = _command_output(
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
        "compiler": _command_output(["c++", "--version"]),
        "gpu": gpu.splitlines() if gpu else [],
    }


def _input_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve(strict=True)
    return {
        "path": str(resolved),
        "sha256": sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def _selection_with_latest_evidence(
    selection: Mapping[str, Any], evidence: Mapping[str, Any], config: JointConfig
) -> dict[str, Any]:
    by_id = {str(row["arc_id"]): dict(row) for row in evidence.get("arcs", ())}
    result = dict(selection)
    rows = []
    for old in selection.get("selected_arcs", ()):
        row = by_id[str(old["arc_id"])]
        row["utility"] = arc_utility(row, config)
        rows.append(row)
    result["selected_arcs"] = rows
    return result


def _attempt_failure(
    backend: Mapping[str, Any], evaluation: Mapping[str, Any] | None
) -> list[str]:
    if int(backend["miq"]["returncode"]) != 0:
        return ["backend_miq"]
    if backend["qex"].get("returncode") != 0:
        return ["backend_qex"]
    if evaluation is None:
        return ["missing_evaluation"]
    return list(evaluation.get("failure_categories", ()))


def _run_attempt(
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
            _write_json(backend_dir / "evaluation.json", evaluation)
    failures = _attempt_failure(backend, evaluation)
    return {
        "name": name,
        "hard_edges": str(hard_edges.resolve()),
        "backend": backend,
        "evaluation": evaluation,
        "failure_categories": failures,
        "success": not failures,
    }


def _append_experiment_index(
    output: Path,
    *,
    report: Mapping[str, Any],
    git_state: Mapping[str, Any],
    target_quads: int,
) -> None:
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
        "success": report["success"],
        "failure_category": ";".join(report.get("failure_categories", ())),
        "output_dir": str(output.resolve()),
        "commit": git_state.get("commit"),
    }
    columns = list(row)
    exists = index.exists()
    with index.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_joint_pipeline(
    *,
    mesh_path: str | Path,
    raw_field_path: str | Path,
    output_dir: str | Path,
    miq_executable: str | Path,
    qex_executable: str | Path,
    target_quads: int | None = None,
    gsize: float | None = None,
    config: JointConfig | None = None,
    timeout_seconds: int = 7200,
    command_line: list[str] | None = None,
) -> dict[str, Any]:
    """Run the fixed two-pass method and at most one conservative fallback."""

    if (target_quads is None) == (gsize is None):
        raise ValueError("provide exactly one of target_quads or gsize")
    if target_quads is not None and target_quads < 1:
        raise ValueError("target_quads must be positive")
    if gsize is not None and (not math.isfinite(gsize) or gsize <= 0.0):
        raise ValueError("gsize must be positive and finite")
    chosen = config or JointConfig()
    chosen.validate()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    output.mkdir(parents=True)
    (output / "backend").mkdir()
    (output / "visualizations").mkdir()
    started_total = time.perf_counter()
    timing: dict[str, float] = {}
    failures: list[dict[str, Any]] = []
    lifecycle: list[str] = []

    mesh_file = Path(mesh_path).resolve(strict=True)
    field_file = Path(raw_field_path).resolve(strict=True)
    if target_quads is not None:
        target = int(target_quads)
    else:
        assert gsize is not None
        target = int(round(gsize**2))
    backend_gsize = float(gsize if gsize is not None else math.sqrt(target))
    mesh = load_obj(mesh_file)
    _, areas, _ = triangle_geometry(mesh)
    h0 = float(math.sqrt(float(areas.sum()) / target))
    config_record = {
        "schema_version": "weak-layout.joint-config.v2",
        "algorithm": asdict(chosen),
        "fixed": {
            "geometry_candidate_preset": "permissive",
            "geometry_arc_evidence": "per-arc-v2",
            "selection_passes": 2,
            "backend_primary_calls": 1,
            "backend_fallback_calls_maximum": 1,
            "direction_field": "fixed",
            "random_seed": 0,
        },
        "target_quads": target,
        "gsize": backend_gsize,
    }
    _write_json(output / "config.json", config_record)
    git_state = _git_state()
    _write_json(output / "git_state.json", git_state)
    _write_json(output / "environment.json", _environment())
    inputs = {
        "mesh": _input_record(mesh_file),
        "field": _input_record(field_file),
        "miq": _input_record(miq_executable),
        "qex": _input_record(qex_executable),
        "config": _input_record(output / "config.json"),
    }
    _write_json(output / "input_manifest.json", inputs)
    command = command_line or [
        sys.executable,
        "-m",
        "weak_layout_pipeline.pipeline.cli",
        "--mesh",
        str(mesh_file),
        "--field",
        str(field_file),
        "--target-quads",
        str(target),
        "--miq",
        str(Path(miq_executable).resolve()),
        "--qex",
        str(Path(qex_executable).resolve()),
        "--out",
        str(output),
    ]
    (output / "commands.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join(command) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    started = time.perf_counter()
    generation = generate_structural_graph(
        mesh_path=mesh_file,
        raw_field_path=field_file,
        output_dir=output / "structural_graph",
        geometry_preset="permissive",
        arc_evidence_mode="per-arc-v2",
        preserve_mandatory=True,
    )
    timing["candidate_graph"] = time.perf_counter() - started
    graph_path = Path(str(generation["sparse_graph"]))
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    pd1_path = Path(str(generation["pd1"]))
    pd2_path = Path(str(generation["pd2"]))
    field = load_direction_field(mesh, pd1_path, pd2_path)
    lifecycle.append(f"generated {len(graph.get('arcs', []))} whole-arc candidates")

    started = time.perf_counter()
    evidence_initial = compute_arc_evidence(mesh, field, graph)
    initial_selection = select_arcs(mesh, evidence_initial, chosen, stage="initial")
    _write_json(output / "initial_selection.json", initial_selection)
    timing["initial_selection"] = time.perf_counter() - started

    started = time.perf_counter()
    initial_size_dir = output / "size_field" / "initial"
    initial_size = solve_constrained_size_field(
        mesh,
        initial_selection,
        h0=h0,
        config=chosen,
        output_dir=initial_size_dir,
    )
    initial_size["directory"] = str(initial_size_dir.resolve())
    timing["initial_size"] = time.perf_counter() - started

    started = time.perf_counter()
    evidence_realizable = compute_arc_evidence(
        mesh,
        field,
        graph,
        rho=initial_size["rho"],
        size=initial_size["size"],
        h0=h0,
    )
    final_selection = select_arcs(
        mesh, evidence_realizable, chosen, stage="realizability_update"
    )
    timing["final_selection"] = time.perf_counter() - started

    started = time.perf_counter()
    final_size_dir = output / "size_field" / "final"
    final_size = solve_constrained_size_field(
        mesh,
        final_selection,
        h0=h0,
        config=chosen,
        output_dir=final_size_dir,
        initial_u=initial_size["u"],
    )
    final_size["directory"] = str(final_size_dir.resolve())
    timing["final_size"] = time.perf_counter() - started
    evidence_final = compute_arc_evidence(
        mesh,
        field,
        graph,
        rho=final_size["rho"],
        size=final_size["size"],
        h0=h0,
    )
    final_selection = _selection_with_latest_evidence(
        final_selection, evidence_final, chosen
    )
    _write_json(
        output / "arc_evidence.json",
        {
            "schema_version": "weak-layout.joint-arc-evidence.v2",
            "initial": evidence_initial,
            "after_initial_size": evidence_realizable,
            "after_final_size": evidence_final,
        },
    )
    shutil.copy2(
        final_size_dir / "size_field.ply",
        output / "visualizations" / "final_size_field.ply",
    )

    started = time.perf_counter()
    primary = _run_attempt(
        name="primary",
        output=output,
        mesh_path=mesh_file,
        pd1_path=pd1_path,
        pd2_path=pd2_path,
        field=field,
        selection=final_selection,
        size_result=final_size,
        h0=h0,
        gsize=backend_gsize,
        miq_executable=miq_executable,
        qex_executable=qex_executable,
        timeout_seconds=timeout_seconds,
    )
    timing["backend_primary"] = time.perf_counter() - started
    attempts = [primary]
    actual_selection = final_selection
    actual_size = final_size
    fallback: dict[str, Any] = {"triggered": False, "removed_arc_id": None}

    if not primary["success"]:
        fallback_selection, removed = remove_fallback_arc(final_selection)
        if removed is not None:
            fallback["triggered"] = True
            fallback["removed_arc_id"] = removed
            failures.append(
                {
                    "stage": "primary_backend_or_evaluation",
                    "categories": primary["failure_categories"],
                    "action": "removed one lowest-utility conflicting optional arc",
                    "arc_id": removed,
                }
            )
            fallback_size_dir = output / "size_field" / "fallback"
            fallback_size = solve_constrained_size_field(
                mesh,
                fallback_selection,
                h0=h0,
                config=chosen,
                output_dir=fallback_size_dir,
                initial_u=final_size["u"],
            )
            fallback_size["directory"] = str(fallback_size_dir.resolve())
            started = time.perf_counter()
            fallback_attempt = _run_attempt(
                name="fallback",
                output=output,
                mesh_path=mesh_file,
                pd1_path=pd1_path,
                pd2_path=pd2_path,
                field=field,
                selection=fallback_selection,
                size_result=fallback_size,
                h0=h0,
                gsize=backend_gsize,
                miq_executable=miq_executable,
                qex_executable=qex_executable,
                timeout_seconds=timeout_seconds,
            )
            timing["backend_fallback"] = time.perf_counter() - started
            attempts.append(fallback_attempt)
            actual_selection = fallback_selection
            actual_size = fallback_size

    chosen_attempt = attempts[-1]
    success = bool(chosen_attempt["success"])
    if not success:
        failures.append(
            {
                "stage": "final_backend_or_evaluation",
                "categories": chosen_attempt["failure_categories"],
                "action": "none; fallback budget exhausted",
            }
        )
    _write_json(output / "final_selection.json", actual_selection)
    final_record = None
    if chosen_attempt["backend"]["success"]:
        final_dir = output / "final"
        final_dir.mkdir()
        source_quad = Path(chosen_attempt["backend"]["qex"]["argv"][3])
        shutil.copy2(source_quad, final_dir / "quad.obj")
        final_record = {
            "quad": _input_record(final_dir / "quad.obj"),
            "source_attempt": chosen_attempt["name"],
            "selection_sha256": sha256(output / "final_selection.json"),
            "size_field_sha256": sha256(
                Path(str(actual_size["directory"])) / "face_density.txt"
            ),
        }
        _write_json(final_dir / "manifest.json", final_record)

    evaluation = chosen_attempt.get("evaluation")
    capacity_initial = initial_size["report"]["capacity_final"]
    capacity_final = actual_size["report"]["capacity_final"]
    metrics = {
        "schema_version": "weak-layout.joint-metrics.v2",
        "evaluation": evaluation,
        "optional_arc_retention": (
            actual_selection["selected_optional_count"]
            / max(
                sum(row["state"] == "optional" for row in evidence_initial["arcs"]),
                1,
            )
        ),
        "capacity_residual_initial_mean": capacity_initial["mean_absolute_residual"],
        "capacity_residual_final_mean": capacity_final["mean_absolute_residual"],
        "backend_call_count": len(attempts),
    }
    _write_json(output / "metrics.json", metrics)
    timing["total"] = time.perf_counter() - started_total
    _write_json(output / "runtime.json", timing)
    _write_json(output / "failures.json", {"failures": failures})
    report = {
        "schema_version": "weak-layout.joint-pipeline.v2",
        "success": success,
        "inputs": inputs,
        "config": config_record,
        "h0": h0,
        "candidate_graph": generation,
        "selection": {
            key: actual_selection[key]
            for key in (
                "selected_arc_count",
                "selected_mandatory_count",
                "selected_optional_count",
                "selected_arc_ids",
                "topology",
            )
        },
        "size_field": {
            "initial": initial_size["report"],
            "final": actual_size["report"],
        },
        "backend_call_count": len(attempts),
        "optional_arc_retention": metrics["optional_arc_retention"],
        "backend_attempts": attempts,
        "fallback": fallback,
        "evaluation": evaluation,
        "failure_categories": chosen_attempt["failure_categories"],
        "final": final_record,
        "runtime_seconds": timing,
        "hashes": {
            "arc_evidence": sha256(output / "arc_evidence.json"),
            "initial_selection": sha256(output / "initial_selection.json"),
            "final_selection": sha256(output / "final_selection.json"),
            "metrics": sha256(output / "metrics.json"),
        },
    }
    _write_json(output / "pipeline_report.json", report)
    _append_experiment_index(
        output, report=report, git_state=git_state, target_quads=target
    )
    lifecycle.extend(
        (
            f"selected {actual_selection['selected_arc_count']} arcs",
            f"called backend {len(attempts)} time(s)",
            f"success={success}",
        )
    )
    (output / "stdout.log").write_text("\n".join(lifecycle) + "\n", encoding="utf-8")
    (output / "stderr.log").write_text(
        "\n".join(
            f"{item['stage']}: {','.join(item['categories'])}" for item in failures
        )
        + ("\n" if failures else ""),
        encoding="utf-8",
    )
    summary_lines = [
        "# Joint weak-layout run summary",
        "",
        f"- Model: `{mesh_file.name}`",
        f"- Target quads: `{target}`; backend gsize: `{backend_gsize:.8g}`",
        f"- Candidate arcs: `{evidence_initial['arc_count']}`",
        f"- Initial selected arcs: `{initial_selection['selected_arc_count']}`",
        f"- Final selected arcs: `{actual_selection['selected_arc_count']}`",
        f"- Backend calls: `{len(attempts)}`; fallback: `{fallback['triggered']}`",
        f"- Success: `{success}`",
        f"- Failures: `{', '.join(chosen_attempt['failure_categories']) or 'none'}`",
        "- Baseline comparison: not supplied in this individual run.",
        "- Next check: compare against frozen B0/B1/B2 at matched resolution and quad count.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return report


__all__ = ["JointConfig", "run_joint_pipeline"]
