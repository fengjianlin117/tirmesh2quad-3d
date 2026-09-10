"""Two-pass joint weak-layout graph selection and constrained size solve."""

from __future__ import annotations

import json
import math
import shlex
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.pipeline.attempts import (
    _attempt_failure,
    _run_attempt,
)
from weak_layout_pipeline.pipeline.generated import generate_structural_graph
from weak_layout_pipeline.pipeline.mesh import load_obj, triangle_geometry
from weak_layout_pipeline.pipeline.reporting import (
    _append_experiment_index,
    _environment,
    _git_state,
    _input_record,
    _write_json,
)
from weak_layout_pipeline.size_field.constrained import solve_constrained_size_field
from weak_layout_pipeline.pipeline.miq_safe import (
    MiqSafeConfig,
    make_trial_runner,
    select_miq_safe_arcs,
)
from weak_layout_pipeline.size_field.reconciled import reconcile_size_field
from weak_layout_pipeline.structural_lines.admission import OracleAdmissionConfig
from weak_layout_pipeline.structural_lines.evidence import compute_arc_evidence
from weak_layout_pipeline.structural_lines.selection import (
    arc_utility,
    remove_fallback_arc,
    select_arcs,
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
    method: str = "joint",
    probe_executable: str | Path | None = None,
    miq_safe_config: "MiqSafeConfig | None" = None,
) -> dict[str, Any]:
    """Run the fixed two-pass method and at most one conservative fallback.

    待办 §阶段0 要求「保留当前 Joint Pipeline，增加新 method/mode，不直接覆盖旧算法」。
    默认 ``method="joint"`` 与改动前逐位一致；``method="miq-safe-coarse-layout"``
    时两次选择都改走 macro-arc 聚合 + 解析 probe + 保守准入
    （:mod:`weak_layout_pipeline.pipeline.miq_safe`）。
    """

    if method not in ("joint", "miq-safe-coarse-layout"):
        raise ValueError(f"unknown method: {method}")
    if method == "miq-safe-coarse-layout" and probe_executable is None:
        raise ValueError("method miq-safe-coarse-layout requires probe_executable")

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
    selection_graph: Mapping[str, Any] = graph
    evidence_initial = compute_arc_evidence(mesh, field, graph)
    if method == "miq-safe-coarse-layout":
        # 阶段1（macro-arc 聚合）+ 阶段2/3（probe + 保守准入）
        miq_safe_initial = select_miq_safe_arcs(
            mesh=mesh,
            field=field,
            graph=graph,
            mesh_path=mesh_file,
            pd1_path=pd1_path,
            pd2_path=pd2_path,
            gsize=backend_gsize,
            work_dir=output / "miq_safe",
            h0=h0,
            miq_executable=miq_executable,
            qex_executable=qex_executable,
            config=miq_safe_config,
            timeout_seconds=timeout_seconds,
        )
        initial_selection = miq_safe_initial["selection"]
        # 后续所有证据都必须在 macro 弧上算，否则 arc_id 对不上
        selection_graph = miq_safe_initial["macro_graph"]
        _write_json(output / "miq_safe_audit.json", miq_safe_initial["audit"])
    else:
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
        selection_graph,
        rho=initial_size["rho"],
        size=initial_size["size"],
        h0=h0,
    )
    if method == "miq-safe-coarse-layout":
        # 准入证书已经承担了可实现性判定；这里不再用尺寸场证据重选，
        # 以保持「准入后的集合就是最终集合」这一可审计语义。
        final_selection = initial_selection
    else:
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
        selection_graph,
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

    if method == "miq-safe-coarse-layout":
        # 阶段4：尺寸场只在准入之后参与；在【该密度下】重跑 whole-set safety probe，
        # 恶化则沿阻尼阶梯把 rho 拉向 uniform（同时充任 trust region 之后的回滚）。
        started = time.perf_counter()
        _admitted = list(
            miq_safe_initial["audit"]["admission"]["selected_arc_ids"]
        )
        _arc_edges = {
            str(row["arc_id"]): [
                tuple(int(v) for v in e) for e in row["arc"].get("mesh_edges", ())
            ]
            for row in final_selection.get("selected_arcs", ())
        }
        reconciliation = reconcile_size_field(
            mesh=mesh,
            rho=np.asarray(final_size["rho"], dtype=float),
            selected_arc_edges=_arc_edges,
            run_trial=make_trial_runner(
                mesh_path=mesh_file,
                pd1_path=pd1_path,
                pd2_path=pd2_path,
                field=field,
                mesh=mesh,
                h0=h0,
                gsize=backend_gsize,
                miq_executable=miq_executable,
                qex_executable=qex_executable,
                output_dir=output / "size_field" / "reconciled_trials",
                timeout_seconds=timeout_seconds,
                arc_edges=_arc_edges,
                arc_ids=_admitted,
            ),
            baseline_trial=miq_safe_initial["audit"]["baseline_trial"],
        )
        timing["size_reconciliation"] = time.perf_counter() - started
        _write_json(
            output / "size_reconciliation.json",
            {k: v for k, v in reconciliation.items() if k != "rho"},
        )
        reconciled_dir = output / "size_field" / "reconciled"
        reconciled_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            reconciled_dir / "face_density.txt",
            reconciliation["rho"], fmt="%.17g",
        )
        np.savetxt(
            reconciled_dir / "face_size.txt",
            reconciliation["rho"] * h0, fmt="%.17g",
        )
        final_size = dict(final_size)
        final_size["directory"] = str(reconciled_dir.resolve())
        final_size["rho"] = reconciliation["rho"]
        final_size["size"] = reconciliation["rho"] * h0
        final_size["reconciliation"] = {
            "accepted_damping": reconciliation["accepted_damping"],
            "damped": reconciliation["damped"],
        }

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

    if method == "miq-safe-coarse-layout":
        # fallback 触发口径必须与准入判据一致：**相对成功 baseline 退化**，
        # 而不是「全门是否通过」——baseline 自身在 model4 上就挂 surface/quality，
        # 用绝对门集会让回滚必然误触发（实测 primary 已优于 baseline 时仍被回滚）。
        # 回滚对象也按论文取「**最后接受的那条**」，而不是最低 utility 的冲突弧。
        baseline_trial = miq_safe_initial["audit"]["baseline_trial"]
        guard_name = "scaled_jacobian_min"
        margin = (
            miq_safe_config.oracle_admission.min_margin
            if miq_safe_config is not None
            else OracleAdmissionConfig().min_margin
        )
        primary_quality = (primary.get("evaluation") or {}).get("quality") or {}
        primary_value = primary_quality.get(guard_name)
        baseline_value = baseline_trial.get(guard_name)
        backend_ok = (
            int(primary["backend"]["miq"]["returncode"]) == 0
            and primary["backend"]["qex"].get("returncode") == 0
        )
        regressed = (not backend_ok) or (
            primary_value is not None
            and baseline_value is not None
            and float(primary_value) < float(baseline_value) - float(margin)
        )
        fallback["criterion"] = {
            "guard": guard_name,
            "baseline": baseline_value,
            "primary": primary_value,
            "margin": margin,
            "regressed": bool(regressed),
        }
        trigger = regressed
        removed = None
        fallback_selection = final_selection
        if trigger:
            admitted = list(miq_safe_initial["admission"]["selected_arc_ids"])
            if admitted:
                removed = admitted[-1]
                keep = set(admitted[:-1])
                fallback_selection = dict(final_selection)
                kept_rows = [
                    row for row in final_selection.get("selected_arcs", ())
                    if str(row["arc_id"]) in keep
                ]
                hard = sorted(
                    {
                        (int(e[0]), int(e[1]))
                        for row in kept_rows
                        for e in row["arc"].get("mesh_edges", ())
                    }
                )
                fallback_selection.update(
                    {
                        "stage": "fallback",
                        "selected_arcs": kept_rows,
                        "selected_arc_ids": [str(r["arc_id"]) for r in kept_rows],
                        "selected_arc_count": len(kept_rows),
                        "hard_edges": [list(e) for e in hard],
                    }
                )
    else:
        trigger = not primary["success"]
        removed = None
        fallback_selection = final_selection
        if trigger:
            fallback_selection, removed = remove_fallback_arc(final_selection)

    if trigger:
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
