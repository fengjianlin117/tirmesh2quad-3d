"""Quality-gated outer search for the smallest usable MIQ grid size."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class AutoGSizePolicy:
    complexity_scale: float = 1.8
    lower_quad_fraction: float = 0.125
    upper_scale: float = 2.2
    absolute_min: int = 12
    absolute_max: int = 512
    refinement_steps: int = 3
    min_scaled_jacobian_p05: float = 0.25
    max_planarity_p95: float = 0.15
    max_field_mean_degrees: float = 15.0
    min_hard_coverage: float = 0.90


def estimate_seed_gsize(face_count: int, policy: AutoGSizePolicy) -> int:
    if face_count <= 0:
        raise ValueError("face_count must be positive")
    value = round(policy.complexity_scale * math.sqrt(face_count / 2.0))
    return min(policy.absolute_max, max(policy.absolute_min, int(value)))


def coarse_gsize_candidates(face_count: int, policy: AutoGSizePolicy) -> list[int]:
    seed = estimate_seed_gsize(face_count, policy)
    lower = round(math.sqrt(face_count * policy.lower_quad_fraction))
    lower = min(policy.absolute_max, max(policy.absolute_min, int(lower)))
    upper = round(policy.upper_scale * math.sqrt(face_count / 2.0))
    upper = min(policy.absolute_max, max(seed, int(upper)))
    geometric_middle = round(math.sqrt(lower * seed))
    return sorted({lower, geometric_middle, seed, upper})


def assess_candidate(result: dict[str, object], policy: AutoGSizePolicy) -> dict[str, object]:
    evaluation = result.get("evaluation")
    reasons: list[str] = []
    if not bool(result.get("success")) or not isinstance(evaluation, dict):
        reasons.append("pipeline_or_surface_topology_gate_failed")
        return {"passed": False, "reasons": reasons, "gates": {"pipeline": False}}

    miq = evaluation["miq"]
    quality = evaluation["quality"]
    field = evaluation["field_alignment"]
    hard = evaluation["structure"]["hard_feature"]
    gates = {
        "pipeline": True,
        "uv_near_zero": int(miq["near_zero_uv_faces"]) == 0,
        "uv_orientation": int(miq["orientation_flips"]) == 0,
        "scaled_jacobian": float(quality["scaled_jacobian_p05"]) >= policy.min_scaled_jacobian_p05,
        "planarity": float(quality["planarity_p95"]) <= policy.max_planarity_p95,
        "field_alignment": float(field["mean_degrees"]) <= policy.max_field_mean_degrees,
    }
    hard_samples = int(hard.get("sample_count") or 0)
    gates["hard_coverage"] = (
        True if hard_samples == 0
        else float(hard["coverage_within_h0"]) >= policy.min_hard_coverage
    )
    reasons.extend(name for name, passed in gates.items() if not passed)
    return {"passed": not reasons, "reasons": reasons, "gates": gates}


def run_auto_gsize_search(
    *,
    face_count: int,
    output_dir: str | Path,
    run_candidate: Callable[[int, Path], dict[str, object]],
    policy: AutoGSizePolicy | None = None,
) -> dict[str, object]:
    """Search an automatically derived bracket and refine its first pass.

    The search assumes quality is approximately monotone in gsize. Every
    attempt is retained so non-monotone cases remain auditable.
    """

    config = policy or AutoGSizePolicy()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    attempts: dict[int, dict[str, object]] = {}

    def execute(gsize: int) -> dict[str, object]:
        if gsize in attempts:
            return attempts[gsize]
        attempt_dir = output / f"gsize_{gsize}"
        try:
            result = run_candidate(gsize, attempt_dir)
            assessment = assess_candidate(result, config)
            evaluation = result.get("evaluation") or {}
            topology = evaluation.get("topology", {}) if isinstance(evaluation, dict) else {}
            record = {
                "gsize": gsize,
                "attempt_dir": str(attempt_dir.resolve()),
                "quad_count": topology.get("quad_count"),
                "assessment": assessment,
                "result_success": bool(result.get("success")),
                "error": None,
            }
        except Exception as exc:  # retain one model's failure without stopping others
            record = {
                "gsize": gsize,
                "attempt_dir": str(attempt_dir.resolve()),
                "quad_count": None,
                "assessment": {"passed": False, "reasons": ["exception"], "gates": {}},
                "result_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        attempts[gsize] = record
        return record

    lower_failure: int | None = None
    upper_pass: int | None = None
    coarse = coarse_gsize_candidates(face_count, config)
    for candidate in coarse:
        record = execute(candidate)
        if bool(record["assessment"]["passed"]):
            upper_pass = candidate
            break
        lower_failure = candidate

    if upper_pass is not None and lower_failure is not None:
        for _ in range(config.refinement_steps):
            if upper_pass - lower_failure <= 1:
                break
            middle = (lower_failure + upper_pass) // 2
            record = execute(middle)
            if bool(record["assessment"]["passed"]):
                upper_pass = middle
            else:
                lower_failure = middle

    passing = [row for row in attempts.values() if bool(row["assessment"]["passed"])]
    chosen = min(
        passing,
        key=lambda row: (
            math.inf if row["quad_count"] is None else int(row["quad_count"]),
            int(row["gsize"]),
        ),
        default=None,
    )
    report = {
        "schema_version": "weak-layout.auto-gsize.v1",
        "face_count": face_count,
        "seed_gsize": estimate_seed_gsize(face_count, config),
        "coarse_candidates": coarse,
        "policy": asdict(config),
        "assumption": "quality is approximately monotone during bracket refinement",
        "attempts": [attempts[key] for key in sorted(attempts)],
        "chosen": chosen,
        "success": chosen is not None,
    }
    (output / "auto_gsize.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
