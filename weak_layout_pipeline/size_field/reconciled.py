"""尺寸场后验调和（待办 §阶段4）：尺寸更新后重跑安全试跑，恶化则阻尼/回滚。

**为什么是 oracle 而不是解析探针**：本模块最初用 ``run_miq_probe`` 的解析
safety probe 判退化。判据探索（`research_runs/pilot/判据探索.md`）证明那条路失效——
失败**不在 UV 层**（`quality.scaled_jacobian_min` 是四边形网格在 3D 下的几何形状
指标），实测调和接受完整尺寸场、真实后端却折叠。现在改为与准入**同一判据**：

> 在候选密度下跑一次真实 MIQ+QEx，guard 指标（默认 `scaled_jacobian_min`）
> 相对「成功 baseline」不得退化超过 ``min_margin``。

判据与准入共用 :func:`weak_layout_pipeline.structural_lines.admission.oracle_verdict`，
避免两处口径分叉。

阻尼阶梯 ``(1.0, 0.75, 0.5, 0.25, 0.0)``：``rho_t = rho**t``（``t=1`` 是原尺寸场，
``t=0`` 是 uniform）。trust region 先限制 ``|u - u_uniform|``，再走阶梯。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from weak_layout_pipeline.structural_lines.admission import (
    OracleAdmissionConfig,
    oracle_verdict,
)

SCHEMA = "weak-layout.size-reconciliation.v1"


@dataclass(frozen=True)
class ReconciliationConfig:
    """Damping ladder and trust region for the size update."""

    damping_ladder: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0)
    max_trust_region: float = 0.5  # |u - u_uniform| 的上界（u = log rho）
    criterion: OracleAdmissionConfig = dataclass_field(
        default_factory=OracleAdmissionConfig
    )

    def validate(self) -> None:
        if not self.damping_ladder:
            raise ValueError("damping_ladder must not be empty")
        if any(not (0.0 <= t <= 1.0) for t in self.damping_ladder):
            raise ValueError("damping ladder entries must lie in [0, 1]")
        if list(self.damping_ladder) != sorted(self.damping_ladder, reverse=True):
            raise ValueError("damping ladder must be non-increasing")
        if not (self.max_trust_region > 0.0):
            raise ValueError("max_trust_region must be positive")


def apply_trust_region(
    u: np.ndarray, *, reference: np.ndarray | None = None, max_delta: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Clamp ``u`` so no entry moves further than ``max_delta`` from uniform.

    ``u = log(rho)``; the uniform reference is ``0`` unless ``reference`` is
    given (then the *step* relative to it is bounded instead).
    """

    log_rho = np.asarray(u, dtype=float)
    base = np.zeros_like(log_rho) if reference is None else np.asarray(reference, dtype=float)
    delta = log_rho - base
    clipped = np.clip(delta, -float(max_delta), float(max_delta))
    return base + clipped, {
        "max_abs_delta_before": float(np.abs(delta).max(initial=0.0)),
        "max_abs_delta_after": float(np.abs(clipped).max(initial=0.0)),
        "clipped_entries": int(np.count_nonzero(clipped != delta)),
    }


def damp_density(rho: np.ndarray, t: float) -> np.ndarray:
    """``rho_t = rho**t`` — ``t = 1`` keeps the field, ``t = 0`` pulls to uniform."""

    values = np.asarray(rho, dtype=float)
    if np.any(values <= 0.0):
        raise ValueError("rho must be strictly positive")
    return np.power(values, float(t))


def reconcile_size_field(
    *,
    mesh: Any,
    rho: np.ndarray,
    selected_arc_edges: Mapping[str, Sequence[Sequence[int]]],
    run_trial: Callable[[np.ndarray], Mapping[str, Any]],
    baseline_trial: Mapping[str, Any],
    config: ReconciliationConfig | None = None,
) -> dict[str, Any]:
    """Re-verify the admitted set at the proposed density; damp or roll back.

    ``run_trial(density) -> trial record`` is injected (see
    :func:`weak_layout_pipeline.pipeline.miq_safe.make_trial_runner`) so this
    module stays free of subprocess plumbing and stays testable.
    """

    settings = config or ReconciliationConfig()
    settings.validate()
    criteria = settings.criterion
    values = np.asarray(rho, dtype=float)
    if values.shape != (mesh.face_count,):
        raise ValueError(
            f"rho has {values.shape} entries but the mesh has {mesh.face_count} faces"
        )
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("rho must be finite and strictly positive")

    trusted_u, trust = apply_trust_region(
        np.log(values), max_delta=settings.max_trust_region
    )
    reference = np.exp(trusted_u)

    attempts: list[dict[str, Any]] = []
    accepted_t: float | None = None
    accepted_rho: np.ndarray | None = None
    for t in settings.damping_ladder:
        candidate = damp_density(reference, t)
        trial = dict(run_trial(candidate))
        ok, reasons, measurements = oracle_verdict(trial, baseline_trial, criteria)
        attempts.append(
            {
                "t": t,
                "passed": ok,
                "reasons": reasons,
                "density_min": float(candidate.min()),
                "density_max": float(candidate.max()),
                **measurements,
                "failure_categories": list(trial.get("failure_categories", ())),
            }
        )
        if ok:
            accepted_t = t
            accepted_rho = candidate
            break

    if accepted_rho is None:
        # 全部阶梯失败：回滚到 uniform（t = 0 口径，等价 B0）并如实标记
        accepted_t = 0.0
        accepted_rho = damp_density(reference, 0.0)
        rolled_back = True
    else:
        rolled_back = accepted_t != settings.damping_ladder[0]

    return {
        "schema_version": SCHEMA,
        "criterion": "oracle MIQ+QEx trial; guard metrics must not regress vs baseline",
        "config": {
            "damping_ladder": list(settings.damping_ladder),
            "max_trust_region": settings.max_trust_region,
            "guard_metrics": list(criteria.guard_metrics),
            "min_margin": criteria.min_margin,
        },
        "trust_region": trust,
        "admitted_arc_ids": sorted(selected_arc_edges),
        "baseline_trial": dict(baseline_trial),
        "attempts": attempts,
        "accepted_damping": accepted_t,
        "damped": rolled_back,
        "rho": accepted_rho,
        "note": (
            "尺寸场只在准入之后参与（待办 §阶段4）；每个候选密度都在该密度下重跑一次"
            "真实 MIQ+QEx，判据与准入完全一致。"
        ),
    }
