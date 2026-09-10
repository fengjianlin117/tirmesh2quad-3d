"""尺寸场后验调和（待办 §阶段4）：尺寸更新后重跑安全探针，恶化则阻尼/回滚。

**为什么需要**：整合阶段（见 `research_runs/pilot/整合报告_miqsafe方法.md`）实测发现
证书是在 **uniform 密度**下评估的，而后端实际跑在 **size field 密度**下——两者口径不一致，
而且即便在同一个密度下，证书的预测也未必迁移到真实求解器。论文 §3.4 的对策是：

> 在尺寸修改后重新运行 whole-set safety probe。若 constraint residual、correction
> energy 或 Jacobian margin 恶化，则阻尼或回滚尺寸更新。

本模块就是这一环：

```text
size field 解出的 rho
  -> 在【该密度下】重跑 baseline probe 与每条 accepted 弧的 probe
  -> 叠加约束行、解式 (4)、评估三重门
  -> 通过  -> 接受该密度
     不通过 -> 按阻尼阶梯把 rho 拉向 uniform（t 递减）后重试
  -> 全部阶梯都失败 -> 回滚到 uniform 密度（t = 0，等价于 B0 口径）
```

阻尼阶梯默认 ``(1.0, 0.75, 0.5, 0.25, 0.0)``：`rho_t = rho**t`（`t=1` 是原尺寸场，
`t=0` 是 uniform）。它同时充当 **trust region**——`max_trust_region` 直接限制
`|u - u_uniform|` 的上界，超出即视为"单步变化过大"。

**尚未实现**：待办还要求把三维欧氏 corridor 距离换成曲面内在/近似测地距离
（避免薄壳两侧误判）。那要改 `structural_lines/evidence.py` 的 `corridor_conflicts`，
与本模块的正交性较高，本轮未做。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from weak_layout_pipeline.pipeline.mesh import Mesh
from weak_layout_pipeline.structural_lines.admission import (
    AdmissionConfig,
    Candidate,
    ProbeDump,
    assert_pool_compatible,
)
from weak_layout_pipeline.structural_lines.miq_certificate import (
    correction_with_rows,
    face_jacobians,
)

SCHEMA = "weak-layout.size-reconciliation.v1"


@dataclass(frozen=True)
class ReconciliationConfig:
    """Damping ladder and trust region for the size update."""

    damping_ladder: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0)
    max_trust_region: float = 0.5  # |u - u_uniform| 的上界（u = log rho）
    near_zero_det: float = 1e-8
    max_constraint_residual: float = 1e-6
    max_normalized_energy: float = 1.0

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


def _write_density(path: Path, rho: np.ndarray) -> None:
    np.savetxt(path, np.asarray(rho, dtype=float), fmt="%.17g")


def _probe_gates(
    base_dump: ProbeDump,
    candidates: Sequence[Candidate],
    config: ReconciliationConfig,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Solve Eq. (4) for the whole accepted set and evaluate the three gates."""

    if not candidates:
        return True, [], {"note": "empty selection passes vacuously"}
    rows = sp.vstack([c.rows for c in candidates], format="csr")
    rhs = np.concatenate([np.asarray(c.rhs, dtype=float) for c in candidates])
    correction = correction_with_rows(base_dump, rows, rhs)

    reasons: list[str] = []
    residual = float(correction["candidate_constraint_residual"])
    energy = float(correction["correction_energy"])
    baseline_energy = float(correction["baseline_energy"]) or 1.0
    if residual > config.max_constraint_residual:
        reasons.append("constraint_residual")
    if energy / baseline_energy > config.max_normalized_energy:
        reasons.append("correction_energy")

    uv0 = base_dump.cut_uv(base_dump.X)
    j0, det0 = face_jacobians(base_dump.Vcut, base_dump.Fcut, uv0)
    uv1 = uv0 + base_dump.cut_uv(correction["dx"])
    j1, det1 = face_jacobians(base_dump.Vcut, base_dump.Fcut, uv1)
    near_zero = float(config.near_zero_det)
    newly_degenerate = int(
        np.count_nonzero((np.abs(det1) <= near_zero) & (np.abs(det0) > near_zero))
    )
    newly_flipped = int(np.count_nonzero((det1 < 0.0) & (det0 >= 0.0)))
    if newly_degenerate:
        reasons.append("uv_degenerate")
    if newly_flipped:
        reasons.append("uv_flipped")

    delta = j1 - j0
    rho = np.full(j0.shape[0], np.inf)
    safe = np.abs(det0) > 1e-12
    if np.any(safe):
        solved = np.linalg.solve(j0[safe], delta[safe])
        rho[safe] = np.linalg.norm(solved, ord=2, axis=(1, 2))
    finite = rho[np.isfinite(rho)]
    return (
        not reasons,
        reasons,
        {
            "constraint_residual": residual,
            "correction_energy": energy,
            "normalized_energy": energy / baseline_energy,
            "newly_degenerate": newly_degenerate,
            "newly_flipped": newly_flipped,
            "min_det": float(det1.min()),
            "rho_max": float(finite.max()) if finite.size else None,
        },
    )


def reconcile_size_field(
    *,
    mesh: Mesh,
    rho: np.ndarray,
    selected_arc_edges: Mapping[str, Sequence[Sequence[int]]],
    mesh_path: Path,
    pd1_path: Path,
    pd2_path: Path,
    gsize: float,
    probe_executable: str | Path,
    work_dir: Path,
    run_probe: Any,
    config: ReconciliationConfig | None = None,
    admission_config: AdmissionConfig | None = None,
    timeout_seconds: int = 900,
    u: np.ndarray | None = None,
) -> dict[str, Any]:
    """Re-verify the admitted set at the proposed density; damp or roll back.

    ``run_probe`` is injected (see
    :func:`weak_layout_pipeline.pipeline.miq_safe.run_probe_command`) so this
    module stays testable without spawning subprocesses.
    """

    settings = config or ReconciliationConfig()
    settings.validate()
    admitted = AdmissionConfig() if admission_config is None else admission_config
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    values = np.asarray(rho, dtype=float)
    if values.shape != (mesh.face_count,):
        raise ValueError(
            f"rho has {values.shape} entries but the mesh has {mesh.face_count} faces"
        )
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("rho must be finite and strictly positive")

    log_density = np.log(values)
    trusted_u, trust = apply_trust_region(
        log_density, max_delta=settings.max_trust_region
    )
    trust_reference = np.exp(trusted_u)

    attempts: list[dict[str, Any]] = []
    accepted_t: float | None = None
    accepted_rho: np.ndarray | None = None
    for t in settings.damping_ladder:
        candidate_rho = damp_density(trust_reference, t)
        density_path = work / f"density_t{t:g}.txt"
        _write_density(density_path, candidate_rho)

        baseline = run_probe(
            density=density_path, prefix=work / f"base_t{t:g}",
            hard_edges=None, solve=True,
        )
        if baseline["returncode"] != 0:
            attempts.append({"t": t, "passed": False, "reason": "baseline_probe_failed"})
            continue

        dumped: list[Candidate] = []
        probe_failures: list[str] = []
        for arc_id, edges in sorted(selected_arc_edges.items()):
            hard_edges = work / "hard_edges" / f"{arc_id}.txt"
            hard_edges.parent.mkdir(parents=True, exist_ok=True)
            with hard_edges.open("w", encoding="utf-8", newline="\n") as stream:
                for u_edge, v_edge in sorted({(int(e[0]), int(e[1])) for e in edges}):
                    stream.write(f"{u_edge} {v_edge}\n")
            dump = run_probe(
                density=density_path, prefix=work / f"{arc_id}_t{t:g}",
                hard_edges=hard_edges, solve=False,
            )
            if dump["returncode"] != 0:
                probe_failures.append(arc_id)
                continue
            parsed = ProbeDump(work / f"{arc_id}_t{t:g}")
            n_base = parsed.baseline_constraint_rows
            dumped.append(
                Candidate(arc_id=arc_id, rows=parsed.A[n_base:],
                          rhs=np.asarray(parsed.c[n_base:], dtype=float))
            )
        if probe_failures:
            attempts.append(
                {"t": t, "passed": False, "reason": "arc_probe_failed",
                 "arcs": probe_failures}
            )
            continue

        base_dump = ProbeDump(work / f"base_t{t:g}")
        try:
            assert_pool_compatible(base_dump, dumped)
        except ValueError as exc:
            attempts.append({"t": t, "passed": False, "reason": str(exc)})
            continue

        ok, reasons, measurements = _probe_gates(base_dump, dumped, settings)
        attempts.append(
            {"t": t, "passed": ok, "reasons": reasons, **measurements,
             "density_min": float(candidate_rho.min()),
             "density_max": float(candidate_rho.max())}
        )
        if ok:
            accepted_t = t
            accepted_rho = candidate_rho
            break

    if accepted_rho is None:
        # 全部阶梯失败：回滚到 uniform（t = 0 的口径，等价于 B0）
        accepted_t = 0.0
        accepted_rho = damp_density(trust_reference, 0.0)
        rolled_back = True
    else:
        rolled_back = accepted_t != settings.damping_ladder[0]

    return {
        "schema_version": SCHEMA,
        "config": {
            "damping_ladder": list(settings.damping_ladder),
            "max_trust_region": settings.max_trust_region,
            "near_zero_det": settings.near_zero_det,
            "max_constraint_residual": settings.max_constraint_residual,
            "max_normalized_energy": settings.max_normalized_energy,
        },
        "trust_region": trust,
        "admitted_arc_ids": sorted(selected_arc_edges),
        "attempts": attempts,
        "accepted_damping": accepted_t,
        "damped": rolled_back,
        "rho": accepted_rho,
        "note": (
            "尺寸场只在准入之后参与（待办 §阶段4）；每次候选密度都在该密度下重跑 "
            "whole-set safety probe，失败则沿阻尼阶梯把 rho^t 拉向 uniform。"
        ),
    }


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI
    raise SystemExit("reconcile_size_field is driven by the joint pipeline")
