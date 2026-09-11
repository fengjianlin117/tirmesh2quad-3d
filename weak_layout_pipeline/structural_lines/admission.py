"""保守顺序 arc admission（待办 §阶段3）。

本模块有**两条**准入路径，实际使用的是后者：

- :func:`admit` —— **解析**路径（论文式 (4)：冻结 k₀ 后的最小连续修正）。
  现仅作消融对照保留。
- :func:`admit_oracle` —— **oracle** 路径，`miq-safe-coarse-layout` 走的是它：
  对每个候选集合跑一次**真实 MIQ+QEx**，判据是 quad 质量指标相对成功 baseline
  不退化。**为什么不用解析判据**：实测失败**不在 UV 层**——
  `quality.scaled_jacobian_min` 是四边形网格在 3D 下的几何形状指标（反向/蝴蝶结
  quad），而这些失败案例的 UV 参数化是干净的，所以所有基于 UV 的解析判据
  （ρ、修正端点退化、near-zero UV、mismatch 环闭合）全都看不见它。
- 论文 §3.3 的门是 ``max_f ρ_f ≤ τ_J < 1``。阶段 2a/2b 用两条独立路径
  （真实 MIQ 重解 / 式 (4) 解析）证明它在 model4 上**不可用**：两条 harmful 弧的
  ρ_max 是 1.00287/1.00306，而一条 **helpful** 弧是 1.00794——排序方向是反的，
  阈值扫描证明不存在能分开的阈值。故 ``rho`` 在此**只作报告**。

回滚语义（论文 §3.3 末）：最终 MIQ/QEx 失败时**只回滚最后接受的一条**完整可选弧。
触发口径与判据共用 :func:`backend_regression`，避免准入与回滚两处口径分叉。

整数闭合（论文 §3.2 的 `C(Γ)n = d`）：见 :func:`cycle_closure`。它是**完整实现**
（不再是筛查），但实测裁定为**尺寸调和条件而非准入判据**——格点只有
``{floor(r_a), ceil(r_a)}`` 两个连续剩余类，对单条自闭合弧，可解与否由
``floor(r_a) mod 4`` 决定，而它随密度漂移。故 :func:`enforce_closure` 默认不启用。
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from weak_layout_pipeline.structural_lines.miq_certificate import (
    ProbeDump,
    correction_with_rows,
    face_jacobians,
)

SCHEMA = "weak-layout.arc-admission.v1"


@dataclass(frozen=True)
class AdmissionConfig:
    """Thresholds live in config, never as untraceable constants."""

    max_selected: int = 4
    near_zero_det: float = 1e-8
    max_constraint_residual: float = 1e-6
    max_normalized_energy: float = 1.0
    tau_j: float = 0.7  # 报告用；不再是判据（见模块 docstring）
    max_rollbacks: int = 1


@dataclass
class Candidate:
    arc_id: str
    rows: sp.csr_matrix
    rhs: np.ndarray
    priority: float = 0.0
    utility: float = 0.0
    mesh_edges: list[tuple[int, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.mesh_edges is None:
            self.mesh_edges = []


def load_candidate_pool(
    baseline_prefix: str | Path,
    dump_dir: str | Path,
    ranking: dict[str, dict[str, float]] | None = None,
) -> tuple[ProbeDump, list[Candidate]]:
    """Load the baseline dump and every candidate dump in ``dump_dir``.

    Requires the verified precondition that baseline constraint rows, ``Fcut``,
    ``Vcut`` and system sizes are identical across dumps (checked in
    :func:`assert_pool_compatible`), so rows can be stacked directly.
    """

    base = ProbeDump(baseline_prefix)
    n_base = base.baseline_constraint_rows
    directory = Path(dump_dir)
    candidates: list[Candidate] = []
    for sizes_path in sorted(directory.glob("*_sizes.tsv")):
        name = sizes_path.name[: -len("_sizes.tsv")]
        if Path(baseline_prefix).name == name:
            continue
        dump = ProbeDump(directory / name)
        meta = (ranking or {}).get(name, {})
        candidates.append(
            Candidate(
                arc_id=name,
                rows=dump.A[n_base:],
                rhs=np.asarray(dump.c[n_base:], dtype=float),
                priority=float(meta.get("priority", 0.0)),
                utility=float(meta.get("utility", 0.0)),
            )
        )
    return base, candidates


def assert_pool_compatible(base: ProbeDump, candidates: Sequence[Candidate]) -> None:
    """Refuse to run if the stacking precondition does not hold."""

    n_base = base.baseline_constraint_rows
    for candidate in candidates:
        if candidate.rows.shape[1] != base.A.shape[1]:
            raise ValueError(
                f"{candidate.arc_id}: constraint column count differs from baseline"
            )
        if candidate.rows.shape[0] == 0:
            raise ValueError(f"{candidate.arc_id}: no hard-feature rows dumped")


def _gates(
    base: ProbeDump,
    correction: dict[str, Any],
    config: AdmissionConfig,
    *,
    baseline_uv: np.ndarray,
    baseline_jacobian: np.ndarray,
    baseline_det: np.ndarray,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    residual = float(correction["candidate_constraint_residual"])
    energy = float(correction["correction_energy"])
    baseline_energy = float(correction["baseline_energy"]) or 1.0
    normalized_energy = energy / baseline_energy

    if residual > config.max_constraint_residual:
        reasons.append("constraint_residual")
    if normalized_energy > config.max_normalized_energy:
        reasons.append("correction_energy")

    uv = baseline_uv + base.cut_uv(correction["dx"])
    jacobian, det = face_jacobians(base.Vcut, base.Fcut, uv)
    near_zero = float(config.near_zero_det)
    newly_degenerate = int(
        np.count_nonzero(
            (np.abs(det) <= near_zero) & (np.abs(baseline_det) > near_zero)
        )
    )
    newly_flipped = int(np.count_nonzero((det < 0.0) & (baseline_det >= 0.0)))
    if newly_degenerate:
        reasons.append("uv_degenerate")
    if newly_flipped:
        reasons.append("uv_flipped")

    delta = jacobian - baseline_jacobian
    rho = np.full(baseline_jacobian.shape[0], np.inf)
    safe = np.abs(baseline_det) > 1e-12
    if np.any(safe):
        solved = np.linalg.solve(baseline_jacobian[safe], delta[safe])
        rho[safe] = np.linalg.norm(solved, ord=2, axis=(1, 2))
    finite = rho[np.isfinite(rho)]

    measurements = {
        "constraint_residual": residual,
        "kkt_stationarity_residual": float(correction["kkt_stationarity_residual"]),
        "correction_energy": energy,
        "normalized_energy": normalized_energy,
        "newly_degenerate": newly_degenerate,
        "newly_flipped": newly_flipped,
        "min_det": float(det.min()),
        # ρ 只作报告：它是充分条件的上界，不紧到能当判据（见模块 docstring）。
        "rho_max": float(finite.max()) if finite.size else None,
        "rho_p95": float(np.percentile(finite, 95)) if finite.size else None,
        "rho_exceeds_tau_j": int(np.count_nonzero(rho > config.tau_j)),
    }
    return not reasons, reasons, measurements


def _solve(base: ProbeDump, accepted: Sequence[Candidate]) -> dict[str, Any]:
    rows = sp.vstack([c.rows for c in accepted], format="csr")
    rhs = np.concatenate([np.asarray(c.rhs, dtype=float) for c in accepted])
    return correction_with_rows(base, rows, rhs)


def admit(
    base: ProbeDump,
    candidates: Sequence[Candidate],
    *,
    config: AdmissionConfig | None = None,
) -> dict[str, Any]:
    """Sequential conservative admission. Returns a full, auditable record."""

    settings = config or AdmissionConfig()
    ordered = sorted(
        candidates,
        key=lambda c: (-float(c.priority), -float(c.utility), c.arc_id),
    )

    baseline_uv = base.cut_uv(base.X)
    baseline_jacobian, baseline_det = face_jacobians(base.Vcut, base.Fcut, baseline_uv)

    accepted: list[Candidate] = []
    accepted_ids: list[str] = []
    rejected: list[dict[str, Any]] = []
    sequence: list[dict[str, Any]] = []
    for candidate in ordered:
        if len(accepted) >= settings.max_selected:
            rejected.append({"arc_id": candidate.arc_id, "reason": "selected_cap"})
            continue
        trial = list(accepted) + [candidate]
        correction = _solve(base, trial)
        ok, reasons, measurements = _gates(
            base,
            correction,
            settings,
            baseline_uv=baseline_uv,
            baseline_jacobian=baseline_jacobian,
            baseline_det=baseline_det,
        )
        sequence.append(
            {
                "arc_id": candidate.arc_id,
                "accepted": ok,
                "reasons": reasons,
                **measurements,
            }
        )
        if ok:
            accepted = trial
            accepted_ids.append(candidate.arc_id)
        else:
            rejected.append(
                {
                    "arc_id": candidate.arc_id,
                    "reason": reasons[0],
                    "reasons": reasons,
                    **measurements,
                }
            )

    final_measurements: dict[str, Any] = {}
    whole_set_ok = True
    if accepted:
        # 整组单独复验（防非单调性）
        correction = _solve(base, accepted)
        whole_set_ok, reasons, final_measurements = _gates(
            base,
            correction,
            settings,
            baseline_uv=baseline_uv,
            baseline_jacobian=baseline_jacobian,
            baseline_det=baseline_det,
        )
        if not whole_set_ok:
            # 只回滚最后接受的一条完整可选弧
            rolled = accepted_ids.pop()
            accepted = [c for c in accepted if c.arc_id != rolled]
            rejected.append(
                {"arc_id": rolled, "reason": "whole_set_recheck", "reasons": reasons}
            )
            whole_set_ok = True
            if accepted:
                correction = _solve(base, accepted)
                whole_set_ok, reasons, final_measurements = _gates(
                    base,
                    correction,
                    settings,
                    baseline_uv=baseline_uv,
                    baseline_jacobian=baseline_jacobian,
                    baseline_det=baseline_det,
                )

    return {
        "schema_version": SCHEMA,
        "config": {
            "max_selected": settings.max_selected,
            "near_zero_det": settings.near_zero_det,
            "max_constraint_residual": settings.max_constraint_residual,
            "max_normalized_energy": settings.max_normalized_energy,
            "tau_j_reported_only": settings.tau_j,
        },
        "admission_rule": "minimum-correction endpoint non-degeneracy",
        "note": (
            "论文 §3.3 的 rho <= tau_j 准入门在 model4 上被证伪（helpful 弧的 rho_max "
            "高于 harmful 弧），故 rho 仅作报告；实际判据是修正端点无退化。"
        ),
        "candidate_count": len(ordered),
        "selected_arc_ids": accepted_ids,
        "selected_count": len(accepted_ids),
        "sequence": sequence,
        "rejected": sorted(rejected, key=lambda row: row["arc_id"]),
        "whole_set_ok": whole_set_ok,
        "whole_set_measurements": final_measurements,
    }


@dataclass(frozen=True)
class OracleAdmissionConfig:
    """判据配置：**oracle 模式**（真实 MIQ+QEx 试跑 + quad 质量层判定）。

    为什么不是解析判据：实测（见 `research_runs/pilot/判据探索.md`）表明失败**不在
    UV 层**——`quality.scaled_jacobian_min` 是**四边形网格在 3D 下的几何形状**指标
    （检测反向/蝴蝶结 quad），而这些失败案例的 UV 参数化是干净的。因此基于 UV 的
    所有判据（ρ、修正端点退化、near-zero UV、mismatch 环闭合）都看不见它。

    有效的判据是：**跑一次真实 MIQ+QEx，看 guard 指标相对「成功 baseline」是否退化**。
    代价是每次候选评估一次后端试跑（O(N) 次），这正是待办 §阶段2 预留的
    ``backend_oracle`` 保守方案。
    """

    max_selected: int = 4
    guard_metrics: tuple[str, ...] = ("scaled_jacobian_min",)
    # 允许的退化余量（绝对量，作用于 guard_metrics）。
    #
    # 数据依据（`research_runs/pilot/判据探索.md` §7）：后端是确定性的（同配置两次
    # 运行 sj_min 逐位一致，噪声为零），所以余量不是抗噪，而是「分布有没有间隙」。
    # model4 全池 34 条单弧的 delta 分成两簇——一簇贴零（-0.0003 ~ +0.002），
    # 另一簇在 -0.09 ~ -0.11，中间是空的。任何落在 [0.001, 0.09] 的余量都在间隙里；
    # min_margin=0 会把 delta=-3e-05 这种贴零弧误判为退化。
    min_margin: float = 0.01


def oracle_verdict(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    config: OracleAdmissionConfig,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    miq_rc = candidate.get("miq_returncode")
    qex_rc = candidate.get("qex_returncode")
    # 后端在 MIQ 失败时会把 QEx 记成 {"returncode": None, "skipped": True}，
    # 所以这里必须容忍 None，不能直接 int()。
    if miq_rc is None or int(miq_rc) != 0:
        reasons.append("backend_miq")
    elif qex_rc is None or int(qex_rc) != 0:
        reasons.append("backend_qex")
    measurements: dict[str, Any] = {}
    for metric in config.guard_metrics:
        base_value = baseline.get(metric)
        candidate_value = candidate.get(metric)
        measurements[f"baseline_{metric}"] = base_value
        measurements[metric] = candidate_value
        if base_value is None or candidate_value is None:
            reasons.append(f"{metric}_unavailable")
            continue
        if float(candidate_value) < float(base_value) - config.min_margin:
            reasons.append(f"{metric}_regressed")
    return not reasons, reasons, measurements


def admit_oracle(
    *,
    ranked_arc_ids: Sequence[str],
    arc_edges: Mapping[str, Sequence[Sequence[int]]],
    baseline_trial: Mapping[str, Any],
    run_trial: Any,
    config: OracleAdmissionConfig | None = None,
) -> dict[str, Any]:
    """Sequential admission judged by a real MIQ+QEx trial per candidate set.

    ``run_trial(arc_ids: list[str]) -> dict`` must return at least
    ``miq_returncode``, ``qex_returncode`` and every guarded metric. It is
    injected so this stays testable without spawning the backend.
    """

    settings = config or OracleAdmissionConfig()
    accepted: list[str] = []
    sequence: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    trials: list[dict[str, Any]] = []
    for arc_id in ranked_arc_ids:
        if len(accepted) >= settings.max_selected:
            rejected.append({"arc_id": arc_id, "reason": "selected_cap"})
            continue
        trial_ids = accepted + [arc_id]
        trial = dict(run_trial(trial_ids))
        ok, reasons, measurements = oracle_verdict(trial, baseline_trial, settings)
        trials.append(
            {"arc_ids": trial_ids, "accepted": ok, "reasons": reasons, **trial}
        )
        sequence.append(
            {"arc_id": arc_id, "accepted": ok, "reasons": reasons, **measurements}
        )
        if ok:
            accepted.append(arc_id)
        else:
            rejected.append(
                {"arc_id": arc_id, "reason": reasons[0], "reasons": reasons}
            )
    return {
        "schema_version": "weak-layout.oracle-admission.v1",
        "admission_rule": "real MIQ+QEx trial; guard metrics must not regress vs baseline",
        "config": {
            "max_selected": settings.max_selected,
            "guard_metrics": list(settings.guard_metrics),
            "min_margin": settings.min_margin,
        },
        "baseline": dict(baseline_trial),
        "candidate_count": len(ranked_arc_ids),
        "selected_arc_ids": accepted,
        "selected_count": len(accepted),
        "sequence": sequence,
        "trials": trials,
        "rejected": sorted(rejected, key=lambda row: row["arc_id"]),
    }


def backend_regression(
    attempt: Mapping[str, Any],
    *,
    baseline_trial: Mapping[str, Any],
    guard_metric: str = "scaled_jacobian_min",
    margin: float = 0.01,
) -> tuple[bool, dict[str, Any]]:
    """最终 MIQ/QEx 失败时是否该回滚（论文 §3.3 的最后一道门）。

    **触发口径**：只在「后端返回码非 0」或「guard 指标相对**成功 baseline** 退化超过
    ``margin``」时回滚，而不是看全部门是否通过。实测 model4 @gsize30 上连**无弧
    baseline** 都过不了 ``surface`` 门（symmetric_p95_bbox 5.9e-3 > 1e-3），用全门集
    做触发会让回滚必然误触发、预算瞬间烧完。这也与待办 §阶段3 的验收口径一致：
    「最终集合**相对成功 baseline** 不新增 zero/near-zero UV face 或 orientation flip」。

    本函数与 :func:`oracle_verdict` 共用同一套「相对 baseline 不退化」判据，
    避免准入与回滚两处口径分叉。
    """

    backend = attempt.get("backend") or {}
    miq_rc = (backend.get("miq") or {}).get("returncode")
    qex_rc = (backend.get("qex") or {}).get("returncode")
    quality = (attempt.get("evaluation") or {}).get("quality") or {}
    primary_value = quality.get(guard_metric)
    baseline_value = baseline_trial.get(guard_metric)

    backend_ok = miq_rc == 0 and qex_rc == 0
    metric_available = primary_value is not None and baseline_value is not None
    metric_regressed = bool(
        metric_available
        and float(primary_value) < float(baseline_value) - float(margin)
    )
    regressed = (not backend_ok) or metric_regressed
    return regressed, {
        "guard": guard_metric,
        "baseline": baseline_value,
        "primary": primary_value,
        "margin": float(margin),
        "miq_returncode": miq_rc,
        "qex_returncode": qex_rc,
        "backend_ok": bool(backend_ok),
        "metric_available": bool(metric_available),
        "regressed": bool(regressed),
    }


def rollback_last_accepted(
    selection: Mapping[str, Any],
    admitted_arc_ids: Sequence[str],
    *,
    stage: str = "fallback",
) -> tuple[dict[str, Any], str | None]:
    """论文 §3.3：失败时回滚**最后接受的那条**完整可选 macro 弧。

    返回 ``(新 selection, 被移除的 arc_id)``；没有可选弧时原样返回 ``None``。
    只回滚一条、不重排优先级，是「不要求选满、破坏性最小」的保守语义。
    """

    admitted = [str(identifier) for identifier in admitted_arc_ids]
    if not admitted:
        return dict(selection), None
    removed = admitted[-1]
    keep = set(admitted[:-1])
    kept_rows = [
        row
        for row in selection.get("selected_arcs", ())
        if str(row.get("arc_id")) in keep
    ]
    hard_edges = sorted(
        {
            (int(edge[0]), int(edge[1]))
            for row in kept_rows
            for edge in (row.get("arc") or {}).get("mesh_edges", ())
        }
    )
    result = dict(selection)
    result.update(
        {
            "stage": stage,
            "selected_arcs": kept_rows,
            "selected_arc_ids": [str(row.get("arc_id")) for row in kept_rows],
            "selected_arc_count": len(kept_rows),
            "hard_edges": [list(edge) for edge in hard_edges],
        }
    )
    # 计数字段必须跟着一起更新，否则下游（metrics 的 optional_arc_retention）
    # 会读到回滚前的旧值。
    if "selected_optional_count" in selection:
        result["selected_optional_count"] = sum(
            row.get("state") == "optional" for row in kept_rows
        )
    if "selected_mandatory_count" in selection:
        result["selected_mandatory_count"] = sum(
            row.get("state") == "mandatory" for row in kept_rows
        )
    return result, removed


def enforce_closure(
    arc_rows: Sequence[Mapping[str, Any]],
    *,
    closure_of: Any,
    admitted_order: Sequence[str],
) -> tuple[list[Mapping[str, Any]], dict[str, Any], list[str]]:
    """可选闭合门：反复回滚**最后接受的**涉事弧，直到闭合成立或无可回滚。

    ``closure_of(rows) -> closure`` 由调用方注入（它需要网格、尺寸场与 mismatch，
    这些不该塞进本模块）。返回 ``(保留的行, 最终 closure, 被回滚的 arc_id 列表)``。

    **为什么不是「有没有环就否决」**：`closure_checked=False`（缺 dump、缺场）时
    本函数**不动任何弧**——判据无法评估时不假装有判据，与准入的域外处理一致。

    终止性：每一轮从 ``arc_rows`` 里真的移掉一条弧，而涉事弧必然来自 ``arc_rows``
    （``closure`` 就是按它们算的），所以要么闭合成立、要么涉事弧清空。
    """

    rows = list(arc_rows)
    closure = dict(closure_of(rows))
    rollbacks: list[str] = []
    while (
        closure.get("closure_checked") and not closure.get("closure_satisfied") and rows
    ):
        offenders = {
            str(identifier)
            for record in closure.get("cycle_records", ())
            for identifier in record["arc_ids"]
        }
        # 按**准入顺序**取「最后接受的那条」，与 §3.3 的整弧回滚语义一致。
        ordered = [
            identifier for identifier in admitted_order if identifier in offenders
        ]
        if not ordered:
            break
        drop = ordered[-1]
        rows = [row for row in rows if str(row.get("arc_id")) != drop]
        rollbacks.append(drop)
        closure = dict(closure_of(rows))
    return rows, closure, rollbacks


def detect_cycles(arcs: Sequence[dict[str, Any]]) -> list[list[str]]:
    """Fundamental cycles of the selected arcs, each as a list of arc ids.

    DFS on the mesh-vertex graph; every back edge closes exactly one fundamental
    cycle, which is the back edge plus the tree path between its endpoints. The
    returned arc sets form a cycle basis, which is what the closure screen needs.
    """

    adjacency: dict[int, list[tuple[int, str]]] = {}
    for arc in arcs:
        identifier = str(arc.get("arc_id"))
        for edge in arc.get("mesh_edges", ()):
            u, v = int(edge[0]), int(edge[1])
            adjacency.setdefault(u, []).append((v, identifier))
            adjacency.setdefault(v, []).append((u, identifier))

    parent: dict[int, int | None] = {}
    tree_arc: dict[int, str] = {}  # child vertex -> arc id of the tree edge
    visited_edges: set[frozenset[int]] = set()
    cycles: list[list[str]] = []

    for root in sorted(adjacency):
        if root in parent:
            continue
        parent[root] = None
        stack = [root]
        while stack:
            node = stack.pop()
            for neighbour, arc_id in adjacency.get(node, ()):
                key = frozenset((node, neighbour))
                if key in visited_edges:
                    continue
                visited_edges.add(key)
                if neighbour not in parent:
                    parent[neighbour] = node
                    tree_arc[neighbour] = arc_id
                    stack.append(neighbour)
                else:
                    # 回边：另一端可能是祖先也可能是后代（栈式 DFS 下两者都会出现），
                    # 所以从两端各自上溯到公共祖先，两条树路径 + 回边构成基本环。
                    cycle = {arc_id}
                    left = _ancestry(node, parent)
                    right = _ancestry(neighbour, parent)
                    right_index = {vertex: index for index, vertex in enumerate(right)}
                    split = len(left)
                    for index, vertex in enumerate(left):
                        if vertex in right_index:
                            split = index
                            break
                    if split == len(left):
                        continue  # 不连通（不该发生）
                    for vertex in left[:split]:
                        cycle.add(tree_arc[vertex])
                    for vertex in right[: right_index[left[split]]]:
                        cycle.add(tree_arc[vertex])
                    cycles.append(sorted(cycle))
    return cycles


def _ancestry(vertex: int, parent: dict[int, int | None]) -> list[int]:
    """``[vertex, parent, grandparent, ...]`` up to the DFS root."""

    chain: list[int] = []
    cursor: int | None = vertex
    while cursor is not None:
        chain.append(cursor)
        cursor = parent[cursor]
    return chain


@dataclass(frozen=True)
class ClosureConfig:
    """Knobs of the integer-closure check (论文 §3.2 ``C(Γ)n = d``)."""

    modulus: int = 4  # 四向场：过渡按 90° 计，故 mod 4
    max_residual: int = 0  # 允许的闭合残差（mod ``modulus``）
    # 联合枚举是 2^|环上弧数|；论文的 ≤4 条弧给 ≤16 种，超限则如实报告算不了。
    max_lattice_size: int = 4096


def corner_map(faces: np.ndarray) -> dict[tuple[int, int], tuple[int, int]]:
    """``(u, v) -> (face, corner)`` for **directed** face corners.

    Corner ``k`` of face ``f`` is the directed edge
    ``faces[f][k] -> faces[f][(k+1) % 3]``. The map is used to look up the
    cross-field transition of the edge a loop traversal steps across.
    """

    table: dict[tuple[int, int], tuple[int, int]] = {}
    array = np.asarray(faces, dtype=np.int64)
    for face, (a, b, c) in enumerate(array):
        for corner, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            table[(int(u), int(v))] = (face, corner)
    return table


def loop_holonomy(
    edges: Sequence[Sequence[int]],
    *,
    faces: np.ndarray,
    mismatch: np.ndarray,
    config: ClosureConfig | None = None,
) -> dict[str, Any]:
    """Signed sum of cross-field transitions around one closed loop.

    ``edges`` are ``(u, v, arc_id)`` triples so the walk can also report, for
    each arc, whether the loop traverses it **along** its stored vertex order or
    against it. That sign is exactly the ``±1`` entry of ``C(Γ)``.

    ``mismatch[f][k]`` is the quarter-turn transition associated with crossing
    the ``k``-th corner edge of face ``f``. Verified on model4_tri: the array is
    exactly **antisymmetric** across every interior edge (613/613), which is what
    makes the loop sum orientation-consistent and well defined.

    Returns the residual ``mod modulus`` together with the raw walk so a reader
    can re-derive it. A loop that does not consist of degree-2 vertices is
    reported as ``resolved=False`` rather than silently summed.
    """

    settings = config or ClosureConfig()
    adjacency: dict[int, list[tuple[int, str]]] = {}
    for edge in edges:
        u, v, arc_id = int(edge[0]), int(edge[1]), str(edge[2])
        adjacency.setdefault(u, []).append((v, arc_id))
        adjacency.setdefault(v, []).append((u, arc_id))

    odd = sorted(vertex for vertex, nbrs in adjacency.items() if len(nbrs) != 2)
    if not adjacency or odd:
        return {
            "resolved": False,
            "reason": "loop edges do not form a closed degree-2 walk",
            "degree_anomalies": odd[:16],
        }

    table = corner_map(faces)
    start = min(adjacency)
    previous: int | None = None
    cursor = start
    visited: set[frozenset[int]] = set()
    total = 0
    steps = 0
    traversal: dict[str, int] = {}
    while True:
        # 排序保证走法与输入的边序无关：同一几何环永远按同一方向走，
        # 否则 d 会随 ``mesh_edges`` 的存储顺序在 d 与 −d 之间摇摆。
        candidates = sorted((w, aid) for (w, aid) in adjacency[cursor] if w != previous)
        if not candidates:
            return {"resolved": False, "reason": "dead end while walking the loop"}
        following, arc_id = candidates[0]
        key = frozenset((cursor, following))
        if key in visited:
            break
        visited.add(key)
        # 取与**走向一致**的那条有向角；反向则取另一侧并翻转符号。
        if (cursor, following) in table:
            face, corner = table[(cursor, following)]
            total += int(mismatch[face][corner])
        elif (following, cursor) in table:
            face, corner = table[(following, cursor)]
            total -= int(mismatch[face][corner])
        else:
            return {
                "resolved": False,
                "reason": f"edge ({cursor}, {following}) not found in the face list",
            }
        # 弧的走向符号：环沿弧存储顺序走过则 +1，反向则 −1。
        traversal[arc_id] = traversal.get(arc_id, 0) + 1
        steps += 1
        previous, cursor = cursor, following
        if cursor == start:
            break
    if cursor != start:
        return {"resolved": False, "reason": "walk did not close"}

    modulus = int(settings.modulus)
    # --- 方向规范化（关键）------------------------------------------------
    # 一个未定向的环没有固有走向，走法可以让 d 与 C(Γ) 同时反号——若不规范化，
    # 「n ≡ d」是否可解会随任意的起始方向翻转，判据就不是良定义的。
    # 约定：**编号最小的那条弧取 +1**（沿其自身存储顺序走）。整条环随之定向。
    canonical = sorted(aid for aid, walked in traversal.items() if walked != 0)
    flip = False
    if canonical:
        first = canonical[0]
        flip = traversal[first] < 0
    if flip:
        total = -total
        traversal = {aid: -walked for aid, walked in traversal.items()}
    return {
        "resolved": True,
        "edge_count": steps,
        "orientation_canonicalized": bool(canonical),
        "orientation_flipped": flip,
        "raw_transition_sum": total,
        "holonomy": total % modulus,
        "arc_orientation": traversal,
    }


def is_closed_chain(arc: Mapping[str, Any]) -> bool:
    """True when the arc's own edges form a closed loop (every vertex degree 2).

    Such an arc has **no intrinsic direction** — its count can be read as ``+n``
    or ``−n`` depending on an arbitrary convention, which is why
    :func:`cycle_closure` enumerates a signed lattice for it.
    """

    degree: dict[int, int] = {}
    for edge in arc.get("mesh_edges", ()):
        for endpoint in (int(edge[0]), int(edge[1])):
            degree[endpoint] = degree.get(endpoint, 0) + 1
    return bool(degree) and all(value == 2 for value in degree.values())


def _loop_components(
    arcs: Sequence[Mapping[str, Any]],
) -> list[list[tuple[int, int, str]]]:
    """Split the edge union of a cycle's arcs into connected components.

    Each component is a list of ``(u, v, arc_id)`` triples, ordered **along the
    arc**, so the walk in :func:`loop_holonomy` can recover the sign of every
    arc's contribution to ``C(Γ)``.
    """

    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    triples: list[tuple[int, int, str]] = []
    for arc in arcs:
        identifier = str(arc.get("arc_id"))
        for edge in arc.get("mesh_edges", ()):
            u, v = int(edge[0]), int(edge[1])
            union(u, v)
            triples.append((u, v, identifier))
    buckets: dict[int, list[tuple[int, int, str]]] = {}
    for triple in triples:
        buckets.setdefault(find(triple[0]), []).append(triple)
    return [buckets[key] for key in sorted(buckets)]


def arc_interval_counts(
    arcs: Sequence[Mapping[str, Any]],
    *,
    vertices: np.ndarray,
    face_size: np.ndarray,
    faces: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """论文式 (3)：``r_a(h) = ∫_a ds / h(s)`` 与 floor/ceil 整数标签。

    ``ds`` 沿弧的 mesh edges 取三维欧氏长度；``h`` 取该边相邻面的平均绝对
    尺寸（``face_size``，即 ``h0 * rho``，与原始面序对齐）。论文 §3.2 说
    「只枚举 ``r_a`` 附近的 floor 与 ceiling 整数」，这里如实照做。
    """

    points = np.asarray(vertices, dtype=float)
    sizes = np.asarray(face_size, dtype=float).reshape(-1)
    table = corner_map(faces) if faces is not None else None

    def _edge_size(u: int, v: int) -> float:
        if table is None:
            return float(sizes.mean())
        incident = []
        for key in ((u, v), (v, u)):
            if key in table:
                incident.append(sizes[table[key][0]])
        return float(np.mean(incident)) if incident else float(sizes.mean())

    out: dict[str, dict[str, Any]] = {}
    for arc in arcs:
        identifier = str(arc.get("arc_id"))
        length = 0.0
        integral = 0.0
        for edge in arc.get("mesh_edges", ()):
            u, v = int(edge[0]), int(edge[1])
            step = float(np.linalg.norm(points[v] - points[u]))
            length += step
            integral += step / max(_edge_size(u, v), 1e-30)
        out[identifier] = {
            "length": length,
            "r_a": integral,
            "floor": int(np.floor(integral)),
            "ceil": int(np.ceil(integral)),
            "round": int(np.round(integral)),
            "mean_h": length / integral if integral > 0 else None,
        }
    return out


def load_mismatch(source: Any) -> np.ndarray:
    """Read a per-face cross-field transition array, with or without a header.

    Accepts an ``(n_faces, 3)`` array, or a path to either the probe dump's
    ``*_mismatch.tsv`` (which carries a ``<rows> <cols>`` header) or the real
    backend's ``miq_mismatch.txt`` (which does not). Verified on model4_tri that
    the two are **bit-identical**, so either source may be used.
    """

    if isinstance(source, np.ndarray):
        # 单面网格时 loadtxt 会退化成 1-D，统一抬成 (faces, 3)。
        return np.atleast_2d(source)
    path = Path(source)
    with path.open("r", encoding="utf-8") as stream:
        first = stream.readline()
        stream.seek(0)
        headerless = len(stream.readline().split()) != 2
    return np.atleast_2d(np.loadtxt(path, dtype=int, skiprows=0 if headerless else 1))


def cycle_closure(
    selection: Sequence[dict[str, Any]],
    *,
    faces: np.ndarray | None = None,
    vertices: np.ndarray | None = None,
    face_size: np.ndarray | None = None,
    mismatch: Any = None,
    config: ClosureConfig | None = None,
    probe: ProbeDump | None = None,
) -> dict[str, Any]:
    """论文 §3.2 的整数闭合 ``C(Γ)n = d``。

    三个量各自独立地算，任一缺失就如实标 ``closure_checked=False`` 并给出原因，
    绝不退化成一个「看起来通过了」的数：

    - ``C(Γ)``：已选弧成环时按走向定号的有向关联（来自 :func:`detect_cycles`）；
    - ``n_a``：式 (3) 的 ``r_a(h) = ∫_a ds/h(s)``，按论文只取 floor / ceiling；
    - ``d``：环的**绕数**，由继承的 seams 与奇点决定。这里用逐面 cross-field
      transition（mod 4）沿环做带符号累加（Stokes），实测在 model4_tri 上该数组
      对每条内部边严格反对称，故累加是良定义的。

    随后在 ``{floor, ceil}`` 的**小格点**上做联合枚举（≤4 条弧 → ≤16 种），
    报告是否存在满足 ``C(Γ)n ≡ d (mod 4)`` 的整数标签，并直接给出这些标签——
    它们正是论文式 (4) 里 ``z_a`` 要枚举的东西。

    ``mismatch`` 可以传数组或路径（probe dump 的 ``*_mismatch.tsv`` 或真实后端的
    ``miq_mismatch.txt``，两者在 model4_tri 上逐位一致）；也可以传 ``probe`` 让本函数
    自行到 probe dump 旁找。**注意** ``d`` 的 mod-4 单位约定是从 mismatch dump 推断的
    （过渡按 90° 计），这一点在报告里必须如实标注。
    """

    settings = config or ClosureConfig()
    cycles = detect_cycles(selection)
    if not cycles:
        return {
            "closure_checked": True,
            "strict_relation_implemented": False,
            "cycles": 0,
            "closure_residual": 0,
            "reason": "no cycle in the selected arcs; C(Γ)n = d is vacuous",
        }

    by_id = {str(arc.get("arc_id")): arc for arc in selection}
    if mismatch is None and probe is not None:
        candidate = Path(str(probe.prefix) + "_mismatch.tsv")
        mismatch = candidate if candidate.is_file() else None
    if mismatch is not None and not isinstance(mismatch, np.ndarray):
        # 显式给了路径但文件不在（后端没写出来）也要如实报「算不了」，不能抛异常。
        if not Path(mismatch).is_file():
            mismatch = None
    if mismatch is None:
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "reason": "mismatch dump unavailable",
        }
    if faces is None or vertices is None or face_size is None:
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "reason": "faces/vertices/face_size not supplied",
        }

    mismatch = load_mismatch(mismatch)

    face_array = np.asarray(faces, dtype=np.int64)
    counts = arc_interval_counts(
        selection, vertices=vertices, face_size=face_size, faces=face_array
    )

    # --- 每个环：绕数 d 与有向关联 C(Γ) -------------------------------------
    cycle_records: list[dict[str, Any]] = []
    for cycle_arc_ids in cycles:
        arcs = [by_id[aid] for aid in cycle_arc_ids if aid in by_id]
        components = _loop_components(arcs)
        holonomies = []
        for component in components:
            holonomies.append(
                loop_holonomy(
                    component, faces=face_array, mismatch=mismatch, config=settings
                )
            )
        resolved = all(item.get("resolved") for item in holonomies)
        # C(Γ) 的一行：每条弧相对环走向的 ±1（同向 +1，反向 −1）。
        incidence: dict[str, int] = {}
        for item in holonomies:
            for aid, walked in item.get("arc_orientation", {}).items():
                incidence[aid] = incidence.get(aid, 0) + int(np.sign(walked))
        cycle_records.append(
            {
                "arc_ids": list(cycle_arc_ids),
                "components": len(components),
                "holonomy_resolved": resolved,
                "holonomies": holonomies,
                "incidence": {k: incidence[k] for k in sorted(incidence)},
                "d": (
                    sum(int(item["holonomy"]) for item in holonomies) % settings.modulus
                    if resolved
                    else None
                ),
                "r_a": {aid: counts.get(aid, {}).get("r_a") for aid in cycle_arc_ids},
            }
        )

    if not all(record["holonomy_resolved"] for record in cycle_records):
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "cycle_records": cycle_records,
            "reason": "a cycle could not be resolved into a degree-2 closed walk",
        }

    # --- 在 {floor, ceil} 小格点上联合枚举 C(Γ)n ≡ d (mod 4) ----------------
    arc_ids = sorted({aid for record in cycle_records for aid in record["arc_ids"]})
    # n_a 是**正的**计数（论文式 (3) 的 r_a 就是正数），符号完全由 C(Γ) 承担。
    # 环方向本身是任意的，但它同时翻转 C(Γ) 与 d，所以判据在翻转下不变——
    # 前提是走法确定（见 loop_holonomy 里的有序候选），否则 d 会在 d 与 −d 之间摇摆。
    closed = {aid: is_closed_chain(by_id[aid]) for aid in arc_ids}
    labels = {
        aid: sorted({counts[aid]["floor"], counts[aid]["ceil"]}) for aid in arc_ids
    }

    def _lhs(record: Mapping[str, Any], assignment: Mapping[str, int]) -> int:
        return sum(
            int(sign) * int(assignment[aid])
            for aid, sign in record["incidence"].items()
        )

    lattice_size = int(np.prod([len(labels[aid]) for aid in arc_ids])) if arc_ids else 0
    # 联合枚举是 2^|环上弧数|。论文的 ≤4 条弧给 ≤16 种，但本函数不假定调用方守约；
    # 超过上限就**如实报告算不了**，而不是挂住。
    if lattice_size > settings.max_lattice_size:
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "cycle_records": cycle_records,
            "interval_counts": counts,
            "label_lattice": labels,
            "lattice_size": lattice_size,
            "max_lattice_size": int(settings.max_lattice_size),
            "reason": (
                f"label lattice has {lattice_size} combinations, above the "
                f"{int(settings.max_lattice_size)} cap; joint enumeration skipped"
            ),
        }

    feasible: list[dict[str, int]] = []
    for combination in itertools.product(*(labels[aid] for aid in arc_ids)):
        assignment = dict(zip(arc_ids, combination))
        if all(
            _lhs(record, assignment) % settings.modulus == record["d"]
            for record in cycle_records
        ):
            feasible.append(assignment)

    residuals = [
        (
            _lhs(record, {aid: counts[aid]["round"] for aid in arc_ids})
            - int(record["d"])
        )
        % settings.modulus
        for record in cycle_records
    ]
    residual = min(residuals) if residuals else 0

    return {
        "closure_checked": True,
        "strict_relation_implemented": True,
        "modulus": settings.modulus,
        "cycles": len(cycles),
        "cycle_records": cycle_records,
        "cycle_arc_ids": [record["arc_ids"] for record in cycle_records],
        "interval_counts": counts,
        "closed_arcs": sorted(aid for aid, flag in closed.items() if flag),
        "label_lattice": labels,
        "lattice_size": lattice_size,
        "feasible_label_count": len(feasible),
        "feasible_labels": feasible[:32],
        "rounded_residual": residual,
        "closure_residual": residual,
        # 论文的判据是「存在满足闭合的整数标签」，而不是「四舍五入恰好闭合」；
        # rounded_residual 只作为诊断量，报告朴素的 round(r_a) 能不能闭合。
        "closure_satisfied": len(feasible) > 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--baseline", required=True, help="probe dump prefix (with --solve)"
    )
    parser.add_argument(
        "--dumps", required=True, help="directory holding candidate dumps"
    )
    parser.add_argument("--ranking", help="JSON with per-arc priority/utility")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--max-selected", type=int, default=AdmissionConfig.max_selected
    )
    args = parser.parse_args(argv)

    ranking = (
        json.loads(Path(args.ranking).read_text(encoding="utf-8"))
        if args.ranking
        else None
    )
    base, candidates = load_candidate_pool(args.baseline, args.dumps, ranking)
    assert_pool_compatible(base, candidates)
    result = admit(
        base, candidates, config=AdmissionConfig(max_selected=args.max_selected)
    )
    print(
        f"candidates={result['candidate_count']} selected={result['selected_count']} "
        f"-> {result['selected_arc_ids']}"
    )
    for row in result["sequence"]:
        flag = "ACCEPT" if row["accepted"] else "reject"
        detail = "" if row["accepted"] else f" ({', '.join(row['reasons'])})"
        print(
            f"  {flag} {row['arc_id']:16s} dE={row['correction_energy']:.4g} "
            f"rho_max={row['rho_max']:.4f} newdeg={row['newly_degenerate']}"
            f"{detail}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
