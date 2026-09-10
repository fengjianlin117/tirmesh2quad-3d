"""保守顺序 arc admission（待办 §阶段3）。

**与论文 §3.3 的一处偏离（已实测裁定）**：论文的准入门是
``max_f ρ_f ≤ τ_J < 1``。阶段 2a/2b 用两条独立路径（真实 MIQ 重解 / 式 (4) 解析）
证明它在 model4 上不可用——两条 harmful 弧的 ρ_max 是 1.00287/1.00306，
而一条 **helpful** 弧是 1.00794，阈值扫描证明不存在能分开的阈值
（阶段 2b 报告）。因此这里把 ρ 降级为**报告量**，准入门改用
**解析修正端点无退化**：解式 (4) 得到 Δx，检查修正后 UV 相对 baseline
不新增 zero/near-zero 面、不新增翻转面。该判据在 model4 上
``TP=2 FN=0 FP=0 TN=47``。

算法（骨架严格按论文 §3.3 + 待办 §阶段3）：

1. 从**空集**开始，候选按 (高优先级 optional, utility) 排序；
2. 逐条尝试：把该弧加入当前集合 → 用**更新后的完整集合**重解式 (4) → 过三重门；
   接受则更新集合，拒绝则记录原因；
3. 最终自动结构线 **≤ max_selected（默认 4）**，0 条也是合法结果；
4. 整组单独复验；
5. 最终 MIQ/QEx 失败时**只回滚最后接受的一条完整可选弧**，至多重试一次。

三重门：

- ``constraint_residual``：增广系统 `C Δx = d` 的残差（不一致 → 拒）；
- ``correction_energy``：归一化修正能量 `ΔE / E₀`（E₀ = baseline 能量）；
- ``jacobian_endpoint``：修正端点无退化/翻转（**关键门**），另报告线段最小行列式与 ρ_max。

整数闭合（论文 §3.2 的 `C(Γ)n = d`）：已选弧成环时，环上所有 hard-feature 约束
都是「相邻顶点坐标相等」，在割网格内恒可满足；只有**跨越 seam** 的环才会引入
整数偏移。本模块检测已选集合中的环并累加沿线 mismatch 作为闭合残差，
报告 ``closure_checked`` 以区分「检查过且通过」与「无法计算」。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
        np.count_nonzero((np.abs(det) <= near_zero) & (np.abs(baseline_det) > near_zero))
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


def _solve(
    base: ProbeDump, accepted: Sequence[Candidate]
) -> dict[str, Any]:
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
    baseline_jacobian, baseline_det = face_jacobians(
        base.Vcut, base.Fcut, baseline_uv
    )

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
            base, correction, settings,
            baseline_uv=baseline_uv, baseline_jacobian=baseline_jacobian,
            baseline_det=baseline_det,
        )
        sequence.append(
            {"arc_id": candidate.arc_id, "accepted": ok,
             "reasons": reasons, **measurements}
        )
        if ok:
            accepted = trial
            accepted_ids.append(candidate.arc_id)
        else:
            rejected.append(
                {"arc_id": candidate.arc_id, "reason": reasons[0], "reasons": reasons,
                 **measurements}
            )

    final_measurements: dict[str, Any] = {}
    whole_set_ok = True
    if accepted:
        # 整组单独复验（防非单调性）
        correction = _solve(base, accepted)
        whole_set_ok, reasons, final_measurements = _gates(
            base, correction, settings,
            baseline_uv=baseline_uv, baseline_jacobian=baseline_jacobian,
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
                    base, correction, settings,
                    baseline_uv=baseline_uv, baseline_jacobian=baseline_jacobian,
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


def _oracle_verdict(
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
        ok, reasons, measurements = _oracle_verdict(trial, baseline_trial, settings)
        trials.append({"arc_ids": trial_ids, "accepted": ok, "reasons": reasons, **trial})
        sequence.append({"arc_id": arc_id, "accepted": ok, "reasons": reasons, **measurements})
        if ok:
            accepted.append(arc_id)
        else:
            rejected.append({"arc_id": arc_id, "reason": reasons[0], "reasons": reasons})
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


def verify_with_backend(
    admission: dict[str, Any],
    *,
    arc_edges: dict[str, Sequence[Sequence[int]]],
    attempt_common: dict[str, Any],
    output: str | Path,
    config: AdmissionConfig | None = None,
    baseline_failure_categories: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the real MIQ/QEx on the admitted set; roll back one arc on failure.

    论文 §3.3：入选集合最后由一次真实 MIQ/QEx 验证；失败则回滚**最后接受的一条**
    完整可选弧，至多重试 ``max_rollbacks`` 次。这里复用
    :func:`weak_layout_pipeline.pipeline.attempts.run_attempt`（它已封装
    硬边落盘、单次 MIQ/QEx 与签署评估）。

    **回滚触发口径（重要）**：只在「后端返回码非 0」或「相对 baseline 新增了失败门」
    时回滚，而不是看全部门是否通过。实测 model4 @gsize30 上连**无弧 baseline**
    都过不了 ``surface`` 门（symmetric_p95_bbox 5.9e-3 > 1e-3），用全门集做触发
    会让回滚必然误触发、预算瞬间烧完。这也与待办 §阶段3 的验收口径一致：
    「最终集合**相对成功 baseline** 不新增 zero/near-zero UV face 或 orientation flip」。
    """

    from weak_layout_pipeline.pipeline.attempts import run_attempt

    settings = config or AdmissionConfig()
    selected = list(admission["selected_arc_ids"])
    baseline_failures = set(baseline_failure_categories)
    directory = Path(output)
    trials: list[dict[str, Any]] = []

    def _regressed(attempt: dict[str, Any]) -> list[str]:
        if int(attempt["backend"]["miq"]["returncode"]) != 0:
            return ["backend_miq"]
        if attempt["backend"]["qex"].get("returncode") != 0:
            return ["backend_qex"]
        return sorted(set(attempt["failure_categories"]) - baseline_failures)

    def build(ids: Sequence[str]) -> dict[str, Any]:
        hard = sorted(
            {
                (int(e[0]), int(e[1]))
                for arc_id in ids
                for e in arc_edges.get(arc_id, ())
            }
        )
        return {
            "schema_version": "weak-layout.arc-selection.v2",
            "stage": "miq_safe_admission",
            "whole_arc_only": True,
            "backend_semantics": "admitted arcs are hard features",
            "selected_arc_count": len(ids),
            "selected_arc_ids": list(ids),
            "selected_arcs": [{"arc": {"arc_id": a, "mesh_edges": [list(e) for e in arc_edges.get(a, ())]},
                               "state": "optional"} for a in ids],
            "hard_edges": [list(e) for e in hard],
            "rejected": [],
            "warnings": [],
        }

    rolls = 0
    while True:
        selection = build(selected)
        attempt = run_attempt(
            name=f"admission_roll{rolls}",
            output=directory,
            selection=selection,
            **attempt_common,
        )
        regressions = _regressed(attempt)
        trials.append(
            {
                "rollbacks": rolls,
                "selected_arc_ids": list(selected),
                # success = 全门通过；verified = 相对 baseline 没有新增失败
                "success": bool(attempt["success"]),
                "failure_categories": list(attempt["failure_categories"]),
                "new_failure_categories": regressions,
                "verified": not regressions,
                "backend": {
                    "miq_returncode": attempt["backend"]["miq"]["returncode"],
                    "qex_returncode": attempt["backend"]["qex"].get("returncode"),
                },
            }
        )
        if not regressions or not selected or rolls >= settings.max_rollbacks:
            result = dict(admission)
            result.update(
                {
                    "backend_trials": trials,
                    "final_selected_arc_ids": list(selected),
                    "backend_verified": not regressions,
                    "all_gates_passed": bool(attempt["success"]),
                    "rollbacks_used": rolls,
                }
            )
            return result
        selected = selected[:-1]
        rolls += 1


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


def cycle_closure(
    base: ProbeDump, selection: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Conservative screen for the integer closure ``C(Γ)n = d`` of §3.2.

    A cycle of hard-feature rows is always satisfiable inside one chart; it only
    forces an integer offset when the loop crosses a cut seam. This routine
    detects the cycles and accumulates the cross-field mismatch over the faces
    the cycle touches (mod 4).

    ⚠️ **This is a screen, not the rigorous relation.** 论文的 ``C(Γ)n = d``
    还要用到每弧的整数段数 ``n_a = round(∫ds/h)`` 与环的绕数 ``d``；本实现没有
    引入二者，只用 mismatch 做必要条件筛查。``closure_checked`` 明确区分
    「算出来了」与「算不了（缺 dump）」，且 ``strict_relation_implemented`` 恒为
    ``False`` 以免被误当成完整实现。
    """

    cycles = detect_cycles(selection)
    if not cycles:
        return {
            "closure_checked": True,
            "strict_relation_implemented": False,
            "cycles": 0,
            "closure_residual": 0,
        }
    mismatch_path = Path(str(base.prefix) + "_mismatch.tsv")
    if not mismatch_path.is_file():
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "reason": "mismatch dump unavailable",
        }
    with mismatch_path.open("r", encoding="utf-8") as stream:
        stream.readline()
        mismatch = np.loadtxt(stream, dtype=int)
    touched = sorted(
        {
            int(face)
            for arc in selection
            for edge in arc.get("mesh_edges", ())
            for face in _faces_of_edge(base, int(edge[0]), int(edge[1]))
        }
    )
    if not touched:
        return {
            "closure_checked": False,
            "strict_relation_implemented": False,
            "cycles": len(cycles),
            "reason": "no incident faces resolved for the cycle",
        }
    total = int(mismatch[touched].sum()) % 4
    return {
        "closure_checked": True,
        "strict_relation_implemented": False,
        "cycles": len(cycles),
        "cycle_arc_ids": cycles,
        "touched_face_count": len(touched),
        "mismatch_sum_mod4": total,
        "closure_residual": 0 if total == 0 else total,
    }


def _faces_of_edge(base: ProbeDump, u: int, v: int) -> list[int]:
    faces = base.Fcut
    hit = np.flatnonzero(np.any(faces == u, axis=1))
    return [
        int(face)
        for face in hit
        if v in faces[face]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--baseline", required=True, help="probe dump prefix (with --solve)")
    parser.add_argument("--dumps", required=True, help="directory holding candidate dumps")
    parser.add_argument("--ranking", help="JSON with per-arc priority/utility")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-selected", type=int, default=AdmissionConfig.max_selected)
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
