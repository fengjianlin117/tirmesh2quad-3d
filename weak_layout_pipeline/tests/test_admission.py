"""待办 §阶段3 的验收测试：顺序准入门、回滚、确定性、报数口径。

用**合成 probe dump**（自造 H/A/X/Fcut/Vcut）而不是真跑 MIQ，这样「会退化的
约束」与「不会退化的约束」都能精确构造。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import scipy.sparse as sp

from weak_layout_pipeline.structural_lines.admission import (
    AdmissionConfig,
    Candidate,
    ProbeDump,
    admit,
    assert_pool_compatible,
    detect_cycles,
    load_candidate_pool,
)

# --- 合成 dump ---------------------------------------------------------------


def _strip_geometry() -> tuple[np.ndarray, np.ndarray]:
    """两三角形单位方块：底边 (0,0)-(1,0)，顶边 (0,1)-(1,1)。"""

    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    faces = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int64)
    return vertices, faces


def _write_dump(
    prefix: Path,
    *,
    h: np.ndarray,
    a: np.ndarray,
    c: np.ndarray,
    x: np.ndarray | None,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> None:
    n_vert_vars = len(vertices)
    sizes = {
        "n_vert_vars": n_vert_vars,
        "n_integer_vars": 0,
        # 基线 2 行（钉住原点），公式为 num_cut_constraint*2 + n_fixed_vars*2
        "num_cut_constraint": a.shape[0] // 2,
        "n_fixed_vars": 0,
        "num_userdefined_constraint": 0,
        "size_matrix": n_vert_vars * 2,
        "scalar_size": n_vert_vars * 2,
        "num_constraint_equations": a.shape[0],
    }
    prefix.with_name(prefix.name + "_sizes.tsv").write_text(
        "".join(f"{k} {v}\n" for k, v in sizes.items()), encoding="utf-8"
    )

    def sparse(path: Path, matrix: sp.spmatrix) -> None:
        coo = sp.coo_matrix(matrix)
        with path.open("w", encoding="utf-8") as stream:
            stream.write(f"{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n")
            for i, j, v in zip(coo.row, coo.col, coo.data):
                stream.write(f"{int(i)} {int(j)} {float(v):.17g}\n")

    sparse(prefix.with_name(prefix.name + "_H.tsv"), sp.csr_matrix(h))
    sparse(prefix.with_name(prefix.name + "_A.tsv"), sp.csr_matrix(a))
    np.savetxt(prefix.with_name(prefix.name + "_c.tsv"), c, fmt="%.17g")
    np.savetxt(
        prefix.with_name(prefix.name + "_rhs.tsv"),
        np.zeros(len(vertices) * 2),
        fmt="%.17g",
    )
    with prefix.with_name(prefix.name + "_Fcut.tsv").open(
        "w", encoding="utf-8"
    ) as stream:
        stream.write(f"{faces.shape[0]} {faces.shape[1]}\n")
        for row in faces:
            stream.write(" ".join(str(int(v)) for v in row) + "\n")
    with prefix.with_name(prefix.name + "_Vcut.tsv").open(
        "w", encoding="utf-8"
    ) as stream:
        stream.write(f"{vertices.shape[0]} {vertices.shape[1]}\n")
        for row in vertices:
            stream.write(" ".join(f"{float(v):.17g}" for v in row) + "\n")
    np.savetxt(
        prefix.with_name(prefix.name + "_ids_to_round.tsv"),
        np.array([], dtype=int),
        fmt="%d",
    )
    if x is not None:
        np.savetxt(prefix.with_name(prefix.name + "_X.tsv"), x, fmt="%.17g")


def _baseline(tmp_path: Path) -> tuple[ProbeDump, np.ndarray, np.ndarray]:
    """Baseline = identity UV map; one constraint pins the origin."""

    vertices, faces = _strip_geometry()
    identity_uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    x0 = identity_uv.reshape(-1)
    h = np.eye(len(x0)) * 10.0
    # 钉住顶点 0 的 u,v（等价于 MIQ 的 fixBlockedVertex）
    a = np.zeros((2, len(x0)))
    a[0, 0] = 1.0
    a[1, 1] = 1.0
    c = np.array([0.0, 0.0])
    _write_dump(tmp_path / "base", h=h, a=a, c=c, x=x0, vertices=vertices, faces=faces)
    dump = ProbeDump(tmp_path / "base")
    return dump, vertices, faces


def _candidate(
    tmp_path: Path, name: str, i: int, j: int, component: int, *, label: float = 0.0
) -> Candidate:
    """一条 hard-feature 约束行：x[2i+component] - x[2j+component] = label。

    ``label`` 是约束右端；baseline 解 x0 满足 ``label = 0`` 的那些约束，
    所以只有 ``label != 0`` 时才需要真正的连续修正（用于测能量门）。
    """

    n = 8
    row = sp.lil_matrix((1, n))
    row[0, 2 * i + component] = 1.0
    row[0, 2 * j + component] = -1.0
    row = row.tocsr()
    _write_dump(
        tmp_path / name,
        h=np.eye(n) * 10.0,
        a=row,
        c=np.array([float(label)]),
        x=None,
        vertices=_strip_geometry()[0],
        faces=_strip_geometry()[1],
    )
    return Candidate(arc_id=name, rows=row, rhs=np.array([float(label)]))


class TestSequentialAdmission:
    def test_degenerate_constraint_is_rejected_and_harmless_one_accepted(
        self, tmp_path
    ):
        base, _, _ = _baseline(tmp_path)
        # 约束 (v0, v1) 的 u 相等 -> 面 [0,1,3] 塌成一条线 -> 必须拒绝
        harmful = _candidate(tmp_path, "harmful", 0, 1, component=0)
        # 约束 (v0, v2) 的 u 相等 -> 仍是非退化四边形 -> 应接受
        benign = _candidate(tmp_path, "benign", 0, 2, component=0)
        result = admit(base, [harmful, benign], config=AdmissionConfig(max_selected=4))
        assert result["selected_arc_ids"] == ["benign"]
        rejected = {row["arc_id"]: row for row in result["rejected"]}
        assert "harmful" in rejected
        assert "uv_degenerate" in rejected["harmful"]["reasons"]

    def test_selected_cap_is_enforced(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        candidates = [
            _candidate(tmp_path, f"c{i}", 0, 2, component=0) for i in range(6)
        ]
        result = admit(base, candidates, config=AdmissionConfig(max_selected=2))
        assert result["selected_count"] == 2
        assert sum(row["reason"] == "selected_cap" for row in result["rejected"]) == 4

    def test_zero_accepted_is_a_legal_result(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        harmful = _candidate(tmp_path, "harmful", 0, 1, component=0)
        result = admit(base, [harmful], config=AdmissionConfig(max_selected=4))
        assert result["selected_arc_ids"] == []
        assert result["whole_set_ok"] is True

    def test_energy_gate_rejects_when_budget_is_tight(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        # label=1 意味着 baseline 不满足该约束，必须真的做修正 -> 能量 > 0
        benign = _candidate(tmp_path, "benign", 0, 2, component=0, label=1.0)
        result = admit(
            base,
            [benign],
            config=AdmissionConfig(max_selected=4, max_normalized_energy=1e-12),
        )
        assert result["selected_arc_ids"] == []
        assert result["rejected"][0]["reason"] == "correction_energy"
        assert result["sequence"][0]["correction_energy"] > 0.0

    def test_rho_is_reported_but_not_used_as_the_gate(self, tmp_path):
        """论文的 rho 判据已证伪：它必须出现在报告里，但不能决定接受与否。"""

        base, _, _ = _baseline(tmp_path)
        benign = _candidate(tmp_path, "benign", 0, 2, component=0)
        result = admit(
            base,
            [benign],
            config=AdmissionConfig(
                max_selected=4, tau_j=0.0
            ),  # 若 rho 是判据，这里必拒
        )
        assert result["selected_arc_ids"] == ["benign"]
        assert result["sequence"][0]["rho_max"] is not None


class TestDeterminism:
    def test_repeated_runs_are_identical(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        candidates = [
            _candidate(tmp_path, "benign", 0, 2, component=0),
            _candidate(tmp_path, "harmful", 0, 1, component=0),
        ]
        first = admit(base, candidates, config=AdmissionConfig(max_selected=4))
        second = admit(base, candidates, config=AdmissionConfig(max_selected=4))
        assert first == second


class TestPoolCompatibility:
    def test_mismatched_column_count_is_refused(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        bad = Candidate(arc_id="bad", rows=sp.csr_matrix((1, 4)), rhs=np.zeros(1))
        with pytest.raises(ValueError, match="column count"):
            assert_pool_compatible(base, [bad])

    def test_empty_row_block_is_refused(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        empty = Candidate(arc_id="empty", rows=sp.csr_matrix((0, 8)), rhs=np.zeros(0))
        with pytest.raises(ValueError, match="no hard-feature rows"):
            assert_pool_compatible(base, [empty])

    def test_loader_skips_the_baseline_dump(self, tmp_path):
        base, _, _ = _baseline(tmp_path)
        _candidate(tmp_path, "benign", 0, 2, component=0)
        loaded_base, candidates = load_candidate_pool(tmp_path / "base", tmp_path)
        assert [c.arc_id for c in candidates] == ["benign"]


class TestCycleDetection:
    def test_三角形环被检出(self):
        arcs = [
            {"arc_id": "a", "mesh_edges": [[0, 1]]},
            {"arc_id": "b", "mesh_edges": [[1, 2]]},
            {"arc_id": "c", "mesh_edges": [[2, 0]]},
        ]
        # 三角形 -> 一条 fundamental cycle，含全部三条弧
        assert detect_cycles(arcs) == [["a", "b", "c"]]

    def test_树状结构无环(self):
        arcs = [
            {"arc_id": "a", "mesh_edges": [[0, 1]]},
            {"arc_id": "b", "mesh_edges": [[1, 2]]},
        ]
        assert detect_cycles(arcs) == []


# --- oracle 模式（真实 MIQ+QEx 试跑 + quad 质量层判定）------------------------


from weak_layout_pipeline.structural_lines.admission import (  # noqa: E402
    OracleAdmissionConfig,
    admit_oracle,
    backend_regression,
    rollback_last_accepted,
)


def _baseline_trial(sj: float = -0.03) -> dict:
    return {
        "miq_returncode": 0,
        "qex_returncode": 0,
        "scaled_jacobian_min": sj,
        "planarity_p95": 0.29,
    }


class TestOracleAdmission:
    def test_accepts_only_non_regressing_arcs(self):
        # b 改善、c 退化、d 改善
        effects = {"a": -0.02, "b": -0.05, "c": -0.01, "d": -0.08}

        def run_trial(ids):
            worst = min(effects[i] for i in ids)
            return {
                "miq_returncode": 0,
                "qex_returncode": 0,
                "scaled_jacobian_min": worst,
                "planarity_p95": 0.25,
            }

        result = admit_oracle(
            ranked_arc_ids=["a", "b", "c", "d"],
            arc_edges={k: [[0, 1]] for k in "abcd"},
            baseline_trial=_baseline_trial(),
            run_trial=run_trial,
            config=OracleAdmissionConfig(max_selected=4),
        )
        # a 接受(-0.02>-0.03)；b 与已选的 a 一起仍 -0.05 退化 -> 拒；
        # c 与 a 一起 -0.02 -> 收；d 会让集合变 -0.08 -> 拒
        assert result["selected_arc_ids"] == ["a", "c"]
        rejected = {row["arc_id"]: row["reason"] for row in result["rejected"]}
        assert rejected["b"] == "scaled_jacobian_min_regressed"
        assert rejected["d"] == "scaled_jacobian_min_regressed"

    def test_backend_failure_is_rejected(self):
        def run_trial(ids):
            return {
                "miq_returncode": 1,
                "qex_returncode": None,
                "scaled_jacobian_min": None,
            }

        result = admit_oracle(
            ranked_arc_ids=["a"],
            arc_edges={"a": [[0, 1]]},
            baseline_trial=_baseline_trial(),
            run_trial=run_trial,
        )
        assert result["selected_arc_ids"] == []
        assert result["rejected"][0]["reason"] == "backend_miq"

    def test_real_backend_semantics_every_trial_re_evaluates_the_set(self):
        """每次试跑都必须带上【当前已接受集合】+ 新弧，不能独立评价后合并。"""

        seen: list[list[str]] = []

        def run_trial(ids):
            seen.append(list(ids))
            return {
                "miq_returncode": 0,
                "qex_returncode": 0,
                "scaled_jacobian_min": -0.02,
            }

        admit_oracle(
            ranked_arc_ids=["a", "b", "c"],
            arc_edges={k: [[0, 1]] for k in "abc"},
            baseline_trial=_baseline_trial(),
            run_trial=run_trial,
            config=OracleAdmissionConfig(max_selected=2),
        )
        assert seen == [["a"], ["a", "b"]]

    def test_cap_is_enforced(self):
        def run_trial(ids):
            return {
                "miq_returncode": 0,
                "qex_returncode": 0,
                "scaled_jacobian_min": -0.02,
            }

        result = admit_oracle(
            ranked_arc_ids=list("abcdef"),
            arc_edges={k: [[0, 1]] for k in "abcdef"},
            baseline_trial=_baseline_trial(),
            run_trial=run_trial,
            config=OracleAdmissionConfig(max_selected=2),
        )
        assert result["selected_count"] == 2
        assert sum(row["reason"] == "selected_cap" for row in result["rejected"]) == 4

    def test_missing_baseline_metric_is_reported_not_silently_passed(self):
        def run_trial(ids):
            return {
                "miq_returncode": 0,
                "qex_returncode": 0,
                "scaled_jacobian_min": -0.02,
            }

        result = admit_oracle(
            ranked_arc_ids=["a"],
            arc_edges={"a": [[0, 1]]},
            baseline_trial={"miq_returncode": 0, "qex_returncode": 0},
            run_trial=run_trial,
        )
        assert result["selected_arc_ids"] == []
        assert "unavailable" in result["rejected"][0]["reason"]

    def test_is_deterministic(self):
        def run_trial(ids):
            return {
                "miq_returncode": 0,
                "qex_returncode": 0,
                "scaled_jacobian_min": -0.02,
            }

        kwargs = dict(
            ranked_arc_ids=["a", "b"],
            arc_edges={"a": [[0, 1]], "b": [[1, 2]]},
            baseline_trial=_baseline_trial(),
            run_trial=run_trial,
        )
        first = admit_oracle(**kwargs)
        second = admit_oracle(**kwargs)
        assert first == second


def _attempt(
    sj: float | None = -0.02, *, miq_rc: int = 0, qex_rc: int | None = 0
) -> dict:
    quality = {} if sj is None else {"scaled_jacobian_min": sj}
    return {
        "backend": {"miq": {"returncode": miq_rc}, "qex": {"returncode": qex_rc}},
        "evaluation": {"quality": quality},
    }


def _selection(ids: Sequence[str]) -> dict:
    return {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": "miq_safe_coarse_layout",
        "selected_arcs": [
            {
                "arc_id": identifier,
                "arc": {"arc_id": identifier, "mesh_edges": [[0, 1]]},
                "state": "optional",
            }
            for identifier in ids
        ],
        "selected_arc_ids": list(ids),
        "hard_edges": [[0, 1]],
        "warnings": [],
    }


class TestBackendRegression:
    """论文 §3.3 最后一道门：只在后端失败或 guard 相对 baseline 退化时回滚。"""

    def test_miq_failure_triggers(self):
        regressed, criterion = backend_regression(
            _attempt(miq_rc=1), baseline_trial=_baseline_trial()
        )
        assert regressed
        assert not criterion["backend_ok"]

    def test_qex_failure_triggers(self):
        regressed, criterion = backend_regression(
            _attempt(qex_rc=2), baseline_trial=_baseline_trial()
        )
        assert regressed
        assert not criterion["backend_ok"]

    def test_missing_qex_returncode_is_a_failure_not_a_pass(self):
        # MIQ 失败时后端会把 QEx 记成 {"returncode": None, "skipped": True}
        regressed, _ = backend_regression(
            _attempt(qex_rc=None), baseline_trial=_baseline_trial()
        )
        assert regressed

    def test_metric_regression_beyond_margin_triggers(self):
        regressed, criterion = backend_regression(
            _attempt(sj=-0.05), baseline_trial=_baseline_trial(sj=-0.03), margin=0.01
        )
        assert regressed
        assert criterion["metric_available"]

    def test_regression_inside_the_margin_does_not_trigger(self):
        regressed, criterion = backend_regression(
            _attempt(sj=-0.035), baseline_trial=_baseline_trial(sj=-0.03), margin=0.01
        )
        assert not regressed
        assert criterion["metric_available"]
        assert criterion["regressed"] is False

    def test_improvement_does_not_trigger(self):
        regressed, _ = backend_regression(
            _attempt(sj=-0.01), baseline_trial=_baseline_trial(sj=-0.03)
        )
        assert not regressed

    def test_missing_metric_is_recorded_not_treated_as_regression(self):
        """指标缺失不触发回滚，但必须在 criterion 里留痕，不能悄悄当成通过。"""

        regressed, criterion = backend_regression(
            _attempt(sj=None), baseline_trial=_baseline_trial()
        )
        assert not regressed
        assert criterion["metric_available"] is False
        assert criterion["primary"] is None

    def test_missing_baseline_metric_is_recorded(self):
        regressed, criterion = backend_regression(
            _attempt(), baseline_trial={"miq_returncode": 0, "qex_returncode": 0}
        )
        assert not regressed
        assert criterion["metric_available"] is False

    def test_margin_comes_from_the_config(self):
        attempt = _attempt(sj=-0.035)
        baseline = _baseline_trial(sj=-0.03)
        assert (
            backend_regression(attempt, baseline_trial=baseline, margin=0.01)[0]
            is False
        )
        assert (
            backend_regression(attempt, baseline_trial=baseline, margin=0.001)[0]
            is True
        )

    def test_criterion_reports_the_guard_and_values(self):
        _, criterion = backend_regression(
            _attempt(sj=-0.02), baseline_trial=_baseline_trial(sj=-0.03)
        )
        assert criterion["guard"] == "scaled_jacobian_min"
        assert criterion["baseline"] == -0.03
        assert criterion["primary"] == -0.02


class TestRollbackLastAccepted:
    """论文 §3.3：失败时只回滚**最后接受的那条**完整可选弧。"""

    def test_removes_exactly_the_last_admitted_arc(self):
        selection = _selection(["a", "b", "c"])
        rolled, removed = rollback_last_accepted(selection, ["a", "b", "c"])
        assert removed == "c"
        assert rolled["selected_arc_ids"] == ["a", "b"]
        assert rolled["selected_arc_count"] == 2
        assert rolled["stage"] == "fallback"

    def test_keeps_the_original_selection_untouched(self):
        selection = _selection(["a", "b"])
        rollback_last_accepted(selection, ["a", "b"])
        assert selection["selected_arc_ids"] == ["a", "b"]

    def test_empty_admitted_set_removes_nothing(self):
        selection = _selection([])
        rolled, removed = rollback_last_accepted(selection, [])
        assert removed is None
        assert rolled["selected_arc_ids"] == []

    def test_hard_edges_are_recomputed_from_the_kept_rows(self):
        selection = _selection(["a", "b"])
        selection["selected_arcs"][1]["arc"]["mesh_edges"] = [[7, 8], [8, 9]]
        rolled, _ = rollback_last_accepted(selection, ["a", "b"])
        assert rolled["hard_edges"] == [[0, 1]]

    def test_unknown_ids_in_the_admitted_list_are_harmless(self):
        selection = _selection(["a"])
        rolled, removed = rollback_last_accepted(selection, ["a", "missing"])
        assert removed == "missing"
        assert rolled["selected_arc_ids"] == ["a"]

    def test_is_deterministic(self):
        selection = _selection(["a", "b"])
        first = rollback_last_accepted(selection, ["a", "b"])
        second = rollback_last_accepted(selection, ["a", "b"])
        assert first == second
