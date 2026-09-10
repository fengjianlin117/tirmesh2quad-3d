"""待办 §阶段4 的验收测试：trust region、阻尼阶梯、均匀密度等价、密度响应。

`run_trial` 是注入的（判据与准入共用 `admission.oracle_verdict`），所以这里用
一个**假的 oracle 试跑**：密度非均匀时返回退化的 quad 质量，密度为 uniform 时
返回与 baseline 相同——从而把「沿阻尼阶梯拉回 uniform 后通过」整条路径测出来。
"""

from __future__ import annotations

import numpy as np
import pytest

from weak_layout_pipeline.size_field.reconciled import (
    ReconciliationConfig,
    apply_trust_region,
    damp_density,
    reconcile_size_field,
)
from weak_layout_pipeline.structural_lines.admission import OracleAdmissionConfig


class _FakeMesh:
    face_count = 2


BASELINE_SJ = -0.03


def _fake_trial(*, degrade_when_nonuniform: float | None = -0.12):
    """密度非均匀时返回退化质量；uniform 时返回 baseline 值。"""

    def run_trial(density: np.ndarray) -> dict:
        values = np.asarray(density, dtype=float)
        nonuniform = float(np.abs(values - 1.0).max()) > 1e-12
        sj = BASELINE_SJ
        if nonuniform and degrade_when_nonuniform is not None:
            sj = degrade_when_nonuniform
        return {
            "miq_returncode": 0,
            "qex_returncode": 0,
            "scaled_jacobian_min": sj,
            "planarity_p95": 0.25,
            "failure_categories": [],
        }

    return run_trial


def _baseline_trial() -> dict:
    return {
        "miq_returncode": 0,
        "qex_returncode": 0,
        "scaled_jacobian_min": BASELINE_SJ,
        "planarity_p95": 0.29,
        "failure_categories": [],
    }


def _reconcile(rho: np.ndarray, **kwargs):
    return reconcile_size_field(
        mesh=_FakeMesh(),
        rho=rho,
        selected_arc_edges={"arc-a": [[0, 1]]},
        run_trial=kwargs.pop("run_trial", _fake_trial()),
        baseline_trial=kwargs.pop("baseline_trial", _baseline_trial()),
        **kwargs,
    )


class TestTrustRegion:
    def test_clamps_to_the_bound(self):
        u, report = apply_trust_region(np.array([0.0, 2.0, -3.0]), max_delta=0.5)
        assert np.allclose(u, [0.0, 0.5, -0.5])
        assert report["clipped_entries"] == 2
        assert report["max_abs_delta_before"] == 3.0
        assert report["max_abs_delta_after"] == 0.5

    def test_leaves_small_steps_untouched(self):
        u, report = apply_trust_region(np.array([0.1, -0.2]), max_delta=0.5)
        assert np.allclose(u, [0.1, -0.2])
        assert report["clipped_entries"] == 0

    def test_trust_region_bounds_the_candidate_densities(self):
        # rho = e^3 远超 trust region；t=1 的候选密度应被夹到 e^0.5
        result = _reconcile(
            np.exp(np.array([3.0, 0.0])),
            run_trial=_fake_trial(degrade_when_nonuniform=None),
        )
        assert result["trust_region"]["max_abs_delta_after"] == 0.5
        assert result["attempts"][0]["density_max"] == pytest.approx(float(np.exp(0.5)))


class TestDamping:
    def test_endpoints(self):
        rho = np.array([0.5, 1.0, 2.0])
        assert np.allclose(damp_density(rho, 1.0), rho)
        assert np.allclose(damp_density(rho, 0.0), 1.0)

    def test_is_monotone_toward_uniform(self):
        rho = np.array([0.25, 4.0])
        previous = np.abs(damp_density(rho, 1.0) - 1.0).max()
        for t in (0.75, 0.5, 0.25, 0.0):
            current = np.abs(damp_density(rho, t) - 1.0).max()
            assert current <= previous + 1e-12
            previous = current

    def test_rejects_non_positive(self):
        with pytest.raises(ValueError, match="strictly positive"):
            damp_density(np.array([1.0, 0.0]), 0.5)


class TestUniformDensityEquivalence:
    def test_uniform_density_is_accepted_at_full_strength(self):
        result = _reconcile(np.ones(2))
        assert result["accepted_damping"] == 1.0
        assert result["damped"] is False
        assert result["attempts"][0]["passed"] is True

    def test_uniform_density_is_a_fixed_point_of_damping(self):
        for t in (1.0, 0.5, 0.0):
            assert np.allclose(damp_density(np.ones(4), t), 1.0)


class TestSpatialDensityResponse:
    def test_non_uniform_density_is_damped_until_the_trial_passes(self):
        rho = np.array([0.8, 1.3])
        result = _reconcile(rho)
        # t=1/0.75/0.5/0.25 都仍是非均匀 -> 判退化；t=0 变 uniform -> 通过
        assert result["damped"] is True
        assert result["accepted_damping"] == 0.0
        assert [row["passed"] for row in result["attempts"]] == [False, False, False, False, True]
        assert "scaled_jacobian_min_regressed" in result["attempts"][0]["reasons"]

    def test_benign_trial_accepts_the_field_unchanged(self):
        result = _reconcile(
            np.array([0.8, 1.3]), run_trial=_fake_trial(degrade_when_nonuniform=None)
        )
        assert result["accepted_damping"] == 1.0
        assert result["damped"] is False

    def test_backend_failure_is_treated_as_regression(self):
        def failing(density):
            return {"miq_returncode": 1, "qex_returncode": None,
                    "scaled_jacobian_min": None, "failure_categories": []}

        result = _reconcile(np.array([0.8, 1.3]), run_trial=failing)
        assert result["damped"] is True
        assert result["accepted_damping"] == 0.0
        assert "backend_miq" in result["attempts"][0]["reasons"]


class TestCriterionIsSharedWithAdmission:
    def test_margin_comes_from_the_oracle_admission_config(self):
        """调和与准入必须共用同一判据，避免两处口径分叉。"""

        # 退化幅度 0.002，小于默认 margin 0.01 -> 应被判为「不退化」
        result = _reconcile(
            np.array([0.8, 1.3]),
            run_trial=_fake_trial(degrade_when_nonuniform=BASELINE_SJ - 0.002),
        )
        assert result["accepted_damping"] == 1.0
        assert result["config"]["min_margin"] == OracleAdmissionConfig().min_margin

    def test_configured_margin_is_used(self):
        config = ReconciliationConfig(
            criterion=OracleAdmissionConfig(min_margin=1e-9)
        )
        result = _reconcile(
            np.array([0.8, 1.3]),
            run_trial=_fake_trial(degrade_when_nonuniform=BASELINE_SJ - 0.002),
            config=config,
        )
        assert result["damped"] is True


class TestGuards:
    def test_rejects_wrong_length_density(self):
        with pytest.raises(ValueError, match="faces"):
            _reconcile(np.ones(7))

    def test_rejects_non_positive_density(self):
        with pytest.raises(ValueError, match="strictly positive"):
            _reconcile(np.array([1.0, -1.0]))

    def test_rejects_unsorted_ladder(self):
        config = ReconciliationConfig(damping_ladder=(0.5, 1.0))
        with pytest.raises(ValueError, match="non-increasing"):
            _reconcile(np.ones(2), config=config)
