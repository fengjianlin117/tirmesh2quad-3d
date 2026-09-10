"""分层成本控制（oracle 准入的 O(N) 试跑预算）的验收测试。

判据是逐次真实 MIQ+QEx，所以必须有成本控制。实测成本**不是面数的干净函数**
（同量级差 12 倍，且 model3 的瓶颈是 QEx），因此这里只用**本次实测的 baseline
耗时**外推，不做「面数 → 成本」的猜测。
"""

from __future__ import annotations

import pytest

from weak_layout_pipeline.pipeline.miq_safe import (
    MiqSafeConfig,
    affordable_pool_cap,
)


def _cap(baseline_seconds: float, pool_size: int = 34, **overrides):
    settings = MiqSafeConfig(**overrides)
    return affordable_pool_cap(
        baseline_seconds=baseline_seconds, settings=settings, pool_size=pool_size
    )


class TestBudgetFromMeasuredBaseline:
    def test_cheap_baseline_allows_the_whole_pool(self):
        cap, report = _cap(0.05)
        assert cap == 24  # max_candidates
        assert report["out_of_domain"] is False
        assert report["tier1_pruned"] == 10

    def test_midrange_baseline_still_affords_the_full_pool(self):
        cap, report = _cap(13.0)  # model5/model7 量级
        assert cap == 24
        assert report["out_of_domain"] is False

    def test_very_expensive_baseline_is_out_of_domain(self):
        cap, report = _cap(700.0)
        assert cap == 0
        assert report["out_of_domain"] is True
        assert report["affordable_trials"] == 0
        assert report["tier1_pruned"] == 34

    def test_cap_is_never_below_min_candidates_when_in_domain(self):
        # 预算只够 1 次试跑，但仍给出 min_candidates —— 否则判据没有选择空间
        cap, report = _cap(60.0, trial_budget_seconds=100.0, min_candidates=4,
                           max_candidates=24)
        assert report["affordable_trials"] == 1
        assert cap == 4

    def test_pool_size_bounds_the_cap(self):
        cap, _ = _cap(0.05, pool_size=3)
        assert cap == 3

    def test_overhead_factor_is_applied(self):
        _, report = _cap(10.0, trial_overhead_factor=2.0)
        assert report["per_trial_seconds_estimate"] == pytest.approx(20.0)

    def test_report_records_the_measured_basis(self):
        _, report = _cap(12.5)
        assert report["baseline_seconds"] == 12.5
        assert report["trial_budget_seconds"] == 600.0
        assert report["ranked_pool_size"] == 34


class TestOutOfDomainIsExplicit:
    def test_domain_boundary_is_the_budget_not_a_face_count(self):
        """同一面数的网格成本可差 12 倍，所以域界必须由实测耗时定。"""

        cheap, _ = _cap(1.2)   # model2：11,244 面
        pricey, _ = _cap(700.0)  # model3：33,862 面，QEx 是瓶颈
        assert cheap > 0
        assert pricey == 0

    def test_zero_second_baseline_does_not_divide_by_zero(self):
        cap, report = _cap(0.0)
        assert cap == 24
        assert report["out_of_domain"] is False
