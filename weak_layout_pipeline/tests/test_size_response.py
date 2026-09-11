"""``size_response_metrics`` 的测试（含 2026-09-11 新增的 ``reference_rho``）。

这个函数此前**没有任何单元测试**，但每次运行都会被调用（`evaluate.py` 把它写进
`size_fidelity`）。新加的 ``reference_rho`` 是为了做**配对对照**：uniform 运行自身
``rho ≡ 1``，三分位退化、spearman 恒为 ``None``，没法跟空间场运行在同一批空间区域里比。
"""

from __future__ import annotations

import numpy as np
import pytest

from weak_layout_pipeline.pipeline.evaluate import size_response_metrics
from weak_layout_pipeline.pipeline.mesh import Mesh


def _scene() -> tuple[Mesh, Mesh]:
    """单位正方形：源是 2 个三角形（质心在对角），四边形网格是 1 个边长 1 的 quad。"""

    source = Mesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=int),
    )
    quad = Mesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        ),
        faces=np.array([[0, 1, 2, 3]], dtype=int),
    )
    return source, quad


def _strip(slot_values: list[float]) -> tuple[Mesh, Mesh, np.ndarray]:
    """沿 x 的 4 段长条：源是 8 个三角形（每条边 2 个），四边形网格是 4 个 quad。

    每个 quad 的**水平边**中点正落在对应段的源面质心附近，所以每条这样的边都能
    被明确指派到一段 —— 这是让「按哪个场分箱」真正产生区别所必需的。
    返回 ``(source, quad, face_rho)``，``face_rho`` 是把 ``slot_values`` 展开到
    8 个源面上的逐面数组。
    """

    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    vertices = [[x, 0.0, 0.0] for x in xs] + [[x, 1.0, 0.0] for x in xs]
    source_vertices = np.array(vertices)
    source_faces = []
    for i in range(4):  # 每段一个 quad，拆成两个三角形
        a, b, c, d = i, i + 1, i + 5, i + 4  # 下左、下右、上右、上左
        source_faces += [[a, b, c], [a, c, d]]
    source = Mesh(vertices=source_vertices, faces=np.array(source_faces, dtype=int))

    quad_vertices = np.array(
        [
            [xs[i], 0.0, 0.0] if j == 0 else [xs[i], 1.0, 0.0]
            for j in range(2)
            for i in range(5)
        ]
    )
    quad_faces = [[i, i + 1, i + 6, i + 5] for i in range(4)]
    quad = Mesh(vertices=quad_vertices, faces=np.array(quad_faces, dtype=int))

    face_rho = np.repeat(np.asarray(slot_values, dtype=float), 2)[: source.face_count]
    return source, quad, face_rho


def test_returns_the_established_keys():
    source, quad = _scene()
    report = size_response_metrics(
        source, quad, np.array([1.0, 2.0]), np.array([1.0, 1.0])
    )
    for key in (
        "definition",
        "ratio_median",
        "ratio_p05",
        "ratio_p95",
        "log_ratio_rmse",
        "spearman_log_rho_vs_negative_log_edge_length",
        "density_regions",
        "regions_binned_by",
    ):
        assert key in report, key


def test_ratio_is_edge_length_over_local_size():
    source, quad = _scene()
    # 所有 quad 边长都是 1，size 处处为 2 -> ratio 恒为 0.5
    report = size_response_metrics(
        source, quad, np.array([1.0, 1.0]), np.array([2.0, 2.0])
    )
    assert report["ratio_median"] == pytest.approx(0.5)
    assert report["ratio_p05"] == pytest.approx(0.5)
    assert report["ratio_p95"] == pytest.approx(0.5)
    # rmse 是模长，恒非负
    assert report["log_ratio_rmse"] == pytest.approx(abs(np.log(0.5)), abs=1e-12)


class TestReferenceRho:
    """``reference_rho`` 让 uniform 运行也能在空间运行的区域划分下被度量。"""

    def test_default_bins_by_own_rho_and_omits_the_reference_spearman(self):
        source, quad = _scene()
        report = size_response_metrics(
            source, quad, np.array([1.0, 2.0]), np.array([1.0, 1.0])
        )
        assert report["regions_binned_by"] == "own rho"
        assert "spearman_reference_rho_vs_negative_log_edge_length" not in report

    def test_reference_rho_switches_the_binning_source(self):
        """分箱必须**完全**改由参考场决定。

        注意分位数只依赖多重集、与顺序无关，所以「把参考场反过来」这种对称构造
        是**测不出区别**的（实测：变异掉实现后测试仍然全过）。这里用两个**分布不同**
        的场（``[1,1,2,2]`` vs ``[1,2,3,4]``），保证分箱结果必然不同。
        """

        source, quad, own = _strip([1.0, 1.0, 2.0, 2.0])
        _, _, reference = _strip([1.0, 2.0, 3.0, 4.0])
        size = np.ones(source.face_count)

        referenced = size_response_metrics(
            source, quad, own, size, reference_rho=reference
        )
        as_if_own = size_response_metrics(source, quad, reference, size)
        binned_by_self = size_response_metrics(source, quad, own, size)

        # 前提：这两个场分箱结果确实不同，否则本测试是空的
        assert binned_by_self["density_regions"] != as_if_own["density_regions"]
        assert referenced["regions_binned_by"] == "reference_rho"
        assert "spearman_reference_rho_vs_negative_log_edge_length" in referenced
        assert referenced["density_regions"] == as_if_own["density_regions"]
        assert referenced["density_regions"] != binned_by_self["density_regions"]

    def test_uniform_run_reports_a_reference_spearman_where_its_own_is_none(self):
        """这正是加 ``reference_rho`` 的动机：uniform 运行自己的 rho 是常数。"""

        source, quad = _scene()
        uniform_rho = np.ones(2)
        alone = size_response_metrics(source, quad, uniform_rho, np.ones(2))
        assert alone["spearman_log_rho_vs_negative_log_edge_length"] is None

        referenced = size_response_metrics(
            source,
            quad,
            uniform_rho,
            np.ones(2),
            reference_rho=np.array([1.0, 2.0]),
        )
        # 自己的 rho 仍是常数 -> 该键仍为 None；但参考场那个必须算得出来
        assert referenced["spearman_log_rho_vs_negative_log_edge_length"] is None
        assert "spearman_reference_rho_vs_negative_log_edge_length" in referenced

    def test_reference_binning_preserves_the_ratio_definition(self):
        """``ratios`` 必须仍用**本运行自己的** size，而不是参考场的。"""

        source, quad = _scene()
        report = size_response_metrics(
            source,
            quad,
            np.array([1.0, 1.0]),
            np.array([2.0, 2.0]),
            reference_rho=np.array([1.0, 4.0]),
        )
        assert report["ratio_median"] == pytest.approx(0.5, abs=1e-12)

    def test_is_deterministic(self):
        source, quad = _scene()
        args = (source, quad, np.array([1.0, 2.0]), np.array([1.0, 1.0]))
        kwargs = {"reference_rho": np.array([2.0, 1.0])}
        assert size_response_metrics(*args, **kwargs) == size_response_metrics(
            *args, **kwargs
        )
