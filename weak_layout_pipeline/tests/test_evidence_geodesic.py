"""待办 §阶段4 的验收：corridor 距离必须是**曲面内在/近似测地**而不是三维欧氏。

构造一个「薄壳」（两张平行薄片只在 x=0 处折接）：两侧的弧在 3D 上相距 0.01，
但走曲面要绕过整片壳。欧氏口径会把它们误判成 corridor 冲突，测地口径不会。
"""

from __future__ import annotations

import numpy as np

from weak_layout_pipeline.pipeline.mesh import Mesh
from weak_layout_pipeline.structural_lines.evidence import corridor_conflicts

THICKNESS = 0.01
FACE_SIZE = 0.02  # 让欧氏 capacity = 0.5 < 2、测地 capacity = 100 > 2


def _thin_shell() -> Mesh:
    """两张 1x1 薄片（z=0 与 z=thickness），仅沿 x=0 边折接。"""

    vertices = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],       # 下片 0..3
            [0.0, 0.0, THICKNESS], [1.0, 0.0, THICKNESS],
            [1.0, 1.0, THICKNESS], [0.0, 1.0, THICKNESS],                              # 上片 4..7
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],      # 下片
            [4, 5, 6], [4, 6, 7],      # 上片
            [0, 4, 7], [0, 7, 3],      # x=0 处的折接
        ],
        dtype=np.int64,
    )
    return Mesh(vertices=vertices, faces=faces)


def _row(arc_id: str, edges: list[list[int]]) -> dict:
    return {"arc_id": arc_id, "arc": {"arc_id": arc_id, "mesh_edges": edges}}


def _conflicts(metric: str) -> dict[str, list[dict]]:
    mesh = _thin_shell()
    rows = [
        _row("lower", [[1, 2]]),   # 下片远边（x=1，z=0）
        _row("upper", [[5, 6]]),   # 上片远边（x=1，z=thickness）
    ]
    size = np.full(mesh.face_count, FACE_SIZE)
    return corridor_conflicts(mesh, rows, size, metric=metric)


class TestThinShell:
    def test_euclidean_metric_misjudges_the_thin_shell(self):
        """欧氏口径：3D 距离 0.01 -> capacity 0.5 -> 误判为 corridor 冲突。"""

        result = _conflicts("euclidean")
        assert result["lower"], "欧氏口径本应（错误地）报出冲突"
        assert result["lower"][0]["other_arc_id"] == "upper"

    def test_geodesic_metric_does_not(self):
        """测地口径：要走曲面绕过整片壳（≈2）-> capacity ≈100 -> 无冲突。"""

        result = _conflicts("geodesic")
        assert result["lower"] == []
        assert result["upper"] == []

    def test_geodesic_is_the_default(self):
        mesh = _thin_shell()
        rows = [_row("lower", [[1, 2]]), _row("upper", [[5, 6]])]
        size = np.full(mesh.face_count, FACE_SIZE)
        default = corridor_conflicts(mesh, rows, size)
        explicit = corridor_conflicts(mesh, rows, size, metric="geodesic")
        assert default == explicit


class TestGenuinelyCloseArcsStillConflict:
    """测地口径不能把「真的贴着」的弧也放过去。"""

    def test_two_close_arcs_on_the_same_sheet_are_still_flagged(self):
        """下片两条对边：测地 ≈1.22（走曲面），阈值 1.4 -> 仍应报冲突。"""

        mesh = _thin_shell()
        rows = [_row("left", [[0, 1]]), _row("right", [[3, 2]])]
        size = np.full(mesh.face_count, 0.7)  # 阈值 = 2*0.7 = 1.4 > 1.2168
        result = corridor_conflicts(mesh, rows, size, metric="geodesic")
        assert result["left"], "同片上真实相邻的弧仍应被判为冲突"
        assert result["left"][0]["other_arc_id"] == "right"


class TestMeasuredDistances:
    """把实测值固化下来，避免「测地只是把阈值整体放大了」这类误解。"""

    def test_thin_shell_gap_is_two_orders_larger_under_geodesic(self):
        mesh = _thin_shell()
        rows = [_row("lower", [[1, 2]]), _row("upper", [[5, 6]])]
        size = np.full(mesh.face_count, FACE_SIZE)
        euclidean = corridor_conflicts(mesh, rows, size, metric="euclidean")
        geodesic = corridor_conflicts(mesh, rows, size, metric="geodesic")
        assert euclidean["lower"] and not geodesic["lower"]
        # 欧氏 capacity ≈ 0.01/0.02 = 0.5；测地 ≈ 2.83/0.02 = 141
        assert euclidean["lower"][0]["severity"] > 0.7
