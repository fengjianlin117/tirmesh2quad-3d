"""待办 §阶段3 的整数闭合 ``C(Γ)n = d``（论文 §3.2）验收测试。

用**合成 probe dump + 合成几何**构造可精确控制 ``r_a`` 与绕数 ``d`` 的环，
这样「闭合可解」与「闭合不可解」两种情形都能精确造出来，不依赖真跑 MIQ。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from weak_layout_pipeline.structural_lines.admission import (
    ClosureConfig,
    ProbeDump,
    arc_interval_counts,
    corner_map,
    cycle_closure,
    detect_cycles,
    enforce_closure,
    is_closed_chain,
    loop_holonomy,
)

# --- 合成几何 ----------------------------------------------------------------


def _equilateral() -> tuple[np.ndarray, np.ndarray]:
    """单位等边三角形：三条边长都是 1，单个面 ``(0, 1, 2)``。"""

    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]]
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    return vertices, faces


TRIANGLE_LOOP = [(0, 1, "ring"), (1, 2, "ring"), (2, 0, "ring")]


def _write_dump(
    prefix: Path,
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    mismatch: np.ndarray,
) -> None:
    n_vert_vars = len(vertices)
    sizes = {
        "n_vert_vars": n_vert_vars,
        "n_integer_vars": 0,
        "num_cut_constraint": 0,
        "n_fixed_vars": 0,
        "num_userdefined_constraint": 0,
        "size_matrix": n_vert_vars * 2,
        "scalar_size": n_vert_vars * 2,
        "num_constraint_equations": 0,
    }
    prefix.with_name(prefix.name + "_sizes.tsv").write_text(
        "".join(f"{key} {value}\n" for key, value in sizes.items()), encoding="utf-8"
    )

    def sparse(path: Path, matrix: sp.spmatrix) -> None:
        coo = sp.coo_matrix(matrix)
        with path.open("w", encoding="utf-8") as stream:
            stream.write(f"{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n")
            for i, j, v in zip(coo.row, coo.col, coo.data):
                stream.write(f"{int(i)} {int(j)} {float(v):.17g}\n")

    side = n_vert_vars * 2
    sparse(prefix.with_name(prefix.name + "_H.tsv"), sp.identity(side, format="csr"))
    # ProbeDump._read_sparse 读不了零 nnz 的文件，所以给 A 一行占位；
    # cycle_closure 完全不看 A，用不到它。
    placeholder = sp.csr_matrix(
        (np.array([1.0]), (np.array([0]), np.array([0]))), shape=(1, side)
    )
    sparse(prefix.with_name(prefix.name + "_A.tsv"), placeholder)
    np.savetxt(prefix.with_name(prefix.name + "_c.tsv"), np.zeros(0), fmt="%.17g")
    np.savetxt(prefix.with_name(prefix.name + "_rhs.tsv"), np.zeros(side), fmt="%.17g")
    np.savetxt(
        prefix.with_name(prefix.name + "_ids_to_round.tsv"), np.zeros(0, dtype=int)
    )
    for name, array in (("Fcut", faces), ("Vcut", vertices)):
        path = prefix.with_name(f"{prefix.name}_{name}.tsv")
        with path.open("w", encoding="utf-8") as stream:
            stream.write(f"{array.shape[0]} {array.shape[1]}\n")
            for row in array:
                stream.write(" ".join(f"{float(v):.17g}" for v in row) + "\n")
    path = prefix.with_name(prefix.name + "_mismatch.tsv")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{mismatch.shape[0]} {mismatch.shape[1]}\n")
        for row in mismatch:
            stream.write(" ".join(str(int(v)) for v in row) + "\n")


@pytest.fixture
def triangle(tmp_path: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    """单位等边三角形 + 一个临时目录，供下面所有 dump 落盘。"""

    vertices, faces = _equilateral()
    return vertices, faces, tmp_path


def _dump(directory: Path, vertices, faces, mismatch, name: str = "base") -> ProbeDump:
    prefix = directory / name
    _write_dump(prefix, vertices=vertices, faces=faces, mismatch=mismatch)
    return ProbeDump(prefix)


def _mismatch_path(dump: ProbeDump) -> Path:
    """probe dump 的 mismatch 侧车文件名带 ``_mismatch.tsv`` 后缀。"""

    return dump.prefix.with_name(dump.prefix.name + "_mismatch.tsv")


# --- 基础构件 ----------------------------------------------------------------


class TestCornerMap:
    def test_maps_every_directed_corner(self):
        _, faces = _equilateral()
        table = corner_map(faces)
        assert table[(0, 1)] == (0, 0)
        assert table[(1, 2)] == (0, 1)
        assert table[(2, 0)] == (0, 2)

    def test_does_not_invent_reverse_corners(self):
        _, faces = _equilateral()
        table = corner_map(faces)
        assert (1, 0) not in table


class TestIsClosedChain:
    def test_closed_loop_is_detected(self):
        assert is_closed_chain({"mesh_edges": [[0, 1], [1, 2], [2, 0]]})

    def test_open_chain_is_not(self):
        assert not is_closed_chain({"mesh_edges": [[0, 1], [1, 2]]})

    def test_single_edge_is_not_closed(self):
        assert not is_closed_chain({"mesh_edges": [[0, 1]]})

    def test_empty_arc_is_not_closed(self):
        assert not is_closed_chain({"mesh_edges": []})


class TestLoopHolonomy:
    def test_zero_field_gives_zero_holonomy(self):
        _, faces = _equilateral()
        result = loop_holonomy(
            TRIANGLE_LOOP, faces=faces, mismatch=np.zeros((1, 3), dtype=int)
        )
        assert result["resolved"]
        assert result["holonomy"] == 0

    def test_holonomy_sums_the_three_corners(self):
        _, faces = _equilateral()
        result = loop_holonomy(
            TRIANGLE_LOOP, faces=faces, mismatch=np.array([[1, 1, 1]])
        )
        assert result["holonomy"] == 3

    def test_holonomy_is_independent_of_edge_storage_order(self):
        _, faces = _equilateral()
        mismatch = np.array([[1, 2, 3]])
        forward = loop_holonomy(TRIANGLE_LOOP, faces=faces, mismatch=mismatch)
        reversed_edges = [(v, u, "ring") for u, v, _ in reversed(TRIANGLE_LOOP)]
        backward = loop_holonomy(reversed_edges, faces=faces, mismatch=mismatch)
        assert forward["holonomy"] == backward["holonomy"]
        assert forward["arc_orientation"] == backward["arc_orientation"]

    def test_non_degree_two_walk_is_refused(self):
        _, faces = _equilateral()
        result = loop_holonomy(
            [(0, 1, "a"), (1, 2, "a")],
            faces=faces,
            mismatch=np.zeros((1, 3), dtype=int),
        )
        assert not result["resolved"]
        assert "degree-2" in result["reason"]

    def test_edge_missing_from_faces_is_refused(self):
        _, faces = _equilateral()
        result = loop_holonomy(
            [(0, 1, "a"), (1, 2, "a"), (2, 3, "a")],
            faces=faces,
            mismatch=np.zeros((1, 3), dtype=int),
        )
        assert not result["resolved"]


class TestArcIntervalCounts:
    def test_unit_triangle_gives_three_intervals(self):
        vertices, _ = _equilateral()
        counts = arc_interval_counts(
            [{"arc_id": "ring", "mesh_edges": [[0, 1], [1, 2], [2, 0]]}],
            vertices=vertices,
            face_size=np.array([1.0]),
        )
        assert counts["ring"]["length"] == pytest.approx(3.0)
        assert counts["ring"]["r_a"] == pytest.approx(3.0)
        assert counts["ring"]["floor"] == 3
        assert counts["ring"]["ceil"] == 3

    def test_density_halves_the_interval_count(self):
        vertices, _ = _equilateral()
        counts = arc_interval_counts(
            [{"arc_id": "ring", "mesh_edges": [[0, 1], [1, 2], [2, 0]]}],
            vertices=vertices,
            face_size=np.array([2.0]),
        )
        assert counts["ring"]["r_a"] == pytest.approx(1.5)
        assert counts["ring"]["floor"] == 1
        assert counts["ring"]["ceil"] == 2


# --- 闭合检查 ----------------------------------------------------------------


RING = [{"arc_id": "ring", "mesh_edges": [[0, 1], [1, 2], [2, 0]]}]


class TestCycleClosure:
    def test_no_cycle_is_vacuous(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.zeros((1, 3), dtype=int))
        result = cycle_closure(
            [{"arc_id": "open", "mesh_edges": [[0, 1]]}],
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        assert result["closure_checked"]
        assert result["cycles"] == 0
        assert result["closure_residual"] == 0

    def test_closed_arc_is_found(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 1, 1]]))
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        assert result["cycles"] == 1
        assert result["closed_arcs"] == ["ring"]
        assert result["cycle_records"][0]["d"] == 3

    def test_feasible_lattice_closes(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 1, 1]]))
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        # r_a = 3 -> 格点 {3}，d = 3 -> 闭合
        assert result["label_lattice"]["ring"] == [3]
        assert result["feasible_label_count"] == 1
        assert result["closure_satisfied"]

    def test_infeasible_lattice_is_reported(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 0, 0]]))
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        # r_a = 3 -> 格点 {3}，d = 1 -> 无解
        assert result["cycle_records"][0]["d"] == 1
        assert result["feasible_label_count"] == 0
        assert not result["closure_satisfied"]
        assert result["closure_residual"] != 0

    def test_closure_is_invariant_under_edge_reversal(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 2, 3]]))
        edges = [[0, 1], [1, 2], [2, 0]]
        forward = cycle_closure(
            [{"arc_id": "ring", "mesh_edges": edges}],
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        backward = cycle_closure(
            [{"arc_id": "ring", "mesh_edges": [[v, u] for u, v in reversed(edges)]}],
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        assert forward["cycle_records"][0]["d"] == backward["cycle_records"][0]["d"]
        assert forward["closure_satisfied"] == backward["closure_satisfied"]

    def test_missing_mismatch_dump_is_not_silently_green(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.zeros((1, 3), dtype=int))
        dump.prefix.with_name(dump.prefix.name + "_mismatch.tsv").unlink()
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=_mismatch_path(dump),
        )
        assert not result["closure_checked"]
        assert not result["strict_relation_implemented"]
        assert "mismatch" in result["reason"]

    def test_missing_inputs_are_not_silently_green(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 1, 1]]))
        # 不给 faces/vertices/face_size：必须如实报「算不了」，而不是假装通过
        result = cycle_closure(RING, mismatch=_mismatch_path(dump))
        assert not result["closure_checked"]
        assert "not supplied" in result["reason"]

    def test_headerless_backend_mismatch_is_accepted(self, triangle, tmp_path):
        """真实后端的 miq_mismatch.txt 没有表头，探针的 *_mismatch.tsv 有。"""

        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 1, 1]]))
        backend_style = tmp_path / "miq_mismatch.txt"
        backend_style.write_text("1 1 1\n", encoding="utf-8")
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            mismatch=backend_style,
        )
        assert result["closure_checked"]
        assert result["cycle_records"][0]["d"] == 3

    def test_probe_dump_can_be_supplied_directly(self, triangle):
        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.array([[1, 1, 1]]))
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            face_size=np.array([1.0]),
            probe=dump,
        )
        assert result["closure_checked"]
        assert result["closure_satisfied"]


class TestDetectCyclesUnchanged:
    def test_tree_has_no_cycle(self):
        assert detect_cycles([{"arc_id": "a", "mesh_edges": [[0, 1], [1, 2]]}]) == []

    def test_triangle_has_one_cycle(self):
        cycles = detect_cycles(
            [{"arc_id": "a", "mesh_edges": [[0, 1], [1, 2], [2, 0]]}]
        )
        assert cycles == [["a"]]


class TestLatticeGuard:
    def test_oversized_lattice_is_reported_not_enumerated(self, triangle):
        """环上弧多了以后 2^n 会爆；超限必须如实报「算不了」而不是挂住。"""

        vertices, faces, directory = triangle
        dump = _dump(directory, vertices, faces, np.ones((1, 3), dtype=int))
        result = cycle_closure(
            RING,
            faces=faces,
            vertices=vertices,
            # face_size=2 -> r_a = 1.5 -> 格点 {1, 2} -> 2 种组合，超过 cap=1
            face_size=np.array([2.0]),
            mismatch=_mismatch_path(dump),
            config=ClosureConfig(max_lattice_size=1),
        )
        assert not result["closure_checked"]
        assert not result["strict_relation_implemented"]
        assert "cap" in result["reason"]
        assert result["lattice_size"] == 2


def _rows(*ids: str) -> list[dict]:
    return [
        {"arc_id": i, "arc": {"arc_id": i, "mesh_edges": [[0, 1]]}, "state": "optional"}
        for i in ids
    ]


class TestEnforceClosure:
    """可选闭合门：反复回滚**最后接受的**涉事弧，直到闭合成立或无可回滚。"""

    @staticmethod
    def _closure(unsatisfied_while: set[str], *, checked: bool = True) -> object:
        """模拟：只要集合里还有 ``unsatisfied_while`` 的成员就不闭合。"""

        def closure_of(rows):
            present = {str(r["arc_id"]) for r in rows}
            offenders = sorted(present & unsatisfied_while)
            return {
                "closure_checked": checked,
                "closure_satisfied": not offenders,
                "cycle_records": [{"arc_ids": offenders}] if offenders else [],
            }

        return closure_of

    def test_satisfied_closure_leaves_everything_alone(self):
        rows, closure, rolls = enforce_closure(
            _rows("a", "b"),
            closure_of=self._closure(set()),
            admitted_order=["a", "b"],
        )
        assert [r["arc_id"] for r in rows] == ["a", "b"]
        assert closure["closure_satisfied"]
        assert rolls == []

    def test_uncheckable_closure_does_not_drop_arcs(self):
        """判据无法评估时不假装有判据——与准入的域外处理一致。"""

        rows, _, rolls = enforce_closure(
            _rows("a", "b"),
            closure_of=self._closure({"a"}, checked=False),
            admitted_order=["a", "b"],
        )
        assert [r["arc_id"] for r in rows] == ["a", "b"]
        assert rolls == []

    def test_drops_the_last_admitted_offender(self):
        rows, closure, rolls = enforce_closure(
            _rows("a", "b", "c"),
            closure_of=self._closure({"a", "b"}),
            admitted_order=["a", "b", "c"],
        )
        # b 比 a 后接受，所以先掉 b；掉完 b 仍有 a 涉事 -> 再掉 a
        assert rolls == ["b", "a"]
        assert [r["arc_id"] for r in rows] == ["c"]
        assert closure["closure_satisfied"]

    def test_admission_order_not_row_order_decides(self):
        """「最后接受的」按准入顺序判定，不是按行在列表里的位置。"""

        _, _, rolls = enforce_closure(
            _rows("c", "a", "b"),
            closure_of=self._closure({"a", "b"}),
            admitted_order=["a", "b", "c"],
        )
        assert rolls == ["b", "a"]

    def test_offenders_outside_the_rows_terminate(self):
        """涉事弧若不在行里（不该发生），必须停下而不是空转。"""

        rows, _, rolls = enforce_closure(
            _rows("a"),
            closure_of=self._closure({"ghost"}),
            admitted_order=["ghost"],
        )
        assert [r["arc_id"] for r in rows] == ["a"]
        assert rolls == []

    def test_empty_rows_terminate(self):
        rows, _, rolls = enforce_closure(
            [], closure_of=self._closure({"a"}), admitted_order=["a"]
        )
        assert rows == []
        assert rolls == []

    def test_is_deterministic(self):
        args = dict(
            closure_of=self._closure({"a", "b"}), admitted_order=["a", "b", "c"]
        )
        first = enforce_closure(_rows("a", "b", "c"), **args)
        second = enforce_closure(_rows("a", "b", "c"), **args)
        assert [r["arc_id"] for r in first[0]] == [r["arc_id"] for r in second[0]]
        assert first[2] == second[2]
