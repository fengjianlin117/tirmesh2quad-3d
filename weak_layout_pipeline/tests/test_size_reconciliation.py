"""待办 §阶段4 的验收测试：trust region、阻尼阶梯、均匀密度等价、密度响应。

`run_probe` 是注入的，所以这里用一个**假的探针**写合成 dump：
密度非均匀时吐出一条会让面塌掉的约束，密度为 uniform 时吐出无害约束——
从而可以把「沿阻尼阶梯拉回 uniform 后通过」这条路径完整测出来。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from weak_layout_pipeline.size_field.reconciled import (
    ReconciliationConfig,
    apply_trust_region,
    damp_density,
    reconcile_size_field,
)
from weak_layout_pipeline.structural_lines.admission import ProbeDump


# --- 合成 dump ---------------------------------------------------------------


def _geometry() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    faces = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int64)
    return vertices, faces


def _write_dump(prefix: Path, constraint: tuple[int, int] | None) -> None:
    """Baseline = identity UV + H = 10 I + origin pinned; optional extra row."""

    vertices, faces = _geometry()
    identity = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]).reshape(-1)
    h = np.eye(len(identity)) * 10.0
    rows = [np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    if constraint is not None:
        i, j = constraint
        row = np.zeros(len(identity))
        row[2 * i] = 1.0
        row[2 * j] = -1.0
        rows.append(row)
    a = np.vstack(rows)

    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_name(prefix.name + "_sizes.tsv").write_text(
        "".join(
            f"{k} {v}\n"
            for k, v in {
                # 基线永远是 2 行（钉住原点的 u 与 v），公式是
                # num_cut_constraint*2 + n_fixed_vars*2，所以这里是 1 与 0。
                "n_vert_vars": 4, "n_integer_vars": 0,
                "num_cut_constraint": 1,
                "num_userdefined_constraint": 1 if constraint else 0,
                "n_fixed_vars": 0, "size_matrix": 8, "scalar_size": 8,
                "num_constraint_equations": a.shape[0],
            }.items()
        ),
        encoding="utf-8",
    )
    coo = sp.coo_matrix(h)
    with prefix.with_name(prefix.name + "_H.tsv").open("w", encoding="utf-8") as stream:
        stream.write(f"{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n")
        for i, j, v in zip(coo.row, coo.col, coo.data):
            stream.write(f"{int(i)} {int(j)} {float(v):.17g}\n")
    coo = sp.coo_matrix(a)
    with prefix.with_name(prefix.name + "_A.tsv").open("w", encoding="utf-8") as stream:
        stream.write(f"{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n")
        for i, j, v in zip(coo.row, coo.col, coo.data):
            stream.write(f"{int(i)} {int(j)} {float(v):.17g}\n")
    np.savetxt(prefix.with_name(prefix.name + "_c.tsv"), np.zeros(a.shape[0]), fmt="%.17g")
    np.savetxt(prefix.with_name(prefix.name + "_rhs.tsv"), np.zeros(8), fmt="%.17g")
    np.savetxt(prefix.with_name(prefix.name + "_ids_to_round.tsv"), np.array([], dtype=int), fmt="%d")
    with prefix.with_name(prefix.name + "_Fcut.tsv").open("w", encoding="utf-8") as stream:
        stream.write(f"{faces.shape[0]} {faces.shape[1]}\n")
        for row in faces:
            stream.write(" ".join(str(int(v)) for v in row) + "\n")
    with prefix.with_name(prefix.name + "_Vcut.tsv").open("w", encoding="utf-8") as stream:
        stream.write(f"{vertices.shape[0]} {vertices.shape[1]}\n")
        for row in vertices:
            stream.write(" ".join(f"{float(v):.17g}" for v in row) + "\n")
    np.savetxt(prefix.with_name(prefix.name + "_X.tsv"), identity, fmt="%.17g")


class _FakeMesh:
    face_count = 2


def _fake_probe(harmful_when_nonuniform: bool = True):
    """密度非均匀时返回会塌面的约束 (v0,v1)，uniform 时返回无害约束 (v0,v2)。"""

    def run_probe(*, density: Path, prefix: Path, hard_edges, solve: bool):
        rho = np.loadtxt(density, ndmin=1)
        nonuniform = float(np.abs(np.asarray(rho) - 1.0).max()) > 1e-12
        if prefix.name.startswith("base"):
            _write_dump(prefix, None)
        else:
            harmful = harmful_when_nonuniform and nonuniform
            _write_dump(prefix, (0, 1) if harmful else (0, 2))
        return {"returncode": 0, "stdout": "", "stderr": ""}

    return run_probe


def _reconcile(tmp_path: Path, rho: np.ndarray, **kwargs):
    return reconcile_size_field(
        mesh=_FakeMesh(),
        rho=rho,
        selected_arc_edges={"arc-a": [[0, 1]]},
        mesh_path=tmp_path / "mesh.obj",
        pd1_path=tmp_path / "PD1.txt",
        pd2_path=tmp_path / "PD2.txt",
        gsize=30.0,
        probe_executable=tmp_path / "probe",
        work_dir=tmp_path / "work",
        run_probe=kwargs.pop("run_probe", _fake_probe()),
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
    def test_uniform_density_is_accepted_at_full_strength(self, tmp_path):
        result = _reconcile(tmp_path, np.ones(2))
        assert result["accepted_damping"] == 1.0
        assert result["damped"] is False
        assert result["attempts"][0]["passed"] is True

    def test_uniform_density_is_a_fixed_point_of_damping(self, tmp_path):
        for t in (1.0, 0.5, 0.0):
            assert np.allclose(damp_density(np.ones(4), t), 1.0)


class TestSpatialDensityResponse:
    def test_non_uniform_density_is_damped_until_the_probe_passes(self, tmp_path):
        rho = np.array([0.8, 1.3])
        result = _reconcile(tmp_path, rho)
        # t=1/0.75/0.5/0.25 都仍是非均匀 -> 判为 harmful；t=0 变成 uniform -> 通过
        assert result["damped"] is True
        assert result["accepted_damping"] == 0.0
        ladder = [row for row in result["attempts"]]
        assert [row["passed"] for row in ladder] == [False, False, False, False, True]
        assert "uv_degenerate" in ladder[0]["reasons"]

    def test_benign_probe_accepts_the_field_unchanged(self, tmp_path):
        result = _reconcile(
            tmp_path, np.array([0.8, 1.3]),
            run_probe=_fake_probe(harmful_when_nonuniform=False),
        )
        assert result["accepted_damping"] == 1.0
        assert result["damped"] is False


class TestGuards:
    def test_rejects_wrong_length_density(self, tmp_path):
        with pytest.raises(ValueError, match="faces"):
            _reconcile(tmp_path, np.ones(7))

    def test_rejects_non_positive_density(self, tmp_path):
        with pytest.raises(ValueError, match="strictly positive"):
            _reconcile(tmp_path, np.array([1.0, -1.0]))

    def test_rejects_unsorted_ladder(self, tmp_path):
        config = ReconciliationConfig(damping_ladder=(0.5, 1.0))
        with pytest.raises(ValueError, match="non-increasing"):
            _reconcile(tmp_path, np.ones(2), config=config)
