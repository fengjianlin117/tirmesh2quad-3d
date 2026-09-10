"""固定整数类的最小连续修正（论文式 (4)）与 Jacobian 扰动指标。

与 :mod:`weak_layout_pipeline.structural_lines.miq_safety` 的区别：

- ``miq_safety`` 是 **backend oracle**：ΔJ 来自真实 MIQ 重解（整数会重新舍入）。
- 本模块是 **解析 probe**：用 ``run_miq_probe`` 落盘的 MIQ 真实装配矩阵，
  把整数过渡类冻结在 baseline 解上，只解式 (4) 的**最小能量连续修正**

      min_{Δx}  1/2 Δxᵀ H Δx
      s.t.  A0 Δx = 0                      （baseline 约束保持）
            A_a (x0 + Δx) = z_a            （新增弧的约束，z_a 为整数标签）

  再由此得到 ΔJ_f 与 ρ_f = ‖(J⁰_f)⁻¹ ΔJ_f‖₂。

矩阵语义（由 ``run_miq_probe`` 从 PoissonSolver 直接 dump，见 miq.cpp:927-930）：

- ``H``  = ``Lhs``，``n_vert_vars*2 x n_vert_vars*2``（只覆盖连续变量）
- ``A``  = ``Constraints``，``num_constraint_equations x num_total_vars``
- ``c``  = ``constraints_rhs``
- 前 ``num_cut_constraint*2 + n_fixed_vars*2`` 行是割/固定点约束，其余是 hard-feature 行
  （``buildUserDefinedConstraints`` 的 ``constr_row`` 起点）
- offline 整数变量在目标里带 ``PENALIZATION = 1e-6`` 的对角项（``mixedIntegerSolve``）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PENALIZATION = 1e-6
SCHEMA = "weak-layout.miq-certificate.v1"


class ProbeDump:
    """One ``run_miq_probe`` output prefix."""

    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        self.sizes = self._read_sizes(self.prefix.with_name(self.prefix.name + "_sizes.tsv"))
        self.H = self._read_sparse(self.prefix.with_name(self.prefix.name + "_H.tsv"))
        self.A = self._read_sparse(self.prefix.with_name(self.prefix.name + "_A.tsv"))
        self.c = self._read_vector(self.prefix.with_name(self.prefix.name + "_c.tsv"))
        self.rhs = self._read_vector(self.prefix.with_name(self.prefix.name + "_rhs.tsv"))
        self.Fcut = self._read_int_matrix(
            self.prefix.with_name(self.prefix.name + "_Fcut.tsv")
        )
        # Fcut indexes the cut mesh; the geometry must come from Vcut, not the input V.
        self.Vcut = self._read_real_matrix(
            self.prefix.with_name(self.prefix.name + "_Vcut.tsv")
        )
        self.ids_to_round = self._read_index_list(
            self.prefix.with_name(self.prefix.name + "_ids_to_round.tsv")
        )
        x_path = self.prefix.with_name(self.prefix.name + "_X.tsv")
        self.X = self._read_vector(x_path) if x_path.is_file() else None

    @staticmethod
    def _read_sizes(path: Path) -> dict[str, float]:
        sizes: dict[str, float] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            key, value = line.split()
            sizes[key] = float(value)
        for key in (
            "n_vert_vars", "n_integer_vars", "num_constraint_equations",
            "num_cut_constraint", "num_userdefined_constraint", "n_fixed_vars",
            "size_matrix", "scalar_size",
        ):
            sizes[key] = int(sizes[key])
        return sizes

    @staticmethod
    def _read_sparse(path: Path) -> sp.csr_matrix:
        with path.open("r", encoding="utf-8") as stream:
            rows, cols, nnz = (int(v) for v in stream.readline().split())
            data = np.loadtxt(stream, ndmin=2)
        if data.shape[0] != nnz:
            raise ValueError(f"{path}: header says {nnz} entries, found {data.shape[0]}")
        matrix = sp.coo_matrix(
            (data[:, 2], (data[:, 0].astype(int), data[:, 1].astype(int))),
            shape=(rows, cols),
        )
        return matrix.tocsr()

    @staticmethod
    def _read_vector(path: Path) -> np.ndarray:
        return np.loadtxt(path, ndmin=1)

    @staticmethod
    def _read_index_list(path: Path) -> np.ndarray:
        return np.loadtxt(path, dtype=int, ndmin=1)

    @staticmethod
    def _read_int_matrix(path: Path) -> np.ndarray:
        with path.open("r", encoding="utf-8") as stream:
            stream.readline()  # "<rows> <cols>" header
            return np.loadtxt(stream, dtype=int)

    @staticmethod
    def _read_real_matrix(path: Path) -> np.ndarray:
        with path.open("r", encoding="utf-8") as stream:
            stream.readline()
            return np.loadtxt(stream, ndmin=2)

    # ---- derived quantities ------------------------------------------------

    @property
    def num_total_vars(self) -> int:
        return int(self.sizes["size_matrix"])

    @property
    def baseline_constraint_rows(self) -> int:
        """Rows before the user-defined (hard-feature) block."""

        return int(
            self.sizes["num_cut_constraint"] * 2 + self.sizes["n_fixed_vars"] * 2
        )

    def objective_matrix(self) -> sp.csr_matrix:
        """H lifted to the full variable space, with the integer penalty block."""

        n_cont = int(self.sizes["scalar_size"])
        penalty = sp.identity(self.num_total_vars - n_cont, format="csr") * PENALIZATION
        return sp.block_diag((self.H, penalty), format="csr")

    def objective_rhs(self) -> np.ndarray:
        rhs = np.zeros(self.num_total_vars)
        rhs[: self.H.shape[0]] = self.rhs
        return rhs

    def cut_uv(self, x: np.ndarray) -> np.ndarray:
        """Continuous part of the variable vector as ``(n_vert_vars, 2)`` UV."""

        n_cont = int(self.sizes["scalar_size"])
        return np.asarray(x[:n_cont]).reshape(-1, 2)


def correction_with_rows(
    base: ProbeDump, a_new: sp.csr_matrix, c_new: np.ndarray
) -> dict[str, Any]:
    """Solve Eq. (4) for an arbitrary set of added hard-feature rows.

    Verified precondition (2026-09-10): across every candidate probe dump the
    baseline constraint rows, ``Fcut``, ``Vcut`` and all system sizes are
    bit-identical, so rows from different candidates can be stacked directly.
    That makes sequential admission O(N) probe runs instead of O(N^2).
    """

    if base.X is None:
        raise ValueError("baseline probe dump has no _X.tsv; rerun probe with --solve")
    x0 = np.asarray(base.X, dtype=float)

    h_full = base.objective_matrix()
    f_full = base.objective_rhs()

    n_base_rows = base.baseline_constraint_rows
    a0 = base.A[:n_base_rows]
    c0 = base.c[:n_base_rows]
    # baseline constraints are satisfied by x0; require A0 Δx = 0
    base_residual = float(np.abs(a0 @ x0 - c0).max())

    a_new = sp.csr_matrix(a_new)
    c_new = np.asarray(c_new, dtype=float).reshape(-1)
    if a_new.shape[0] == 0:
        raise ValueError("no hard-feature rows were supplied")

    c_matrix = sp.vstack((a0, a_new), format="csr")
    d = np.concatenate((np.zeros(a0.shape[0]), c_new - a_new @ x0))

    # KKT: [[H, C^T], [C, 0]] [dx; lambda] = [0; d]
    # A **closed** arc yields constraint rows that sum to zero around the loop
    # (Σ (x[v1] - x[v2]) ≡ 0), so C can be rank deficient and the KKT matrix
    # singular. Solve the (small) dense system in the least-squares / minimum-norm
    # sense instead of a sparse direct solve, which returns garbage when singular.
    n = h_full.shape[0]
    kkt = np.block(
        [
            [h_full.toarray(), c_matrix.T.toarray()],
            [c_matrix.toarray(), np.zeros((c_matrix.shape[0], c_matrix.shape[0]))],
        ]
    )
    rhs_kkt = np.concatenate((np.zeros(n), d))
    solution, *_ = np.linalg.lstsq(kkt, rhs_kkt, rcond=None)
    dx = np.asarray(solution[:n], dtype=float)
    lam = np.asarray(solution[n:], dtype=float)

    energy = float(0.5 * dx @ (h_full @ dx))
    # The system we solved is H dx + C^T lambda = 0, so stationarity is
    # ||H dx + C^T lambda||.
    stationarity = h_full @ dx + c_matrix.T @ lam
    return {
        "dx": dx,
        "lambda": lam,
        "correction_energy": energy,
        "baseline_constraint_residual": base_residual,
        "candidate_constraint_residual": float(np.abs(c_matrix @ dx - d).max()),
        "kkt_stationarity_residual": float(np.abs(stationarity).max()),
        "baseline_rhs_norm": float(np.linalg.norm(f_full)),
        "new_constraint_rows": int(a_new.shape[0]),
        "baseline_energy": float(0.5 * x0 @ (h_full @ x0)),
    }


def minimal_correction(
    base: ProbeDump, candidate: ProbeDump, *, z_label: float = 0.0
) -> dict[str, Any]:
    """Solve Eq. (4) for one candidate dump's own hard-feature rows.

    The baseline integer class is frozen by *construction*: the candidate's
    baseline-constraint rows are identical to the baseline run's, and we require
    ``A0 Δx = 0``. Only the newly added arc rows carry the integer label.
    """

    n_base_rows = base.baseline_constraint_rows
    result = correction_with_rows(
        base, candidate.A[n_base_rows:], candidate.c[n_base_rows:]
    )
    result["integer_labels"] = {"z": float(z_label)}
    return result


def face_jacobians(
    vertices: np.ndarray, fcut: np.ndarray, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cut-face 2x2 Jacobian (3D face plane -> UV), same convention as miq_safety."""

    triangles = vertices[np.asarray(fcut, dtype=np.int64)]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    normal = np.cross(edge_a, edge_b)
    area2 = np.linalg.norm(normal, axis=1)
    if np.any(area2 <= 1e-30):
        raise ValueError("degenerate triangle in the cut mesh")
    e1 = edge_a / np.linalg.norm(edge_a, axis=1, keepdims=True)
    e2 = np.cross(normal / area2[:, None], e1)
    basis = np.stack((e1, e2), axis=1)
    b_matrix = np.stack(
        (
            np.stack(
                (np.einsum("ij,ij->i", edge_a, basis[:, 0]),
                 np.einsum("ij,ij->i", edge_a, basis[:, 1])), axis=1),
            np.stack(
                (np.einsum("ij,ij->i", edge_b, basis[:, 0]),
                 np.einsum("ij,ij->i", edge_b, basis[:, 1])), axis=1),
        ),
        axis=1,
    )
    uv_triangles = uv[np.asarray(fcut, dtype=np.int64)]
    u_matrix = np.stack(
        (uv_triangles[:, 1] - uv_triangles[:, 0],
         uv_triangles[:, 2] - uv_triangles[:, 0]), axis=1,
    )
    jacobian = np.linalg.solve(b_matrix, u_matrix).transpose(0, 2, 1)
    return jacobian, np.linalg.det(jacobian)


def rho_metrics(j0: np.ndarray, j1: np.ndarray, tau_j: float = 0.7) -> dict[str, Any]:
    delta = j1 - j0
    det0 = np.linalg.det(j0)
    det1 = np.linalg.det(j1)
    rho = np.full(j0.shape[0], np.inf)
    safe = np.abs(det0) > 1e-12
    if np.any(safe):
        solved = np.linalg.solve(j0[safe], delta[safe])
        rho[safe] = np.linalg.norm(solved, ord=2, axis=(1, 2))
    finite = rho[np.isfinite(rho)]
    return {
        "face_count": int(j0.shape[0]),
        "rho_max": float(finite.max()) if finite.size else None,
        "rho_p95": float(np.percentile(finite, 95)) if finite.size else None,
        "rho_mean": float(finite.mean()) if finite.size else None,
        "rho_exceeds_tau_j": int(np.count_nonzero(rho > tau_j)),
        "min_det_base": float(det0.min()),
        "min_det_corrected": float(det1.min()),
        "newly_degenerate": int(np.count_nonzero((np.abs(det1) <= 1e-8) & (np.abs(det0) > 1e-8))),
        "newly_flipped": int(np.count_nonzero((det1 < 0) & (det0 >= 0))),
    }


def certificate(
    *, base_prefix: str | Path, candidate_prefix: str | Path,
    vertices: np.ndarray | None = None, tau_j: float = 0.7,
) -> dict[str, Any]:
    base = ProbeDump(base_prefix)
    candidate = ProbeDump(candidate_prefix)
    correction = minimal_correction(base, candidate)
    uv0 = base.cut_uv(base.X)
    uv1 = uv0 + base.cut_uv(correction["dx"])
    # Fcut indexes Vcut; use the cut geometry dumped alongside the system.
    cut_vertices = base.Vcut if vertices is None else vertices
    j0, _ = face_jacobians(cut_vertices, base.Fcut, uv0)
    j1, _ = face_jacobians(cut_vertices, base.Fcut, uv1)
    metrics = rho_metrics(j0, j1, tau_j)
    metrics["risk"] = bool(
        metrics["newly_degenerate"] > 0 or metrics["newly_flipped"] > 0
    )
    return {
        "schema_version": SCHEMA,
        "role": "analytic_probe",
        "note": (
            "固定 k0 的最小连续修正（论文式 (4)）：新增弧的约束行取自 MIQ 真实装配的 "
            "Constraints 末尾块，整数标签 z_a = 0（与 MIQ 的 hard feature 语义一致）。"
        ),
        "baseline_prefix": str(Path(base_prefix).resolve()),
        "candidate_prefix": str(Path(candidate_prefix).resolve()),
        "tau_j": tau_j,
        "correction": {k: v for k, v in correction.items() if k not in ("dx", "lambda")},
        "metrics": metrics,
        "sizes": {"baseline": base.sizes, "candidate": candidate.sizes},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--baseline-prefix", required=True)
    parser.add_argument("--candidate-prefix", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tau-j", type=float, default=0.7)
    args = parser.parse_args(argv)

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from weak_layout_pipeline.pipeline.mesh import load_obj

    report = certificate(
        base_prefix=args.baseline_prefix,
        candidate_prefix=args.candidate_prefix,
        tau_j=args.tau_j,
    )
    c = report["correction"]
    m = report["metrics"]
    print(
        f"dE={c['correction_energy']:.6g} kkt_stat={c['kkt_stationarity_residual']:.3e} "
        f"constr_res={c['candidate_constraint_residual']:.3e} | "
        f"rho_max={m['rho_max']:.4f} rho_p95={m['rho_p95']:.4f} "
        f"newdeg={m['newly_degenerate']} newflip={m['newly_flipped']} risk={m['risk']}"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
