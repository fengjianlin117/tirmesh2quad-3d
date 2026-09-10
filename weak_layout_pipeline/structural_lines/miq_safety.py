"""QEx 前置的参数化安全指标（backend oracle 形式）。

动机（论文 §3.3）：几何上合法的结构弧不一定与既有整数参数化兼容。硬特征弧会
改变 MIQ 的连续解，若某个面的 Jacobian 在更新中穿过零行列式，UV 三角形退化，
随后 QEx 提取失败或产生零面积面。**这类失败在 MIQ/QEx 的进程返回码上不可见**
（阶段 0 实测：harmful 弧的 miq/qex 返回码均为 0），所以必须在 QEx 之前用
参数化层指标把它抓出来。

本模块是 todo §阶段2 的**保守路径**（``backend_oracle``）：不抽取 MIQ 内部的
``H``/``A``/``k₀``，而是复用 :mod:`weak_layout_pipeline.backend.runner` 已经落盘的
``*_uv.txt`` / ``*_fuv.txt``，对 baseline 与候选两次运行逐面做 Jacobian 差分：

    ρ_f = ‖(J⁰_f)⁻¹ ΔJ_f‖₂        （论文式 (5)）

若 ``max_f ρ_f ≤ τ_J < 1``，则 ``J⁰_f + tΔJ_f`` 在 ``t ∈ [0, 1]`` 上非奇异
（Neumann 级数），线性修正路径不可能穿过零行列式。**注意这是 oracle 近似**：
ΔJ 来自真实 MIQ 重解，而不是论文式 (4) 的固定 ``k₀`` 最小修正，因此这里的 ρ_f
是"线性路径"的代理上界，不是解析证书。解析版见阶段 2b 的 ``run_miq_probe``。

Usage:
    python -m weak_layout_pipeline.structural_lines.miq_safety \
        --mesh model.obj --baseline DIR --candidate DIR --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.backend.runner import sha256

SCHEMA = "weak-layout.miq-safety.v1"

DEFAULT_CONFIG: dict[str, float] = {
    # 与论文一致的无翻转裕量；阶段 3 允许按验证集调，但必须进配置。
    "tau_j": 0.7,
    # 行列式绝对值低于该阈值视为零面积/退化 UV 面。
    "near_zero_det": 1e-8,
}


def load_indexed_matrix(path: str | Path) -> np.ndarray:
    """Read the ``"%d %d"`` header + whitespace rows format the backend writes."""

    with Path(path).open("r", encoding="utf-8") as stream:
        header = stream.readline().split()
        if len(header) != 2:
            raise ValueError(f"{path}: expected a '<rows> <cols>' header")
        rows, cols = int(header[0]), int(header[1])
        values = np.loadtxt(stream, ndmin=2)
    if values.shape != (rows, cols):
        raise ValueError(
            f"{path}: header says {rows}x{cols}, file holds {values.shape}"
        )
    return values


def face_basis(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per-face 2x3 orthonormal tangent frame ``(e1, e2)`` of the 3D triangle."""

    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    normal = np.cross(edge_a, edge_b)
    area2 = np.linalg.norm(normal, axis=1)
    if np.any(area2 <= 1e-30):
        raise ValueError("degenerate 3D triangle in the input mesh")
    e1 = edge_a / np.linalg.norm(edge_a, axis=1, keepdims=True)
    unit_normal = normal / area2[:, None]
    e2 = np.cross(unit_normal, e1)
    return np.stack((e1, e2), axis=1)


def triangle_jacobians(
    vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, fuv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-face ``J`` (F, 2, 2) mapping 3D face plane -> UV, and ``det J``.

    ``fuv`` must have one row per input face (the backend guarantees
    ``len(FUV) == len(F)``), so face order matches the mesh face order.
    """

    faces = np.asarray(faces, dtype=np.int64)
    fuv = np.asarray(fuv, dtype=np.int64)
    if fuv.shape[0] != faces.shape[0]:
        raise ValueError(
            f"FUV has {fuv.shape[0]} rows but the mesh has {faces.shape[0]} faces"
        )
    basis = face_basis(vertices, faces)
    triangles = vertices[faces]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    # 3D edge coordinates in the (e1, e2) frame: B = [[a1, a2], [b1, b2]]
    b_matrix = np.stack(
        (
            np.stack((np.einsum("ij,ij->i", edge_a, basis[:, 0]),
                      np.einsum("ij,ij->i", edge_a, basis[:, 1])), axis=1),
            np.stack((np.einsum("ij,ij->i", edge_b, basis[:, 0]),
                      np.einsum("ij,ij->i", edge_b, basis[:, 1])), axis=1),
        ),
        axis=1,
    )
    uv_triangles = uv[fuv]
    u_matrix = np.stack(
        (uv_triangles[:, 1] - uv_triangles[:, 0], uv_triangles[:, 2] - uv_triangles[:, 0]),
        axis=1,
    )
    # J B^T = U^T (U rows = UV edges, B rows = 3D edge coords) => J = U^T (B^T)^-1.
    # Solving B X = U gives X = B^-1 U = J^T, so transpose back to get J itself.
    # (det and the spectral norm are transpose-invariant, but naming must be exact.)
    jacobian = np.linalg.solve(b_matrix, u_matrix).transpose(0, 2, 1)
    return jacobian, np.linalg.det(jacobian)


def _face_metrics(
    j_base: np.ndarray, j_cand: np.ndarray, config: Mapping[str, float]
) -> dict[str, Any]:
    base_det = np.linalg.det(j_base)
    cand_det = np.linalg.det(j_cand)
    delta = j_cand - j_base
    near_zero = float(config["near_zero_det"])
    tau_j = float(config["tau_j"])

    rho = np.full(j_base.shape[0], np.inf)
    safe = np.abs(base_det) > near_zero
    if np.any(safe):
        # ||J^-1 dJ||_2 = largest singular value of the 2x2 product
        solved = np.linalg.solve(j_base[safe], delta[safe])
        rho[safe] = np.linalg.norm(solved, ord=2, axis=(1, 2))

    base_degenerate = np.abs(base_det) <= near_zero
    cand_degenerate = np.abs(cand_det) <= near_zero
    base_flipped = base_det < 0.0
    cand_flipped = cand_det < 0.0

    def _stats(values: np.ndarray) -> dict[str, float]:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return {"mean": None, "p95": None, "max": None}
        return {
            "mean": float(finite.mean()),
            "p95": float(np.percentile(finite, 95)),
            "max": float(finite.max()),
        }

    return {
        "face_count": int(j_base.shape[0]),
        "rho": _stats(rho),
        "rho_exceeds_tau_j_count": int(np.count_nonzero(rho > tau_j)),
        "rho_infinite_count": int(np.count_nonzero(~np.isfinite(rho))),
        "min_det_base": float(base_det.min()),
        "min_det_candidate": float(cand_det.min()),
        "near_zero_faces_base": int(np.count_nonzero(base_degenerate)),
        "near_zero_faces_candidate": int(np.count_nonzero(cand_degenerate)),
        "newly_degenerate_faces": int(
            np.count_nonzero(cand_degenerate & ~base_degenerate)
        ),
        "flipped_faces_base": int(np.count_nonzero(base_flipped)),
        "flipped_faces_candidate": int(np.count_nonzero(cand_flipped)),
        "newly_flipped_faces": int(np.count_nonzero(cand_flipped & ~base_flipped)),
        # 廉价能量代理：‖J^-1 ΔJ‖_F²，即固定线性下的相对形变能。
        "correction_energy_proxy": float(
            np.mean(np.sum(np.square(np.where(np.isfinite(rho), rho, 0.0)), axis=None))
        ),
        "affected_face_ids": [
            int(i) for i in np.flatnonzero(rho > tau_j)[:256]
        ],
    }


def _require_backend_dir(directory: Path) -> dict[str, Path]:
    paths = {
        "uv": directory / "miq_uv.txt",
        "fuv": directory / "miq_fuv.txt",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {name} artifact: {path}")
    return paths


def safety_report(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    config: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare a baseline and a candidate MIQ run on the same mesh."""

    resolved = dict(DEFAULT_CONFIG)
    if config:
        resolved.update({k: float(v) for k, v in config.items()})

    baseline = Path(baseline_dir)
    candidate = Path(candidate_dir)
    base_paths = _require_backend_dir(baseline)
    cand_paths = _require_backend_dir(candidate)

    metrics = _face_metrics(
        triangle_jacobians(
            vertices, faces,
            load_indexed_matrix(base_paths["uv"]),
            load_indexed_matrix(base_paths["fuv"]),
        )[0],
        triangle_jacobians(
            vertices, faces,
            load_indexed_matrix(cand_paths["uv"]),
            load_indexed_matrix(cand_paths["fuv"]),
        )[0],
        resolved,
    )
    risk = (
        metrics["newly_degenerate_faces"] > 0 or metrics["newly_flipped_faces"] > 0
    )
    metrics["risk"] = bool(risk)
    return {
        "schema_version": SCHEMA,
        "role": "backend_oracle",
        "note": (
            "ΔJ 来自真实 MIQ 重解，不是论文式 (4) 的固定 k0 最小修正；"
            "因此 ρ_f 是线性路径的代理上界，不是解析证书。"
        ),
        "config": resolved,
        "baseline_dir": str(baseline.resolve()),
        "candidate_dir": str(candidate.resolve()),
        "baseline_uv_sha256": sha256(base_paths["uv"]),
        "candidate_uv_sha256": sha256(cand_paths["uv"]),
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tau-j", type=float, default=DEFAULT_CONFIG["tau_j"])
    parser.add_argument(
        "--near-zero-det", type=float, default=DEFAULT_CONFIG["near_zero_det"]
    )
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from weak_layout_pipeline.pipeline.mesh import load_obj

    mesh = load_obj(args.mesh)
    report = safety_report(
        vertices=mesh.vertices,
        faces=mesh.faces,
        baseline_dir=args.baseline,
        candidate_dir=args.candidate,
        config={"tau_j": args.tau_j, "near_zero_det": args.near_zero_det},
    )
    metrics = report["metrics"]
    print(
        f"rho max={metrics['rho']['max']:.4f} p95={metrics['rho']['p95']:.4f} "
        f"| newly degenerate={metrics['newly_degenerate_faces']} "
        f"newly flipped={metrics['newly_flipped_faces']} "
        f"| min det {metrics['min_det_base']:.3e} -> {metrics['min_det_candidate']:.3e}"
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
