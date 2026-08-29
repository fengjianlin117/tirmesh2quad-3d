"""Strict MIQ UV parsing and compatibility diagnostics in original face order."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core.io import ContractError, Mesh


NEAR_ZERO_CANDIDATES = (1e-6, 1e-5, 1e-4)


def _data_lines(path: Path) -> list[tuple[int, str]]:
    result: list[tuple[int, str]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.partition("#")[0].strip()
        if text:
            result.append((line_no, text))
    return result


def read_header_matrix(
    path: str | Path,
    *,
    columns: int,
    integer: bool,
    expected_rows: int | None = None,
) -> np.ndarray:
    """Read the backend's exact 'rows columns' matrix format."""
    matrix_path = Path(path).resolve(strict=True)
    lines = _data_lines(matrix_path)
    if not lines:
        raise ContractError(f"empty matrix file: {matrix_path}")
    header = lines[0][1].split()
    if len(header) != 2:
        raise ContractError(f"{matrix_path}: header must contain exactly two integers")
    try:
        rows, declared_columns = map(int, header)
    except ValueError as exc:
        raise ContractError(f"{matrix_path}: invalid matrix header") from exc
    if rows < 0 or declared_columns != columns:
        raise ContractError(
            f"{matrix_path}: expected column count {columns}, got {declared_columns}"
        )
    if expected_rows is not None and rows != expected_rows:
        raise ContractError(
            f"{matrix_path}: expected {expected_rows} rows, header declares {rows}"
        )
    if len(lines) - 1 != rows:
        raise ContractError(
            f"{matrix_path}: header declares {rows} rows, found {len(lines) - 1}"
        )
    parsed: list[list[float | int]] = []
    for line_no, text in lines[1:]:
        tokens = text.split()
        if len(tokens) != columns:
            raise ContractError(
                f"{matrix_path} line {line_no}: expected exactly {columns} columns"
            )
        try:
            if integer:
                # int('1.0') must fail: FUV is a strict integer index contract.
                row = [int(token) for token in tokens]
            else:
                row = [float(token) for token in tokens]
        except ValueError as exc:
            raise ContractError(f"{matrix_path} line {line_no}: invalid value") from exc
        parsed.append(row)
    dtype = np.int64 if integer else np.float64
    result = np.asarray(parsed, dtype=dtype).reshape(rows, columns)
    if not integer and not np.isfinite(result).all():
        raise ContractError(f"{matrix_path}: matrix contains non-finite values")
    return result


def read_miq_uv(
    uv_path: str | Path,
    fuv_path: str | Path,
    *,
    face_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    uv = read_header_matrix(uv_path, columns=2, integer=False)
    fuv = read_header_matrix(
        fuv_path, columns=3, integer=True, expected_rows=face_count
    )
    if uv.shape[0] == 0:
        raise ContractError("MIQ UV contains no vertices")
    if np.any(fuv < 0) or np.any(fuv >= uv.shape[0]):
        bad = np.argwhere((fuv < 0) | (fuv >= uv.shape[0]))[:10].tolist()
        raise ContractError(f"FUV contains out-of-range indices at {bad}")
    if np.any(
        (fuv[:, 0] == fuv[:, 1])
        | (fuv[:, 1] == fuv[:, 2])
        | (fuv[:, 2] == fuv[:, 0])
    ):
        raise ContractError("FUV contains repeated indices in a face")
    return uv, fuv


def _uv_signed_areas(uv: np.ndarray, fuv: np.ndarray) -> np.ndarray:
    a, b, c = uv[fuv[:, 0]], uv[fuv[:, 1]], uv[fuv[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                  - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def uv_diagnostics(
    uv: np.ndarray,
    fuv: np.ndarray,
    *,
    near_zero_threshold: float,
    face_adjacency: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    if near_zero_threshold <= 0.0 or not math.isfinite(near_zero_threshold):
        raise ContractError("near-zero threshold must be finite and positive")
    uv = np.asarray(uv, dtype=np.float64)
    fuv = np.asarray(fuv)
    if uv.ndim != 2 or uv.shape[1:] != (2,) or uv.shape[0] == 0:
        raise ContractError("UV coordinates must have nonempty shape V x 2")
    if not np.all(np.isfinite(uv)):
        raise ContractError("UV coordinates contain non-finite values")
    if fuv.ndim != 2 or fuv.shape[1:] != (3,) or fuv.shape[0] == 0:
        raise ContractError("FUV indices must have nonempty shape F x 3")
    if not np.issubdtype(fuv.dtype, np.integer):
        raise ContractError("FUV indices must use an integer dtype")
    fuv = np.asarray(fuv, dtype=np.int64)
    if np.any(fuv < 0) or np.any(fuv >= uv.shape[0]):
        raise ContractError("FUV contains out-of-range indices")
    if np.any(
        (fuv[:, 0] == fuv[:, 1])
        | (fuv[:, 1] == fuv[:, 2])
        | (fuv[:, 2] == fuv[:, 0])
    ):
        raise ContractError("FUV contains repeated indices in a face")
    if face_adjacency is not None and len(face_adjacency) != fuv.shape[0]:
        raise ContractError("face_adjacency must have one entry per FUV face")

    with np.errstate(over="ignore", invalid="ignore"):
        signed = _uv_signed_areas(uv, fuv)
    if not np.all(np.isfinite(signed)):
        raise ContractError(
            "UV signed-area computation produced non-finite values"
        )
    triangles = uv[fuv]
    with np.errstate(over="ignore", invalid="ignore"):
        edge_squared = np.sum(
            np.square(triangles - np.roll(triangles, -1, axis=1)),
            axis=2,
        )
    if not np.all(np.isfinite(edge_squared)):
        raise ContractError(
            "UV squared-edge scale computation produced non-finite values"
        )
    local_scale_squared = np.max(edge_squared, axis=1)
    if not np.all(np.isfinite(local_scale_squared)):
        raise ContractError("UV local scale contains non-finite values")
    zero_epsilon_by_face = np.maximum(
        np.finfo(np.float64).eps * local_scale_squared * 64.0,
        1e-300,
    )
    if not np.all(np.isfinite(zero_epsilon_by_face)):
        raise ContractError("UV zero-area tolerance contains non-finite values")
    absolute = np.abs(signed)
    if not np.all(np.isfinite(absolute)):
        raise ContractError("UV absolute areas contain non-finite values")
    zero_mask = absolute <= zero_epsilon_by_face
    nonzero = absolute[~zero_mask]
    if nonzero.size:
        median = float(np.median(nonzero))
        if not math.isfinite(median) or median <= 0.0:
            raise ContractError("UV median nonzero area is not finite and positive")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            normalized = absolute / median
        if not np.all(np.isfinite(normalized)):
            raise ContractError("normalized UV areas contain non-finite values")
        nonzero_sign = np.sign(signed[~zero_mask])
        positive = int(np.count_nonzero(nonzero_sign > 0))
        negative = int(np.count_nonzero(nonzero_sign < 0))
        dominant = 1 if positive >= negative else -1
        minority_mask = (~zero_mask) & (np.sign(signed) != dominant)
        p01 = float(np.percentile(normalized[~zero_mask], 1))
        p05 = float(np.percentile(normalized[~zero_mask], 5))
        if not math.isfinite(p01) or not math.isfinite(p05):
            raise ContractError(
                "normalized UV area percentiles contain non-finite values"
            )
    else:
        median = 0.0
        normalized = np.zeros_like(absolute)
        dominant = 0
        minority_mask = np.zeros_like(zero_mask)
        p01 = 0.0
        p05 = 0.0
    near_mask = (~zero_mask) & (normalized <= near_zero_threshold)

    local_pairs: list[list[int]] = []
    if face_adjacency is not None:
        for face_id, neighbors in enumerate(face_adjacency):
            for neighbor in neighbors:
                if face_id < neighbor and not zero_mask[face_id] and not zero_mask[neighbor]:
                    if np.sign(signed[face_id]) != np.sign(signed[neighbor]):
                        local_pairs.append([face_id, int(neighbor)])
    if face_adjacency is None:
        local_flip_faces = set(np.flatnonzero(minority_mask).astype(int).tolist())
        flip_count = len(local_flip_faces)
    else:
        local_flip_faces = {face for pair in local_pairs for face in pair}
        flip_count = len(local_pairs)
    local_flip_mask = np.zeros_like(zero_mask)
    if local_flip_faces:
        local_flip_mask[list(local_flip_faces)] = True
    bad = np.flatnonzero(zero_mask | near_mask | local_flip_mask).astype(int).tolist()
    return {
        "schema_version": "trimesh2quad.uv_diagnostics.v1",
        "face_count": int(fuv.shape[0]),
        "uv_vertex_count": int(uv.shape[0]),
        "zero_area_epsilon": float(np.max(zero_epsilon_by_face)),
        "zero_area_epsilon_policy": "per-face max squared UV edge times 64*float64 epsilon",
        "zero_area_epsilon_min": float(np.min(zero_epsilon_by_face)),
        "zero_area_epsilon_max": float(np.max(zero_epsilon_by_face)),
        "median_nonzero_absolute_area": median,
        "near_zero_threshold_normalized": float(near_zero_threshold),
        "zero_count": int(np.count_nonzero(zero_mask)),
        "near_zero_count": int(np.count_nonzero(near_mask)),
        "flip_count": flip_count,
        "dominant_orientation": int(dominant),
        "minority_orientation_face_count": int(np.count_nonzero(minority_mask)),
        "p01_normalized_absolute_area": p01,
        "p05_normalized_absolute_area": p05,
        "zero_face_ids": np.flatnonzero(zero_mask).astype(int).tolist(),
        "near_zero_face_ids": np.flatnonzero(near_mask).astype(int).tolist(),
        "flip_face_ids": sorted(local_flip_faces),
        "minority_orientation_face_ids": np.flatnonzero(minority_mask).astype(int).tolist(),
        "local_orientation_flip_pairs": local_pairs,
        "bad_face_ids": bad,
    }


def analyze_miq_uv(
    mesh: Mesh,
    uv_path: str | Path,
    fuv_path: str | Path,
    *,
    near_zero_threshold: float,
) -> dict[str, Any]:
    uv, fuv = read_miq_uv(uv_path, fuv_path, face_count=mesh.face_count)
    result = uv_diagnostics(
        uv,
        fuv,
        near_zero_threshold=near_zero_threshold,
        face_adjacency=mesh.face_adjacency,
    )
    result["path_base"] = "miq_attempt_directory"
    result["uv_path"] = Path(uv_path).name
    result["fuv_path"] = Path(fuv_path).name
    return result


def compatibility_key(
    diagnostics: dict[str, Any] | None,
    *,
    miq_failed: bool,
) -> tuple[int, int, int, int, float]:
    """The frozen strict lexicographic key; smaller is better."""
    if miq_failed or diagnostics is None:
        return (1, 0, 0, 0, 0.0)
    return (
        0,
        int(diagnostics["zero_count"]),
        int(diagnostics["flip_count"]),
        int(diagnostics["near_zero_count"]),
        -float(diagnostics["p01_normalized_absolute_area"]),
    )


def compatibility_key_json(key: tuple[int, int, int, int, float]) -> list[int | float]:
    return [int(key[0]), int(key[1]), int(key[2]), int(key[3]), float(key[4])]
