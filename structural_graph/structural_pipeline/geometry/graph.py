"""Geometry-only Structural Graph extraction.

The implementation is deterministic and deliberately conservative: a
dihedral over-segmentation is followed by area-weighted primitive fitting,
validity-controlled patch merging, and graph tracing on real mesh edges.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

import numpy as np
from scipy.optimize import least_squares

from ..core.io import atomic_output_dir
from ..core.cache import PersistentCache, cache_key
from ..core.io import Edge, Mesh as TriangleMesh, canonical_edge
from ..diagnostics.performance import OperationCounters
from .merge_queue import VersionedMergeQueue
from .region_graph import RegionAdjacencyGraph
from .region_statistics import RegionStatistics
from .superfaces import SuperfaceConfig, Superfaces, build_superfaces


GEOMETRY_SCHEMA_VERSION = "trimesh2quad.geometry_structural_graph.v1"


@dataclass(frozen=True)
class GeometryConfig:
    name: str
    seed_dihedral_deg: float
    rms_bbox: float
    normal_p95_deg: float
    proxy_fit_samples: int = 96
    exact_fit_samples: int = 512
    plane_accept_margin: float = 0.20
    curved_evidence_threshold: float = 0.015
    superface_target_area_fraction: float = 0.0125
    superface_max_area_fraction: float = 0.0600
    superface_max_diameter_fraction: float = 0.40
    mandatory_sharp_deg: float = 30.0
    boundary_optional_score: float = 0.18
    optional_arcs_per_region: float = 0.65
    optional_arcs_per_semantic_node: float = 0.20
    min_curved_fit_faces: int = 8
    established_planar_area_fraction: float = 0.02


PRESET_CONFIGS: tuple[GeometryConfig, ...] = (
    GeometryConfig("strict", 8.0, 5.0e-4, 8.0),
    GeometryConfig("balanced", 15.0, 1.0e-3, 12.0),
    GeometryConfig("permissive", 25.0, 2.0e-3, 20.0),
)
PRESETS = {config.name: config for config in PRESET_CONFIGS}

# Effective model dimensions, not the number of unconstrained optimization
# variables. A cylinder has two axis-direction, two transverse-axis-position,
# and one radius degree of freedom; a cone has two axis-direction, three apex,
# and one opening-angle degree of freedom.
PRIMITIVE_EFFECTIVE_DOF = {"plane": 3, "cylinder": 5, "cone": 6}


@dataclass(frozen=True)
class PrimitiveFit:
    surface_type: str
    parameters: dict[str, Any]
    rms: float
    rms_normalized: float
    normal_mean_deg: float
    normal_p95_deg: float
    bic: float
    sample_count: int

    def is_valid(self, config: GeometryConfig) -> bool:
        return bool(
            np.isfinite(self.rms_normalized)
            and np.isfinite(self.normal_p95_deg)
            and self.rms_normalized <= config.rms_bbox
            and self.normal_p95_deg <= config.normal_p95_deg
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "surface_type": self.surface_type,
            "parameters": self.parameters,
            "rms": self.rms,
            "rms_normalized": self.rms_normalized,
            "normal_mean_deg": self.normal_mean_deg,
            "normal_p95_deg": self.normal_p95_deg,
            "bic": self.bic,
            "sample_count": self.sample_count,
        }


def _canonical_direction(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1.0e-15:
        raise ValueError("cannot canonicalize a zero direction")
    result = value / norm
    pivot = int(np.argmax(np.abs(result)))
    if result[pivot] < 0.0:
        result = -result
    return result


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    threshold = quantile * float(cumulative[-1])
    index = min(
        int(np.searchsorted(cumulative, threshold, side="left")),
        len(sorted_values) - 1,
    )
    return float(sorted_values[index])


def _normal_errors(normals: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.ndim == 1:
        predicted = np.broadcast_to(predicted, normals.shape)
    denom = np.linalg.norm(predicted, axis=1)
    safe = predicted / np.maximum(denom[:, None], 1.0e-15)
    cosine = np.abs(np.einsum("ij,ij->i", normals, safe))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _fit_metrics(
    *,
    surface_type: str,
    parameters: dict[str, Any],
    residuals: np.ndarray,
    residual_weights: np.ndarray,
    normal_errors: np.ndarray,
    face_weights: np.ndarray,
    bbox_diagonal: float,
    parameter_count: int,
) -> PrimitiveFit:
    residual_weights = residual_weights / np.sum(residual_weights)
    face_weights = face_weights / np.sum(face_weights)
    rms = float(np.sqrt(np.sum(residual_weights * residuals**2)))
    scale = max(float(bbox_diagonal), 1.0e-15)
    rms_normalized = rms / scale
    normal_mean = float(np.sum(face_weights * normal_errors))
    normal_p95 = _weighted_quantile(normal_errors, face_weights, 0.95)
    # Both terms are dimensionless.  Normal errors prevent an excellent local
    # positional approximation from incorrectly turning a curved patch planar.
    point_score = (residuals / scale) ** 2
    normal_score = (np.radians(normal_errors) / math.pi) ** 2
    rss = float(
        np.sum(residual_weights * point_score)
        + np.sum(face_weights * normal_score)
    )
    count = int(len(residuals) + len(normal_errors))
    bic = float(count * math.log(max(rss, 1.0e-30)) + parameter_count * math.log(max(count, 2)))
    return PrimitiveFit(
        surface_type=surface_type,
        parameters=parameters,
        rms=rms,
        rms_normalized=rms_normalized,
        normal_mean_deg=normal_mean,
        normal_p95_deg=normal_p95,
        bic=bic,
        sample_count=count,
    )


def _patch_samples(
    mesh: TriangleMesh, face_ids: Iterable[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray(sorted({int(face) for face in face_ids}), dtype=np.int64)
    if len(ids) == 0:
        raise ValueError("a primitive fit needs at least one face")
    mesh.assert_face_array(mesh.face_normals, name="face normals")
    points = mesh.vertices[mesh.faces[ids]].reshape(-1, 3)
    point_weights = np.repeat(mesh.face_areas[ids] / 3.0, 3)
    normals = mesh.face_normals[ids]
    centers = mesh.face_centers[ids]
    face_weights = mesh.face_areas[ids]
    return points, point_weights, centers, normals, face_weights


def _area_stratified_sample(
    weights: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic sample indices and area-preserving fit weights.

    Below the cap every observation is retained with its exact relative area
    weight. Above the cap, equally weighted area quantiles are drawn and
    duplicate draws are aggregated as multiplicities. Returned weights sum to
    the conceptual sample count, preserving point/normal residual-block scale.
    """

    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError("fit weights must be a nonempty vector")
    if type(limit) is not int or limit <= 0:
        raise ValueError("fit sample limit must be a positive integer")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("fit weights must be finite and positive")
    if len(weights) <= limit:
        indices = np.arange(len(weights), dtype=np.int64)
        sampled_weights = weights.copy()
        conceptual_count = len(weights)
    else:
        cumulative = np.cumsum(weights)
        positions = (
            (np.arange(limit, dtype=np.float64) + 0.5)
            * cumulative[-1]
            / limit
        )
        draws = np.searchsorted(cumulative, positions, side="left")
        draws = np.clip(draws, 0, len(weights) - 1).astype(np.int64)
        indices, counts = np.unique(draws, return_counts=True)
        sampled_weights = counts.astype(np.float64)
        conceptual_count = limit
    sampled_weights *= conceptual_count / float(np.sum(sampled_weights))
    return indices, sampled_weights


def fit_plane(
    mesh: TriangleMesh,
    face_ids: Iterable[int],
    *,
    counters: OperationCounters | None = None,
) -> PrimitiveFit:
    if counters is not None:
        counters.increment("exact_plane_fit_count")
    points, weights, _, normals, face_weights = _patch_samples(mesh, face_ids)
    robust = weights.copy()
    center = np.average(points, axis=0, weights=robust)
    normal = np.array([0.0, 0.0, 1.0])
    for _ in range(3):
        centered = points - center
        covariance = (centered * robust[:, None]).T @ centered / np.sum(robust)
        _, vectors = np.linalg.eigh(covariance)
        normal = _canonical_direction(vectors[:, 0])
        signed = centered @ normal
        scale = 1.4826 * np.median(np.abs(signed - np.median(signed)))
        if scale <= 1.0e-15:
            break
        robust = weights / np.sqrt(1.0 + (signed / (2.5 * scale)) ** 2)
        center = np.average(points, axis=0, weights=robust)
    residuals = np.abs((points - center) @ normal)
    errors = _normal_errors(normals, normal)
    return _fit_metrics(
        surface_type="plane",
        parameters={"point": center.tolist(), "normal": normal.tolist()},
        residuals=residuals,
        residual_weights=weights,
        normal_errors=errors,
        face_weights=face_weights,
        bbox_diagonal=mesh.bbox_diagonal,
        parameter_count=PRIMITIVE_EFFECTIVE_DOF["plane"],
    )


def _initial_axes(
    points: np.ndarray,
    normals: np.ndarray,
    point_weights: np.ndarray,
    normal_weights: np.ndarray,
) -> list[np.ndarray]:
    """Area-weighted deterministic axis hypotheses for curved primitives."""

    point_center = np.average(points, axis=0, weights=point_weights)
    point_delta = points - point_center
    point_cov = (
        (point_delta * point_weights[:, None]).T @ point_delta
        / np.sum(point_weights)
    )
    normal_center = np.average(normals, axis=0, weights=normal_weights)
    normal_delta = normals - normal_center
    normal_cov = (
        (normal_delta * normal_weights[:, None]).T @ normal_delta
        / np.sum(normal_weights)
    )
    _, point_vectors = np.linalg.eigh(point_cov)
    _, normal_vectors = np.linalg.eigh(normal_cov)
    # The curved primitive axis is supported independently by the least-varying
    # normal direction and both extreme spatial-extent directions.  The former
    # fourth start (the second normal PCA axis) was consistently redundant on
    # fragmented meshes.  These three hypotheses preserve partial-surface
    # coverage while avoiding one nonlinear solve per primitive fit.
    candidates = [
        normal_vectors[:, 0],
        point_vectors[:, 2],
        point_vectors[:, 0],
    ]
    unique: list[np.ndarray] = []
    for candidate in candidates:
        axis = _canonical_direction(candidate)
        if all(abs(float(np.dot(axis, old))) < 1.0 - 1.0e-8 for old in unique):
            unique.append(axis)
    return unique


def _circle_initial(
    points: np.ndarray, weights: np.ndarray, axis: np.ndarray
) -> tuple[np.ndarray, float]:
    axis = _canonical_direction(axis)
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    basis_x = np.cross(axis, helper)
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(axis, basis_x)
    origin = np.average(points, axis=0, weights=weights)
    centered = points - origin
    x = centered @ basis_x
    y = centered @ basis_y
    design = np.column_stack((2.0 * x, 2.0 * y, np.ones(len(x))))
    root_w = np.sqrt(weights / np.max(weights))
    solution = np.linalg.lstsq(
        design * root_w[:, None],
        (x * x + y * y) * root_w,
        rcond=None,
    )[0]
    radius_sq = max(float(solution[2] + solution[0] ** 2 + solution[1] ** 2), 1.0e-20)
    axis_point = origin + solution[0] * basis_x + solution[1] * basis_y
    return axis_point, math.sqrt(radius_sq)


def fit_cylinder(
    mesh: TriangleMesh,
    face_ids: Iterable[int],
    *,
    sample_limit: int = 512,
    counters: OperationCounters | None = None,
) -> PrimitiveFit:
    if counters is not None:
        counters.increment("nonlinear_cylinder_fit_count")
    points, weights, centers, normals, face_weights = _patch_samples(mesh, face_ids)
    scale = max(mesh.bbox_diagonal, 1.0e-15)
    point_sample, opt_point_weights = _area_stratified_sample(
        weights, max(3, 3 * int(sample_limit))
    )
    face_sample, opt_face_weights = _area_stratified_sample(
        face_weights, int(sample_limit)
    )
    opt_points = points[point_sample]
    opt_centers = centers[face_sample]
    opt_normals = normals[face_sample]
    root_pw = np.sqrt(opt_point_weights)
    root_fw = np.sqrt(opt_face_weights)
    best: PrimitiveFit | None = None
    centroid = np.average(points, axis=0, weights=weights)

    for initial_axis in _initial_axes(
        opt_points,
        opt_normals,
        opt_point_weights,
        opt_face_weights,
    ):
        initial_center, initial_radius = _circle_initial(opt_points, opt_point_weights, initial_axis)
        x0 = np.r_[
            initial_axis,
            initial_center,
            math.log(max(initial_radius, scale * 1.0e-8)),
        ]

        def objective(value: np.ndarray) -> np.ndarray:
            raw_axis = value[:3]
            axis = raw_axis / max(float(np.linalg.norm(raw_axis)), 1.0e-15)
            axis_point = value[3:6]
            radius = math.exp(float(np.clip(value[6], -40.0, 40.0)))
            delta = opt_points - axis_point
            radial = delta - (delta @ axis)[:, None] * axis
            distance = np.linalg.norm(radial, axis=1)
            center_delta = opt_centers - axis_point
            center_radial = center_delta - (center_delta @ axis)[:, None] * axis
            center_radial /= np.maximum(
                np.linalg.norm(center_radial, axis=1)[:, None], 1.0e-15
            )
            perpendicular = opt_normals @ axis
            alignment = 1.0 - np.abs(np.einsum("ij,ij->i", opt_normals, center_radial))
            gauge = np.dot(axis_point - centroid, axis) / scale
            return np.r_[
                root_pw * (distance - radius) / scale,
                0.25 * root_fw * perpendicular,
                0.25 * root_fw * alignment,
                gauge,
            ]

        result = least_squares(
            objective,
            x0,
            loss="soft_l1",
            f_scale=0.1,
            max_nfev=100,
        )
        if counters is not None:
            counters.increment("least_squares_total_nfev", int(result.nfev))
        axis = _canonical_direction(result.x[:3])
        axis_point = result.x[3:6]
        axis_point += np.dot(centroid - axis_point, axis) * axis
        radius = math.exp(float(np.clip(result.x[6], -40.0, 40.0)))
        delta = points - axis_point
        radial = delta - (delta @ axis)[:, None] * axis
        residuals = np.abs(np.linalg.norm(radial, axis=1) - radius)
        center_delta = centers - axis_point
        predicted = center_delta - (center_delta @ axis)[:, None] * axis
        errors = _normal_errors(normals, predicted)
        fit = _fit_metrics(
            surface_type="cylinder",
            parameters={
                "axis_point": axis_point.tolist(),
                "axis": axis.tolist(),
                "radius": radius,
            },
            residuals=residuals,
            residual_weights=weights,
            normal_errors=errors,
            face_weights=face_weights,
            bbox_diagonal=mesh.bbox_diagonal,
            parameter_count=PRIMITIVE_EFFECTIVE_DOF["cylinder"],
        )
        if best is None or (fit.bic, fit.rms_normalized) < (
            best.bic,
            best.rms_normalized,
        ):
            best = fit
    assert best is not None
    return best


def _cone_initial(
    points: np.ndarray,
    weights: np.ndarray,
    axis: np.ndarray,
    counters: OperationCounters | None = None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    axis = _canonical_direction(axis)
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    basis_x = np.cross(axis, helper)
    basis_x /= np.linalg.norm(basis_x)
    basis_y = np.cross(axis, basis_x)
    origin = np.average(points, axis=0, weights=weights)
    centered = points - origin
    x, y, axial = centered @ basis_x, centered @ basis_y, centered @ axis
    root_w = np.sqrt(weights / np.max(weights))

    def objective(value: np.ndarray) -> np.ndarray:
        cx, cy, slope, intercept = value
        radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        return root_w * (radius - (slope * axial + intercept))

    radial0 = np.sqrt(x * x + y * y)
    linear = np.linalg.lstsq(
        np.column_stack((axial, np.ones(len(axial)))) * root_w[:, None],
        radial0 * root_w,
        rcond=None,
    )[0]
    result = least_squares(
        objective,
        np.r_[0.0, 0.0, linear],
        loss="soft_l1",
        max_nfev=150,
    )
    if counters is not None:
        counters.increment("least_squares_total_nfev", int(result.nfev))
    cx, cy, slope, intercept = result.x
    if abs(slope) < math.tan(math.radians(1.0)):
        return None
    if slope < 0.0:
        axis = -axis
        slope = -slope
    slope = float(np.clip(slope, math.tan(math.radians(1.0)), math.tan(math.radians(89.0))))
    apex = origin + cx * basis_x + cy * basis_y - (intercept / slope) * axis
    return axis, apex, slope


def fit_cone(
    mesh: TriangleMesh,
    face_ids: Iterable[int],
    *,
    sample_limit: int = 512,
    counters: OperationCounters | None = None,
) -> PrimitiveFit:
    if counters is not None:
        counters.increment("nonlinear_cone_fit_count")
    points, weights, centers, normals, face_weights = _patch_samples(mesh, face_ids)
    scale = max(mesh.bbox_diagonal, 1.0e-15)
    point_sample, opt_point_weights = _area_stratified_sample(
        weights, max(3, 3 * int(sample_limit))
    )
    face_sample, opt_face_weights = _area_stratified_sample(
        face_weights, int(sample_limit)
    )
    opt_points = points[point_sample]
    opt_centers = centers[face_sample]
    opt_normals = normals[face_sample]
    root_pw = np.sqrt(opt_point_weights)
    root_fw = np.sqrt(opt_face_weights)
    best: PrimitiveFit | None = None

    for initial_axis in _initial_axes(
        opt_points,
        opt_normals,
        opt_point_weights,
        opt_face_weights,
    ):
        initial = _cone_initial(
            opt_points, opt_point_weights, initial_axis, counters
        )
        if initial is None:
            continue
        initial_axis, initial_apex, initial_slope = initial
        x0 = np.r_[initial_axis, initial_apex, math.log(initial_slope)]

        def objective(value: np.ndarray) -> np.ndarray:
            raw_axis = value[:3]
            axis = raw_axis / max(float(np.linalg.norm(raw_axis)), 1.0e-15)
            apex = value[3:6]
            slope = math.exp(float(np.clip(value[6], -4.05, 4.05)))
            delta = opt_points - apex
            axial = delta @ axis
            radial_vec = delta - axial[:, None] * axis
            radial = np.linalg.norm(radial_vec, axis=1)
            center_delta = opt_centers - apex
            center_axial = center_delta @ axis
            center_radial = center_delta - center_axial[:, None] * axis
            center_radial /= np.maximum(
                np.linalg.norm(center_radial, axis=1)[:, None], 1.0e-15
            )
            predicted = center_radial - slope * axis
            predicted /= np.linalg.norm(predicted, axis=1)[:, None]
            alignment = 1.0 - np.abs(np.einsum("ij,ij->i", opt_normals, predicted))
            behind = np.minimum(axial, 0.0)
            return np.r_[
                root_pw * (radial - slope * axial) / scale,
                root_pw * behind / scale,
                0.25 * root_fw * alignment,
            ]

        result = least_squares(
            objective,
            x0,
            loss="soft_l1",
            f_scale=0.1,
            max_nfev=140,
        )
        if counters is not None:
            counters.increment("least_squares_total_nfev", int(result.nfev))
        axis = result.x[:3]
        axis /= max(float(np.linalg.norm(axis)), 1.0e-15)
        apex = result.x[3:6]
        slope = math.exp(float(np.clip(result.x[6], -4.05, 4.05)))
        delta = points - apex
        axial = delta @ axis
        radial_vec = delta - axial[:, None] * axis
        residuals = np.abs(np.linalg.norm(radial_vec, axis=1) - slope * axial)
        center_delta = centers - apex
        center_axial = center_delta @ axis
        center_radial = center_delta - center_axial[:, None] * axis
        center_radial /= np.maximum(
            np.linalg.norm(center_radial, axis=1)[:, None], 1.0e-15
        )
        predicted = center_radial - slope * axis
        errors = _normal_errors(normals, predicted)
        fit = _fit_metrics(
            surface_type="cone",
            parameters={
                "apex": apex.tolist(),
                "axis": axis.tolist(),
                "slope": slope,
                "half_angle_deg": math.degrees(math.atan(slope)),
            },
            residuals=residuals,
            residual_weights=weights,
            normal_errors=errors,
            face_weights=face_weights,
            bbox_diagonal=mesh.bbox_diagonal,
            parameter_count=PRIMITIVE_EFFECTIVE_DOF["cone"],
        )
        if best is None or (fit.bic, fit.rms_normalized) < (
            best.bic,
            best.rms_normalized,
        ):
            best = fit
    if best is None:
        # An almost cylindrical sample has no stable finite cone apex.
        cylinder = fit_cylinder(
            mesh, face_ids, sample_limit=sample_limit, counters=counters
        )
        return PrimitiveFit(
            "cone",
            {"fit_status": "unstable_apex"},
            float("inf"),
            float("inf"),
            180.0,
            180.0,
            float("inf"),
            cylinder.sample_count,
        )
    return best


def fit_best_primitive(
    mesh: TriangleMesh,
    face_ids: Iterable[int],
    *,
    sample_limit: int = 512,
    counters: OperationCounters | None = None,
) -> PrimitiveFit:
    """Return the minimum-BIC area-weighted plane/cylinder/cone fit."""

    ids = tuple(sorted({int(face) for face in face_ids}))
    candidates = (
        fit_plane(mesh, ids, counters=counters),
        fit_cylinder(mesh, ids, sample_limit=sample_limit, counters=counters),
        fit_cone(mesh, ids, sample_limit=sample_limit, counters=counters),
    )
    return min(
        candidates,
        key=lambda fit: (
            fit.bic,
            {"plane": 0, "cylinder": 1, "cone": 2}[fit.surface_type],
        ),
    )



@dataclass(frozen=True)
class Segmentation:
    face_patch_ids: np.ndarray
    patch_faces: tuple[tuple[int, ...], ...]
    fits: tuple[PrimitiveFit, ...]
    initial_patch_count: int
    invalid_initial_patch_count: int
    post_split_patch_count: int
    superface_count: int = 0
    face_superface_ids: np.ndarray | None = None
    hierarchy: tuple[dict[str, Any], ...] = ()
    operation_counters: dict[str, int] | None = None


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        keep, remove = sorted((left_root, right_root))
        self.parent[remove] = keep


def _initial_regions(
    mesh: TriangleMesh, config: GeometryConfig
) -> dict[int, set[int]]:
    disjoint = _DisjointSet(mesh.n_faces)
    for _, incidences in mesh.edge_faces.items():
        if len(incidences) != 2:
            continue
        face_a, local_a = incidences[0][0], incidences[0][1]
        face_b = incidences[1][0]
        angle = float(mesh.face_dihedral_deg[face_a, local_a])
        if angle <= config.seed_dihedral_deg:
            disjoint.union(face_a, face_b)
    regions: dict[int, set[int]] = {}
    for face in range(mesh.n_faces):
        regions.setdefault(disjoint.find(face), set()).add(face)
    return {
        index: set(faces)
        for index, (_, faces) in enumerate(
            sorted(regions.items(), key=lambda item: min(item[1]))
        )
    }


def _fit_for_segmentation(
    mesh: TriangleMesh,
    faces: tuple[int, ...],
    cache: dict[Any, PrimitiveFit],
    config: GeometryConfig,
    counters: OperationCounters,
    *,
    statistics: RegionStatistics | None = None,
    exact: bool = False,
) -> PrimitiveFit:
    key = (
        mesh.sha256,
        faces,
        "exact" if exact else "cascade",
        config.proxy_fit_samples,
        config.exact_fit_samples,
    )
    if key not in cache:
        counters.increment("primitive_fit_cache_misses")
        cache[key] = _compute_segmentation_fit(
            mesh,
            faces,
            config,
            counters,
            statistics=statistics,
            exact=exact,
        )
    else:
        counters.increment("primitive_fit_cache_hits")
    return cache[key]


def _compute_segmentation_fit(
    mesh: TriangleMesh,
    faces: tuple[int, ...],
    config: GeometryConfig,
    counters: OperationCounters,
    *,
    statistics: RegionStatistics | None = None,
    exact: bool = False,
) -> PrimitiveFit:
    """Coarse-to-fine primitive cascade used by segmentation.

    The O(1) plane proxy handles the common coplanar merge.  Curved nonlinear
    fitting is delayed until the proxy has rejected a plane and region normal
    statistics provide curved evidence.  Exact fitting is reserved for final
    publication or near-threshold candidates.
    """

    counters.increment("cheap_fit_count")
    statistics = statistics or RegionStatistics.from_faces(
        mesh, faces, sample_limit=config.proxy_fit_samples
    )
    proxy = statistics.plane_proxy(mesh.bbox_diagonal)
    proxy_fit = PrimitiveFit(
        "plane",
        {"point": proxy.point.tolist(), "normal": proxy.normal.tolist(), "proxy": True},
        proxy.rms_normalized * mesh.bbox_diagonal,
        proxy.rms_normalized,
        proxy.normal_p95_deg,
        proxy.normal_p95_deg,
        float(proxy.rms_normalized + math.radians(proxy.normal_p95_deg)),
        min(2 * len(faces), 2 * config.proxy_fit_samples),
    )
    margin = 1.0 - config.plane_accept_margin
    confidently_planar = (
        proxy.rms_normalized <= margin * config.rms_bbox
        and proxy.normal_p95_deg <= margin * config.normal_p95_deg
    )
    if confidently_planar and not exact:
        return proxy_fit

    if not exact:
        curved_type = _classify_curved_primitive(mesh, statistics)
        return PrimitiveFit(
            curved_type,
            {"proxy": True, "classifier": curved_type},
            0.5 * config.rms_bbox * mesh.bbox_diagonal,
            0.5 * config.rms_bbox,
            0.5 * config.normal_p95_deg,
            0.5 * config.normal_p95_deg,
            proxy_fit.bic - max(1.0, abs(proxy_fit.bic) * 0.05),
            min(2 * len(faces), 2 * config.proxy_fit_samples),
        )

    plane_faces = faces if exact else statistics.sample_faces
    plane = fit_plane(mesh, plane_faces, counters=counters)
    if plane.is_valid(config):
        return plane
    # Tiny regions cannot determine a curved primitive.  Retaining their plane
    # result causes the caller to split further instead of launching unstable
    # optimization.
    if (
        len(faces) < config.min_curved_fit_faces
        or statistics.normal_variation < config.curved_evidence_threshold
    ):
        return plane

    curved_type = _classify_curved_primitive(mesh, statistics)
    fit_faces = faces if exact else statistics.sample_faces
    sample_limit = config.exact_fit_samples if exact else config.proxy_fit_samples
    if curved_type == "cone":
        curved = fit_cone(
            mesh, fit_faces, sample_limit=sample_limit, counters=counters
        )
        # A failed/unstable cone gets one cylinder alternative; the two are not
        # fitted unconditionally.
        if not np.isfinite(curved.bic):
            curved = fit_cylinder(
                mesh, fit_faces, sample_limit=sample_limit, counters=counters
            )
    else:
        curved = fit_cylinder(
            mesh, fit_faces, sample_limit=sample_limit, counters=counters
        )
    return min((plane, curved), key=lambda fit: (fit.bic, fit.surface_type))


def _classify_curved_primitive(
    mesh: TriangleMesh, statistics: RegionStatistics
) -> str:
    """Cheap deterministic cylinder/cone plausibility classifier."""

    ids = np.asarray(statistics.sample_faces, dtype=np.int64)
    centers = mesh.face_centers[ids]
    if len(centers) < 4:
        return "cylinder"
    centered = centers - np.mean(centers, axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    axial = centered @ axis
    radial = np.linalg.norm(centered - axial[:, None] * axis, axis=1)
    if np.std(axial) <= 1.0e-15 or np.std(radial) <= 1.0e-15:
        return "cylinder"
    correlation = abs(float(np.corrcoef(axial, radial)[0, 1]))
    return "cone" if np.isfinite(correlation) and correlation >= 0.45 else "cylinder"


def _validity_controlled_merge(
    mesh: TriangleMesh,
    initial_regions: Iterable[Iterable[int]],
    config: GeometryConfig,
    fit_cache: dict[Any, PrimitiveFit],
    *,
    counters: OperationCounters | None = None,
) -> tuple[dict[int, set[int]], tuple[dict[str, Any], ...]]:
    """Merge on a single-scan RAG using a versioned local-update heap."""

    counters = counters or OperationCounters()
    rag = RegionAdjacencyGraph(mesh, initial_regions, counters=counters)
    queue = VersionedMergeQueue(counters)
    hierarchy: list[dict[str, Any]] = []

    def enqueue(left: int, right: int) -> None:
        pair = tuple(sorted((left, right)))
        boundary = rag.boundaries.get(pair)
        if boundary is None:
            return
        counters.increment("RAG_candidate_count")
        if boundary.dihedral_max >= config.mandatory_sharp_deg:
            return
        left_node, right_node = rag.nodes[pair[0]], rag.nodes[pair[1]]
        left_proxy = left_node.statistics.plane_proxy(mesh.bbox_diagonal)
        right_proxy = right_node.statistics.plane_proxy(mesh.bbox_diagonal)
        left_planar = (
            left_proxy.rms_normalized <= config.rms_bbox
            and left_proxy.normal_p95_deg <= config.normal_p95_deg
        )
        right_planar = (
            right_proxy.rms_normalized <= config.rms_bbox
            and right_proxy.normal_p95_deg <= config.normal_p95_deg
        )
        if left_planar != right_planar:
            planar_node = left_node if left_planar else right_node
            total_area = max(float(np.sum(mesh.face_areas)), 1.0e-30)
            if (
                planar_node.statistics.area / total_area
                >= config.established_planar_area_fraction
            ):
                return
        if boundary.mean_dihedral > max(
            config.seed_dihedral_deg, config.normal_p95_deg
        ):
            return
        statistics = left_node.statistics.merged(
            right_node.statistics, sample_limit=config.proxy_fit_samples
        )
        combined = tuple(sorted(left_node.faces | right_node.faces))
        fit = _fit_for_segmentation(
            mesh,
            combined,
            fit_cache,
            config,
            counters,
            statistics=statistics,
            exact=False,
        )
        if not fit.is_valid(config):
            return
        objective = max(
            fit.rms_normalized / max(config.rms_bbox, 1.0e-30),
            fit.normal_p95_deg / max(config.normal_p95_deg, 1.0e-30),
        )
        queue.push(
            objective,
            pair[0],
            pair[1],
            left_node.version,
            right_node.version,
        )

    for left, right in sorted(rag.boundaries):
        enqueue(left, right)
    while queue:
        objective, left, right, left_version, right_version, _ = queue.pop()
        if left not in rag.nodes or right not in rag.nodes:
            counters.increment("RAG_stale_entries")
            continue
        if (
            rag.nodes[left].version != left_version
            or rag.nodes[right].version != right_version
            or not rag.adjacent(left, right)
        ):
            counters.increment("RAG_stale_entries")
            continue
        left_min, right_min = min(rag.nodes[left].faces), min(rag.nodes[right].faces)
        keep, affected = rag.merge(left, right)
        hierarchy.append(
            {
                "left_min_face": left_min,
                "right_min_face": right_min,
                "objective_threshold": float(objective),
                "result_min_face": min(rag.nodes[keep].faces),
            }
        )
        for neighbor in affected:
            enqueue(keep, neighbor)
    return {key: set(node.faces) for key, node in rag.nodes.items()}, tuple(hierarchy)


def _split_invalid_region(
    mesh: TriangleMesh,
    faces: Iterable[int],
    config: GeometryConfig,
    fit_cache: dict[Any, PrimitiveFit],
    superfaces: Superfaces,
    counters: OperationCounters,
) -> list[set[int]]:
    """Rebuild an invalid coarse region from existing physical superfaces."""

    face_set = {int(face) for face in faces}
    seeds = [
        set(group) & face_set
        for group in superfaces.faces
        if set(group) & face_set
    ]
    seeds = [seed for seed in seeds if seed]
    # No fitting or private RAG is performed here.  All returned superfaces
    # enter the one global hierarchy built by ``segment_geometry``.
    return sorted(seeds, key=lambda region: min(region))


def _connected_bisect(
    mesh: TriangleMesh, faces: set[int]
) -> tuple[set[int], set[int]]:
    target = max(1, len(faces) // 2)
    first: set[int] = set()
    queue = [min(faces)]
    while queue and len(first) < target:
        face = queue.pop(0)
        if face in first or face not in faces:
            continue
        first.add(face)
        queue.extend(
            sorted(
                int(value)
                for value in mesh.face_neighbors[face]
                if int(value) >= 0 and int(value) in faces and int(value) not in first
            )
        )
    second = faces - first
    if not second:
        ordered = sorted(faces)
        first, second = set(ordered[:target]), set(ordered[target:])
    return first, second


def _coalesce_invalid_final_regions(
    mesh: TriangleMesh,
    regions: dict[int, set[int]],
    config: GeometryConfig,
    fit_cache: dict[Any, PrimitiveFit],
    counters: OperationCounters,
) -> dict[int, set[int]]:
    """Repair only tiny invalid leftovers using one final adjacency scan."""

    face_to_region = np.full(mesh.n_faces, -1, dtype=np.int64)
    for region_id, faces in regions.items():
        face_to_region[list(faces)] = region_id
    adjacency: dict[int, set[int]] = {region_id: set() for region_id in regions}
    counters.increment("full_mesh_edge_scans")
    for incidences in mesh.edge_faces.values():
        if len(incidences) != 2:
            continue
        left = int(face_to_region[int(incidences[0][0])])
        right = int(face_to_region[int(incidences[1][0])])
        if left != right:
            adjacency[left].add(right)
            adjacency[right].add(left)
    repaired = {key: set(value) for key, value in regions.items()}
    for region_id in sorted(list(repaired), key=lambda key: min(repaired[key])):
        if region_id not in repaired:
            continue
        faces = tuple(sorted(repaired[region_id]))
        fit = _fit_for_segmentation(
            mesh, faces, fit_cache, config, counters, exact=True
        )
        if fit.is_valid(config):
            continue
        live_neighbors = sorted(
            (value for value in adjacency[region_id] if value in repaired),
            key=lambda key: (-len(repaired[key]), min(repaired[key])),
        )
        neighbor_fits = [
            (
                neighbor,
                _fit_for_segmentation(
                    mesh,
                    tuple(sorted(repaired[neighbor])),
                    fit_cache,
                    config,
                    counters,
                    exact=True,
                ),
            )
            for neighbor in live_neighbors
        ]
        curved_neighbors = [
            item
            for item in neighbor_fits
            if item[1].is_valid(config)
            and item[1].surface_type in {"cylinder", "cone"}
        ]
        accepted_neighbor = (
            curved_neighbors[0][0]
            if curved_neighbors
            else live_neighbors[0]
            if live_neighbors
            else None
        )
        if accepted_neighbor is not None:
            combined = tuple(
                sorted(repaired[region_id] | repaired[accepted_neighbor])
            )
            neighbor_fit = next(
                value for neighbor, value in neighbor_fits
                if neighbor == accepted_neighbor
            )
            combined_fit = (
                _fit_for_segmentation(
                    mesh, combined, fit_cache, config, counters, exact=True
                )
                if neighbor_fit.surface_type in {"cylinder", "cone"}
                else fit_plane(mesh, combined, counters=counters)
            )
            if not combined_fit.is_valid(config):
                accepted_neighbor = None
        if accepted_neighbor is not None:
            keep, remove = sorted((region_id, accepted_neighbor))
            repaired[keep].update(repaired.pop(remove))
            for neighbor in adjacency.get(remove, set()):
                adjacency.setdefault(keep, set()).add(neighbor)
                adjacency.setdefault(neighbor, set()).discard(remove)
                adjacency[neighbor].add(keep)
        else:
            # Keep an unsupported local cell intact.  Final publication marks
            # it as an exact mesh-backed freeform primitive instead of
            # resolution-dependent recursive triangle splitting.
            continue
    return repaired


def segment_geometry(
    mesh: TriangleMesh,
    config: GeometryConfig | str = "balanced",
    *,
    fit_cache: dict[Any, PrimitiveFit] | None = None,
    counters: OperationCounters | None = None,
    superfaces: Superfaces | None = None,
) -> Segmentation:
    """Over-segment and deterministically merge primitive-compatible regions."""

    config = resolve_config(config)
    if fit_cache is None:
        fit_cache = {}
    counters = counters or OperationCounters()
    if superfaces is None:
        superfaces = build_superfaces(
            mesh,
            SuperfaceConfig(
                target_area_fraction=config.superface_target_area_fraction,
                max_area_fraction=config.superface_max_area_fraction,
                max_diameter_fraction=config.superface_max_diameter_fraction,
                mandatory_sharp_deg=config.mandatory_sharp_deg,
            ),
            counters=counters,
        )
    coarse_regions = _initial_regions(mesh, config)
    initial_count = len(coarse_regions)
    counters.set("initial_region_count", initial_count)
    invalid_initial_count = 0
    valid_seeds: list[set[int]] = []
    for faces in sorted(coarse_regions.values(), key=lambda region: min(region)):
        ordered_faces = tuple(sorted(faces))
        # Plane-first coarse validation deliberately does not launch nonlinear
        # fitting.  Non-planar coarse components are decomposed into the
        # already-built superfaces and reconsidered by the single hierarchy.
        fit = fit_plane(mesh, ordered_faces, counters=counters)
        if fit.is_valid(config):
            valid_seeds.append(set(faces))
        else:
            invalid_initial_count += 1
            valid_seeds.extend(
                _split_invalid_region(
                    mesh, faces, config, fit_cache, superfaces, counters
                )
            )
    counters.set("invalid_region_count", invalid_initial_count)
    post_split_count = len(valid_seeds)
    regions, hierarchy = _validity_controlled_merge(
        mesh,
        valid_seeds,
        config,
        fit_cache,
        counters=counters,
    )
    regions = _coalesce_invalid_final_regions(
        mesh, regions, config, fit_cache, counters
    )

    ordered_regions = sorted(regions.values(), key=lambda faces: min(faces))
    labels = np.empty(mesh.n_faces, dtype=np.int64)
    patch_faces: list[tuple[int, ...]] = []
    fits: list[PrimitiveFit] = []
    for patch_id, region in enumerate(ordered_regions):
        ordered_faces = tuple(sorted(region))
        labels[list(ordered_faces)] = patch_id
        patch_faces.append(ordered_faces)
        final_fit = _fit_for_segmentation(
            mesh, ordered_faces, fit_cache, config, counters, exact=True
        )
        if not final_fit.is_valid(config):
            final_fit = PrimitiveFit(
                "freeform",
                {
                    "representation": "exact_mesh_faces",
                    "face_count": len(ordered_faces),
                },
                0.0,
                0.0,
                0.0,
                0.0,
                final_fit.bic,
                final_fit.sample_count,
            )
        fits.append(final_fit)
    return Segmentation(
        face_patch_ids=labels,
        patch_faces=tuple(patch_faces),
        fits=tuple(fits),
        initial_patch_count=initial_count,
        invalid_initial_patch_count=invalid_initial_count,
        post_split_patch_count=post_split_count,
        superface_count=len(superfaces.faces),
        face_superface_ids=superfaces.face_superface_ids.copy(),
        hierarchy=hierarchy,
        operation_counters=counters.to_dict(),
    )


def resolve_config(config: GeometryConfig | str | dict[str, Any]) -> GeometryConfig:
    if isinstance(config, GeometryConfig):
        return config
    if isinstance(config, str):
        try:
            return PRESETS[config]
        except KeyError as exc:
            raise ValueError(
                f"unknown geometry preset {config!r}; choose {sorted(PRESETS)}"
            ) from exc
    required = {"name", "seed_dihedral_deg", "rms_bbox", "normal_p95_deg"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"geometry config missing {sorted(missing)}")
    defaults = GeometryConfig(
        str(config["name"]),
        float(config["seed_dihedral_deg"]),
        float(config["rms_bbox"]),
        float(config["normal_p95_deg"]),
    )
    values = asdict(defaults)
    values.update({key: value for key, value in config.items() if key in values})
    integer_fields = {
        "proxy_fit_samples", "exact_fit_samples", "min_curved_fit_faces"
    }
    for key in values:
        if key == "name":
            values[key] = str(values[key])
        elif key in integer_fields:
            values[key] = int(values[key])
        else:
            values[key] = float(values[key])
    return GeometryConfig(**values)


def boundary_edges(
    mesh: TriangleMesh,
    face_patch_ids: np.ndarray,
    *,
    counters: OperationCounters | None = None,
) -> dict[tuple[int, int], list[Edge]]:
    mesh.assert_face_array(face_patch_ids, name="face_patch_ids")
    if counters is not None:
        counters.increment("full_mesh_edge_scans")
    grouped: dict[tuple[int, int], list[Edge]] = {}
    for edge, incidences in mesh.edge_faces.items():
        if len(incidences) != 2:
            continue
        patch_a = int(face_patch_ids[incidences[0][0]])
        patch_b = int(face_patch_ids[incidences[1][0]])
        if patch_a == patch_b:
            continue
        pair = (patch_a, patch_b) if patch_a < patch_b else (patch_b, patch_a)
        grouped.setdefault(pair, []).append(edge)
    return {pair: sorted(edges) for pair, edges in sorted(grouped.items())}


def _trace_edge_group(edges: Iterable[Edge]) -> list[tuple[list[int], list[Edge], bool]]:
    remaining = {canonical_edge(*edge) for edge in edges}
    adjacency: dict[int, set[int]] = {}
    for u, v in remaining:
        adjacency.setdefault(u, set()).add(v)
        adjacency.setdefault(v, set()).add(u)
    paths: list[tuple[list[int], list[Edge], bool]] = []

    def walk(start: int, neighbor: int) -> tuple[list[int], list[Edge], bool]:
        vertices = [start, neighbor]
        edge_path = [canonical_edge(start, neighbor)]
        remaining.remove(edge_path[-1])
        current = neighbor
        while len(adjacency[current]) == 2:
            choices = [
                candidate
                for candidate in sorted(adjacency[current])
                if canonical_edge(current, candidate) in remaining
            ]
            if not choices:
                break
            following = choices[0]
            next_edge = canonical_edge(current, following)
            remaining.remove(next_edge)
            edge_path.append(next_edge)
            vertices.append(following)
            current = following
            if current == start:
                break
        return vertices, edge_path, vertices[-1] == vertices[0]

    for start in sorted(vertex for vertex in adjacency if len(adjacency[vertex]) != 2):
        for neighbor in sorted(adjacency[start]):
            if canonical_edge(start, neighbor) in remaining:
                paths.append(walk(start, neighbor))
    while remaining:
        first = min(remaining)
        start = min(first)
        neighbor = first[1] if first[0] == start else first[0]
        path = walk(start, neighbor)
        if not path[2]:
            raise RuntimeError("degree-two boundary component did not close")
        paths.append(path)
    return paths


def _fit_margin(fit: PrimitiveFit, config: GeometryConfig) -> float:
    return float(
        np.clip(
            min(
                1.0 - fit.rms_normalized / max(config.rms_bbox, 1.0e-30),
                1.0 - fit.normal_p95_deg / max(config.normal_p95_deg, 1.0e-30),
            ),
            0.0,
            1.0,
        )
    )


def _region_pair_boundary_evidence(
    mesh: TriangleMesh,
    patch_pair: tuple[int, int],
    edges: Iterable[Edge],
    fits: tuple[PrimitiveFit, ...],
    stability: Mapping[Edge, float],
    config: GeometryConfig,
) -> dict[str, Any]:
    edge_list = tuple(edges)
    angles: list[float] = []
    length = 0.0
    for edge in edge_list:
        incidences = mesh.edge_faces[edge]
        first, local = int(incidences[0][0]), int(incidences[0][1])
        angles.append(float(mesh.face_dihedral_deg[first, local]))
        length += float(np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]]))
    mean_angle = float(np.mean(angles)) if angles else 0.0
    max_angle = max(angles, default=0.0)
    persistence = float(np.mean([stability.get(edge, 0.0) for edge in edge_list]))
    transition = fits[patch_pair[0]].surface_type != fits[patch_pair[1]].surface_type
    score = float(
        np.clip(
            0.40 * mean_angle / max(config.seed_dihedral_deg, 1.0e-12)
            + 0.20 * length / max(mesh.bbox_diagonal, 1.0e-30)
            + 0.20 * float(transition)
            + 0.20 * persistence,
            0.0,
            1.0,
        )
    )
    mandatory = bool(max_angle >= config.mandatory_sharp_deg)
    return {
        "patch_pair": list(patch_pair),
        "edge_count": len(edge_list),
        "length": length,
        "mean_dihedral_deg": mean_angle,
        "max_dihedral_deg": max_angle,
        "primitive_transition": transition,
        "persistence": persistence,
        "utility": score,
        "classification": (
            "mandatory"
            if mandatory
            else "optional"
            if score >= config.boundary_optional_score
            else "rejected"
        ),
    }


def _arc_boundary_evidence_v2(
    mesh: TriangleMesh,
    patch_pair: tuple[int, int],
    edges: Iterable[Edge],
    fits: tuple[PrimitiveFit, ...],
    stability: Mapping[Edge, float],
    config: GeometryConfig,
) -> dict[str, Any]:
    """Measure evidence on one traced arc, never on its whole patch pair.

    The legacy extractor intentionally remains available through
    ``arc_evidence_mode="patch-pair-v1"``.  The joint weak-layout pipeline uses
    this v2 path so an isolated sharp mesh edge cannot promote disconnected
    arcs that merely separate the same two fitted patches.
    """

    edge_list = tuple(edges)
    angles: list[float] = []
    lengths: list[float] = []
    persistences: list[float] = []
    for edge in edge_list:
        incidences = mesh.edge_faces[edge]
        first, local = int(incidences[0][0]), int(incidences[0][1])
        angles.append(float(mesh.face_dihedral_deg[first, local]))
        lengths.append(
            float(np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]]))
        )
        persistences.append(float(stability.get(edge, 0.0)))
    length_values = np.asarray(lengths, dtype=np.float64)
    angle_values = np.asarray(angles, dtype=np.float64)
    persistence_values = np.asarray(persistences, dtype=np.float64)
    total_length = float(length_values.sum())
    if total_length > 0.0:
        mean_angle = float(np.average(angle_values, weights=length_values))
        p90_angle = _weighted_quantile(angle_values, length_values, 0.90)
        sharp_fraction = float(
            length_values[angle_values >= config.mandatory_sharp_deg].sum()
            / total_length
        )
        persistence = float(np.average(persistence_values, weights=length_values))
    else:
        mean_angle = p90_angle = sharp_fraction = persistence = 0.0
    normalized_length = total_length / max(mesh.bbox_diagonal, 1.0e-30)
    if len(fits) != 2:
        raise ValueError("per-arc evidence requires exactly two adjacent patch fits")
    transition = fits[0].surface_type != fits[1].surface_type
    geometry_quality = float(
        np.clip(
            0.40 * mean_angle / max(config.seed_dihedral_deg, 1.0e-12)
            + 0.20 * p90_angle / max(config.mandatory_sharp_deg, 1.0e-12)
            + 0.15 * min(normalized_length / 0.10, 1.0)
            + 0.10 * float(transition)
            + 0.15 * persistence,
            0.0,
            1.0,
        )
    )
    # Mandatory means sustained, persistent, macroscopic sharpness.  A single
    # maximum angle is deliberately absent from this decision.
    mandatory = bool(
        p90_angle >= config.mandatory_sharp_deg
        and sharp_fraction >= 0.60
        and persistence >= (2.0 / 3.0)
        and normalized_length >= 0.01
    )
    return {
        "patch_pair": list(patch_pair),
        "edge_count": len(edge_list),
        "length": total_length,
        "normalized_length": normalized_length,
        "length_weighted_mean_dihedral_deg": mean_angle,
        "length_weighted_p90_dihedral_deg": p90_angle,
        "sharp_length_fraction": sharp_fraction,
        "primitive_transition": transition,
        "persistence": persistence,
        "utility": geometry_quality,
        "classification": (
            "mandatory"
            if mandatory
            else "optional"
            if geometry_quality >= config.boundary_optional_score
            else "rejected"
        ),
        "mandatory_rule": (
            "sustained_sharp_and_cross_preset_stable"
            if mandatory
            else None
        ),
    }


def _adaptive_geometry_candidate_budget(
    arcs: list[dict[str, Any]],
    region_count: int,
    config: GeometryConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Keep every mandatory arc, then utility-ranked optional endpoint cover."""

    mandatory = [arc for arc in arcs if arc.get("constraint") == "hard_mandatory"]
    optional = [arc for arc in arcs if arc.get("constraint") != "hard_mandatory"]
    degrees: dict[int, int] = {}
    for arc in arcs:
        vertices = arc["mesh_vertices"]
        for vertex in {int(vertices[0]), int(vertices[-1])}:
            degrees[vertex] = degrees.get(vertex, 0) + 1
    semantic_nodes = {vertex for vertex, degree in degrees.items() if degree != 2}
    optional_budget = int(
        math.ceil(
            config.optional_arcs_per_region * region_count
            + config.optional_arcs_per_semantic_node * len(semantic_nodes)
            + math.sqrt(max(region_count, 1))
        )
    )
    if len(optional) <= optional_budget:
        return arcs, [], {
            "mandatory_arc_count": len(mandatory),
            "optional_budget": optional_budget,
            "applied": False,
        }
    ordered = sorted(
        optional,
        key=lambda arc: (
            float(arc["evidence"]["region_pair_boundary"]["utility"]),
            float(arc["confidence"]),
            float(arc["length"]),
            str(arc["arc_id"]),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    covered = {
        int(vertex)
        for arc in mandatory
        for vertex in (arc["mesh_vertices"][0], arc["mesh_vertices"][-1])
    }
    # Coverage pass precedes pure utility fill.
    for arc in ordered:
        endpoints = {int(arc["mesh_vertices"][0]), int(arc["mesh_vertices"][-1])}
        if len(kept) < optional_budget and endpoints & (semantic_nodes - covered):
            kept.append(arc)
            covered.update(endpoints)
    for arc in ordered:
        if len(kept) >= optional_budget:
            break
        if arc not in kept:
            kept.append(arc)
    kept_ids = {str(arc["arc_id"]) for arc in mandatory + kept}
    rejected = [
        {"arc_id": arc["arc_id"], "reason": "adaptive_optional_candidate_budget"}
        for arc in optional
        if str(arc["arc_id"]) not in kept_ids
    ]
    result = [arc for arc in arcs if str(arc["arc_id"]) in kept_ids]
    return result, rejected, {
        "mandatory_arc_count": len(mandatory),
        "optional_budget": optional_budget,
        "semantic_node_count": len(semantic_nodes),
        "applied": True,
    }


def extract_geometry_graph(
    mesh: TriangleMesh,
    config: GeometryConfig | str | dict[str, Any] = "balanced",
    *,
    compute_stability: bool = True,
    geometry_mode: str = "fast",
    fit_cache: dict[Any, PrimitiveFit] | None = None,
    segmentation_cache: dict[Any, Segmentation] | None = None,
    counters: OperationCounters | None = None,
    cache_dir: str | Path | None = None,
    code_version: str = "working-tree",
    arc_evidence_mode: str = "patch-pair-v1",
) -> dict[str, Any]:
    """Extract a versioned geometry Structural Graph from a validated mesh."""

    extraction_started = time.perf_counter()
    chosen = resolve_config(config)
    if geometry_mode not in {"fast", "audit"}:
        raise ValueError("geometry_mode must be 'fast' or 'audit'")
    if arc_evidence_mode not in {"patch-pair-v1", "per-arc-v2"}:
        raise ValueError(
            "arc_evidence_mode must be 'patch-pair-v1' or 'per-arc-v2'"
        )
    counters = counters or OperationCounters()
    persistent = PersistentCache(cache_dir) if cache_dir is not None else None
    if fit_cache is None:
        fit_cache = {}
    if segmentation_cache is None:
        segmentation_cache = {}
    initial_fit_keys = set(fit_cache)
    segmentation_elapsed: dict[str, float] = {}
    superface_config = SuperfaceConfig(
        target_area_fraction=chosen.superface_target_area_fraction,
        max_area_fraction=chosen.superface_max_area_fraction,
        max_diameter_fraction=chosen.superface_max_diameter_fraction,
        mandatory_sharp_deg=chosen.mandatory_sharp_deg,
    )
    superface_cache_key = cache_key(
        "superfaces",
        mesh_sha256=mesh.sha256,
        config=superface_config,
        code_version=code_version,
    )
    shared_superfaces = (
        persistent.get("superfaces", superface_cache_key)
        if persistent is not None
        else None
    )
    if not isinstance(shared_superfaces, Superfaces):
        shared_superfaces = build_superfaces(
            mesh, superface_config, counters=counters
        )
        if persistent is not None:
            persistent.put("superfaces", superface_cache_key, shared_superfaces)
    else:
        counters.set("superface_count", len(shared_superfaces.faces))

    def cached_segmentation(item: GeometryConfig) -> Segmentation:
        key = (
            mesh.sha256,
            item.name,
            item.seed_dihedral_deg,
            item.rms_bbox,
            item.normal_p95_deg,
            geometry_mode,
        )
        if key not in segmentation_cache:
            started = time.perf_counter()
            persistent_key = cache_key(
                "geometry_segmentation",
                mesh_sha256=mesh.sha256,
                config={"geometry": asdict(item), "mode": geometry_mode},
                code_version=code_version,
            )
            restored = (
                persistent.get("segmentations", persistent_key)
                if persistent is not None
                else None
            )
            if isinstance(restored, Segmentation):
                segmentation_cache[key] = restored
            else:
                segmentation_cache[key] = segment_geometry(
                    mesh,
                    item,
                    fit_cache=fit_cache,
                    counters=counters,
                    superfaces=shared_superfaces,
                )
                if persistent is not None:
                    persistent.put(
                        "segmentations", persistent_key, segmentation_cache[key]
                    )
            segmentation_elapsed[item.name] = time.perf_counter() - started
        else:
            segmentation_elapsed[item.name] = 0.0
        return segmentation_cache[key]

    segmentations: dict[str, Segmentation] = {}
    if compute_stability and geometry_mode == "audit":
        for preset in PRESET_CONFIGS:
            segmentations[preset.name] = cached_segmentation(preset)
    if chosen.name not in segmentations:
        segmentations[chosen.name] = cached_segmentation(chosen)
    selected = segmentations[chosen.name]

    boundary_started = time.perf_counter()
    boundary_sets: dict[str, set[Edge]] = {}
    for name, segmentation in segmentations.items():
        grouped = boundary_edges(
            mesh, segmentation.face_patch_ids, counters=counters
        )
        boundary_sets[name] = {edge for edges in grouped.values() for edge in edges}
    all_boundary_edges = set().union(*boundary_sets.values()) if boundary_sets else set()
    stability = {
        edge: sum(edge in edges for edges in boundary_sets.values()) / len(boundary_sets)
        for edge in all_boundary_edges
    }
    if geometry_mode == "fast":
        # A single hierarchy replaces three full preset runs.  Boundary
        # persistence is approximated by the normalized disappearance
        # threshold (local dihedral salience) of the hierarchy cut.
        for edge in all_boundary_edges:
            incidences = mesh.edge_faces[edge]
            first, local = int(incidences[0][0]), int(incidences[0][1])
            angle = float(mesh.face_dihedral_deg[first, local])
            stability[edge] = float(
                np.clip(angle / max(chosen.seed_dihedral_deg, 1.0e-12), 0.0, 1.0)
            )
    boundary_elapsed = time.perf_counter() - boundary_started

    patches: list[dict[str, Any]] = []
    for patch_id, (faces, fit) in enumerate(
        zip(selected.patch_faces, selected.fits, strict=True)
    ):
        patches.append(
            {
                "patch_id": patch_id,
                "face_ids": list(faces),
                "area": float(np.sum(mesh.face_areas[list(faces)])),
                "surface_type": fit.surface_type,
                "fit": fit.to_json(),
                "valid": fit.is_valid(chosen),
            }
        )

    arc_started = time.perf_counter()
    arcs: list[dict[str, Any]] = []
    rejected_boundaries: list[dict[str, Any]] = []
    grouped_edges = boundary_edges(
        mesh, selected.face_patch_ids, counters=counters
    )
    for patch_pair, edges in grouped_edges.items():
        counters.increment("boundary_pair_count")
        pair_evidence = (
            _region_pair_boundary_evidence(
                mesh, patch_pair, edges, selected.fits, stability, chosen
            )
            if arc_evidence_mode == "patch-pair-v1"
            else None
        )
        if (
            arc_evidence_mode == "patch-pair-v1"
            and pair_evidence is not None
            and pair_evidence["classification"] == "rejected"
        ):
            counters.increment("boundary_pairs_rejected_before_arc_tracing")
            counters.increment("boundary_edges_avoided", len(edges))
            rejected_boundaries.append(pair_evidence)
            continue
        traced = _trace_edge_group(edges)
        counters.increment("raw_arc_count", len(traced))
        for vertices, arc_edges, closed in traced:
            fits = (selected.fits[patch_pair[0]], selected.fits[patch_pair[1]])
            evidence = (
                _arc_boundary_evidence_v2(
                    mesh, patch_pair, arc_edges, fits, stability, chosen
                )
                if arc_evidence_mode == "per-arc-v2"
                else pair_evidence
            )
            if evidence is None:
                raise RuntimeError("missing legacy patch-pair evidence")
            if evidence["classification"] == "rejected":
                counters.increment("arcs_rejected_after_tracing")
                rejected_boundaries.append(
                    {
                        **evidence,
                        "stage": "per_arc_evidence_v2",
                    }
                )
                continue
            edge_stability = [float(stability.get(edge, 0.0)) for edge in arc_edges]
            fitting_margin = min(_fit_margin(fit, chosen) for fit in fits)
            boundary_stability = min(edge_stability) if edge_stability else 0.0
            confidence = min(fitting_margin, boundary_stability)
            incident_by_edge = [
                sorted(int(item[0]) for item in mesh.edge_faces[edge])
                for edge in arc_edges
            ]
            incident_faces = sorted({face for pair in incident_by_edge for face in pair})
            length = float(
                sum(
                    np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]])
                    for edge in arc_edges
                )
            )
            arc_id = f"geo-{len(arcs):06d}"
            edge_lists = [[int(u), int(v)] for u, v in arc_edges]
            vertex_list = [int(vertex) for vertex in vertices]
            arcs.append(
                {
                    "arc_id": arc_id,
                    "id": arc_id,
                    "source": "geometry",
                    "constraint": (
                        "hard_mandatory"
                        if evidence["classification"] == "mandatory"
                        else "candidate"
                    ),
                    "vertices": vertex_list,
                    "mesh_vertices": vertex_list,
                    "edges": edge_lists,
                    "mesh_edges": edge_lists,
                    "closed": bool(closed),
                    "length": length,
                    "adjacent_patches": list(patch_pair),
                    "patches": list(patch_pair),
                    "patch_surface_types": [fit.surface_type for fit in fits],
                    "incident_faces": incident_faces,
                    "edge_incident_faces": incident_by_edge,
                    "fit_error": {
                        "rms_normalized": max(fit.rms_normalized for fit in fits),
                        "normal_p95_deg": max(fit.normal_p95_deg for fit in fits),
                        "bic": sum(fit.bic for fit in fits),
                    },
                    "confidence": float(np.clip(confidence, 0.0, 1.0)),
                    "evidence": {
                        "fitting_margin": fitting_margin,
                        "boundary_stability": boundary_stability,
                        "edge_stability": edge_stability,
                        "preset_support": {
                            name: all(edge in edge_set for edge in arc_edges)
                            for name, edge_set in sorted(boundary_sets.items())
                        },
                        "region_pair_boundary": evidence,
                        "mandatory_origin": (
                            str(
                                evidence.get(
                                    "mandatory_rule", "auto_sharp_edge"
                                )
                            )
                            if evidence["classification"] == "mandatory"
                            else None
                        ),
                    },
                }
            )

    if arc_evidence_mode == "per-arc-v2":
        # Open mesh boundaries are explicit mandatory weak-layout arcs.  They
        # are unavailable in the legacy closed-mesh contract and therefore
        # only appear through the opt-in v2 API.
        open_edges = sorted(
            edge for edge, incidences in mesh.edge_faces.items()
            if len(incidences) == 1
        )
        for vertices, arc_edges, closed in _trace_edge_group(open_edges):
            patch_ids = sorted({
                int(selected.face_patch_ids[int(mesh.edge_faces[edge][0][0])])
                for edge in arc_edges
            })
            patch_fits = [selected.fits[patch] for patch in patch_ids]
            incident_by_edge = [
                [int(item[0]) for item in mesh.edge_faces[edge]]
                for edge in arc_edges
            ]
            incident_faces = sorted({face for pair in incident_by_edge for face in pair})
            length = float(sum(
                np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]])
                for edge in arc_edges
            ))
            arc_id = f"geo-{len(arcs):06d}"
            edge_lists = [[int(u), int(v)] for u, v in arc_edges]
            vertex_list = [int(vertex) for vertex in vertices]
            open_evidence = {
                "edge_count": len(arc_edges),
                "length": length,
                "normalized_length": length / max(mesh.bbox_diagonal, 1.0e-30),
                "utility": 1.0,
                "classification": "mandatory",
                "mandatory_rule": "open_boundary",
            }
            arcs.append({
                "arc_id": arc_id,
                "id": arc_id,
                "source": "geometry",
                "constraint": "hard_mandatory",
                "vertices": vertex_list,
                "mesh_vertices": vertex_list,
                "edges": edge_lists,
                "mesh_edges": edge_lists,
                "closed": bool(closed),
                "length": length,
                "adjacent_patches": patch_ids,
                "patches": patch_ids,
                "patch_surface_types": [fit.surface_type for fit in patch_fits],
                "incident_faces": incident_faces,
                "edge_incident_faces": incident_by_edge,
                "fit_error": {
                    "rms_normalized": max(fit.rms_normalized for fit in patch_fits),
                    "normal_p95_deg": max(fit.normal_p95_deg for fit in patch_fits),
                    "bic": sum(fit.bic for fit in patch_fits),
                },
                "confidence": 1.0,
                "evidence": {
                    "fitting_margin": min(_fit_margin(fit, chosen) for fit in patch_fits),
                    "boundary_stability": 1.0,
                    "edge_stability": [1.0] * len(arc_edges),
                    "preset_support": {name: True for name in sorted(boundary_sets)},
                    "region_pair_boundary": open_evidence,
                    "mandatory_origin": "open_boundary",
                },
            })
        counters.set("open_boundary_mandatory_arc_count", len(_trace_edge_group(open_edges)))

    arcs, budget_rejections, budget_report = _adaptive_geometry_candidate_budget(
        arcs, len(selected.patch_faces), chosen
    )
    candidates = sorted({edge for arc in arcs for edge in map(tuple, arc["edges"])})
    counters.set("published_geometry_candidate_arc_count", len(arcs))
    arc_elapsed = time.perf_counter() - arc_started
    new_fit_keys = set(fit_cache) - initial_fit_keys
    primitive_types: dict[str, int] = {}
    for key in new_fit_keys:
        surface_type = fit_cache[key].surface_type
        primitive_types[surface_type] = primitive_types.get(surface_type, 0) + 1
    operation_counts = counters.to_dict()
    nonlinear_fit_calls = (
        operation_counts["nonlinear_cylinder_fit_count"]
        + operation_counts["nonlinear_cone_fit_count"]
    )
    graph: dict[str, Any] = {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "index_base": 0,
        "mesh": {
            "path": str(mesh.path),
            "sha256": mesh.sha256,
            "vertex_count": mesh.n_vertices,
            "face_count": mesh.n_faces,
            "edge_count": len(mesh.edge_faces),
            "face_order": "obj",
        },
        "config": asdict(chosen),
        "face_patch_ids": selected.face_patch_ids.astype(int).tolist(),
        "patches": patches,
        "arcs": arcs,
        "candidate_edges": [[int(u), int(v)] for u, v in candidates],
        "diagnostics": {
            "geometry_mode": geometry_mode,
            "arc_evidence_mode": arc_evidence_mode,
            "merge_hierarchy_run_count": len(segmentations),
            "initial_patch_count": selected.initial_patch_count,
            "invalid_initial_patch_count": selected.invalid_initial_patch_count,
            "post_split_patch_count": selected.post_split_patch_count,
            "final_patch_count": len(selected.patch_faces),
            "superface_count": selected.superface_count,
            "arc_count": len(arcs),
            "candidate_edge_count": len(candidates),
            "preset_boundary_edge_counts": {
                name: len(edges) for name, edges in sorted(boundary_sets.items())
            },
            "boundary_filter": {
                "boundary_pairs_total": len(grouped_edges),
                "boundary_pairs_rejected_before_tracing": len(rejected_boundaries),
                "boundary_edges_avoided": sum(
                    int(item["edge_count"]) for item in rejected_boundaries
                ),
                "rejected": rejected_boundaries,
            },
            "candidate_budget": {
                **budget_report,
                "rejected_arc_count": len(budget_rejections),
                "rejected": budget_rejections,
            },
            "merge_hierarchy": list(selected.hierarchy),
            "operation_counters": operation_counts,
            "cache": None if persistent is None else persistent.report(),
            "runtime": {
                "segmentation_elapsed_seconds": {
                    name: segmentation_elapsed[name]
                    for name in sorted(segmentation_elapsed)
                },
                "boundary_evidence_elapsed_seconds": boundary_elapsed,
                "arc_construction_elapsed_seconds": arc_elapsed,
                "total_elapsed_seconds": time.perf_counter() - extraction_started,
                "primitive_fitting_call_count": (
                    operation_counts["cheap_fit_count"]
                    + operation_counts["exact_plane_fit_count"]
                    + nonlinear_fit_calls
                ),
                "nonlinear_primitive_fitting_call_count": nonlinear_fit_calls,
                "primitive_candidate_evaluation_count": (
                    len(new_fit_keys) + 2 * nonlinear_fit_calls
                ),
                "primitive_fit_result_histogram": dict(sorted(primitive_types.items())),
            },
        },
    }
    validate_geometry_graph(mesh, graph)
    return graph


def validate_geometry_graph(mesh: TriangleMesh, graph: dict[str, Any]) -> None:
    if graph.get("schema_version") != GEOMETRY_SCHEMA_VERSION:
        raise ValueError("unsupported geometry graph schema")
    if type(graph.get("index_base")) is not int or graph["index_base"] != 0:
        raise ValueError("geometry graph index_base must be integer zero")
    metadata = graph.get("mesh", {})
    if metadata.get("sha256") != mesh.sha256:
        raise ValueError("geometry graph mesh SHA256 mismatch")
    if metadata.get("face_count") != mesh.n_faces:
        raise ValueError("geometry graph face count mismatch")
    labels = np.asarray(graph.get("face_patch_ids"), dtype=np.int64)
    mesh.assert_face_array(labels, name="face_patch_ids")
    real_edges = set(mesh.edge_faces)
    seen_edges: set[Edge] = set()
    seen_ids: set[str] = set()
    for arc in graph.get("arcs", []):
        arc_id = str(arc["arc_id"])
        if arc_id in seen_ids:
            raise ValueError(f"duplicate geometry arc id {arc_id}")
        seen_ids.add(arc_id)
        vertices = [int(v) for v in arc["mesh_vertices"]]
        edges = [canonical_edge(int(e[0]), int(e[1])) for e in arc["mesh_edges"]]
        if len(edges) != len(vertices) - 1:
            raise ValueError(f"arc {arc_id} chain length mismatch")
        if bool(arc["closed"]) != (vertices[0] == vertices[-1]):
            raise ValueError(f"arc {arc_id} closed flag mismatch")
        if len(vertices) < 2 or any(v < 0 or v >= mesh.n_vertices for v in vertices):
            raise ValueError(f"arc {arc_id} has an invalid vertex")
        for index, edge in enumerate(edges):
            if vertices[index] == vertices[index + 1]:
                raise ValueError(f"arc {arc_id} has a self-loop")
            if edge != canonical_edge(vertices[index], vertices[index + 1]):
                raise ValueError(f"arc {arc_id} edge order mismatch")
            if edge not in real_edges:
                raise ValueError(f"arc {arc_id} contains non-mesh edge {edge}")
            if edge in seen_edges:
                raise ValueError(f"geometry edge {edge} appears in multiple arcs")
            seen_edges.add(edge)
        confidence = float(arc["confidence"])
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"arc {arc_id} confidence is outside [0,1]")
    candidates = {
        canonical_edge(int(edge[0]), int(edge[1]))
        for edge in graph.get("candidate_edges", [])
    }
    if candidates != seen_edges:
        raise ValueError("candidate_edges do not equal the union of geometry arcs")


def write_geometry_outputs(
    mesh: TriangleMesh,
    graph: dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Atomically publish the four required geometry products, without replace."""

    validate_geometry_graph(mesh, graph)
    target = Path(output_dir).expanduser().absolute()
    with atomic_output_dir(target) as temporary:
        (temporary / "geometry_structural_graph.json").write_text(
            json.dumps(graph, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        candidates = graph["candidate_edges"]
        (temporary / "geometry_candidate_edges.txt").write_text(
            "".join(f"{int(edge[0])} {int(edge[1])}\n" for edge in candidates),
            encoding="utf-8",
        )
        (temporary / "face_patch_ids.txt").write_text(
            "".join(f"{int(patch)}\n" for patch in graph["face_patch_ids"]),
            encoding="utf-8",
        )
        obj_lines = [
            "# geometry structural arcs; vertex ids preserve the source OBJ\n"
        ]
        obj_lines.extend(
            f"v {point[0]:.17g} {point[1]:.17g} {point[2]:.17g}\n"
            for point in mesh.vertices
        )
        for arc in graph["arcs"]:
            obj_lines.append(f"o {arc['arc_id']}\n")
            obj_lines.append(
                "l " + " ".join(str(int(v) + 1) for v in arc["mesh_vertices"]) + "\n"
            )
        (temporary / "geometry_arcs.obj").write_text(
            "".join(obj_lines), encoding="utf-8"
        )
    return target
