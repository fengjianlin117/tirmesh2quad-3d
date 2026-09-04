"""Incrementally composable sufficient statistics for geometry regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..core.io import Mesh as TriangleMesh


@dataclass(frozen=True)
class PlaneProxy:
    point: np.ndarray
    normal: np.ndarray
    rms_normalized: float
    normal_p95_deg: float


@dataclass(frozen=True)
class RegionStatistics:
    area: float
    centroid: np.ndarray
    second_moment: np.ndarray
    normal_mean: np.ndarray
    normal_second_moment: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    sample_faces: tuple[int, ...]

    @classmethod
    def from_faces(
        cls, mesh: TriangleMesh, face_ids: Iterable[int], *, sample_limit: int = 96
    ) -> "RegionStatistics":
        ids = np.asarray(sorted({int(face) for face in face_ids}), dtype=np.int64)
        if not len(ids):
            raise ValueError("region statistics require faces")
        weights = mesh.face_areas[ids]
        area = float(np.sum(weights))
        centers = mesh.face_centers[ids]
        centroid = np.average(centers, axis=0, weights=weights)
        second = np.einsum("i,ij,ik->jk", weights, centers, centers) / area
        normals = mesh.face_normals[ids]
        normal_mean = np.average(normals, axis=0, weights=weights)
        normal_second = np.einsum("i,ij,ik->jk", weights, normals, normals) / area
        vertices = mesh.vertices[mesh.faces[ids]].reshape(-1, 3)
        samples = _bounded_area_samples(ids, weights, sample_limit)
        return cls(
            area,
            centroid,
            second,
            normal_mean,
            normal_second,
            np.min(vertices, axis=0),
            np.max(vertices, axis=0),
            samples,
        )

    def merged(
        self, other: "RegionStatistics", *, sample_limit: int = 96
    ) -> "RegionStatistics":
        area = self.area + other.area
        left = self.area / area
        right = other.area / area
        samples = tuple(sorted(set(self.sample_faces) | set(other.sample_faces)))
        if len(samples) > sample_limit:
            positions = np.linspace(0, len(samples) - 1, sample_limit)
            samples = tuple(samples[int(round(value))] for value in positions)
        return RegionStatistics(
            area,
            left * self.centroid + right * other.centroid,
            left * self.second_moment + right * other.second_moment,
            left * self.normal_mean + right * other.normal_mean,
            left * self.normal_second_moment + right * other.normal_second_moment,
            np.minimum(self.bbox_min, other.bbox_min),
            np.maximum(self.bbox_max, other.bbox_max),
            samples,
        )

    def plane_proxy(self, bbox_diagonal: float) -> PlaneProxy:
        covariance = self.second_moment - np.outer(self.centroid, self.centroid)
        values, vectors = np.linalg.eigh(covariance)
        mean_norm = float(np.linalg.norm(self.normal_mean))
        # Face-center covariance is rank deficient for one/two-face cells.
        # Their coherent area-weighted normal is the better plane estimate.
        normal = (
            self.normal_mean / mean_norm
            if mean_norm >= 0.90
            else vectors[:, int(np.argmin(values))]
        )
        pivot = int(np.argmax(np.abs(normal)))
        if normal[pivot] < 0.0:
            normal = -normal
        rms = float(
            np.sqrt(max(float(normal @ covariance @ normal), 0.0))
        )
        normal_second = self.normal_second_moment
        expected_cos_sq = float(normal @ normal_second @ normal)
        # sqrt(E cos^2) is an optimistic alignment bound and therefore safe as
        # a cheap rejection/acceptance proxy with explicit margins.
        alignment = float(np.sqrt(np.clip(expected_cos_sq, 0.0, 1.0)))
        normal_error = float(np.degrees(np.arccos(alignment)))
        return PlaneProxy(
            self.centroid.copy(),
            normal,
            rms / max(float(bbox_diagonal), 1.0e-30),
            normal_error,
        )

    @property
    def normal_variation(self) -> float:
        mean_norm = float(np.linalg.norm(self.normal_mean))
        return float(np.clip(1.0 - mean_norm, 0.0, 1.0))


def _bounded_area_samples(
    ids: np.ndarray, weights: np.ndarray, limit: int
) -> tuple[int, ...]:
    if len(ids) <= limit:
        return tuple(map(int, ids))
    cumulative = np.cumsum(weights)
    positions = (np.arange(limit, dtype=float) + 0.5) * cumulative[-1] / limit
    draws = np.searchsorted(cumulative, positions, side="left")
    return tuple(int(ids[index]) for index in np.unique(draws))
