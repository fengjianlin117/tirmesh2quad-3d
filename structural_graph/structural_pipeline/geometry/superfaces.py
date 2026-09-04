"""Resolution-aware local superfaces for primitive segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Iterable

import numpy as np

from ..core.io import Edge, Mesh as TriangleMesh
from ..diagnostics.performance import OperationCounters


@dataclass(frozen=True)
class SuperfaceConfig:
    """Physically normalized controls; no face/hop budget is used."""

    target_area_fraction: float = 0.0125
    max_area_fraction: float = 0.0600
    max_diameter_fraction: float = 0.40
    normal_change_deg: float = 18.0
    curvature_change_deg: float = 12.0
    mandatory_sharp_deg: float = 30.0

    def __post_init__(self) -> None:
        if not 0.0 < self.target_area_fraction <= self.max_area_fraction <= 1.0:
            raise ValueError("superface area fractions must satisfy 0 < target <= max <= 1")
        if not 0.0 < self.max_diameter_fraction <= 1.0:
            raise ValueError("superface max_diameter_fraction must lie in (0,1]")


@dataclass(frozen=True)
class Superfaces:
    face_superface_ids: np.ndarray
    faces: tuple[tuple[int, ...], ...]
    mandatory_sharp_edges: frozenset[Edge]
    mesh_edge_scan_count: int


def _face_curvature(mesh: TriangleMesh) -> np.ndarray:
    values = np.zeros(mesh.n_faces, dtype=np.float64)
    for face in range(mesh.n_faces):
        finite = mesh.face_dihedral_deg[face][
            np.isfinite(mesh.face_dihedral_deg[face])
        ]
        # Median suppresses a mandatory sharp rim incident on an otherwise
        # smooth face; using the mean would prevent any growth along cylinders
        # whose every triangle touches such a rim.
        values[face] = float(np.median(finite)) if len(finite) else 0.0
    return values


def build_superfaces(
    mesh: TriangleMesh,
    config: SuperfaceConfig | None = None,
    *,
    mandatory_edges: Iterable[Edge] = (),
    counters: OperationCounters | None = None,
) -> Superfaces:
    """Grow connected analysis cells in one local-adjacency pass.

    Every face is assigned exactly once.  Growth is limited by physical area
    and bounding-box diameter, making cell count substantially less sensitive
    to triangulation density than singleton or fixed-hop seeds.
    """

    config = config or SuperfaceConfig()
    counters = counters or OperationCounters()
    forced = {tuple(sorted((int(a), int(b)))) for a, b in mandatory_edges}
    adjacency: list[list[tuple[float, int, Edge]]] = [
        [] for _ in range(mesh.n_faces)
    ]
    sharp = set(forced)
    counters.increment("full_mesh_edge_scans")
    for edge, incidences in mesh.edge_faces.items():
        if len(incidences) != 2:
            continue
        first, local = int(incidences[0][0]), int(incidences[0][1])
        second = int(incidences[1][0])
        angle = float(mesh.face_dihedral_deg[first, local])
        if angle >= config.mandatory_sharp_deg:
            sharp.add(edge)
        adjacency[first].append((angle, second, edge))
        adjacency[second].append((angle, first, edge))
    for items in adjacency:
        items.sort(key=lambda item: (item[0], item[1], item[2]))

    total_area = max(float(np.sum(mesh.face_areas)), 1.0e-30)
    target_area = config.target_area_fraction * total_area
    max_area = config.max_area_fraction * total_area
    max_diameter = config.max_diameter_fraction * max(mesh.bbox_diagonal, 1.0e-30)
    curvature = _face_curvature(mesh)
    assigned = np.full(mesh.n_faces, -1, dtype=np.int64)
    groups: list[tuple[int, ...]] = []

    for seed in range(mesh.n_faces):
        if assigned[seed] >= 0:
            continue
        region_id = len(groups)
        faces: list[int] = []
        area = 0.0
        bbox_min = np.full(3, np.inf)
        bbox_max = np.full(3, -np.inf)
        frontier: list[tuple[float, int, int, Edge]] = [(0.0, seed, seed, (-1, -1))]
        queued = {seed}
        while frontier:
            score, face, parent, crossing = heapq.heappop(frontier)
            if assigned[face] >= 0:
                continue
            vertices = mesh.vertices[mesh.faces[face]]
            trial_min = np.minimum(bbox_min, np.min(vertices, axis=0))
            trial_max = np.maximum(bbox_max, np.max(vertices, axis=0))
            trial_area = area + float(mesh.face_areas[face])
            trial_diameter = float(np.linalg.norm(trial_max - trial_min))
            if faces and (
                trial_area > max_area
                or trial_diameter > max_diameter
                or crossing in sharp
            ):
                continue
            assigned[face] = region_id
            faces.append(face)
            area = trial_area
            bbox_min, bbox_max = trial_min, trial_max
            for angle, neighbor, edge in adjacency[face]:
                if assigned[neighbor] >= 0 or neighbor in queued or edge in sharp:
                    continue
                normal_change = float(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                np.dot(mesh.face_normals[face], mesh.face_normals[neighbor]),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
                curvature_change = abs(float(curvature[face] - curvature[neighbor]))
                if (
                    normal_change > config.normal_change_deg
                    or curvature_change > config.curvature_change_deg
                ):
                    continue
                queued.add(neighbor)
                priority = (
                    normal_change / max(config.normal_change_deg, 1.0e-12)
                    + curvature_change / max(config.curvature_change_deg, 1.0e-12)
                    + angle / max(config.mandatory_sharp_deg, 1.0e-12)
                )
                heapq.heappush(frontier, (priority, neighbor, face, edge))
            # Do not stop at target_area: accepting compatible neighbors until
            # the physical max yields fewer density-dependent fragments.
            _ = target_area
        groups.append(tuple(sorted(faces)))

    # Faces rejected by a prior cell's physical cap become later seeds and are
    # therefore all assigned; this is a defensive contract check.
    if np.any(assigned < 0):
        raise RuntimeError("superface construction left unassigned faces")
    counters.set("superface_count", len(groups))
    return Superfaces(assigned, tuple(groups), frozenset(sharp), 1)
