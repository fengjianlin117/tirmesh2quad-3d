"""Incrementally updated Region Adjacency Graph (RAG)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..core.io import Edge, Mesh as TriangleMesh
from ..diagnostics.performance import OperationCounters
from .region_statistics import RegionStatistics


@dataclass
class RegionNode:
    region_id: int
    faces: set[int]
    statistics: RegionStatistics
    version: int = 0


@dataclass(frozen=True)
class BoundaryStatistics:
    edges: tuple[Edge, ...]
    length: float
    dihedral_sum: float
    dihedral_max: float
    dihedral_histogram: tuple[int, ...]

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    @property
    def mean_dihedral(self) -> float:
        return self.dihedral_sum / max(self.edge_count, 1)

    @property
    def p95_dihedral(self) -> float:
        total = sum(self.dihedral_histogram)
        threshold = 0.95 * total
        cumulative = 0
        for degree, count in enumerate(self.dihedral_histogram):
            cumulative += count
            if cumulative >= threshold:
                return float(degree)
        return 180.0

    def merged(self, other: "BoundaryStatistics") -> "BoundaryStatistics":
        return BoundaryStatistics(
            tuple(sorted(set(self.edges) | set(other.edges))),
            self.length + other.length,
            self.dihedral_sum + other.dihedral_sum,
            max(self.dihedral_max, other.dihedral_max),
            tuple(a + b for a, b in zip(self.dihedral_histogram, other.dihedral_histogram)),
        )


class RegionAdjacencyGraph:
    def __init__(
        self,
        mesh: TriangleMesh,
        initial_regions: Iterable[Iterable[int]],
        *,
        counters: OperationCounters | None = None,
        sample_limit: int = 96,
    ) -> None:
        self.mesh = mesh
        self.counters = counters or OperationCounters()
        self.sample_limit = int(sample_limit)
        ordered = sorted(
            (set(map(int, faces)) for faces in initial_regions),
            key=lambda faces: min(faces),
        )
        self.nodes = {
            region_id: RegionNode(
                region_id,
                faces,
                RegionStatistics.from_faces(mesh, faces, sample_limit=sample_limit),
            )
            for region_id, faces in enumerate(ordered)
        }
        face_to_region = np.full(mesh.n_faces, -1, dtype=np.int64)
        for region_id, node in self.nodes.items():
            face_to_region[list(node.faces)] = region_id
        raw: dict[tuple[int, int], list[tuple[Edge, float, float]]] = {}
        self.counters.increment("full_mesh_edge_scans")
        for edge, incidences in mesh.edge_faces.items():
            if len(incidences) != 2:
                continue
            first, local = int(incidences[0][0]), int(incidences[0][1])
            second = int(incidences[1][0])
            left, right = int(face_to_region[first]), int(face_to_region[second])
            if left < 0 or right < 0 or left == right:
                continue
            pair = tuple(sorted((left, right)))
            length = float(np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]]))
            angle = float(mesh.face_dihedral_deg[first, local])
            raw.setdefault(pair, []).append((edge, length, angle))
        self.boundaries = {
            pair: _make_boundary(items) for pair, items in sorted(raw.items())
        }
        self.neighbors: dict[int, set[int]] = {key: set() for key in self.nodes}
        for left, right in self.boundaries:
            self.neighbors[left].add(right)
            self.neighbors[right].add(left)

    def adjacent(self, left: int, right: int) -> bool:
        return tuple(sorted((left, right))) in self.boundaries

    def merge(self, left: int, right: int) -> tuple[int, tuple[int, ...]]:
        keep, remove = sorted((int(left), int(right)))
        if not self.adjacent(keep, remove):
            raise ValueError("RAG merge requires adjacent live regions")
        keep_node, remove_node = self.nodes[keep], self.nodes[remove]
        keep_node.faces.update(remove_node.faces)
        keep_node.statistics = keep_node.statistics.merged(
            remove_node.statistics, sample_limit=self.sample_limit
        )
        keep_node.version += 1
        affected = sorted((self.neighbors[keep] | self.neighbors[remove]) - {keep, remove})
        self.boundaries.pop((keep, remove), None)
        for neighbor in affected:
            old_keep = self.boundaries.pop(tuple(sorted((keep, neighbor))), None)
            old_remove = self.boundaries.pop(tuple(sorted((remove, neighbor))), None)
            combined = old_keep if old_remove is None else old_remove if old_keep is None else old_keep.merged(old_remove)
            assert combined is not None
            self.boundaries[tuple(sorted((keep, neighbor)))] = combined
            self.neighbors[neighbor].discard(remove)
            self.neighbors[neighbor].add(keep)
        self.neighbors[keep] = set(affected)
        self.neighbors.pop(remove)
        self.nodes.pop(remove)
        self.counters.increment("region_merge_count")
        return keep, tuple(affected)


def _make_boundary(items: list[tuple[Edge, float, float]]) -> BoundaryStatistics:
    histogram = [0] * 181
    for _, _, angle in items:
        histogram[min(180, max(0, int(round(angle))))] += 1
    return BoundaryStatistics(
        tuple(sorted(item[0] for item in items)),
        float(sum(item[1] for item in items)),
        float(sum(item[2] for item in items)),
        float(max(item[2] for item in items)),
        tuple(histogram),
    )
