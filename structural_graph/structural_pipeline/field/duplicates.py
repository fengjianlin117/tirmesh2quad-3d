"""Bucketed near-duplicate detection for field arcs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..diagnostics.performance import OperationCounters


@dataclass(frozen=True)
class _Entry:
    endpoint: tuple[int, int]
    region: int
    edges: frozenset[tuple[int, int]]
    length: float
    corridor: tuple[int, ...]


class DuplicateBuckets:
    """Compare only candidates sharing semantic or spatial evidence."""

    def __init__(self, bbox_diagonal: float, counters: OperationCounters | None = None) -> None:
        self.scale = max(float(bbox_diagonal) * 0.05, 1.0e-15)
        self.counters = counters or OperationCounters()
        self.entries: list[_Entry] = []
        self.endpoint_bucket: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.region_bucket: dict[int, set[int]] = defaultdict(set)
        self.edge_bucket: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.corridor_bucket: dict[tuple[int, ...], set[int]] = defaultdict(set)

    def _corridor(self, points: np.ndarray) -> tuple[int, ...]:
        center = np.mean(points, axis=0)
        extent = np.max(points, axis=0) - np.min(points, axis=0)
        return tuple(np.floor(np.r_[center, extent] / self.scale).astype(int))

    def is_duplicate(
        self,
        *,
        endpoint: tuple[int, int],
        region: int,
        edges: Iterable[tuple[int, int]],
        length: float,
        points: np.ndarray,
        jaccard_threshold: float = 0.80,
    ) -> bool:
        edge_set = frozenset(edges)
        corridor = self._corridor(points)
        plausible = set(self.endpoint_bucket.get(endpoint, ()))
        plausible.update(self.region_bucket.get(region, ()))
        plausible.update(self.corridor_bucket.get(corridor, ()))
        for edge in edge_set:
            plausible.update(self.edge_bucket.get(edge, ()))
        duplicate = False
        for index in sorted(plausible):
            old = self.entries[index]
            if max(length, old.length) / max(min(length, old.length), 1.0e-15) > 1.35:
                continue
            if not (
                old.endpoint == endpoint
                or old.region == region
                or old.corridor == corridor
                or old.edges & edge_set
            ):
                continue
            self.counters.increment("near_duplicate_pair_comparisons")
            union = old.edges | edge_set
            overlap = len(old.edges & edge_set) / max(len(union), 1)
            if overlap >= jaccard_threshold:
                duplicate = True
                self.counters.increment("duplicate_cluster_count")
                break
        if not duplicate:
            index = len(self.entries)
            self.entries.append(_Entry(endpoint, int(region), edge_set, float(length), corridor))
            self.endpoint_bucket[endpoint].add(index)
            self.region_bucket[int(region)].add(index)
            self.corridor_bucket[corridor].add(index)
            for edge in edge_set:
                self.edge_bucket[edge].add(index)
        return duplicate

    def finalize(self) -> None:
        count = len(self.entries)
        self.counters.set("near_duplicate_theoretical_pairs", count * (count - 1) // 2)
