"""Stable versioned priority queue for local RAG updates."""

from __future__ import annotations

import heapq
from typing import Iterator

from ..diagnostics.performance import OperationCounters


class VersionedMergeQueue:
    def __init__(self, counters: OperationCounters | None = None) -> None:
        self._heap: list[tuple[float, int, int, int, int, int]] = []
        self._tie = 0
        self.counters = counters or OperationCounters()

    def push(
        self,
        objective_delta: float,
        left: int,
        right: int,
        left_version: int,
        right_version: int,
    ) -> None:
        left, right = sorted((int(left), int(right)))
        heapq.heappush(
            self._heap,
            (
                float(objective_delta),
                left,
                right,
                int(left_version),
                int(right_version),
                self._tie,
            ),
        )
        self._tie += 1
        self.counters.increment("RAG_heap_pushes")

    def pop(self) -> tuple[float, int, int, int, int, int]:
        self.counters.increment("RAG_heap_pops")
        return heapq.heappop(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)
