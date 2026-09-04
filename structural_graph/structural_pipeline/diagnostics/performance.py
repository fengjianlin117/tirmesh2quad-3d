"""Deterministic operation counters and lightweight phase timing.

Wall-clock benchmarks are useful evidence, but operation counts are the stable
contract used by the Structural Graph performance tests.  The counter names
live in one place so every produced graph contains a complete (zero-filled)
record rather than an ad-hoc subset.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import time
from typing import Iterator, Mapping


COUNTER_NAMES = (
    "initial_region_count",
    "invalid_region_count",
    "superface_count",
    "region_merge_count",
    "RAG_candidate_count",
    "RAG_heap_pushes",
    "RAG_heap_pops",
    "RAG_stale_entries",
    "full_mesh_edge_scans",
    "cheap_fit_count",
    "exact_plane_fit_count",
    "nonlinear_cylinder_fit_count",
    "nonlinear_cone_fit_count",
    "least_squares_total_nfev",
    "primitive_fit_cache_hits",
    "primitive_fit_cache_misses",
    "boundary_pair_count",
    "boundary_pairs_rejected_before_arc_tracing",
    "boundary_edges_avoided",
    "raw_arc_count",
    "published_geometry_candidate_arc_count",
    "singularity_count",
    "port_count",
    "ports_rejected_before_path_search",
    "early_rejected_port_count",
    "nominal_trace_count",
    "second_trace_count",
    "third_trace_count",
    "AStar_states_expanded",
    "AStar_trace_count",
    "AStar_states_expanded_max",
    "AStar_queue_peak",
    "trace_cache_hits",
    "near_duplicate_theoretical_pairs",
    "near_duplicate_pair_comparisons",
    "duplicate_cluster_count",
    "field_candidate_arc_count",
    "pre_miq_arc_count",
    "pre_miq_edge_count",
    "MIQ_call_count",
    "MIQ_cache_hits",
    "QEx_call_count",
)


class OperationCounters:
    """Mutable integer counters with deterministic JSON serialization."""

    def __init__(self, initial: Mapping[str, int] | None = None) -> None:
        self._values: Counter[str] = Counter()
        if initial:
            self._values.update({str(k): int(v) for k, v in initial.items()})

    def increment(self, name: str, amount: int = 1) -> None:
        self._values[str(name)] += int(amount)

    def set(self, name: str, value: int) -> None:
        self._values[str(name)] = int(value)

    def get(self, name: str, default: int = 0) -> int:
        return int(self._values.get(name, default))

    def update(self, values: Mapping[str, int]) -> None:
        for name, value in values.items():
            self.increment(name, int(value))

    def to_dict(self) -> dict[str, int]:
        names = set(COUNTER_NAMES) | set(self._values)
        return {name: int(self._values.get(name, 0)) for name in sorted(names)}


class PhaseTimer:
    """Accumulate named elapsed times without coupling code to a profiler."""

    def __init__(self) -> None:
        self.seconds: Counter[str] = Counter()

    @contextmanager
    def measure(self, phase: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[str(phase)] += time.perf_counter() - started

    def to_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in sorted(self.seconds.items())}
