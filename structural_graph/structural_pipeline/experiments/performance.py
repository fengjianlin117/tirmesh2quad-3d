"""Profiling and report utilities for Structural Graph performance evidence."""

from __future__ import annotations

import cProfile
import csv
import json
import math
from pathlib import Path
import pstats
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence


def profile_call(
    function: Callable[[], Any], *, pstats_path: str | Path
) -> tuple[Any, dict[str, Any]]:
    """Run one cold/warm phase with cProfile and Python peak allocation."""

    profiler = cProfile.Profile()
    tracemalloc.start()
    started = time.perf_counter()
    profiler.enable()
    try:
        result = function()
    finally:
        profiler.disable()
        elapsed = time.perf_counter() - started
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    path = Path(pstats_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(path)
    statistics = pstats.Stats(profiler)
    return result, {
        "elapsed_seconds": elapsed,
        "python_current_bytes": current,
        "python_peak_bytes": peak,
        "profile_total_calls": statistics.total_calls,
        "profile_primitive_calls": statistics.prim_calls,
        "profile_total_tt_seconds": statistics.total_tt,
    }


def flatten_record(record: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            result.update(flatten_record(value, name))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[name] = value
    return result


def write_performance_record(
    output_dir: str | Path,
    stem: str,
    record: Mapping[str, Any],
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{stem}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    flat = flatten_record(record)
    with (root / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerows((key, flat[key]) for key in sorted(flat))
    lines = [f"# {stem.replace('_', ' ').title()}", ""]
    lines.extend(f"- `{key}`: {flat[key]}" for key in sorted(flat))
    (root / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def scaling_exponent(face_counts: Sequence[int], runtimes: Sequence[float]) -> float | None:
    if len(face_counts) != len(runtimes) or len(face_counts) < 2:
        return None
    pairs = [
        (float(face), float(runtime))
        for face, runtime in zip(face_counts, runtimes)
        if face > 0 and runtime > 0.0 and math.isfinite(runtime)
    ]
    if len(pairs) < 2:
        return None
    import numpy as np

    x = np.log([item[0] for item in pairs])
    y = np.log([item[1] for item in pairs])
    return float(np.polyfit(x, y, 1)[0])


def performance_comparison(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    old_flat, new_flat = flatten_record(old), flatten_record(new)
    rows = []
    for metric in sorted(set(old_flat) & set(new_flat)):
        left, right = old_flat[metric], new_flat[metric]
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            continue
        rows.append(
            {
                "metric": metric,
                "old": left,
                "new": right,
                "change": right - left,
                "speedup_or_reduction": (
                    None if right == 0 else left / right
                ),
            }
        )
    return {"schema_version": "trimesh2quad.performance_comparison.v2", "rows": rows}
