"""Produce the required cold/warm geometry profiling bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from structural_pipeline.core.mesh import load_triangle_mesh
from structural_pipeline.experiments.performance import profile_call, write_performance_record
from structural_pipeline.geometry.graph import extract_geometry_graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--preset", default="balanced", choices=("strict", "balanced", "permissive"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--stem", default="performance_after")
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    mesh = load_triangle_mesh(args.mesh)
    cold_graph, cold = profile_call(
        lambda: extract_geometry_graph(
            mesh,
            args.preset,
            geometry_mode="fast",
            cache_dir=args.cache_dir,
        ),
        pstats_path=root / "geometry_profile.pstats",
    )
    warm_graph, warm = profile_call(
        lambda: extract_geometry_graph(
            mesh,
            args.preset,
            geometry_mode="fast",
            cache_dir=args.cache_dir,
        ),
        pstats_path=root / "geometry_warm_profile.pstats",
    )
    record = {
        "schema_version": "trimesh2quad.performance.v2",
        "mesh": cold_graph["mesh"],
        "cold": cold,
        "warm_cache": warm,
        "phases": cold_graph["diagnostics"]["runtime"],
        "operation_counters": cold_graph["diagnostics"]["operation_counters"],
        "cache": {
            "cold": cold_graph["diagnostics"].get("cache"),
            "warm": warm_graph["diagnostics"].get("cache"),
        },
    }
    write_performance_record(root, args.stem, record)
    (root / "operation_counters.json").write_text(
        json.dumps(record["operation_counters"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
