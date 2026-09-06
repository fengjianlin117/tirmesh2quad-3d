#!/usr/bin/env python3
"""Run one fixed-graph, quality-gated automatic gsize search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weak_layout_pipeline.pipeline.auto_gsize import AutoGSizePolicy, run_auto_gsize_search
from weak_layout_pipeline.pipeline.mesh import load_obj
from weak_layout_pipeline.pipeline.run import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--pd1", required=True)
    parser.add_argument("--pd2", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--miq", required=True)
    parser.add_argument("--qex", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--field-mode", choices=("original", "local-reconcile"), default="original")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    mesh = load_obj(args.mesh)

    def run(gsize: int, output: Path) -> dict[str, object]:
        return run_pipeline(
            mesh_path=args.mesh,
            pd1_path=args.pd1,
            pd2_path=args.pd2,
            graph_path=args.graph,
            gsize=gsize,
            output_dir=output,
            miq_executable=args.miq,
            qex_executable=args.qex,
            size_mode="full",
            constraint_mode="role-aware",
            field_mode=args.field_mode,
            fitting=args.fit,
            timeout_seconds=args.timeout,
        )

    report = run_auto_gsize_search(
        face_count=mesh.face_count,
        output_dir=args.output,
        run_candidate=run,
        policy=AutoGSizePolicy(),
    )
    print(json.dumps({
        "success": report["success"],
        "seed_gsize": report["seed_gsize"],
        "chosen": report["chosen"],
    }, indent=2))
    raise SystemExit(0 if report["success"] else 4)


if __name__ == "__main__":
    main()
