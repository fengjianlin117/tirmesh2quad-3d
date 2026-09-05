#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from weak_layout_pipeline.pipeline.run import run_pipeline
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Weak-layout adaptive quad meshing")
    parser.add_argument("--mesh", required=True); parser.add_argument("--pd1", required=True); parser.add_argument("--pd2", required=True)
    parser.add_argument("--graph", required=True); parser.add_argument("--gsize", required=True, type=float); parser.add_argument("--out", required=True)
    parser.add_argument("--miq", required=True); parser.add_argument("--qex", required=True); parser.add_argument("--baseline-quad")
    parser.add_argument("--size-mode", choices=("uniform", "geometry-only", "structure-only", "field-only", "full"), default="full")
    parser.add_argument("--constraint-mode", choices=("role-aware", "legacy-all-hard"), default="role-aware")
    parser.add_argument("--field-mode", choices=("original", "local-reconcile"), default="original")
    parser.add_argument("--fit", action="store_true"); parser.add_argument("--size-config")
    args = parser.parse_args()
    config = SizeFieldConfig(**json.loads(Path(args.size_config).read_text())) if args.size_config else SizeFieldConfig()
    result = run_pipeline(mesh_path=args.mesh, pd1_path=args.pd1, pd2_path=args.pd2, graph_path=args.graph,
                          gsize=args.gsize, output_dir=args.out, miq_executable=args.miq, qex_executable=args.qex,
                          size_mode=args.size_mode, constraint_mode=args.constraint_mode, field_mode=args.field_mode,
                          fitting=args.fit, baseline_quad=args.baseline_quad, size_config=config)
    print(json.dumps({"output": str(Path(args.out).resolve()), "success": result["success"], "runtime_seconds": result["runtime_seconds"]}, indent=2))
    return 0 if result["success"] else 4


if __name__ == "__main__": raise SystemExit(main())
