#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from weak_layout_pipeline.pipeline.auto_gsize import AutoGSizePolicy
from weak_layout_pipeline.pipeline.generated import GENERATED_GRAPH_PRESETS, run_generated_pipeline
from weak_layout_pipeline.pipeline.joint import JointConfig, run_joint_pipeline
from weak_layout_pipeline.pipeline.run import run_pipeline
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Joint weak-layout graph and size optimization")
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--field", help="fixed raw F x 6 direction field")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-quads", type=int)
    target.add_argument("--gsize", type=float)
    parser.add_argument("--out", required=True)
    parser.add_argument("--miq", required=True)
    parser.add_argument("--qex", required=True)
    parser.add_argument("--joint-config")
    parser.add_argument(
        "--method",
        choices=("joint", "miq-safe-coarse-layout"),
        default="joint",
        help="joint = 现有两遍选择（默认，行为不变）；"
             "miq-safe-coarse-layout = macro-arc 聚合 + 解析 probe + 保守准入",
    )
    parser.add_argument(
        "--probe",
        help="run_miq_probe 可执行文件；--method miq-safe-coarse-layout 时必填",
    )
    parser.add_argument("--timeout", type=int, default=7200)
    legacy = parser.add_argument_group("legacy and ablation options")
    legacy.add_argument("--legacy-auto-gsize", action="store_true")
    legacy.add_argument("--pd1"); legacy.add_argument("--pd2"); legacy.add_argument("--graph")
    legacy.add_argument("--baseline-quad")
    legacy.add_argument("--size-mode", choices=("uniform", "geometry-only", "structure-only", "field-only", "full"), default="full")
    legacy.add_argument("--constraint-mode", choices=("role-aware", "legacy-all-hard"), default="role-aware")
    legacy.add_argument("--field-mode", choices=("original", "local-reconcile"), default="original")
    legacy.add_argument("--fit", action="store_true")
    legacy.add_argument("--size-config"); legacy.add_argument("--gsize-policy")
    legacy.add_argument("--geometry-preset", choices=GENERATED_GRAPH_PRESETS, default="permissive")
    legacy.add_argument("--backend-singularities")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = SizeFieldConfig(**json.loads(Path(args.size_config).read_text())) if args.size_config else SizeFieldConfig()
    if args.field:
        forbidden = [name for name in ("pd1", "pd2", "graph", "gsize", "baseline_quad") if getattr(args, name) is not None]
        if args.legacy_auto_gsize:
            forbidden = [name for name in ("pd1", "pd2", "graph", "gsize", "target_quads", "baseline_quad") if getattr(args, name) is not None]
        else:
            forbidden = [name for name in ("pd1", "pd2", "graph", "baseline_quad") if getattr(args, name) is not None]
        if forbidden:
            raise ValueError("--field generated mode cannot be combined with " + ", ".join(f"--{name.replace('_', '-')}" for name in forbidden))
        if args.legacy_auto_gsize:
            policy = AutoGSizePolicy(**json.loads(Path(args.gsize_policy).read_text())) if args.gsize_policy else AutoGSizePolicy()
            result = run_generated_pipeline(
                mesh_path=args.mesh,
                raw_field_path=args.field,
                output_dir=args.out,
                miq_executable=args.miq,
                qex_executable=args.qex,
                geometry_preset=args.geometry_preset,
                field_mode=args.field_mode,
                fitting=args.fit,
                size_config=config,
                gsize_policy=policy,
                timeout_seconds=args.timeout,
                backend_singularities=args.backend_singularities,
            )
        else:
            if args.target_quads is None and args.gsize is None:
                raise ValueError("joint mode requires --target-quads or --gsize")
            if (
                args.size_mode != "full"
                or args.constraint_mode != "role-aware"
                or args.field_mode != "original"
                or args.fit
                or args.size_config
                or args.gsize_policy
                or args.backend_singularities
            ):
                raise ValueError("legacy/ablation options require --legacy-auto-gsize or fixed-input mode")
            joint_config = JointConfig(**json.loads(Path(args.joint_config).read_text())) if args.joint_config else JointConfig()
            result = run_joint_pipeline(
                mesh_path=args.mesh,
                raw_field_path=args.field,
                output_dir=args.out,
                miq_executable=args.miq,
                qex_executable=args.qex,
                target_quads=args.target_quads,
                gsize=args.gsize,
                config=joint_config,
                timeout_seconds=args.timeout,
                method=args.method,
                probe_executable=args.probe,
            )
        print(json.dumps({"output": str(Path(args.out).resolve()), "success": result["success"], "final": result["final"]}, indent=2))
        return 0 if result["success"] else 4

    missing = [name for name in ("pd1", "pd2", "graph", "gsize") if getattr(args, name) is None]
    if missing:
        raise ValueError("legacy fixed-input mode requires " + ", ".join(f"--{name}" for name in missing))
    result = run_pipeline(mesh_path=args.mesh, pd1_path=args.pd1, pd2_path=args.pd2, graph_path=args.graph,
                          gsize=args.gsize, output_dir=args.out, miq_executable=args.miq, qex_executable=args.qex,
                          size_mode=args.size_mode, constraint_mode=args.constraint_mode, field_mode=args.field_mode,
                          fitting=args.fit, baseline_quad=args.baseline_quad, size_config=config,
                          timeout_seconds=args.timeout)
    print(json.dumps({"output": str(Path(args.out).resolve()), "success": result["success"], "runtime_seconds": result["runtime_seconds"]}, indent=2))
    return 0 if result["success"] else 4


if __name__ == "__main__": raise SystemExit(main())
