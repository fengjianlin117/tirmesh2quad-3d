#!/usr/bin/env python3
"""Run the three-case structural-line gain experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weak_layout_pipeline.experiments.structural_line_gain import (
    CaseSpec,
    ExperimentConfig,
    run_structural_line_gain,
    summarize_existing,
)


def build_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Measure real backend gain from structural-line candidates"
    )
    parser.add_argument(
        "--data-root",
        default=str(repository.parent / "test-data"),
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--miq", required=True)
    parser.add_argument("--qex", required=True)
    parser.add_argument("--candidate-limit", type=int, default=20)
    parser.add_argument("--baseline-repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local-radius-h0", type=float, default=1.5)
    parser.add_argument("--practical-relative-threshold", type=float, default=0.01)
    parser.add_argument(
        "--gate-profile",
        choices=("moderate", "strict"),
        default="moderate",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="rebuild the aggregate report from immutable case outputs",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_root = Path(args.data_root).resolve()
    repository = Path(__file__).resolve().parents[2]
    cases = (
        CaseSpec(
            "model_tri",
            data_root / "1" / "model_tri.obj",
            data_root / "1" / "model_tri_iter_9999.txt",
            60.0,
        ),
        CaseSpec(
            "model4_tri",
            data_root / "2" / "model4_tri.obj",
            data_root / "2" / "model4_tri_iter_9999.txt",
            16.0,
        ),
        CaseSpec(
            "model_tri_test",
            data_root / "3" / "model_tri_test.obj",
            data_root / "3" / "model_tri_test_iter_9999.txt",
            35.0,
            validation_holdout=True,
        ),
    )
    config = ExperimentConfig(
        research_root=Path(args.out).resolve(),
        miq_executable=(repository / args.miq).resolve()
        if not Path(args.miq).is_absolute()
        else Path(args.miq).resolve(),
        qex_executable=(repository / args.qex).resolve()
        if not Path(args.qex).is_absolute()
        else Path(args.qex).resolve(),
        seed=args.seed,
        candidate_limit=args.candidate_limit,
        baseline_repeats=args.baseline_repeats,
        timeout_seconds=args.timeout,
        local_radius_h0=args.local_radius_h0,
        practical_relative_threshold=args.practical_relative_threshold,
        gate_profile=args.gate_profile,
    )
    result = (
        summarize_existing(cases, config)
        if args.summarize_only
        else run_structural_line_gain(cases, config)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
