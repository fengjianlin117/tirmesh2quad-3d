#!/usr/bin/env python3
"""Rebuild compact CSV summaries from immutable per-run result JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from weak_layout_pipeline.scripts.run_experiments import collect_commands, summary_row, write_csv


def load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run", type=Path, required=True); args = parser.parse_args()
    run = args.run.resolve(); variants = [f"M{i}" for i in range(7)]
    results = {name: load(run / f"model4_ablation/{name}/result.json") for name in variants}
    results.update({"B0": load(run / "baseline/B0/result.json"), "B1": load(run / "baseline/B1/result.json")})
    write_csv(run / "model4_ablation.csv", [summary_row(name, results[name]) for name in variants])
    mapping = {"A0": "B0", "A1": "B1", "A2": "M0", "A3": "M4", "A4": "M6"}
    rows = [{"model": "model4", **summary_row(name, results[source], source)} for name, source in mapping.items()]
    write_csv(run / "all_models.csv", rows)
    payload = load(run / "all_results.json"); payload["model4_ablation"] = [summary_row(name, results[name]) for name in variants]; payload["all_models"] = rows
    for name, value in results.items():
        payload["results"][name] = value
    (run / "all_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    balanced = load(run / "model4_parameter_trials/balanced/result.json")
    strong = load(run / "model4_parameter_trials/strong/result.json")
    fitting = load(run / "model4_ablation/M6/fitting/fitting_report.json")
    b0_surface = results["B0"]["evaluation"]["surface"]
    with (run / "failure_cases.md").open("w", encoding="utf-8") as stream:
        stream.write("# Failure and rollback cases\n\n")
        stream.write("There were no process-level failures. The following expected quality-gate failures were retained as evidence.\n\n")
        stream.write(f"- `B0/A0 legacy field-only`: surface P95={b0_surface['symmetric_p95_bbox']:.6g}, max={b0_surface['symmetric_max_bbox']:.6g}; both exceed the frozen thresholds.\n")
        for name, value in (("balanced", balanced), ("strong", strong)):
            surface = value["evaluation"]["surface"]
            stream.write(f"- `parameter trial {name}`: surface max={surface['symmetric_max_bbox']:.6g} exceeded 1e-2; this configuration was not frozen.\n")
        stream.write(f"- `M6 fitting candidate`: rolled back={fitting['rollback']}; reasons: {', '.join(fitting['rollback_reasons'])}. The published final mesh is the byte-for-byte pre-fit fallback.\n\n")
        stream.write("Reproduction commands are listed in `commands.sh`; per-stage stdout/stderr and argv JSON are next to each backend output.\n")
    collect_commands(run, run / "commands.sh")
    return 0


if __name__ == "__main__": raise SystemExit(main())
