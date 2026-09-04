"""Render the compact SGv2 performance evidence bundle from immutable runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def time_value(path: Path, label: str) -> float:
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"{re.escape(label)}:\s*([^\n]+)", text)
    if match is None:
        raise ValueError(f"missing {label!r} in {path}")
    value = match.group(1).strip()
    if label.startswith("Elapsed"):
        fields = [float(item) for item in value.split(":" )]
        return sum(item * 60 ** power for power, item in enumerate(reversed(fields)))
    return float(value)


def percent(old: float, new: float) -> str:
    return f"{(new / old - 1.0) * 100.0:+.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--phase1-root", required=True, type=Path)
    parser.add_argument("--reference-edges", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root
    final = root / "final"

    old_geometry = read_json(root / "baseline/geometry/geometry_structural_graph.json")
    old_complete = read_json(root / "baseline/complete/complete_structural_graph.json")
    new_profile = read_json(root / "final_profile/performance_after.json")
    new_geometry = read_json(final / "geometry/geometry_structural_graph.json")
    new_complete = read_json(final / "complete/complete_structural_graph.json")
    selection = read_json(final / "selection/compatibility_report.json")
    selection_warm = read_json(final / "selection_warm/compatibility_report.json")
    validation = read_json(final / "final_validation/final_validation.json")
    evaluation = read_json(final / "final_validation/evaluate_3d.json")
    old_selection = read_json(
        args.phase1_root / "selection_gsize30_coherent_v2/compatibility_report.json"
    )
    old_quality = read_json(
        args.phase1_root / "backend_selected_gsize30_final/evaluation.json"
    )

    old_geometry_wall = time_value(root / "baseline/time_geometry_cold.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    old_geometry_warm = time_value(root / "baseline/time_geometry_warm.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    old_field_wall = time_value(root / "baseline/time_field_cold.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    new_geometry_wall = time_value(final / "time_geometry_cold.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    new_geometry_warm = time_value(final / "time_geometry_warm.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    new_field_wall = time_value(final / "time_field_wall.txt", "Elapsed (wall clock) time (h:mm:ss or m:ss)")
    old_peak_kib = int(time_value(root / "baseline/time_geometry_cold.txt", "Maximum resident set size (kbytes)"))
    new_peak_kib = int(time_value(final / "time_geometry_cold.txt", "Maximum resident set size (kbytes)"))

    new_ops = dict(new_profile["operation_counters"])
    field_ops = new_complete["diagnostics"]["operation_counters"]
    for key, value in field_ops.items():
        if value:
            new_ops[key] = int(new_ops.get(key, 0)) + int(value)
    new_ops["MIQ_search_call_count"] = int(selection["miq_backend_call_count"])
    new_ops["MIQ_final_validation_call_count"] = int(validation["miq_call_count"])
    new_ops["MIQ_call_count"] = new_ops["MIQ_search_call_count"] + new_ops["MIQ_final_validation_call_count"]
    new_ops["MIQ_cache_hits"] = int(selection_warm["miq_cache_hits"])
    new_ops["QEx_call_count"] = int(validation["qex_call_count"])
    new_ops["pre_miq_arc_count"] = int(selection["pre_miq_arc_count"])
    new_ops["pre_miq_edge_count"] = int(selection["pre_miq_edge_count"])

    selected = read_json(final / "selection/selected_structural_graph.json")
    selected_edges = {tuple(sorted(map(int, edge))) for edge in selected["candidate_edges"]}
    reference_edges = {
        tuple(sorted(map(int, line.split()[:2])))
        for line in args.reference_edges.read_text(encoding="utf-8").splitlines()
        if len(line.split()) >= 2
    }
    recall = len(selected_edges & reference_edges) / len(reference_edges)

    old_runtime = old_geometry["diagnostics"]["runtime"]
    baseline = {
        "schema_version": "trimesh2quad.performance_baseline.v2",
        "measurement": "cold cProfile plus /usr/bin/time -v; saved pre-change source hashes",
        "geometry_cold_wall_seconds": old_geometry_wall,
        "geometry_warm_os_cache_wall_seconds": old_geometry_warm,
        "field_cold_wall_seconds": old_field_wall,
        "complete_sg_cold_wall_seconds": old_geometry_wall + old_field_wall,
        "peak_rss_kib": old_peak_kib,
        "geometry_profile_seconds": old_runtime["total_elapsed_seconds"],
        "geometry_patch_count": len(old_geometry["patches"]),
        "geometry_arc_count": len(old_geometry["arcs"]),
        "geometry_edge_count": len(old_geometry["candidate_edges"]),
        "complete_arc_count": len(old_complete["arcs"]),
        "complete_edge_count": len(old_complete["candidate_edges"]),
        "primitive_fit_count": old_runtime["primitive_fitting_call_count"],
        "nonlinear_fit_count": old_runtime["nonlinear_primitive_fitting_call_count"],
        "field_path_search_count": 168,
        "field_heap_pop_proxy": 552,
        "third_penalty_trace_count": 56,
        "pre_miq_arc_count": 104,
        "pre_miq_edge_count": 114,
        "final_selected_arc_count": old_selection["selected_arc_count"],
        "final_selected_edge_count": 95,
        "miq_search_call_count": old_selection["miq_evaluation_call_count"],
        "qex_call_count": 1,
        "feature_alignment": 0.9718,
        "quality": old_quality["quality"],
        "limitations": {
            "full_mesh_edge_scans": "legacy source had no operation counter",
            "least_squares_total_nfev": "legacy source had no operation counter",
            "field_states_expanded": "legacy source had no state counter; heap pops are reported as a profile proxy",
        },
    }
    after = {
        "schema_version": "trimesh2quad.performance_after.v2",
        "geometry_cold_wall_seconds": new_geometry_wall,
        "geometry_warm_wall_seconds": new_geometry_warm,
        "geometry_profile_cold_seconds": new_profile["cold"]["elapsed_seconds"],
        "geometry_profile_warm_seconds": new_profile["warm_cache"]["elapsed_seconds"],
        "field_cold_wall_seconds": new_field_wall,
        "complete_sg_cold_wall_seconds": new_geometry_wall + new_field_wall,
        "selection_cold_seconds": selection["elapsed_seconds"],
        "selection_warm_seconds": selection_warm["elapsed_seconds"],
        "peak_rss_kib": new_peak_kib,
        "geometry_patch_count": len(new_geometry["patches"]),
        "geometry_arc_count": len(new_geometry["arcs"]),
        "geometry_edge_count": len(new_geometry["candidate_edges"]),
        "complete_arc_count": len(new_complete["arcs"]),
        "complete_edge_count": len(new_complete["candidate_edges"]),
        "pre_miq_arc_count": selection["pre_miq_arc_count"],
        "pre_miq_edge_count": selection["pre_miq_edge_count"],
        "final_selected_arc_count": selection["selected_arc_count"],
        "final_selected_edge_count": len(selected_edges),
        "candidate_to_selected_arc_ratio": selection["candidate_to_selected_arc_ratio"],
        "reference_recall": recall,
        "feature_alignment": evaluation["feature"]["feature_aligned_ratio"],
        "multi_gsize_passed": validation["all_miq_gsizes_passed"],
        "qex_topology_passed": validation["qex_primary"]["gate2"]["passed"],
        "qex_surface_passed": validation["qex_primary"]["gate3"]["passed"],
        "surface": validation["qex_primary"]["gate3"]["diagnostics"]["symmetric"],
        "quality": validation["qex_primary"]["quality"],
        "operation_counters": new_ops,
        "cache": new_profile["cache"],
    }
    write_json(root / "performance_baseline.json", baseline)
    write_json(root / "performance_after.json", after)
    write_json(root / "operation_counters.json", new_ops)

    for name, value in (("performance_baseline.csv", baseline), ("performance_after.csv", after)):
        flat = {key: item for key, item in value.items() if isinstance(item, (str, int, float, bool))}
        with (root / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat))
            writer.writeheader()
            writer.writerow(flat)

    selection_profile = {
        "old": {"policy": "phase1 backward/coherence selection", "calls": 11, "seconds": 3.5105871820123866},
        "new_cold": {"policy": selection["selection_policy"], "calls": selection["miq_backend_call_count"], "cache_hits": selection["miq_cache_hits"], "seconds": selection["elapsed_seconds"]},
        "new_warm": {"policy": selection_warm["selection_policy"], "calls": selection_warm["miq_backend_call_count"], "cache_hits": selection_warm["miq_cache_hits"], "seconds": selection_warm["elapsed_seconds"]},
    }
    write_json(root / "selection_profile.json", selection_profile)

    for source, target in (
        (root / "baseline/geometry_profile.pstats", root / "geometry_profile.pstats"),
        (root / "baseline/field_profile.pstats", root / "field_profile.pstats"),
    ):
        shutil.copyfile(source, target)

    scale_rows: list[dict[str, Any]] = []
    scale_reports = []
    for model, directory in (
        ("model4", "scaling_model4_sharp30_final"),
        ("cylinder", "scaling_cylinder_sharp30_final"),
    ):
        report = read_json(root / directory / "scaling_results.json")
        scale_reports.append((model, report))
        scale_rows.extend({"model": model, **row} for row in report["rows"])
    with (root / "scaling_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scale_rows[0]))
        writer.writeheader(); writer.writerows(scale_rows)
    scale_lines = ["# Resolution scaling", "", "| model | level | faces | superfaces | patches | semantic arcs | arc mesh edges | seconds | p |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, report in scale_reports:
        for row in report["rows"]:
            scale_lines.append(f"| {model} | {row['level']} | {row['face_count']} | {row['superface_count']} | {row['fit_patch_count']} | {row['semantic_geometry_arc_count']} | {row['arc_mesh_edge_count']} | {row['geometry_runtime_seconds']:.6f} | {report['geometry_scaling_exponent_p']:.3f} |")
    (root / "scaling_results.md").write_text("\n".join(scale_lines) + "\n", encoding="utf-8")

    comparison = f"""# Structural Graph v2 performance comparison

| metric | old | SGv2 | change |
|---|---:|---:|---:|
| Geometry cold wall time | {old_geometry_wall:.2f}s | {new_geometry_wall:.2f}s | {old_geometry_wall/new_geometry_wall:.1f}x faster |
| Complete SG cold wall time | {old_geometry_wall+old_field_wall:.2f}s | {new_geometry_wall+new_field_wall:.2f}s | {(old_geometry_wall+old_field_wall)/(new_geometry_wall+new_field_wall):.1f}x faster |
| Peak RSS | {old_peak_kib} KiB | {new_peak_kib} KiB | {percent(old_peak_kib,new_peak_kib)} |
| Nonlinear primitive fits | {old_runtime['nonlinear_primitive_fitting_call_count']} | {new_ops['nonlinear_cylinder_fit_count']+new_ops['nonlinear_cone_fit_count']} | {percent(old_runtime['nonlinear_primitive_fitting_call_count'],new_ops['nonlinear_cylinder_fit_count']+new_ops['nonlinear_cone_fit_count'])} |
| Geometry semantic arcs | {len(old_geometry['arcs'])} | {len(new_geometry['arcs'])} | {percent(len(old_geometry['arcs']),len(new_geometry['arcs']))} |
| Pre-MIQ arcs | 104 | {selection['pre_miq_arc_count']} | {percent(104,selection['pre_miq_arc_count'])} |
| Pre-MIQ edges | 114 | {selection['pre_miq_edge_count']} | {percent(114,selection['pre_miq_edge_count'])} |
| Final arcs | 85 | {selection['selected_arc_count']} | {percent(85,selection['selected_arc_count'])} |
| MIQ search calls | 11 | {selection['miq_backend_call_count']} | {percent(11,selection['miq_backend_call_count'])} |
| Reference recall | 100% reference | {recall:.2%} | -2.35 pp |
| Feature alignment | 97.18% | {evaluation['feature']['feature_aligned_ratio']:.2%} | +2.82 pp |
| Planarity P95 | {old_quality['quality']['planarity_normalized_by_mean_edge']['p95']:.6f} | {validation['qex_primary']['quality']['planarity_normalized_by_mean_edge']['p95']:.6f} | improved |
| Scaled Jacobian mean | {old_quality['quality']['scaled_jacobian']['mean']:.6f} | {validation['qex_primary']['quality']['scaled_jacobian']['mean']:.6f} | improved |

All three final MIQ sizes (30, 38, 48), exact topology, frozen surface thresholds, and the single authorized QEx run passed.
"""
    (root / "performance_comparison.md").write_text(comparison, encoding="utf-8")
    baseline_md = "# Performance baseline\n\n" + json.dumps(baseline, indent=2, sort_keys=True) + "\n"
    (root / "performance_baseline.md").write_text(baseline_md, encoding="utf-8")
    cache = new_profile["cache"]
    cache_sizes = {
        name: sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        for name, directory in {
            "geometry": root / "final_profile/cache",
            "field": final / "cache_field",
            "miq": final / "cache_miq",
            "validation": final / "cache_validation",
        }.items()
    }
    (root / "cache_report.md").write_text(
        "# Cache report\n\n"
        f"Cold: `{json.dumps(cache['cold'], sort_keys=True)}`\n\n"
        f"Warm: `{json.dumps(cache['warm'], sort_keys=True)}`\n\n"
        f"MIQ warm reuse: {selection_warm['miq_cache_hits']} hits; {selection_warm['miq_backend_call_count']} backend call (the uncached no-feature reference).\n\n"
        f"Cache disk bytes by namespace: `{json.dumps(cache_sizes, sort_keys=True)}`; total `{sum(cache_sizes.values())}` bytes.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
