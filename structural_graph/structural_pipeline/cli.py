"""Unified command-line interface for the Structural Graph research pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from .core.io import (
    atomic_output_dir,
    graph_edges,
    load_field_array,
    load_structural_graph,
    load_triangle_obj,
    read_edges,
    read_json,
    validate_structural_graph,
    write_pd_files,
    write_json,
)
from .evaluation.gates import SURFACE_THRESHOLDS
from .evaluation.uv import NEAR_ZERO_CANDIDATES
from .experiments.runner import run_experiment_matrix
from .workflows.backend import QExConfig, evaluate_backend
from .workflows.selection import MIQConfig, run_selection
from .workflows.final_validation import validate_final_graph


def _miq_config(args: argparse.Namespace) -> MIQConfig:
    return MIQConfig(
        executable=Path(args.miq_executable),
        gsize=int(args.gsize),
        near_zero_threshold=float(args.near_zero_threshold),
        timeout_seconds=int(args.backend_timeout),
        soft_miq_call_budget=int(getattr(args, "soft_miq_call_budget", 15)),
        hard_miq_call_warning=int(getattr(args, "hard_miq_call_warning", 20)),
        max_pair_trials=int(getattr(args, "max_pair_trials", 4)),
        max_batch_split_depth=int(getattr(args, "max_batch_split_depth", 6)),
        persistent_cache_dir=(
            None
            if getattr(args, "cache_dir", None) is None
            else Path(args.cache_dir)
        ),
    )


def command_audit(args: argparse.Namespace) -> None:
    mesh = load_triangle_obj(args.mesh)
    with atomic_output_dir(args.output) as work:
        write_json(work / "mesh_audit.json", mesh.audit())


def command_geometry(args: argparse.Namespace) -> None:
    from .core.mesh import load_triangle_mesh
    from .geometry.graph import extract_geometry_graph, write_geometry_outputs

    mesh = load_triangle_mesh(args.mesh)
    graph = extract_geometry_graph(
        mesh,
        args.preset,
        compute_stability=True,
        geometry_mode=args.geometry_mode,
        cache_dir=args.cache_dir,
    )
    graph = validate_structural_graph(graph, load_triangle_obj(args.mesh))
    write_geometry_outputs(mesh, graph, args.output)


def _geometry_graph_summary(graph: dict[str, Any], elapsed: float) -> dict[str, Any]:
    patches = graph["patches"]
    valid = [patch for patch in patches if patch["valid"]]
    valid_area = float(sum(float(patch["area"]) for patch in valid))
    total_area = float(sum(float(patch["area"]) for patch in patches))
    if valid_area > 0.0:
        rms = float(sum(
            float(patch["area"]) * float(patch["fit"]["rms_normalized"])
            for patch in valid
        ) / valid_area)
        normal = float(sum(
            float(patch["area"]) * float(patch["fit"]["normal_p95_deg"])
            for patch in valid
        ) / valid_area)
    else:
        rms = None
        normal = None
    return {
        "preset": graph["config"]["name"],
        "graph_legal": True,
        "valid_fitted_area": valid_area,
        "valid_fit_present": bool(valid),
        "total_mesh_area": total_area,
        "valid_fitted_area_fraction": (
            0.0 if total_area <= 0.0 else valid_area / total_area
        ),
        "area_weighted_rms_normalized": rms,
        "area_weighted_normal_p95_deg": normal,
        "patch_count": len(patches),
        "arc_count": len(graph["arcs"]),
        "candidate_edge_count": len(graph["candidate_edges"]),
        "elapsed_seconds": elapsed,
    }


def command_geometry_sweep(args: argparse.Namespace) -> None:
    from .geometry.graph import (
        PRESET_CONFIGS,
        extract_geometry_graph,
        write_geometry_outputs,
    )
    from .core.mesh import load_triangle_mesh

    mesh = load_triangle_mesh(args.mesh)
    contract_mesh = load_triangle_obj(args.mesh)
    fit_cache: dict[Any, Any] = {}
    segmentation_cache: dict[Any, Any] = {}
    with atomic_output_dir(args.output) as work:
        summaries = []
        for config in PRESET_CONFIGS:
            start = time.monotonic()
            graph = extract_geometry_graph(
                mesh,
                config,
                compute_stability=True,
                geometry_mode="audit",
                fit_cache=fit_cache,
                segmentation_cache=segmentation_cache,
            )
            graph = validate_structural_graph(graph, contract_mesh)
            elapsed = time.monotonic() - start
            write_geometry_outputs(mesh, graph, work / config.name)
            summaries.append(_geometry_graph_summary(graph, elapsed))
        write_json(
            work / "geometry_sweep.json",
            {
                "schema_version": "trimesh2quad.geometry_sweep.v1",
                "selection_order": [
                    "graph_legal (required)",
                    "valid_fitted_area_fraction (maximize)",
                    "valid_fit_present (required before residual comparison)",
                    "area_weighted_rms_normalized (minimize; null sorts last)",
                    "area_weighted_normal_p95_deg (minimize; null sorts last)",
                    "patch_count (minimize)",
                    "preset strictness (strict before balanced before permissive)",
                ],
                "mesh": contract_mesh.audit(),
                "presets": summaries,
                "cache": {
                    "fit_entry_count": len(fit_cache),
                    "segmentation_entry_count": len(segmentation_cache),
                },
            },
        )


def command_geo_init(args: argparse.Namespace) -> None:
    from .core.mesh import load_triangle_mesh
    from .initialization.geometry import (
        generate_geometry_initialization,
        write_geo_init_outputs,
    )

    weight = float(args.connection_weight)
    if weight not in (10.0, 100.0, 1000.0):
        raise ValueError("connection weight must be one of 10, 100, 1000")
    mesh = load_triangle_mesh(args.mesh)
    graph = read_json(args.geometry_graph)
    result = generate_geometry_initialization(
        mesh, graph, connection_weight=weight
    )
    write_geo_init_outputs(
        mesh,
        result,
        args.output,
        parameters={"connection_weight_candidate": weight},
    )


def command_complete(args: argparse.Namespace) -> None:
    from .core.mesh import load_triangle_mesh
    from .field.graph import TraceConfig, complete_field_graph, write_field_outputs

    mesh = load_triangle_mesh(args.mesh)
    field = load_field_array(args.field)
    geometry_graph = load_structural_graph(
        args.geometry_graph,
        load_triangle_obj(args.mesh),
        require_unique_global_edges=True,
    )
    config = TraceConfig(
        alignment_penalties=tuple(float(x) for x in args.alignment_penalties),
        trace_engine=args.trace_engine,
        diagnostic_level=args.diagnostic_level,
    )
    result = complete_field_graph(
        mesh,
        field,
        geometry_graph,
        config=config,
        backend_singularities=args.backend_singularities,
        cache_dir=args.cache_dir,
    )
    write_field_outputs(mesh, result, args.output)


def command_adapt_field(args: argparse.Namespace) -> None:
    mesh = load_triangle_obj(args.mesh)
    field = load_field_array(args.field)
    with atomic_output_dir(args.output) as work:
        manifest = write_pd_files(
            mesh, field, work / "PD1.txt", work / "PD2.txt"
        )
        manifest["mesh"] = mesh.audit()
        manifest["source_field"] = str(Path(args.field).resolve(strict=True))
        write_json(work / "adapter_manifest.json", manifest)


def command_diagnose_graph(args: argparse.Namespace) -> None:
    from .diagnostics.graph import analyze_structural_graph, write_diagnostics

    mesh = load_triangle_obj(args.mesh)
    graph = load_structural_graph(
        args.graph, mesh, require_unique_global_edges=False
    )
    graph_diagnostics, arc_diagnostics = analyze_structural_graph(mesh, graph)
    write_diagnostics(args.output, graph_diagnostics, arc_diagnostics)


def command_sparsify(args: argparse.Namespace) -> None:
    from .workflows.sparsify import (
        sparsify_structural_graph,
        write_sparsify_outputs,
    )

    mesh = load_triangle_obj(args.mesh)
    graph = load_structural_graph(
        args.graph, mesh, require_unique_global_edges=False
    )
    result = sparsify_structural_graph(mesh, graph)
    write_sparsify_outputs(result, args.output)


def command_select(args: argparse.Namespace) -> None:
    mesh = load_triangle_obj(args.mesh)
    graph = load_structural_graph(
        args.graph, mesh, require_unique_global_edges=False
    )
    report = run_selection(
        mesh,
        graph,
        args.pd1,
        args.pd2,
        args.output,
        _miq_config(args),
    )
    if not report["success"]:
        raise SystemExit(3)


def command_evaluate(args: argparse.Namespace) -> None:
    mesh = load_triangle_obj(args.mesh)
    if args.graph is not None:
        graph = load_structural_graph(
            args.graph, mesh, require_unique_global_edges=False
        )
        edges = graph_edges(graph)
    elif args.edges is not None:
        edges = read_edges(args.edges, mesh)
    elif args.no_structural_graph:
        edges = None
    else:
        raise ValueError(
            "evaluate requires exactly one of --graph, --edges, or --no-structural-graph"
        )
    report = evaluate_backend(
        mesh,
        args.pd1,
        args.pd2,
        args.output,
        _miq_config(args),
        QExConfig(
            executable=Path(args.qex_executable),
            planarize=0,
            timeout_seconds=int(args.backend_timeout),
        ),
        structural_edges=edges,
        p95_threshold=float(args.surface_p95_threshold),
        max_threshold=float(args.surface_max_threshold),
    )
    if not report["all_gates_passed"]:
        raise SystemExit(4)


def command_validate_final(args: argparse.Namespace) -> None:
    mesh = load_triangle_obj(args.mesh)
    graph = load_structural_graph(
        args.graph, mesh, require_unique_global_edges=False
    )
    report = validate_final_graph(
        mesh,
        args.pd1,
        args.pd2,
        graph_edges(graph),
        args.output,
        _miq_config(args),
        QExConfig(
            executable=Path(args.qex_executable),
            planarize=0,
            timeout_seconds=int(args.backend_timeout),
        ),
        p95_threshold=float(args.surface_p95_threshold),
        max_threshold=float(args.surface_max_threshold),
    )
    if not report["all_miq_gsizes_passed"]:
        raise SystemExit(4)


def command_run_matrix(args: argparse.Namespace) -> None:
    spec = read_json(args.spec)
    report = run_experiment_matrix(
        spec, args.output, max_parallel=int(args.max_parallel)
    )
    if report["failure_count"]:
        raise SystemExit(1)


def command_run_suite(args: argparse.Namespace) -> None:
    from .experiments.suite import SuiteInfrastructureError, run_paired_backend_suite

    spec = read_json(args.spec)
    try:
        report = run_paired_backend_suite(spec, args.output)
    except FileExistsError:
        raise
    except (SuiteInfrastructureError, OSError) as exc:
        print(
            f"paired suite infrastructure failure: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(75) from exc
    if not report["success"]:
        raise SystemExit(4)


def command_build_observations(args: argparse.Namespace) -> None:
    from .experiments.observations import build_observations_from_file

    observations, audit = build_observations_from_file(args.spec)
    with atomic_output_dir(args.output) as work:
        write_json(work / "claim_observations.json", observations)
        write_json(work / "observation_build_audit.json", audit)


def command_summarize(args: argparse.Namespace) -> None:
    from .experiments.claims import summarize_observation_file

    report = summarize_observation_file(args.observations)
    with atomic_output_dir(args.output) as work:
        write_json(work / "claim_summary.json", report)


def _backend_options(parser: argparse.ArgumentParser, *, qex: bool) -> None:
    parser.add_argument("--miq-executable", required=True)
    if qex:
        parser.add_argument("--qex-executable", required=True)
    parser.add_argument(
        "--near-zero-threshold",
        required=True,
        type=float,
        choices=NEAR_ZERO_CANDIDATES,
    )
    parser.add_argument("--backend-timeout", type=int, default=7200)
    parser.add_argument("--soft-miq-call-budget", type=int, default=15)
    parser.add_argument("--hard-miq-call-warning", type=int, default=20)
    parser.add_argument("--max-pair-trials", type=int, default=4)
    parser.add_argument("--max-batch-split-depth", type=int, default=6)
    parser.add_argument("--cache-dir")
    parser.add_argument(
        "--gsize",
        type=int,
        required=True,
        help="positive model-adaptive MIQ grid size",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m structural_pipeline")
    parser.add_argument("--version", action="version", version="structural_pipeline 2.0.0")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit", help="strictly audit a triangle OBJ")
    audit.add_argument("--mesh", required=True)
    audit.add_argument("--output", required=True)
    audit.set_defaults(function=command_audit)

    geometry = commands.add_parser("geometry", help="extract geometry Structural Graph")
    geometry.add_argument("--mesh", required=True)
    geometry.add_argument("--preset", required=True, choices=("strict", "balanced", "permissive"))
    geometry.add_argument("--output", required=True)
    geometry.add_argument(
        "--geometry-mode", choices=("fast", "audit"), default="fast"
    )
    geometry.add_argument("--cache-dir")
    geometry.set_defaults(function=command_geometry)

    geometry_sweep = commands.add_parser(
        "geometry-sweep",
        help="extract all predeclared geometry presets with shared caches",
    )
    geometry_sweep.add_argument("--mesh", required=True)
    geometry_sweep.add_argument("--output", required=True)
    geometry_sweep.set_defaults(function=command_geometry_sweep)

    geo_init = commands.add_parser("geo-init", help="generate harmonic geometry initialization")
    geo_init.add_argument("--mesh", required=True)
    geo_init.add_argument("--geometry-graph", required=True)
    geo_init.add_argument("--connection-weight", required=True, type=float)
    geo_init.add_argument("--output", required=True)
    geo_init.set_defaults(function=command_geo_init)

    complete = commands.add_parser("complete", help="trace field-derived structural arcs")
    complete.add_argument("--mesh", required=True)
    complete.add_argument("--field", required=True)
    complete.add_argument("--geometry-graph", required=True)
    complete.add_argument("--backend-singularities")
    complete.add_argument(
        "--alignment-penalties", nargs=3, required=True, type=float
    )
    complete.add_argument(
        "--trace-engine", choices=("astar", "legacy"), default="astar"
    )
    complete.add_argument(
        "--diagnostic-level", choices=("summary", "full"), default="summary"
    )
    complete.add_argument("--cache-dir")
    complete.add_argument("--output", required=True)
    complete.set_defaults(function=command_complete)

    adapt = commands.add_parser("adapt-field", help="strictly convert F x 6 field to PD1/PD2")
    adapt.add_argument("--mesh", required=True)
    adapt.add_argument("--field", required=True)
    adapt.add_argument("--output", required=True)
    adapt.set_defaults(function=command_adapt_field)

    diagnose = commands.add_parser(
        "diagnose-graph",
        help="write unified diagnostics for any structural graph schema",
    )
    diagnose.add_argument("--mesh", required=True)
    diagnose.add_argument("--graph", required=True)
    diagnose.add_argument("--output", required=True)
    diagnose.set_defaults(function=command_diagnose_graph)

    sparsify = commands.add_parser(
        "sparsify",
        help="prune unstable fragments and topology excess as whole arcs",
    )
    sparsify.add_argument("--mesh", required=True)
    sparsify.add_argument("--graph", required=True)
    sparsify.add_argument("--output", required=True)
    sparsify.set_defaults(function=command_sparsify)

    select = commands.add_parser("select", help="select whole arcs by MIQ compatibility")
    select.add_argument("--mesh", required=True)
    select.add_argument("--field", help=argparse.SUPPRESS)
    select.add_argument("--pd1", required=True)
    select.add_argument("--pd2", required=True)
    select.add_argument("--graph", required=True)
    select.add_argument("--output", required=True)
    _backend_options(select, qex=False)
    select.set_defaults(function=command_select)

    evaluate = commands.add_parser("evaluate", help="run staged MIQ/QEx backend gates")
    evaluate.add_argument("--mesh", required=True)
    evaluate.add_argument("--pd1", required=True)
    evaluate.add_argument("--pd2", required=True)
    structure = evaluate.add_mutually_exclusive_group(required=True)
    structure.add_argument("--graph")
    structure.add_argument("--edges")
    structure.add_argument("--no-structural-graph", action="store_true")
    evaluate.add_argument("--surface-p95-threshold", required=True, type=float)
    evaluate.add_argument("--surface-max-threshold", required=True, type=float)
    evaluate.add_argument("--output", required=True)
    _backend_options(evaluate, qex=True)
    evaluate.set_defaults(function=command_evaluate)

    validate_final = commands.add_parser(
        "validate-final",
        help="validate the final graph at 0.8x/1.0x/1.25x gsize and run QEx once",
    )
    validate_final.add_argument("--mesh", required=True)
    validate_final.add_argument("--pd1", required=True)
    validate_final.add_argument("--pd2", required=True)
    validate_final.add_argument("--graph", required=True)
    validate_final.add_argument("--surface-p95-threshold", required=True, type=float)
    validate_final.add_argument("--surface-max-threshold", required=True, type=float)
    validate_final.add_argument("--output", required=True)
    _backend_options(validate_final, qex=True)
    validate_final.set_defaults(function=command_validate_final)

    matrix = commands.add_parser("run-matrix", help="run an immutable explicit-argv matrix")
    matrix.add_argument("--spec", required=True)
    matrix.add_argument("--output", required=True)
    matrix.add_argument("--max-parallel", required=True, type=int, choices=(1, 2, 3))
    matrix.set_defaults(function=command_run_matrix)

    suite = commands.add_parser(
        "run-suite", help="run the frozen paired backend ablation suite"
    )
    suite.add_argument("--spec", required=True)
    suite.add_argument("--output", required=True)
    suite.set_defaults(function=command_run_suite)

    build_observations = commands.add_parser(
        "build-observations",
        help="strictly build 216 claim observations and whole-arc evidence",
    )
    build_observations.add_argument("--spec", required=True)
    build_observations.add_argument("--output", required=True)
    build_observations.set_defaults(function=command_build_observations)

    summarize = commands.add_parser(
        "summarize", help="strictly evaluate the three frozen paper claims"
    )
    summarize.add_argument("--observations", required=True)
    summarize.add_argument("--output", required=True)
    summarize.set_defaults(function=command_summarize)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        pair = (float(args.surface_p95_threshold), float(args.surface_max_threshold))
        if pair not in SURFACE_THRESHOLDS:
            raise ValueError(f"surface threshold pair is not predeclared: {pair}")
    args.function(args)
