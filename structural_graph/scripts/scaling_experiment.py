"""Deterministic three-resolution geometry scaling experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trimesh

from structural_pipeline.core.mesh import load_triangle_mesh
from structural_pipeline.diagnostics.performance import OperationCounters
from structural_pipeline.experiments.performance import scaling_exponent
from structural_pipeline.geometry.graph import extract_geometry_graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--low")
    parser.add_argument(
        "--shape",
        choices=("input", "cylinder"),
        default="input",
        help="Use --low, or generate a simple deterministic cylinder CAD input.",
    )
    parser.add_argument("--medium", help="deprecated; medium is deterministically subdivided from --low")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    if args.shape == "cylinder":
        low_path = inputs / "cylinder_low.obj"
        low_mesh = trimesh.creation.cylinder(radius=1.0, height=2.0, sections=16)
        low_mesh.export(low_path)
    else:
        if not args.low:
            parser.error("--low is required when --shape=input")
        low_path = Path(args.low)
        low_mesh = trimesh.load(low_path, process=False)
    medium_path = inputs / "medium_subdivide_once.obj"
    high_path = inputs / "high_subdivide_twice.obj"
    medium_vertices, medium_faces = trimesh.remesh.subdivide(
        low_mesh.vertices, low_mesh.faces
    )
    trimesh.Trimesh(
        vertices=medium_vertices, faces=medium_faces, process=False
    ).export(medium_path)
    high_vertices, high_faces = trimesh.remesh.subdivide(
        medium_vertices, medium_faces
    )
    trimesh.Trimesh(
        vertices=high_vertices, faces=high_faces, process=False
    ).export(high_path)
    rows = []
    for level, path in (("low", low_path), ("medium", medium_path), ("high", high_path)):
        mesh = load_triangle_mesh(path)
        counters = OperationCounters()
        tracemalloc.start()
        started = time.perf_counter()
        graph = extract_geometry_graph(
            mesh,
            "balanced",
            geometry_mode="fast",
            counters=counters,
            code_version="scaling-v2",
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "level": level,
                "mesh_path": str(path),
                "face_count": mesh.n_faces,
                "mesh_edge_count": len(mesh.edge_faces),
                "superface_count": graph["diagnostics"]["superface_count"],
                "fit_patch_count": len(graph["patches"]),
                "structural_region_count": len(graph["patches"]),
                "semantic_geometry_arc_count": len(graph["arcs"]),
                "field_candidate_arc_count": 0,
                "pre_miq_arc_count": len(graph["arcs"]),
                "final_selected_arc_count": "",
                "arc_mesh_edge_count": len(graph["candidate_edges"]),
                "geometry_runtime_seconds": elapsed,
                "field_runtime_seconds": "",
                "selection_runtime_seconds": "",
                "peak_python_bytes": peak,
                **counters.to_dict(),
            }
        )
    exponent = scaling_exponent(
        [int(row["face_count"]) for row in rows],
        [float(row["geometry_runtime_seconds"]) for row in rows],
    )
    with (root / "scaling_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "schema_version": "trimesh2quad.scaling.v2",
        "simplification_or_refinement": {
            "method": "deterministic midpoint subdivision",
            "medium_source": str(low_path),
            "high_source": str(medium_path),
            "formal_inputs_modified": False,
            "sharp_feature_note": "existing edges are retained by subdivision",
        },
        "geometry_scaling_exponent_p": exponent,
        "rows": rows,
    }
    (root / "scaling_results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Resolution Scaling Results",
        "",
        "The high input is a deterministic midpoint subdivision stored only in this run.",
        f"Estimated geometry exponent `p = {exponent:.6f}`.",
        "",
        "| level | faces | superfaces | patches | arcs | seconds | nonlinear fits | full edge scans | RAG pops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['level']} | {row['face_count']} | {row['superface_count']} | {row['fit_patch_count']} | {row['semantic_geometry_arc_count']} | {row['geometry_runtime_seconds']:.6f} | {row['nonlinear_cylinder_fit_count'] + row['nonlinear_cone_fit_count']} | {row.get('full_mesh_edge_scans', 0)} | {row['RAG_heap_pops']} |"
        )
    lines.extend([
        "",
        "Field/selection columns are intentionally blank: no resolution-matched learned field was available, so values were not fabricated.",
    ])
    (root / "scaling_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
