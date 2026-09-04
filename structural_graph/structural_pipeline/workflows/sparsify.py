"""Publish a sparse whole-arc graph before expensive MIQ compatibility checks."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from ..core.io import (
    Mesh,
    atomic_output_dir,
    graph_edges,
    validate_structural_graph,
    write_edges,
    write_json,
)
from ..diagnostics.graph import analyze_structural_graph, summary_markdown
from .prefilter import PrefilterConfig, prefilter_structural_arcs


def sparsify_structural_graph(
    mesh: Mesh,
    graph: Mapping[str, Any],
    config: PrefilterConfig | None = None,
) -> dict[str, Any]:
    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    prefilter = prefilter_structural_arcs(mesh, normalized, config)
    kept = set(prefilter["kept_arc_ids"])
    retained_arcs = [
        arc for arc in normalized["arcs"]
        if str(arc["arc_id"]) in kept
    ]
    input_sources = Counter(arc["source"] for arc in normalized["arcs"])
    output_sources = Counter(arc["source"] for arc in retained_arcs)
    sparse = dict(normalized)
    # This remains a candidate graph.  Only the MIQ compatibility workflow may
    # Publish the selected graph schema only after MIQ compatibility succeeds.
    sparse["schema_version"] = "trimesh2quad.complete_structural_graph.v1"
    sparse["arcs"] = retained_arcs
    sparse["candidate_edges"] = [list(edge) for edge in graph_edges(sparse)]
    sparse["input_geometry_arc_count"] = int(input_sources["geometry"])
    sparse["input_field_arc_count"] = int(input_sources["field"])
    sparse["geometry_arc_count"] = int(output_sources["geometry"])
    sparse["field_arc_count"] = int(output_sources["field"])
    sparse["sparsification"] = {
        "policy": prefilter["policy"],
        "backend_compatibility_verified": False,
        "whole_arc_only": True,
        "input_arc_count": prefilter["input_arc_count"],
        "retained_arc_count": prefilter["kept_arc_count"],
        "rejected_arc_count": prefilter["rejected_arc_count"],
        "retained_arc_ids": sorted(kept),
        "rejected_arc_ids": prefilter["rejected_arc_ids"],
        "config": prefilter["config"],
        "budgets": prefilter["budgets"],
    }
    sparse = validate_structural_graph(
        sparse, mesh, require_unique_global_edges=False
    )

    rejected = {item["arc_id"]: item for item in prefilter["rejected"]}
    decisions = {
        str(arc["arc_id"]): (
            {
                "retained": True,
                "stage": "topology-prefilter-v1",
                "reason": "retained_for_miq_compatibility_check",
            }
            if str(arc["arc_id"]) in kept
            else {
                "retained": False,
                "stage": rejected[str(arc["arc_id"])]["stage"],
                "reason": rejected[str(arc["arc_id"])]["reason"],
            }
        )
        for arc in normalized["arcs"]
    }
    graph_diagnostics, arc_diagnostics = analyze_structural_graph(
        mesh, normalized, decisions=decisions
    )
    graph_diagnostics["sparsified_output"] = {
        "arc_count": len(retained_arcs),
        **prefilter["output_topology"],
        "rejection_reason_counts": prefilter["rejection_reason_counts"],
    }
    return {
        "input_graph": normalized,
        "sparse_graph": sparse,
        "prefilter": prefilter,
        "graph_diagnostics": graph_diagnostics,
        "arc_diagnostics": arc_diagnostics,
    }


def write_sparsify_outputs(result: Mapping[str, Any], output_dir: str | Path) -> Path:
    with atomic_output_dir(output_dir) as work:
        write_json(work / "input_graph_snapshot.json", result["input_graph"])
        write_json(
            work / "sparsified_structural_graph.json", result["sparse_graph"]
        )
        write_edges(
            work / "sparsified_candidate_edges.txt",
            graph_edges(result["sparse_graph"]),
        )
        write_json(work / "graph_diagnostics.json", result["graph_diagnostics"])
        write_json(
            work / "arc_diagnostics.json",
            {
                "schema_version": "trimesh2quad.arc_diagnostics.v2",
                "arcs": result["arc_diagnostics"],
            },
        )
        write_json(
            work / "sparsification_report.json",
            {
                key: value
                for key, value in result["prefilter"].items()
                if key != "rejected"
            },
        )
        write_json(
            work / "rejected_arcs.json",
            {
                "schema_version": "trimesh2quad.rejected_arcs.v2",
                "arcs": result["prefilter"]["rejected"],
            },
        )
        (work / "summary.md").write_text(
            summary_markdown(result["graph_diagnostics"]), encoding="utf-8"
        )
    return Path(output_dir).resolve()


__all__ = ["sparsify_structural_graph", "write_sparsify_outputs"]
