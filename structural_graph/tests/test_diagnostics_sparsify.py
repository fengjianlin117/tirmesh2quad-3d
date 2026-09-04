from __future__ import annotations

import json

import numpy as np

from structural_pipeline.cli import main as cli_main
from structural_pipeline.core.io import validate_structural_graph
from structural_pipeline.diagnostics.graph import analyze_structural_graph
from structural_pipeline.workflows.sparsify import sparsify_structural_graph


def _arc(mesh, index, edge, *, support=2):
    edge = tuple(map(int, edge))
    return {
        "arc_id": f"geo-{index}",
        "source": "geometry",
        "vertices": list(edge),
        "edges": [list(edge)],
        "closed": False,
        "length": float(np.linalg.norm(
            mesh.vertices[edge[1]] - mesh.vertices[edge[0]]
        )),
        "confidence": support / 3.0,
        "incident_faces": list(mesh.edge_face_ids[edge]),
        "patches": [0],
        "fit_error": {
            "rms_normalized": 0.0,
            "normal_p95_deg": 0.0,
            "bic": 0.0,
        },
        "evidence": {
            "preset_support": {
                "strict": True,
                "balanced": support >= 2,
                "permissive": support >= 3,
            }
        },
    }


def _graph(mesh, arcs, schema="trimesh2quad.complete_structural_graph.v1"):
    value = {
        "schema_version": schema,
        "index_base": 0,
        "mesh": {
            "sha256": mesh.sha256,
            "vertex_count": mesh.vertex_count,
            "face_count": mesh.face_count,
            "edge_count": mesh.edge_count,
            "face_order": "obj",
        },
        "face_patch_ids": [0] * mesh.face_count,
        "patches": [{
            "patch_id": 0,
            "face_ids": list(range(mesh.face_count)),
            "area": float(np.sum(mesh.face_areas)),
        }],
        "arcs": arcs,
        "candidate_edges": [list(edge) for edge in sorted({
            tuple(edge) for arc in arcs for edge in arc["edges"]
        })],
    }
    if schema == "trimesh2quad.selected_structural_graph.v1":
        value.update({
            "geometry_arc_count": len(arcs),
            "field_arc_count": 0,
            "input_geometry_arc_count": len(arcs),
            "input_field_arc_count": 0,
            "selection": {
                "success": True,
                "miq_evaluation_call_count": 4,
                "elapsed_seconds": 1.25,
                "input_geometry_arc_count": len(arcs),
                "input_field_arc_count": 0,
                "selected_geometry_arc_count": len(arcs),
                "selected_field_arc_count": 0,
            },
        })
    return value


def test_unified_diagnostics_cover_geometry_complete_and_selected(tetra_mesh):
    arcs = [_arc(tetra_mesh, 0, tetra_mesh.edges[0], support=3)]
    for schema in (
        "trimesh2quad.geometry_structural_graph.v1",
        "trimesh2quad.complete_structural_graph.v1",
        "trimesh2quad.selected_structural_graph.v1",
    ):
        graph, rows = analyze_structural_graph(
            tetra_mesh, _graph(tetra_mesh, arcs, schema)
        )
        assert graph["arc_count"] == 1
        assert graph["unique_candidate_edge_count"] == 1
        assert graph["singleton_arc_fraction"] == 1.0
        assert graph["cycle_rank"] == 0
        row = rows[0]
        assert row["edge_count"] == 1
        assert row["length_normalized_by_bbox_diagonal"] > 0.0
        assert row["patch_areas"]
        assert row["min_patch_area_fraction"] == 1.0
        assert row["preset_support_count"] == 3
        assert 0.0 <= row["structural_score"] <= 1.0
        assert len(row["endpoint_degrees"]) == 2
        if schema == "trimesh2quad.selected_structural_graph.v1":
            assert row["retained"] is True
            assert row["decision_reason"] == "present_in_selected_graph"
            assert graph["runtime"]["miq_evaluation_call_count"] == 4
            assert graph["runtime"]["selection_elapsed_seconds"] == 1.25
        else:
            assert row["retained"] is None
            assert row["decision_reason"] == "not_yet_selected_or_rejected"


def test_sparsify_cli_is_atomic_auditable_and_whole_arc(tetra_mesh, tmp_path):
    face = list(map(int, tetra_mesh.faces[0]))
    face_edges = [
        tuple(sorted((face[index], face[(index + 1) % 3])))
        for index in range(3)
    ]
    arcs = [
        _arc(tetra_mesh, index, edge, support=2)
        for index, edge in enumerate(face_edges)
    ]
    source = _graph(tetra_mesh, arcs)
    source_path = tmp_path / "complete.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    output = tmp_path / "sparse"

    cli_main([
        "sparsify",
        "--mesh", str(tetra_mesh.path),
        "--graph", str(source_path),
        "--output", str(output),
    ])
    assert {path.name for path in output.iterdir()} == {
        "arc_diagnostics.json",
        "graph_diagnostics.json",
        "input_graph_snapshot.json",
        "rejected_arcs.json",
        "sparsification_report.json",
        "sparsified_candidate_edges.txt",
        "sparsified_structural_graph.json",
        "summary.md",
    }
    sparse = json.loads(
        (output / "sparsified_structural_graph.json").read_text(encoding="utf-8")
    )
    normalized = validate_structural_graph(
        sparse, tetra_mesh, require_unique_global_edges=False
    )
    assert normalized["arcs"] == []
    assert normalized["candidate_edges"] == []
    assert sparse["sparsification"]["whole_arc_only"]
    assert not sparse["sparsification"]["backend_compatibility_verified"]
    rows = json.loads(
        (output / "arc_diagnostics.json").read_text(encoding="utf-8")
    )["arcs"]
    assert len(rows) == 3
    assert all(row["retained"] is False for row in rows)
    assert {row["decision_reason"] for row in rows} == {
        "isolated_triangle_component"
    }
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "## Sparsified output" in summary
    assert "- Arcs / edges: 0 / 0" in summary
    assert "- isolated_triangle_component: 3" in summary


def test_sparsify_function_does_not_mutate_input(tetra_mesh):
    arcs = [_arc(tetra_mesh, 0, tetra_mesh.edges[0], support=1)]
    graph = _graph(tetra_mesh, arcs)
    snapshot = json.dumps(graph, sort_keys=True)
    result = sparsify_structural_graph(tetra_mesh, graph)
    assert json.dumps(graph, sort_keys=True) == snapshot
    assert result["input_graph"]["arcs"]
    assert result["sparse_graph"]["arcs"] == []
