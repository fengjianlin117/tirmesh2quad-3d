from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import structural_pipeline.evaluation.gates as gates_module

from structural_pipeline.cli import main as cli_main
from structural_pipeline.evaluation.gates import (
    gate1,
    gate2,
    gate3,
    load_polygon_obj,
    quality_metrics,
    surface_distance_diagnostics,
)
from structural_pipeline.core.io import (
    ContractError,
    load_structural_graph,
    load_triangle_obj,
    validate_structural_graph,
    write_pd_files,
)
from structural_pipeline.workflows.selection import (
    MIQConfig,
    MIQEvaluation,
    run_selection,
)
from structural_pipeline.workflows.forward_selection import select_forward_batches
from structural_pipeline.workflows.prefilter import prefilter_structural_arcs
from structural_pipeline.evaluation.uv import compatibility_key

from conftest import write_obj


CUBE_VERTICES = [
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
]
CUBE_QUADS = [
    (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
    (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
]


def test_topology_surface_and_quality_gates(tmp_path):
    triangles = []
    for a, b, c, d in CUBE_QUADS:
        triangles.extend([(a, b, c), (a, c, d)])
    tri = load_triangle_obj(write_obj(tmp_path / "cube_tri.obj", CUBE_VERTICES, triangles))
    quad_path = write_obj(tmp_path / "cube_quad.obj", CUBE_VERTICES, CUBE_QUADS)
    second = gate2(tri, quad_path)
    assert second["passed"], second
    third = gate3(tri, quad_path, p95_threshold=1e-5, max_threshold=1e-4)
    assert third["passed"], third
    quality = quality_metrics(quad_path)
    assert np.isclose(quality["scaled_jacobian"]["min"], 1.0)
    assert quality["planarity_normalized_by_mean_edge"]["max"] < 1e-12


def test_gate3_has_an_exact_fallback_without_python_igl(tmp_path, monkeypatch):
    triangles = []
    for a, b, c, d in CUBE_QUADS:
        triangles.extend([(a, b, c), (a, c, d)])
    tri = load_triangle_obj(
        write_obj(tmp_path / "fallback_tri.obj", CUBE_VERTICES, triangles)
    )
    quad_path = write_obj(tmp_path / "fallback_quad.obj", CUBE_VERTICES, CUBE_QUADS)
    monkeypatch.setitem(sys.modules, "igl", None)
    third = gate3(tri, quad_path, p95_threshold=1e-5, max_threshold=1e-4)
    assert third["passed"], third


def test_quality_planarity_uses_centered_fit_plane(tmp_path):
    vertices = [
        (0.0, 0.0, 0.2),
        (1.0, 0.0, -0.2),
        (1.0, 1.0, 0.2),
        (0.0, 1.0, -0.2),
    ]
    path = write_obj(
        tmp_path / "warped.obj",
        vertices,
        [(0, 1, 2, 3)],
    )
    quality = quality_metrics(path)
    planarity = quality["planarity_normalized_by_mean_edge"]["max"]
    assert 0.18 < planarity < 0.20


def test_gate1_requires_a_valid_reference():
    candidate = {
        "zero_count": 0,
        "flip_count": 0,
        "near_zero_count": 0,
        "p01_normalized_absolute_area": 1.0,
        "face_count": 1,
        "zero_face_ids": [],
    }
    result = gate1(None, candidate, miq_returncode=0)
    assert not result["passed"]
    assert result["reasons"] == ["reference UV diagnostics unavailable"]


def test_gate1_rejects_relocated_zero_face_with_unchanged_count():
    shared = {
        "face_count": 3,
        "zero_count": 1,
        "flip_count": 0,
        "near_zero_count": 0,
        "p01_normalized_absolute_area": 1.0,
    }
    reference = {**shared, "zero_face_ids": [0]}
    candidate = {**shared, "zero_face_ids": [1]}
    result = gate1(reference, candidate, miq_returncode=0)
    assert not result["passed"]
    assert result["reference_zero_face_ids"] == [0]
    assert result["candidate_zero_face_ids"] == [1]
    assert result["added_zero_face_ids"] == [1]
    assert result["reasons"] == [
        "candidate adds zero-area UV faces relative to reference"
    ]


def test_gate2_rejects_concave_or_inverted_quad(tmp_path):
    triangles = []
    for a, b, c, d in CUBE_QUADS:
        triangles.extend([(a, b, c), (a, c, d)])
    tri = load_triangle_obj(
        write_obj(tmp_path / "cube_input.obj", CUBE_VERTICES, triangles)
    )
    damaged = list(CUBE_VERTICES)
    damaged[6] = (-0.1047435, -1.7013054, 1.1728858)
    quad_path = write_obj(tmp_path / "cube_concave.obj", damaged, CUBE_QUADS)
    result = gate2(tri, quad_path)
    assert not result["passed"]
    assert result["diagnostics"]["invalid_corner_orientation_face_ids"]


def test_surface_p95_is_maximum_of_directional_p95(tmp_path, monkeypatch):
    triangles = []
    for a, b, c, d in CUBE_QUADS:
        triangles.extend([(a, b, c), (a, c, d)])
    tri = load_triangle_obj(
        write_obj(tmp_path / "surface_input.obj", CUBE_VERTICES, triangles)
    )
    quad = load_polygon_obj(
        write_obj(tmp_path / "surface_output.obj", CUBE_VERTICES, CUBE_QUADS)
    )
    calls = 0

    def fake_distances(points, *args, **kwargs):
        nonlocal calls
        values = np.ones(len(points), dtype=np.float64)
        if calls == 0:
            high_count = int(np.ceil(
                0.06 * gates_module._SURFACE_MIN_AREA_SAMPLES
            ))
            values[:high_count] = 100.0
        calls += 1
        return values

    monkeypatch.setattr(
        "structural_pipeline.evaluation.gates._distances_to_mesh",
        fake_distances,
    )
    diagnostics = surface_distance_diagnostics(tri, quad)
    directional = max(
        diagnostics["output_to_input"]["p95"],
        diagnostics["input_to_output"]["p95"],
    )
    assert diagnostics["symmetric"]["p95"] == directional
    assert diagnostics["symmetric"]["p95"] > diagnostics["pooled_diagnostic"]["p95"]


def test_surface_sampling_uses_fixed_triangles_for_nonplanar_quad():
    vertices = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
    ])
    triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    samples = gates_module._surface_samples(vertices, triangles)
    query = np.vstack((samples.area, samples.support))
    distances = gates_module._distances_to_mesh(query, vertices, triangles)
    assert np.max(distances) < 1e-12

    old_quad_mean = np.mean(vertices, axis=0, keepdims=True)
    old_distance = gates_module._distances_to_mesh(
        old_quad_mean, vertices, triangles
    )
    assert old_distance[0] > 0.1


def test_surface_sampling_population_is_area_controlled():
    vertices = np.asarray([
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [30.0, 0.0, 0.0],
        [32.0, 0.0, 0.0],
        [30.0, 1.0, 0.0],
    ])
    triangles = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    samples = gates_module._surface_samples(vertices, triangles)
    large_fraction = float(np.mean(samples.area_triangle_ids == 0))
    assert 0.985 < large_fraction < 0.995


def test_gate3_rejects_nonfinite_distance_backend(tmp_path, monkeypatch):
    triangles = []
    for a, b, c, d in CUBE_QUADS:
        triangles.extend([(a, b, c), (a, c, d)])
    tri = load_triangle_obj(
        write_obj(tmp_path / "nan_input.obj", CUBE_VERTICES, triangles)
    )
    quad_path = write_obj(tmp_path / "nan_output.obj", CUBE_VERTICES, CUBE_QUADS)
    monkeypatch.setattr(
        "structural_pipeline.evaluation.gates._distances_to_mesh",
        lambda *args, **kwargs: np.asarray([np.nan]),
    )
    result = gate3(tri, quad_path, p95_threshold=1e-5, max_threshold=1e-4)
    assert not result["passed"]
    json.dumps(result, allow_nan=False)


def test_quality_metrics_remain_finite_with_coincident_coordinates(tmp_path):
    vertices = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ]
    path = write_obj(tmp_path / "coincident_quad.obj", vertices, [(0, 1, 2, 3)])
    quality = quality_metrics(path)
    jacobian = quality["scaled_jacobian"]
    assert jacobian["min"] == -1.0
    assert jacobian["invalid_corner_count"] > 0
    assert jacobian["invalid_face_count"] == 1
    assert np.isfinite(jacobian["mean"])


def _diag(zero, bad):
    return {
        "face_count": max(4, zero, max(bad, default=-1) + 1),
        "zero_count": zero,
        "flip_count": 0,
        "near_zero_count": 0,
        "p01_normalized_absolute_area": 1.0,
        "zero_face_ids": list(range(zero)),
        "bad_face_ids": bad,
    }


def _evaluation(ids, diagnostics, path):
    return MIQEvaluation(
        tuple(sorted(ids)),
        0,
        diagnostics,
        compatibility_key(diagnostics, miq_failed=False),
        Path(path),
        {"returncode": 0},
    )


def _edge_arc(mesh, arc_id, edge, *, support=3, confidence=0.9):
    edge = (int(edge[0]), int(edge[1]))
    return {
        "arc_id": arc_id,
        "source": "geometry",
        "vertices": list(edge),
        "edges": [list(edge)],
        "closed": False,
        "length": float(np.linalg.norm(
            mesh.vertices[edge[1]] - mesh.vertices[edge[0]]
        )),
        "confidence": confidence,
        "incident_faces": list(mesh.edge_face_ids[edge]),
        "patches": [0],
        "fit_error": {
            "rms_normalized": 0.0,
            "normal_p95_deg": 0.0,
            "bic": 0.0,
        },
        "evidence": {
            "preset_support": {
                "strict": support >= 1,
                "balanced": support >= 2,
                "permissive": support >= 3,
            }
        },
    }


def _graph_from_arcs(mesh, arcs):
    return {
        "schema_version": "trimesh2quad.complete_structural_graph.v1",
        "index_base": 0,
        "mesh": {
            "sha256": mesh.sha256,
            "vertex_count": mesh.vertex_count,
            "face_count": mesh.face_count,
            "edge_count": mesh.edge_count,
            "face_order": "obj",
        },
        "face_patch_ids": [0] * mesh.face_count,
        "patches": [{"patch_id": 0}],
        "arcs": arcs,
        "candidate_edges": [list(edge) for edge in sorted({
            tuple(map(int, edge))
            for arc in arcs
            for edge in arc["edges"]
        })],
    }


def test_prefilter_removes_triangulation_fragments_and_bounds_topology(tmp_path):
    triangles = []
    perimeter = set()
    for first, second, third, fourth in CUBE_QUADS:
        triangles.extend([
            (first, second, third),
            (first, third, fourth),
        ])
        perimeter.update({
            tuple(sorted((first, second))),
            tuple(sorted((second, third))),
            tuple(sorted((third, fourth))),
            tuple(sorted((fourth, first))),
        })
    mesh = load_triangle_obj(
        write_obj(tmp_path / "cube_prefilter.obj", CUBE_VERTICES, triangles)
    )
    arcs = []
    promoted_diagonal = min(set(mesh.edges) - perimeter)
    for index, edge in enumerate(mesh.edges):
        support = 3 if edge in perimeter else 1
        if edge == promoted_diagonal:
            support = 2
        arcs.append(_edge_arc(
            mesh, f"geo-{index}", edge, support=support,
            confidence=support / 3.0,
        ))
    result = prefilter_structural_arcs(mesh, _graph_from_arcs(mesh, arcs))
    output = result["output_topology"]
    assert output["max_degree"] <= 3
    assert output["cycle_rank"] <= result["budgets"]["cycle_rank"]
    assert output["edge_count"] == len(perimeter)
    assert "unstable_single_edge_geometry_fragment" in result["rejection_reason_counts"]
    assert "vertex_degree_budget" in result["rejection_reason_counts"]


def test_prefilter_rejects_isolated_triangle_component(tetra_mesh):
    face_edges = [
        tuple(sorted((tetra_mesh.faces[0][index], tetra_mesh.faces[0][(index + 1) % 3])))
        for index in range(3)
    ]
    arcs = [
        _edge_arc(tetra_mesh, f"triangle-{index}", edge, support=2)
        for index, edge in enumerate(face_edges)
    ]
    result = prefilter_structural_arcs(
        tetra_mesh, _graph_from_arcs(tetra_mesh, arcs)
    )
    assert result["kept_arc_ids"] == []
    assert result["rejection_reason_counts"] == {
        "isolated_triangle_component": 3
    }


def test_prefilter_rejects_isolated_two_edge_chain(tetra_mesh):
    first = tuple(map(int, tetra_mesh.edges[0]))
    second = next(
        tuple(map(int, edge))
        for edge in tetra_mesh.edges[1:]
        if len(set(first) & set(map(int, edge))) == 1
    )
    arcs = [
        _edge_arc(tetra_mesh, "short-0", first, support=2),
        _edge_arc(tetra_mesh, "short-1", second, support=2),
    ]
    result = prefilter_structural_arcs(
        tetra_mesh, _graph_from_arcs(tetra_mesh, arcs)
    )
    assert result["kept_arc_ids"] == []
    assert result["rejection_reason_counts"] == {
        "isolated_short_component": 2
    }


def test_batched_selection_accounts_for_every_candidate(tetra_mesh, tmp_path):
    # Reuse real edges while allowing arc overlap, as complete geometry/field
    # graphs do.  IDs and confidence establish a deterministic weak-first order.
    arcs = [
        _edge_arc(
            tetra_mesh,
            f"geo-{index}",
            tetra_mesh.edges[index % len(tetra_mesh.edges)],
            confidence=(index + 1) / 10.0,
        )
        for index in range(8)
    ]
    graph = _graph_from_arcs(tetra_mesh, arcs)
    reference = _evaluation(set(), _diag(0, []), tmp_path / "reference")
    calls = []

    def evaluate(ids):
        calls.append(frozenset(ids))
        damaged = max(0, len(ids) - 4)
        return _evaluation(
            ids,
            _diag(damaged, list(range(damaged))),
            tmp_path / f"trial-{len(calls)}",
        )

    result = select_forward_batches(
        tetra_mesh, graph, reference, evaluate
    )
    assert result["success"]
    accounted = set(result["kept_arc_ids"]) | {
        item["arc_id"] for item in result["rejected"]
    }
    assert accounted == {arc["arc_id"] for arc in arcs}
    assert len(calls) <= 15


def test_run_selection_rechecks_miq_after_postselection_fragment_cleanup(
    tetra_mesh, tmp_path, monkeypatch
):
    arcs = [
        _edge_arc(tetra_mesh, f"geo-{index}", edge, support=2)
        for index, edge in enumerate(tetra_mesh.edges)
    ]
    graph = _graph_from_arcs(tetra_mesh, arcs)
    short_ids = {arcs[0]["arc_id"], arcs[1]["arc_id"]}

    def fake_select(mesh, graph, reference, evaluate, *, initial_arc_ids=None):
        final = evaluate(set(short_ids))
        return {
            "success": True,
            "failure": None,
            "kept_arc_ids": sorted(short_ids),
            "rejected": [],
            "iterations": [],
            "final_evaluation": final,
        }

    def fake_run_miq(
        mesh, pd1_path, pd2_path, out_dir, config, *, edges,
        selected_arc_ids=(),
    ):
        return _evaluation(set(selected_arc_ids), _diag(0, []), out_dir)

    monkeypatch.setattr(
        "structural_pipeline.workflows.selection.run_miq_only", fake_run_miq
    )
    output = tmp_path / "postselection-cleanup"
    report = run_selection(
        tetra_mesh, graph, tmp_path / "PD1", tmp_path / "PD2", output,
        MIQConfig(executable=tmp_path / "miq"),
        selector=fake_select,
    )
    assert report["success"]
    assert report["selected_arc_count"] == 0
    assert report["miq_evaluation_call_count"] == 3
    assert report["postselection_coherence"]["accepted"]
    assert set(report["postselection_coherence"]["removed_arc_ids"]) == short_ids
    selected = json.loads(
        (output / "selected_structural_graph.json").read_text(encoding="utf-8")
    )
    assert selected["arcs"] == []
    assert selected["candidate_edges"] == []


def test_selection_removes_whole_low_confidence_field_arc(tetra_mesh, tmp_path, monkeypatch):
    edge_geo, edge_field = tetra_mesh.edges[:2]
    def arc(arc_id, source, edge, confidence):
        return {
            "arc_id": arc_id,
            "source": source,
            "vertices": list(edge),
            "edges": [list(edge)],
            "closed": False,
            "length": float(np.linalg.norm(
                tetra_mesh.vertices[edge[1]] - tetra_mesh.vertices[edge[0]]
            )),
            "confidence": confidence,
            "incident_faces": list(tetra_mesh.edge_face_ids[edge]),
            "patches": [0],
            "fit_error": (
                {
                    "rms_normalized": 0.0,
                    "normal_p95_deg": 0.0,
                    "bic": 0.0,
                }
                if source == "geometry"
                else None
            ),
            "evidence": {"fixture": True},
        }
    graph = {
        "schema_version": "trimesh2quad.complete_structural_graph.v1",
        "index_base": 0,
        "mesh": {
            "sha256": tetra_mesh.sha256,
            "vertex_count": tetra_mesh.vertex_count,
            "face_count": tetra_mesh.face_count,
            "edge_count": tetra_mesh.edge_count,
            "face_order": "obj",
        },
        "face_patch_ids": [0] * tetra_mesh.face_count,
        "patches": [{"patch_id": 0}],
        "arcs": [
            arc("geo-0", "geometry", edge_geo, 0.9),
            arc("field-0", "field", edge_field, 0.1),
        ],
        "candidate_edges": [list(edge_geo), list(edge_field)],
    }
    reference = _evaluation(set(), _diag(0, []), tmp_path / "reference")
    def evaluate(ids):
        damaged = "field-0" in ids
        return _evaluation(
            ids,
            _diag(1 if damaged else 0, [0] if damaged else []),
            tmp_path / ("-".join(sorted(ids)) or "empty"),
        )
    result = select_forward_batches(tetra_mesh, graph, reference, evaluate)
    assert result["success"]
    assert result["kept_arc_ids"] == ["geo-0"]
    assert result["rejected"][0]["arc_id"] == "field-0"
    assert result["rejected"][0]["arc"]["edges"] == [list(edge_field)]

    def fake_run_miq(
        mesh, pd1_path, pd2_path, out_dir, config, *, edges,
        selected_arc_ids=(),
    ):
        ids = set(selected_arc_ids)
        diagnostics = (
            _diag(0, [])
            if edges is None
            else _diag(1 if "field-0" in ids else 0, [0] if "field-0" in ids else [])
        )
        return _evaluation(ids, diagnostics, out_dir)

    monkeypatch.setattr(
        "structural_pipeline.workflows.selection.run_miq_only", fake_run_miq
    )
    output = tmp_path / "selection_bundle"
    report = run_selection(
        tetra_mesh, graph, tmp_path / "unused-pd1", tmp_path / "unused-pd2",
        output, MIQConfig(executable=tmp_path / "unused-miq"),
    )
    selected = json.loads(
        (output / "selected_structural_graph.json").read_text(encoding="utf-8")
    )
    assert selected["input_geometry_arc_count"] == 1
    assert selected["input_field_arc_count"] == 1
    assert selected["geometry_arc_count"] == 1
    assert selected["field_arc_count"] == 0
    assert selected["selection"]["selected_field_arc_count"] == 0
    assert report["selected_geometry_arc_count"] == 1
    assert report["selected_field_arc_count"] == 0
    validate_structural_graph(
        selected, tetra_mesh, require_unique_global_edges=False
    )
    damaged_selected = json.loads(json.dumps(selected))
    damaged_selected["selection"]["selected_field_arc_count"] = 1
    with pytest.raises(ContractError, match="selection.selected_field_arc_count"):
        validate_structural_graph(
            damaged_selected, tetra_mesh, require_unique_global_edges=False
        )


def _single_arc_graph(mesh):
    edge = mesh.edges[0]
    return {
        "schema_version": "trimesh2quad.complete_structural_graph.v1",
        "index_base": 0,
        "mesh": {
            "sha256": mesh.sha256,
            "vertex_count": mesh.vertex_count,
            "face_count": mesh.face_count,
            "edge_count": mesh.edge_count,
            "face_order": "obj",
        },
        "face_patch_ids": [0] * mesh.face_count,
        "patches": [{"patch_id": 0}],
        "arcs": [{
            "arc_id": "geo-0",
            "source": "geometry",
            "vertices": list(edge),
            "edges": [list(edge)],
            "closed": False,
            "length": float(np.linalg.norm(
                mesh.vertices[edge[1]] - mesh.vertices[edge[0]]
            )),
            "confidence": 0.5,
            "incident_faces": list(mesh.edge_face_ids[edge]),
            "patches": [0],
            "fit_error": {
                "rms_normalized": 0.0,
                "normal_p95_deg": 0.0,
                "bic": 0.0,
            },
            "evidence": {"fixture": True},
        }],
        "candidate_edges": [list(edge)],
    }


def _pd_inputs(mesh, tmp_path):
    field = np.empty((mesh.face_count, 6), dtype=np.float64)
    for face_id, normal in enumerate(mesh.face_normals):
        axis = np.asarray([1.0, 0.0, 0.0])
        if abs(float(normal @ axis)) > 0.9:
            axis = np.asarray([0.0, 1.0, 0.0])
        first = np.cross(normal, axis)
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        field[face_id] = np.r_[first, second]
    pd1 = tmp_path / "PD1.txt"
    pd2 = tmp_path / "PD2.txt"
    write_pd_files(mesh, field, pd1, pd2)
    return pd1, pd2


def test_reference_miq_failure_publishes_evidence_and_cli_exits_three(
    tetra_mesh, tmp_path
):
    graph_path = tmp_path / "complete_graph.json"
    graph_path.write_text(
        json.dumps(_single_arc_graph(tetra_mesh)), encoding="utf-8"
    )
    pd1, pd2 = _pd_inputs(tetra_mesh, tmp_path)
    executable = tmp_path / "miq-fails"
    executable.write_text("#!/bin/sh\nexit 9\n", encoding="utf-8")
    executable.chmod(0o700)
    output = tmp_path / "selection-reference-failure"

    with pytest.raises(SystemExit) as stopped:
        cli_main([
            "select",
            "--mesh", str(tetra_mesh.path),
            "--pd1", str(pd1),
            "--pd2", str(pd2),
            "--graph", str(graph_path),
            "--output", str(output),
            "--miq-executable", str(executable),
            "--near-zero-threshold", "1e-5",
            "--gsize", "16",
            "--backend-timeout", "2",
        ])
    assert stopped.value.code == 3
    report = json.loads(
        (output / "compatibility_report.json").read_text(encoding="utf-8")
    )
    assert not report["success"]
    assert report["reference"]["returncode"] == 9
    assert not report["selected_graph_published"]
    assert report["diagnostic_input_graph_snapshot"] == "input_graph_snapshot.json"
    assert (output / "input_graph_snapshot.json").is_file()
    assert not (output / "selected_structural_graph.json").exists()
    assert not (output / "selected_hard_edges.txt").exists()


def test_all_worsening_loo_publishes_failure_without_consumable_selected_graph(
    tetra_mesh, tmp_path, monkeypatch
):
    graph = _single_arc_graph(tetra_mesh)
    pd1, pd2 = _pd_inputs(tetra_mesh, tmp_path)
    executable = tmp_path / "unused-miq"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o700)

    def fake_miq(
        mesh,
        pd1_path,
        pd2_path,
        out_dir,
        config,
        *,
        edges,
        selected_arc_ids=(),
    ):
        directory = Path(out_dir)
        directory.mkdir()
        if edges is None:
            diagnostics = _diag(0, [])
        elif selected_arc_ids:
            diagnostics = _diag(1, [0])
        else:
            diagnostics = _diag(2, [0])
        key = compatibility_key(diagnostics, miq_failed=False)
        record = {
            "returncode": 0,
            "selected_arc_ids": sorted(selected_arc_ids),
            "uv_diagnostics": diagnostics,
            "compatibility_key": list(key),
        }
        return MIQEvaluation(
            tuple(sorted(selected_arc_ids)), 0, diagnostics, key, directory, record
        )

    monkeypatch.setattr(
        "structural_pipeline.workflows.selection.run_miq_only", fake_miq
    )
    output = tmp_path / "selection-loo-failure"
    report = run_selection(
        tetra_mesh,
        graph,
        pd1,
        pd2,
        output,
        MIQConfig(executable=executable),
    )
    # The mandatory-first algorithm reuses the valid no-feature reference for
    # an empty baseline.  The harmful optional arc is rejected without
    # fabricating a backward-LOO failure on an empty hard-edge file.
    assert report["success"]
    assert report["retained_arc_ids"] == []
    assert report["selected_graph_published"]
    selected_path = output / "selected_structural_graph.json"
    assert load_structural_graph(selected_path, tetra_mesh)["arcs"] == []
    assert (output / "selected_hard_edges.txt").exists()
    iterations = [
        json.loads(line)
        for line in (output / "compatibility_iterations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert iterations[-1]["event"] == "final-primary-validation"
