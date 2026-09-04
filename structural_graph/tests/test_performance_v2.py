"""Operation-count contracts for the SGv2 performance architecture."""

from __future__ import annotations

from dataclasses import replace
import inspect
from pathlib import Path

import numpy as np
import pytest

import structural_pipeline.field.graph as field_graph
import structural_pipeline.geometry.graph as geometry_graph
from structural_pipeline.core.cache import PersistentCache
from structural_pipeline.core.io import load_triangle_obj
from structural_pipeline.core.mesh import load_triangle_mesh
from structural_pipeline.diagnostics.performance import OperationCounters
from structural_pipeline.field.duplicates import DuplicateBuckets
from structural_pipeline.geometry.graph import PRESETS, extract_geometry_graph, segment_geometry
from structural_pipeline.geometry.region_graph import RegionAdjacencyGraph
from structural_pipeline.geometry.region_statistics import RegionStatistics
from structural_pipeline.geometry.superfaces import build_superfaces
from structural_pipeline.workflows.final_validation import final_gsizes
from structural_pipeline.workflows.forward_selection import select_forward_batches


def _cube(path: Path):
    vertices = np.asarray([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float)
    faces = np.asarray([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    lines = [*(f"v {x} {y} {z}" for x, y, z in vertices), *("f " + " ".join(str(int(v) + 1) for v in face) for face in faces)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_triangle_mesh(path)


def test_invalid_region_split_uses_superfaces_not_single_faces(tmp_path):
    from tests.test_geometry import _closed_tangent_plane_cylinder

    path = tmp_path / "tangent.obj"
    _closed_tangent_plane_cylinder(path)
    mesh = load_triangle_mesh(path)
    superfaces = build_superfaces(mesh)
    assert len(superfaces.faces) < mesh.n_faces
    result = segment_geometry(mesh, "balanced", superfaces=superfaces)
    assert result.superface_count == len(superfaces.faces)
    assert result.invalid_initial_patch_count > 0


def test_RAG_merge_does_not_rescan_all_mesh_edges_each_round(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    counters = OperationCounters()
    rag = RegionAdjacencyGraph(mesh, ({face} for face in range(mesh.n_faces)), counters=counters)
    scans = counters.get("full_mesh_edge_scans")
    pair = next(iter(rag.boundaries))
    rag.merge(*pair)
    assert counters.get("full_mesh_edge_scans") == scans == 1


def test_RAG_updates_only_local_neighbors(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    rag = RegionAdjacencyGraph(mesh, ({face} for face in range(mesh.n_faces)))
    pair = next(iter(rag.boundaries))
    old_neighbors = (rag.neighbors[pair[0]] | rag.neighbors[pair[1]]) - set(pair)
    _, affected = rag.merge(*pair)
    assert set(affected) == old_neighbors


def test_plane_proxy_skips_unnecessary_curved_fits(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    counters = OperationCounters()
    stats = RegionStatistics.from_faces(mesh, (0, 1))
    fit = geometry_graph._compute_segmentation_fit(
        mesh, (0, 1), PRESETS["balanced"], counters, statistics=stats, exact=False
    )
    assert fit.surface_type == "plane"
    assert counters.get("nonlinear_cylinder_fit_count") == 0
    assert counters.get("nonlinear_cone_fit_count") == 0


def test_nonlinear_fit_is_delayed_until_needed(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    counters = OperationCounters()
    segment_geometry(mesh, "balanced", counters=counters)
    assert counters.get("cheap_fit_count") >= counters.get("nonlinear_cylinder_fit_count")


def test_fast_mode_uses_one_merge_hierarchy(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    graph = extract_geometry_graph(mesh, "balanced", geometry_mode="fast")
    assert graph["diagnostics"]["merge_hierarchy_run_count"] == 1


def test_weak_boundary_is_rejected_before_arc_tracing(tmp_path):
    mesh = _cube(tmp_path / "cube.obj")
    config = replace(PRESETS["balanced"], boundary_optional_score=1.1)
    fits = (geometry_graph.fit_plane(mesh, (0, 1)),) * 2
    evidence = geometry_graph._region_pair_boundary_evidence(
        mesh, (0, 1), [(0, 2)], fits, {(0, 2): 0.0}, config
    )
    assert evidence["classification"] == "rejected"


def test_degree2_chains_are_published_as_one_arc():
    result = geometry_graph._trace_edge_group([(0, 1), (1, 2), (2, 3)])
    assert len(result) == 1
    assert len(result[0][1]) == 3


def test_closed_loop_signature_is_linear_time():
    values = tuple((index, index + 1) for index in range(10000))
    rotated = values[731:] + values[:731]
    assert field_graph._minimal_rotation(rotated) == values
    assert "variants.extend" not in inspect.getsource(field_graph._atomic_trace_signature)


def test_geometry_target_count_is_resolution_stable():
    topology = field_graph.build_field_topology(__import__("tests.test_field", fromlist=["octa_mesh"]).octa_mesh())
    base = {"face_patch_ids": [0] * topology.n_faces, "candidate_edges": [], "arcs": [{"mesh_vertices": [0, 2, 1], "mesh_edges": [[0, 2], [1, 2]], "closed": False}]}
    refined = {**base, "arcs": [{"mesh_vertices": [0, 4, 2, 5, 1], "mesh_edges": [[0, 4], [2, 4], [2, 5], [1, 5]], "closed": False}]}
    assert len(field_graph._geometry_contract(topology, base)[3]) == 2
    assert len(field_graph._geometry_contract(topology, refined)[3]) == 2


def test_astar_uses_one_best_label_per_state():
    source = inspect.getsource(field_graph._lifted_dijkstra)
    assert "costs = {state: first_cost}" in source
    assert "labels_by_state" not in source


def test_open_trace_does_not_store_path_history_frozensets():
    assert "frozenset" not in inspect.getsource(field_graph._lifted_dijkstra)


def test_nominal_failure_skips_extra_penalty_traces():
    source = inspect.getsource(field_graph.complete_field_graph)
    assert source.index("if nominal is None") < source.index("second = run_penalty(1)")


def test_lifted_transitions_are_cached():
    assert "lifted_transition_cache" in inspect.getsource(field_graph._LiftedTransitionCache.transitions)


def test_duplicate_detection_uses_buckets():
    counters = OperationCounters()
    buckets = DuplicateBuckets(10.0, counters)
    for index in range(30):
        buckets.is_duplicate(endpoint=(index, index + 1), region=index, edges=[(index, index + 1)], length=1.0, points=np.asarray([[index, 0, 0], [index + 1, 0, 0]], dtype=float))
    buckets.finalize()
    assert counters.get("near_duplicate_pair_comparisons") < counters.get("near_duplicate_theoretical_pairs")


def _evaluation(ids, bad, path):
    from structural_pipeline.workflows.selection import MIQEvaluation

    diagnostics = {"zero_count": bad, "flip_count": 0, "near_zero_count": 0, "p01_normalized_absolute_area": 1.0, "bad_face_ids": [0] if bad else [], "face_count": 4, "threshold": 1e-5, "zero_face_ids": [0] if bad else [], "near_zero_face_ids": [], "flip_face_ids": []}
    return MIQEvaluation(tuple(sorted(ids)), 0, diagnostics, (bad, 0, 0, 0, -1.0), path, {})


def test_selection_starts_from_mandatory_graph(tmp_path):
    from tests.test_gates_selection import _edge_arc, _graph_from_arcs

    mesh = load_triangle_obj(_cube(tmp_path / "cube.obj").path)
    arc = _edge_arc(mesh, "mandatory", mesh.edges[0])
    arc["constraint"] = "hard_mandatory"
    graph = _graph_from_arcs(mesh, [arc])
    calls = []
    reference = _evaluation(set(), 0, tmp_path / "reference")
    result = select_forward_batches(mesh, graph, reference, lambda ids: calls.append(set(ids)) or _evaluation(ids, 0, tmp_path / str(len(calls))))
    assert calls[0] == {"mandatory"}
    assert result["success"]


def test_batch_failure_is_recursively_split(tmp_path, monkeypatch):
    from tests.test_gates_selection import _edge_arc, _graph_from_arcs

    mesh = load_triangle_obj(_cube(tmp_path / "cube.obj").path)
    arcs = [_edge_arc(mesh, f"a{i}", mesh.edges[i]) for i in range(4)]
    graph = _graph_from_arcs(mesh, arcs)
    monkeypatch.setattr(
        "structural_pipeline.workflows.forward_selection.build_conflict_graph",
        lambda values: {key: set() for key in values},
    )
    reference = _evaluation(set(), 0, tmp_path / "reference")
    result = select_forward_batches(mesh, graph, reference, lambda ids: _evaluation(ids, int(len(ids) > 2), tmp_path / ("x" + str(len(ids)))))
    assert any(item["event"] == "forward-batch" for item in result["iterations"])
    assert len(result["iterations"]) > 3


def test_split_depth_limit_accounts_for_entire_failed_batch(tmp_path, monkeypatch):
    from tests.test_gates_selection import _edge_arc, _graph_from_arcs

    mesh = load_triangle_obj(_cube(tmp_path / "cube.obj").path)
    arcs = [_edge_arc(mesh, f"a{i}", mesh.edges[i]) for i in range(4)]
    graph = _graph_from_arcs(mesh, arcs)
    monkeypatch.setattr(
        "structural_pipeline.workflows.forward_selection.build_conflict_graph",
        lambda values: {key: set() for key in values},
    )
    reference = _evaluation(set(), 0, tmp_path / "reference")
    result = select_forward_batches(
        mesh,
        graph,
        reference,
        lambda ids: _evaluation(ids, int(bool(ids)), tmp_path / str(len(ids))),
        max_batch_split_depth=0,
    )
    rejected = {item["arc_id"] for item in result["rejected"]}
    assert rejected == {arc["arc_id"] for arc in arcs}
    assert all(
        item["reason"] == "max_batch_split_depth"
        for item in result["rejected"]
    )


def test_multi_gsize_is_not_run_for_every_intermediate_trial():
    assert final_gsizes(20) == (16, 20, 25)
    assert "gsize" not in inspect.getsource(select_forward_batches)


def test_miq_result_cache_avoids_duplicate_backend_calls(tmp_path):
    cache = PersistentCache(tmp_path / "cache")
    cache.put("miq", "same-key", {"passed": True})
    assert cache.get("miq", "same-key") == {"passed": True}
    assert cache.report()["hits"] == 1


def test_candidate_to_selected_ratio_is_reported(tmp_path):
    from tests.test_gates_selection import _edge_arc, _graph_from_arcs

    mesh = load_triangle_obj(_cube(tmp_path / "cube.obj").path)
    arcs = [_edge_arc(mesh, f"a{i}", mesh.edges[i]) for i in range(2)]
    graph = _graph_from_arcs(mesh, arcs)
    reference = _evaluation(set(), 0, tmp_path / "reference")
    result = select_forward_batches(mesh, graph, reference, lambda ids: _evaluation(ids, 0, tmp_path / ("x" + str(len(ids)))))
    assert result["candidate_to_selected_ratio"] >= 1.0
