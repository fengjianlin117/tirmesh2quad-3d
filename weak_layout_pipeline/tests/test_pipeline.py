from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from weak_layout_pipeline.direction_field.adapter import DirectionField, load_direction_field
from weak_layout_pipeline.direction_field.compatibility import audit_graph_compatibility, fourfold_error
from weak_layout_pipeline.pipeline.auto_gsize import AutoGSizePolicy, assess_candidate, coarse_gsize_candidates, estimate_seed_gsize, run_auto_gsize_search
from weak_layout_pipeline.pipeline.cli import build_parser
from weak_layout_pipeline.pipeline.fitting import Match, chain_is_continuous, should_rollback
from weak_layout_pipeline.pipeline.evaluate import GATE_PROFILES
from weak_layout_pipeline.pipeline.mesh import (
    Mesh,
    SurfaceProjector,
    edge_topology,
    load_obj,
    triangle_geometry,
    unique_edges,
    write_obj,
)
from weak_layout_pipeline.pipeline.run import final_success
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig, _weighted_face_graph, build_size_field, distinct_arc_spacing, multi_source_distance
from weak_layout_pipeline.structural_lines.roles import classify_roles


@pytest.fixture
def tetra() -> Mesh:
    vertices = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=int)
    return Mesh(vertices, faces)


@pytest.fixture
def field(tetra: Mesh) -> DirectionField:
    normals, _, _ = triangle_geometry(tetra)
    raw = np.tile([1.0, 0.0, 0.0], (tetra.face_count, 1))
    pd1 = raw - np.einsum("ij,ij->i", raw, normals)[:, None] * normals
    pd1 /= np.linalg.norm(pd1, axis=1)[:, None]
    pd2 = np.cross(normals, pd1)
    return DirectionField(pd1, pd2, normals, {})


@pytest.fixture
def graph() -> dict[str, object]:
    return {"arcs": [
        {"arc_id": "sharp", "source": "geometry", "constraint": "hard_mandatory", "mesh_vertices": [0, 1], "mesh_edges": [[0, 1]], "confidence": 1},
        {"arc_id": "soft", "source": "geometry", "constraint": "selected", "mesh_vertices": [1, 2], "mesh_edges": [[1, 2]], "confidence": .8},
        {"arc_id": "guide", "source": "field", "mesh_vertices": [2, 3], "mesh_edges": [[2, 3]], "confidence": .7},
    ]}


def _roles(graph, tmp_path=None):
    return classify_roles(graph, tmp_path)


def test_baseline_files_unchanged():
    root = os.environ.get("WEAK_BASELINE_ROOT")
    manifest = os.environ.get("WEAK_BASELINE_MANIFEST")
    if not root or not manifest:
        pytest.skip("baseline manifest integration environment not configured")
    expected = json.loads(Path(manifest).read_text())["files"]
    actual = {}
    for relative in expected:
        path = Path(root) / relative
        actual[relative] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    assert not {path: (row["sha256"], actual[path]) for path, row in expected.items() if row["sha256"] != actual[path]}


def test_field_face_order_and_tangent_frame(tetra, tmp_path):
    normals, _, _ = triangle_geometry(tetra)
    values = np.tile([1.0, 0.0, 0.0], (4, 1))
    pd1 = tmp_path / "PD1.txt"; pd2 = tmp_path / "PD2.txt"
    np.savetxt(pd1, np.column_stack((np.arange(4), values)))
    np.savetxt(pd2, np.column_stack((np.arange(4), np.cross(normals, values))))
    adapted = load_direction_field(tetra, pd1, pd2)
    assert np.allclose(np.linalg.norm(adapted.pd1, axis=1), 1)
    assert np.allclose(np.einsum("ij,ij->i", adapted.pd1, normals), 0)
    bad = np.column_stack(([1, 0, 2, 3], values)); np.savetxt(pd1, bad)
    with pytest.raises(ValueError, match="face order"): load_direction_field(tetra, pd1, pd2)


def test_fourfold_graph_field_alignment(tetra, field, graph):
    error, branch = fourfold_error(field.pd1[0], field.pd1[0], field.pd2[0])
    assert error == pytest.approx(0); assert branch == 0
    report = audit_graph_compatibility(tetra, field, graph)
    assert report["arc_count"] == 3
    assert all(row["max_degrees"] is None or 0 <= row["max_degrees"] <= 45 for row in report["arcs"])


def test_role_classification(graph):
    roles = _roles(graph)
    assert [len(roles["roles"][key]) for key in ("hard_feature", "soft_structure", "field_guide")] == [1, 1, 1]


def test_only_hard_features_export_to_miq(graph, tmp_path):
    _roles(graph, tmp_path)
    assert (tmp_path / "hard_feature_edges.txt").read_text().strip() == "0 1"


def test_uniform_density_equals_one(tetra, field, graph):
    result = build_size_field(tetra, field, _roles(graph), mode="uniform", config=SizeFieldConfig(), h0=1)
    assert np.array_equal(result["rho"], np.ones(4))


def test_density_positive_and_finite(tetra, field, graph):
    rho = build_size_field(tetra, field, _roles(graph), mode="full", config=SizeFieldConfig(), h0=1)["rho"]
    assert np.all(np.isfinite(rho) & (rho > 0))


def test_budget_normalization(tetra, field, graph):
    result = build_size_field(tetra, field, _roles(graph), mode="full", config=SizeFieldConfig(), h0=1)
    assert result["report"]["budget"]["ratio"] == pytest.approx(1, abs=1e-9)


def test_gradation_limit(tetra, field, graph):
    config = SizeFieldConfig(max_neighbor_ratio=1.1)
    rho = build_size_field(tetra, field, _roles(graph), mode="full", config=config, h0=1)["rho"]
    _, adjacency = edge_topology(tetra)
    assert max(max(rho[a], rho[b]) / min(rho[a], rho[b]) for a, b, _ in adjacency) <= 1.1 + 1e-8


def test_distinct_arc_spacing(tetra):
    dual, _ = _weighted_face_graph(tetra)
    spacing = distinct_arc_spacing(tetra, dual, {"hard_feature": {0: {"a"}}, "soft_structure": {2: {"b"}}, "field_guide": {}})
    assert np.all(np.isfinite(spacing)); assert np.all(spacing >= 0)
    absent = distinct_arc_spacing(tetra, dual, {"hard_feature": {0: {"same"}}, "soft_structure": {2: {"same"}}, "field_guide": {}})
    assert np.all(np.isinf(absent))


def test_distinct_arc_spacing_matches_per_arc_dijkstra(tetra):
    dual, _ = _weighted_face_graph(tetra)
    arc_faces = {
        "hard_feature": {0: {"a"}, 1: {"a", "b"}},
        "soft_structure": {2: {"b"}},
        "field_guide": {3: {"c"}},
    }
    optimized = distinct_arc_spacing(tetra, dual, arc_faces)
    sources = {"a": {0, 1}, "b": {1, 2}, "c": {3}}
    per_arc = [multi_source_distance(dual, faces) for faces in sources.values()]
    expected = np.sort(np.vstack(per_arc), axis=0)[:2].sum(axis=0)
    assert np.allclose(optimized, expected)


def test_size_field_deterministic(tetra, field, graph):
    args = dict(mesh=tetra, field=field, roles=_roles(graph), mode="full", config=SizeFieldConfig(), h0=1)
    assert np.array_equal(build_size_field(**args)["rho"], build_size_field(**args)["rho"])


def test_uniform_backend_equivalence(tmp_path):
    names = ["WEAK_MIQ", "LEGACY_MIQ", "MODEL4_MESH", "MODEL4_PD1", "MODEL4_PD2", "MODEL4_EDGES"]
    if any(not os.environ.get(name) for name in names): pytest.skip("MIQ equivalence environment not configured")
    mesh = load_obj(os.environ["MODEL4_MESH"]); density = tmp_path / "density.txt"; np.savetxt(density, np.ones(mesh.face_count))
    old = tmp_path / "old"; new = tmp_path / "new"; old.mkdir(); new.mkdir()
    old_prefix = old / "miq"; new_prefix = new / "miq"
    old_argv = [os.environ["LEGACY_MIQ"], os.environ["MODEL4_MESH"], os.environ["MODEL4_PD1"], os.environ["MODEL4_PD2"], str(old_prefix), "38", os.environ["MODEL4_EDGES"]]
    new_argv = [os.environ["WEAK_MIQ"], os.environ["MODEL4_MESH"], os.environ["MODEL4_PD1"], os.environ["MODEL4_PD2"], str(density), str(new_prefix), "38", os.environ["MODEL4_EDGES"]]
    assert subprocess.run(old_argv, timeout=180).returncode == 0
    assert subprocess.run(new_argv, timeout=180).returncode == 0
    for suffix in ("_mismatch.txt", "_seams.txt", "_singularities_detailed.txt"):
        assert np.array_equal(np.loadtxt(str(old_prefix) + suffix), np.loadtxt(str(new_prefix) + suffix))
    for suffix in ("_uv.txt", "_fuv.txt"):
        assert np.allclose(np.loadtxt(str(old_prefix) + suffix, skiprows=1), np.loadtxt(str(new_prefix) + suffix, skiprows=1), atol=1e-11, rtol=0)


def test_piecewise_density_changes_quad_size():
    result = os.environ.get("WEAK_SYNTHETIC_RESULT")
    if not result: pytest.skip("synthetic backend result not configured")
    payload = json.loads(Path(result).read_text())
    assert payload["high_density_median_edge"] < payload["low_density_median_edge"]
    assert payload["response_ratio"] < 0.9


def test_role_aware_backend_constraints(graph, tmp_path):
    roles = _roles(graph, tmp_path)
    submitted = {tuple(map(int, line.split())) for line in (tmp_path / "hard_feature_edges.txt").read_text().splitlines()}
    assert submitted == {(0, 1)}
    assert not submitted.intersection({(1, 2), (2, 3)})


def test_structural_matching_continuity():
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    assert chain_is_continuous((0, 1, 2, 3), edges)
    assert not chain_is_continuous((0, 2, 3), edges)


def test_fitting_rollback():
    base = {"success": True, "surface": {"symmetric_max_bbox": 1e-4}, "quality": {"scaled_jacobian_p05": .8, "planarity_p95": .01}, "structure": {"hard_feature": {"alignment_p95_bbox": .01}}}
    bad = {"success": False, "surface": {"symmetric_max_bbox": 2e-2}, "quality": {"scaled_jacobian_p05": .2, "planarity_p95": .2}, "structure": {"hard_feature": {"alignment_p95_bbox": .02}}}
    rollback, reasons = should_rollback(base, bad)
    assert rollback and len(reasons) >= 4


def test_final_success_requires_all_gates():
    assert final_success({"a": True, "b": True})
    assert not final_success({"a": True, "b": False})
    assert not final_success({})


def test_moderate_gate_profile_is_less_strict_than_release_profile():
    moderate = GATE_PROFILES["moderate"]
    strict = GATE_PROFILES["strict"]
    assert moderate.surface_p95_bbox >= strict.surface_p95_bbox
    assert moderate.surface_max_bbox >= strict.surface_max_bbox
    assert moderate.maximum_planarity_p95 >= strict.maximum_planarity_p95
    assert moderate.maximum_field_mean_degrees >= strict.maximum_field_mean_degrees
    assert moderate.minimum_structure_coverage <= strict.minimum_structure_coverage
    assert not moderate.gate_structure
    assert strict.gate_structure
    assert moderate.require_closed_topology
    assert strict.require_closed_topology


def test_surface_projector_uses_exact_triangle_distance():
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [1.0, -1.0, 0.0],
        ]
    )
    mesh = Mesh(vertices, np.asarray([[0, 1, 2], [3, 4, 5]]))
    projected, distances = SurfaceProjector(mesh).project(
        np.asarray([[9.0, 0.1, 0.0]])
    )
    assert distances[0] < 1e-12
    assert np.allclose(projected[0], [9.0, 0.1, 0.0])


def test_auto_gsize_schedule_and_quality_gate():
    policy = AutoGSizePolicy()
    candidates = coarse_gsize_candidates(448, policy)
    assert candidates == sorted(set(candidates))
    assert candidates[0] >= policy.absolute_min
    assert estimate_seed_gsize(448, policy) in candidates
    evaluation = {
        "miq": {"near_zero_uv_faces": 0, "orientation_flips": 0},
        "quality": {"scaled_jacobian_p05": 0.8, "planarity_p95": 0.05},
        "field_alignment": {"mean_degrees": 7.0},
        "structure": {"hard_feature": {"sample_count": 10, "coverage_within_h0": 1.0}},
    }
    assert assess_candidate({"success": True, "evaluation": evaluation}, policy)["passed"]
    evaluation["quality"]["planarity_p95"] = 0.5
    assert not assess_candidate({"success": True, "evaluation": evaluation}, policy)["passed"]


def test_auto_gsize_search_refines_first_passing_bracket(tmp_path):
    def run_candidate(gsize, output):
        passed = gsize >= 19
        return {
            "success": passed,
            "evaluation": {
                "miq": {"near_zero_uv_faces": 0, "orientation_flips": 0},
                "topology": {"quad_count": gsize * gsize},
                "quality": {"scaled_jacobian_p05": 0.8, "planarity_p95": 0.05},
                "field_alignment": {"mean_degrees": 7.0},
                "structure": {"hard_feature": {"sample_count": 0}},
            },
        }

    report = run_auto_gsize_search(
        face_count=702,
        output_dir=tmp_path / "search",
        run_candidate=run_candidate,
    )
    assert report["success"]
    assert report["chosen"]["gsize"] == 19
    assert [row["gsize"] for row in report["attempts"]] == [12, 16, 18, 19, 20]
    assert (tmp_path / "search" / "auto_gsize.json").is_file()


def test_generated_cli_defaults_to_current_pipeline():
    args = build_parser().parse_args([
        "--mesh", "mesh.obj", "--field", "field.txt", "--out", "run",
        "--miq", "adaptive-miq", "--qex", "qex",
    ])
    assert args.graph is None and args.gsize is None
    assert args.geometry_preset == "permissive"
    assert args.size_mode == "full"
    assert args.constraint_mode == "role-aware"
