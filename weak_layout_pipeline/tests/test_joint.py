from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from structural_graph.structural_pipeline.geometry.graph import (
    PRESETS,
    _arc_boundary_evidence_v2,
)
from weak_layout_pipeline.direction_field.adapter import DirectionField
from weak_layout_pipeline.pipeline.evaluate import (
    _nearest_polyline_segment,
    quality_metrics,
)
from weak_layout_pipeline.pipeline.joint import JointConfig
from weak_layout_pipeline.pipeline.mesh import Mesh, triangle_geometry, write_obj
from weak_layout_pipeline.size_field.constrained import solve_constrained_size_field
from weak_layout_pipeline.structural_lines.evidence import (
    _segment_segment_distance,
    compute_arc_evidence,
)
from weak_layout_pipeline.structural_lines.selection import (
    arc_utility,
    remove_fallback_arc,
    select_arcs,
    write_hard_edges,
)


@pytest.fixture
def tetra() -> Mesh:
    vertices = np.array(
        [[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]],
        dtype=float,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=int)
    return Mesh(vertices, faces)


@pytest.fixture
def field(tetra: Mesh) -> DirectionField:
    normals, _, _ = triangle_geometry(tetra)
    seed = np.tile([1.0, 0.0, 0.0], (tetra.face_count, 1))
    pd1 = seed - np.einsum("ij,ij->i", seed, normals)[:, None] * normals
    pd1 /= np.linalg.norm(pd1, axis=1)[:, None]
    return DirectionField(pd1, np.cross(normals, pd1), normals, {})


def _arc(
    identifier: str, edge: tuple[int, int], *, mandatory: bool = False
) -> dict[str, object]:
    u, v = edge
    return {
        "arc_id": identifier,
        "id": identifier,
        "source": "geometry",
        "constraint": "hard_mandatory" if mandatory else "candidate",
        "vertices": [u, v],
        "mesh_vertices": [u, v],
        "edges": [[min(u, v), max(u, v)]],
        "mesh_edges": [[min(u, v), max(u, v)]],
        "closed": False,
        "length": 1.0,
        "confidence": 0.8,
        "incident_faces": [0],
        "patches": [0],
        "fit_error": {"rms_normalized": 0.0, "normal_p95_deg": 0.0, "bic": 0.0},
        "evidence": {
            "mandatory_origin": "user_specified_boundary" if mandatory else None,
            "region_pair_boundary": {
                "utility": 0.8,
                "persistence": 1.0,
                "primitive_transition": False,
            },
        },
    }


def _evidence_row(
    arc: dict[str, object], *, field_error: float, real_error: float = 0.0
) -> dict[str, object]:
    return {
        "arc_id": arc["arc_id"],
        "state": "mandatory" if "mandatory" in str(arc["constraint"]) else "optional",
        "mandatory_reasons": ["test"] if "mandatory" in str(arc["constraint"]) else [],
        "source": "geometry",
        "arc": arc,
        "geometry": {"quality": 0.8, "persistence": 1.0},
        "field": {"normalized_error": field_error},
        "realizability": {
            "error": real_error,
            "capacity": None,
            "corridor_conflicts": [],
        },
    }


def test_sharp_edge_does_not_promote_all_same_patch_pair_arcs():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
        dtype=float,
    )
    first_edges = ((0, 1), (1, 2))
    second_edges = ((3, 4), (4, 5))
    all_edges = first_edges + second_edges
    mesh = SimpleNamespace(
        vertices=vertices,
        bbox_diagonal=float(
            np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
        ),
        edge_faces={
            edge: [(index, 0), (index + 4, 0)] for index, edge in enumerate(all_edges)
        },
        face_dihedral_deg=np.array([[45.0], [42.0], [5.0], [6.0], [0], [0], [0], [0]]),
    )
    fits = (
        SimpleNamespace(surface_type="plane"),
        SimpleNamespace(surface_type="plane"),
    )
    stability = {edge: 1.0 for edge in all_edges}
    sharp = _arc_boundary_evidence_v2(
        mesh, (0, 1), first_edges, fits, stability, PRESETS["permissive"]
    )
    smooth = _arc_boundary_evidence_v2(
        mesh, (0, 1), second_edges, fits, stability, PRESETS["permissive"]
    )
    assert sharp["classification"] == "mandatory"
    assert smooth["classification"] != "mandatory"
    assert "max_dihedral_deg" not in smooth


def test_mandatory_arc_is_never_deleted(tetra: Mesh):
    mandatory = _evidence_row(
        _arc("mandatory", (0, 1), mandatory=True), field_error=1.0
    )
    mandatory["geometry"]["quality"] = 0.0
    result = select_arcs(
        tetra, {"arcs": [mandatory]}, JointConfig(), stage="realizability_update"
    )
    assert result["selected_arc_ids"] == ["mandatory"]
    fallback, removed = remove_fallback_arc(result)
    assert removed is None
    assert fallback["selected_arc_ids"] == ["mandatory"]


def test_field_error_lowers_optional_utility():
    arc = _arc("optional", (0, 1))
    low = _evidence_row(arc, field_error=0.1)
    high = _evidence_row(arc, field_error=0.9)
    assert arc_utility(high, JointConfig()) < arc_utility(low, JointConfig())


def test_constrained_size_budget_bounds_gradation_and_residual(tetra: Mesh):
    row = _evidence_row(_arc("optional", (0, 1)), field_error=0.0)
    selection = {"selected_arcs": [row]}
    result = solve_constrained_size_field(
        tetra, selection, h0=2.0, config=JointConfig()
    )
    report = result["report"]
    assert report["budget"]["relative_error"] < 1.0e-9
    assert report["bounds"]["rho_minimum_realized"] >= 0.55 - 1.0e-10
    assert report["bounds"]["rho_maximum_realized"] <= 1.80 + 1.0e-10
    assert report["gradation"]["maximum_neighbor_ratio_realized"] <= 1.35 + 1.0e-9
    assert (
        report["capacity_final"]["mean_absolute_residual"]
        <= report["capacity_initial"]["mean_absolute_residual"] + 1.0e-10
    )


def test_final_graph_changes_the_constrained_size_field(tetra: Mesh):
    row = _evidence_row(_arc("optional", (0, 1)), field_error=0.0)
    empty = solve_constrained_size_field(
        tetra, {"selected_arcs": []}, h0=0.7, config=JointConfig()
    )
    selected = solve_constrained_size_field(
        tetra, {"selected_arcs": [row]}, h0=0.7, config=JointConfig()
    )
    assert not np.allclose(empty["rho"], selected["rho"])


def test_final_refinement_responds_when_selection_changes(tetra: Mesh):
    row = _evidence_row(_arc("optional", (0, 1)), field_error=0.0)
    initial = solve_constrained_size_field(
        tetra, {"selected_arcs": [row]}, h0=0.7, config=JointConfig()
    )
    final = solve_constrained_size_field(
        tetra,
        {"selected_arcs": []},
        h0=0.7,
        config=JointConfig(),
        initial_u=initial["u"],
    )
    assert not np.allclose(initial["rho"], final["rho"])
    assert (
        final["report"]["output_iterate_policy"]
        == "fifth projected joint-objective iterate for graph-dependent final refinement"
    )


def test_insufficient_corridor_rejects_lower_utility_optional(tetra: Mesh):
    high = _evidence_row(_arc("high", (0, 1)), field_error=0.0)
    low = _evidence_row(_arc("low", (2, 3)), field_error=0.1, real_error=0.9)
    low["realizability"]["corridor_conflicts"] = [
        {"other_arc_id": "high", "severity": 0.8}
    ]
    result = select_arcs(
        tetra, {"arcs": [low, high]}, JointConfig(), stage="realizability_update"
    )
    assert result["selected_arc_ids"] == ["high"]
    assert result["rejected"][0]["reason"] == "insufficient_corridor_capacity"


def test_joint_selection_and_size_are_deterministic(tetra: Mesh):
    rows = [
        _evidence_row(_arc("a", (0, 1)), field_error=0.0),
        _evidence_row(_arc("b", (2, 3)), field_error=0.2),
    ]
    first = select_arcs(
        tetra, {"arcs": copy.deepcopy(rows)}, JointConfig(), stage="initial"
    )
    second = select_arcs(
        tetra, {"arcs": copy.deepcopy(rows)}, JointConfig(), stage="initial"
    )
    assert first == second
    size_a = solve_constrained_size_field(tetra, first, h0=2.0, config=JointConfig())
    size_b = solve_constrained_size_field(tetra, second, h0=2.0, config=JointConfig())
    assert np.array_equal(size_a["rho"], size_b["rho"])


def test_zero_field_arcs_runs_normally(tetra: Mesh, field: DirectionField):
    graph = {"arcs": [_arc("geometry", (0, 1))]}
    evidence = compute_arc_evidence(tetra, field, graph)
    assert evidence["arc_count"] == 1
    assert all(row["source"] == "geometry" for row in evidence["arcs"])
    selection = select_arcs(tetra, evidence, JointConfig(), stage="initial")
    solve_constrained_size_field(tetra, selection, h0=2.0, config=JointConfig())


def test_field_arc_nested_persistence_evidence(tetra: Mesh, field: DirectionField):
    arc = _arc("field", (0, 1))
    arc["source"] = "field"
    arc["fit_error"] = None
    arc["evidence"] = {
        "persistence": {
            "persistence": 2.0 / 3.0,
            "endpoint_agreement_fraction": 2.0 / 3.0,
        }
    }
    evidence = compute_arc_evidence(tetra, field, {"arcs": [arc]})
    assert evidence["arcs"][0]["geometry"]["persistence"] == pytest.approx(2.0 / 3.0)


def test_fallback_removes_at_most_one_conflicting_optional(tetra: Mesh):
    rows = [
        _evidence_row(_arc("a", (0, 1)), field_error=0.0, real_error=0.2),
        _evidence_row(_arc("b", (2, 3)), field_error=0.0, real_error=0.4),
    ]
    selection = select_arcs(tetra, {"arcs": rows}, JointConfig(), stage="initial")
    fallback, removed = remove_fallback_arc(selection)
    assert removed is not None
    assert selection["selected_arc_count"] - fallback["selected_arc_count"] == 1


def test_fallback_does_not_remove_unrelated_optional(tetra: Mesh):
    row = _evidence_row(_arc("clean", (0, 1)), field_error=0.0, real_error=0.0)
    selection = select_arcs(tetra, {"arcs": [row]}, JointConfig(), stage="initial")
    fallback, removed = remove_fallback_arc(selection)
    assert removed is None
    assert fallback["selected_arc_ids"] == ["clean"]


def test_signed_jacobian_detects_reversed_quad():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    source = Mesh(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=int))
    good = Mesh(vertices, np.array([[0, 1, 2, 3]], dtype=int))
    reversed_quad = Mesh(vertices, np.array([[0, 3, 2, 1]], dtype=int))
    assert quality_metrics(good, source)["scaled_jacobian_min"] > 0.0
    assert quality_metrics(reversed_quad, source)["scaled_jacobian_min"] < 0.0


def test_continuous_segment_query_is_exact_for_long_edge():
    starts = np.array([[-10.0, 0.0, 0.0], [9.8, 1.0, 0.0]])
    ends = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0]])
    point = np.array([9.9, 0.1, 0.0])
    tree = cKDTree(0.5 * (starts + ends))
    distance, edge_id = _nearest_polyline_segment(
        point,
        starts,
        ends,
        tree,
        max_half_length=10.0,
    )
    assert edge_id == 0
    assert distance == pytest.approx(0.1)


def test_corridor_distance_uses_continuous_segments():
    distance = _segment_segment_distance(
        np.array([0.0, 0.0, 0.0]),
        np.array([10.0, 0.0, 0.0]),
        np.array([2.0, -1.0, 0.0]),
        np.array([2.0, 2.0, 0.0]),
    )
    assert distance == pytest.approx(0.0)


def test_all_selected_arcs_are_written_as_backend_hard_edges(
    tetra: Mesh, tmp_path: Path
):
    rows = [
        _evidence_row(_arc("a", (0, 1)), field_error=0.0),
        _evidence_row(_arc("b", (2, 3)), field_error=0.0),
    ]
    selection = select_arcs(tetra, {"arcs": rows}, JointConfig(), stage="initial")
    path = tmp_path / "hard_edges.txt"
    write_hard_edges(path, selection)
    written = {tuple(map(int, line.split())) for line in path.read_text().splitlines()}
    assert written == {(0, 1), (2, 3)}


def _fake_generation_factory(
    tetra: Mesh, field: DirectionField, graph: dict[str, object]
):
    def generate(*, output_dir, **_kwargs):
        output = Path(output_dir)
        adapter = output / "field_adapter"
        sparse = output / "sparse"
        adapter.mkdir(parents=True)
        sparse.mkdir()
        pd1 = adapter / "PD1.txt"
        pd2 = adapter / "PD2.txt"
        np.savetxt(pd1, np.column_stack((np.arange(tetra.face_count), field.pd1)))
        np.savetxt(pd2, np.column_stack((np.arange(tetra.face_count), field.pd2)))
        graph_path = sparse / "sparsified_structural_graph.json"
        graph_path.write_text(__import__("json").dumps(graph), encoding="utf-8")
        return {
            "sparse_graph": str(graph_path.resolve()),
            "pd1": str(pd1.resolve()),
            "pd2": str(pd2.resolve()),
            "field_arc_count": 0,
            "sparse_arc_count": len(graph["arcs"]),
        }

    return generate


def _successful_attempt(output: Path, name: str) -> dict[str, object]:
    backend = output / "backend" / name
    backend.mkdir(parents=True, exist_ok=True)
    quad = backend / "quad.obj"
    quad.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n", encoding="utf-8")
    evaluation = {
        "failure_categories": [],
        "quality": {"scaled_jacobian_p05": 1.0, "planarity_p95": 0.0},
        "surface": {"symmetric_p95_bbox": 0.0},
        "topology": {"quad_count": 1},
    }
    return {
        "name": name,
        "hard_edges": "fake",
        "backend": {
            "success": True,
            "miq": {"returncode": 0},
            "qex": {"returncode": 0, "argv": ["qex", "mesh", "miq", str(quad)]},
        },
        "evaluation": evaluation,
        "failure_categories": [],
        "success": True,
    }


def test_joint_backend_call_count_is_one_normally_and_two_with_fallback(
    tetra: Mesh, field: DirectionField, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import weak_layout_pipeline.pipeline.joint as joint

    mesh_path = tmp_path / "tetra.obj"
    write_obj(mesh_path, tetra)
    raw_field = tmp_path / "field.txt"
    np.savetxt(raw_field, np.column_stack((field.pd1, field.pd2)))
    miq = tmp_path / "miq"
    qex = tmp_path / "qex"
    miq.write_text("stub", encoding="utf-8")
    qex.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(joint, "_environment", lambda: {"test": True})

    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": []}),
    )
    calls: list[str] = []

    def success_once(*, name, output, **_kwargs):
        calls.append(name)
        return _successful_attempt(output, name)

    monkeypatch.setattr(joint, "_run_attempt", success_once)
    normal = joint.run_joint_pipeline(
        mesh_path=mesh_path,
        raw_field_path=raw_field,
        output_dir=tmp_path / "normal",
        miq_executable=miq,
        qex_executable=qex,
        target_quads=16,
    )
    assert normal["backend_call_count"] == 1
    assert calls == ["primary"]

    optional = _arc("optional", (0, 1))
    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": [optional]}),
    )
    calls.clear()

    def fail_then_pass(*, name, output, **_kwargs):
        calls.append(name)
        if name == "primary":
            return {
                "name": name,
                "hard_edges": "fake",
                "backend": {
                    "success": False,
                    "miq": {"returncode": 7},
                    "qex": {"returncode": None},
                },
                "evaluation": None,
                "failure_categories": ["backend_miq"],
                "success": False,
            }
        return _successful_attempt(output, name)

    monkeypatch.setattr(joint, "_run_attempt", fail_then_pass)
    fallback = joint.run_joint_pipeline(
        mesh_path=mesh_path,
        raw_field_path=raw_field,
        output_dir=tmp_path / "fallback",
        miq_executable=miq,
        qex_executable=qex,
        target_quads=16,
    )
    assert fallback["backend_call_count"] <= 2
    assert fallback["fallback"]["triggered"]
    assert calls == ["primary", "fallback"]


# --- miq-safe 回滚路径（此前完全没有测试，正是它藏住了那个 KeyError）---------


def _fake_miq_safe_selection(arcs: list[dict[str, object]]) -> dict[str, object]:
    """``select_miq_safe_arcs`` 的返回形状：只有 selection/audit/macro_graph。

    这里刻意**不**带 ``admission`` 键 —— 那正是曾经让回滚路径 KeyError 的地方。
    macro_graph 必须真的含这些弧：joint 会拿它重算 evidence 并按 arc_id 取行。
    """

    arc_ids = [str(arc["arc_id"]) for arc in arcs]
    rows = [
        {"arc_id": str(arc["arc_id"]), "arc": arc, "state": "optional"} for arc in arcs
    ]
    selection = {
        "schema_version": "weak-layout.arc-selection.v2",
        "stage": "miq_safe_coarse_layout",
        "method": "miq-safe-coarse-layout",
        "selected_arc_count": len(rows),
        "selected_mandatory_count": 0,
        "selected_optional_count": len(rows),
        "selected_arc_ids": arc_ids,
        "selected_arcs": rows,
        "hard_edges": [[0, 1]],
        "topology": {"edge_count": 1, "cycle_count": 0},
        "warnings": [],
    }
    audit = {
        "baseline_trial": {
            "miq_returncode": 0,
            "qex_returncode": 0,
            "scaled_jacobian_min": -0.03,
        },
        "admission": {"selected_arc_ids": arc_ids},
        "integer_closure": {"closure_checked": True, "cycles": 0},
    }
    return {"selection": selection, "audit": audit, "macro_graph": {"arcs": arcs}}


def _fake_trial_runner(**_kwargs):
    """reconcile_size_field 用的试跑器：总是通过，返回已接受的密度。"""

    def run_trial(density):
        return {
            "miq_returncode": 0,
            "qex_returncode": 0,
            "scaled_jacobian_min": -0.02,
            "failure_categories": [],
        }

    return run_trial


def test_miq_safe_fallback_rolls_back_the_last_admitted_arc(
    tetra: Mesh, field: DirectionField, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """论文 §3.3：最终 MIQ/QEx 失败时回滚**最后接受的那条**整弧。"""

    import weak_layout_pipeline.pipeline.joint as joint

    mesh_path = tmp_path / "tetra.obj"
    write_obj(mesh_path, tetra)
    raw_field = tmp_path / "field.txt"
    np.savetxt(raw_field, np.column_stack((field.pd1, field.pd2)))
    miq = tmp_path / "miq"
    qex = tmp_path / "qex"
    miq.write_text("stub", encoding="utf-8")
    qex.write_text("stub", encoding="utf-8")
    probe = tmp_path / "probe"
    probe.write_text("stub", encoding="utf-8")

    monkeypatch.setattr(joint, "_environment", lambda: {"test": True})
    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": []}),
    )
    arcs = [_arc("arc-a", (0, 1)), _arc("arc-b", (1, 2))]
    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": arcs}),
    )
    monkeypatch.setattr(
        joint,
        "select_miq_safe_arcs",
        lambda **_kwargs: _fake_miq_safe_selection(arcs),
    )
    monkeypatch.setattr(joint, "make_trial_runner", _fake_trial_runner)

    seen: list[tuple[str, list[str]]] = []

    def fail_then_pass(*, name, output, selection, **_kwargs):
        seen.append((name, list(selection.get("selected_arc_ids", ()))))
        if name == "primary":
            return {
                "name": name,
                "hard_edges": "fake",
                "backend": {
                    "success": False,
                    "miq": {"returncode": 7},
                    "qex": {"returncode": None},
                },
                "evaluation": None,
                "failure_categories": ["backend_miq"],
                "success": False,
            }
        return _successful_attempt(output, name)

    monkeypatch.setattr(joint, "_run_attempt", fail_then_pass)

    result = joint.run_joint_pipeline(
        mesh_path=mesh_path,
        raw_field_path=raw_field,
        output_dir=tmp_path / "miq_safe_fallback",
        miq_executable=miq,
        qex_executable=qex,
        target_quads=16,
        method="miq-safe-coarse-layout",
        probe_executable=probe,
    )

    assert result["fallback"]["triggered"]
    # 「最后接受的那条」是 arc-b，不是「最低 utility 的冲突弧」
    assert result["fallback"]["removed_arc_id"] == "arc-b"
    assert [name for name, _ in seen] == ["primary", "fallback"]
    assert seen[-1][1] == ["arc-a"]


def test_miq_safe_fallback_is_not_triggered_when_the_guard_holds(
    tetra: Mesh, field: DirectionField, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """guard 指标相对 baseline 没退化时不得回滚（口径：相对退化，不是全门集）。"""

    import weak_layout_pipeline.pipeline.joint as joint

    mesh_path = tmp_path / "tetra.obj"
    write_obj(mesh_path, tetra)
    raw_field = tmp_path / "field.txt"
    np.savetxt(raw_field, np.column_stack((field.pd1, field.pd2)))
    miq = tmp_path / "miq"
    qex = tmp_path / "qex"
    probe = tmp_path / "probe"
    for path in (miq, qex, probe):
        path.write_text("stub", encoding="utf-8")

    monkeypatch.setattr(joint, "_environment", lambda: {"test": True})
    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": []}),
    )
    arcs = [_arc("arc-a", (0, 1)), _arc("arc-b", (1, 2))]
    monkeypatch.setattr(
        joint,
        "generate_structural_graph",
        _fake_generation_factory(tetra, field, {"arcs": arcs}),
    )
    monkeypatch.setattr(
        joint,
        "select_miq_safe_arcs",
        lambda **_kwargs: _fake_miq_safe_selection(arcs),
    )
    monkeypatch.setattr(joint, "make_trial_runner", _fake_trial_runner)
    monkeypatch.setattr(
        joint,
        "_run_attempt",
        lambda *, name, output, **_kwargs: _successful_attempt(output, name),
    )

    result = joint.run_joint_pipeline(
        mesh_path=mesh_path,
        raw_field_path=raw_field,
        output_dir=tmp_path / "miq_safe_ok",
        miq_executable=miq,
        qex_executable=qex,
        target_quads=16,
        method="miq-safe-coarse-layout",
        probe_executable=probe,
    )

    assert not result["fallback"]["triggered"]
    assert result["backend_call_count"] == 1
