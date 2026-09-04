from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

import structural_pipeline.experiments.suite as suite_module
from structural_pipeline.cli import build_parser, main as cli_main
from structural_pipeline.core.io import (
    ContractError, graph_edges, load_triangle_obj, sha256_file, write_edges,
    write_json,
)
from structural_pipeline.experiments.suite import (
    ALIGNMENT_PENALTIES,
    PAIRED_SEEDS,
    PRIMARY_ARMS,
    PROTOCOL_DAG,
    SUITE_SCHEMA,
    SuiteInfrastructureError,
    TERMINAL_ARMS,
    run_paired_backend_suite,
    validate_protocol_invariants,
    validate_suite_spec,
)
from structural_pipeline.field.graph import FieldCompletionError

from conftest import TETRA_FACES, TETRA_VERTICES, write_obj


def _field(mesh):
    reference = np.tile([1.0, 0.0, 0.0], (mesh.face_count, 1))
    parallel = np.abs(np.einsum("ij,ij->i", reference, mesh.face_normals)) > 0.8
    reference[parallel] = [0.0, 1.0, 0.0]
    alpha = reference - np.einsum(
        "ij,ij->i", reference, mesh.face_normals
    )[:, None] * mesh.face_normals
    alpha /= np.linalg.norm(alpha, axis=1)[:, None]
    beta = np.cross(mesh.face_normals, alpha)
    return np.concatenate((alpha, beta), axis=1)


def _fixture(tmp_path: Path, *, terminal: bool = True):
    mesh_path = write_obj(
        tmp_path / "model4_tri.obj", TETRA_VERTICES, TETRA_FACES
    )
    mesh = load_triangle_obj(mesh_path)
    base = tmp_path / "base.npy"
    geometry = tmp_path / "geometry.npy"
    field = _field(mesh)
    np.save(base, field)
    np.save(geometry, np.concatenate((field[:, 3:], -field[:, :3]), axis=1))
    terminal_base = tmp_path / "terminal_base.npy"
    terminal_geometry = tmp_path / "terminal_geometry.npy"
    np.save(terminal_base, field)
    np.save(terminal_geometry, np.concatenate((field[:, 3:], -field[:, :3]), axis=1))

    def checkpoint_report(path, field_path, angle_init):
        report = {
            "schema_version": "trimesh2quad.neurcross.research_checkpoint.v1",
            "step": 1500,
            "completed_updates": 1500,
            "seed": 3627473,
            "mesh_sha256": mesh.sha256,
            "face_count": mesh.face_count,
            "grid_res": 2,
            "angle_init": angle_init,
            "field_state": "step_1500",
            "cross_field": {
                "rows": mesh.face_count,
                "columns": 6,
                "sha256": sha256_file(field_path),
            },
        }
        if angle_init == "geometry":
            report["geometry_initialization"] = {
                "schema_version": "trimesh2quad.neurcross.geometry_prefit.v1"
            }
        write_json(path, report)

    def terminal_report(path, field_path, angle_init):
        provenance = {
            "seed": 3627473,
            "mesh_sha256": mesh.sha256,
            "grid_res": 2,
            "angle_init": angle_init,
            "field_state": "automatic_terminal",
            "termination": "automatic",
            "automatic_terminal": True,
        }
        if angle_init == "geometry":
            provenance["geometry_initialization"] = {
                "schema_version": "trimesh2quad.neurcross.geometry_prefit.v1"
            }
        write_json(path, {
            "schema_version": 1,
            "termination": "automatic",
            "completed_updates": 2000,
            "end_to_end_elapsed_seconds": 1.25,
            "research_provenance": provenance,
            "terminal_cross_field": {
                "rows": mesh.face_count,
                "columns": 6,
                "sha256": sha256_file(field_path),
            },
        })

    base_report = tmp_path / "base_report.json"
    geometry_report = tmp_path / "geometry_report.json"
    terminal_base_report = tmp_path / "terminal_base_report.json"
    terminal_geometry_report = tmp_path / "terminal_geometry_report.json"
    checkpoint_report(base_report, base, "random")
    checkpoint_report(geometry_report, geometry, "geometry")
    terminal_report(terminal_base_report, terminal_base, "random")
    terminal_report(terminal_geometry_report, terminal_geometry, "geometry")
    edge = mesh.edges[0]
    arc = {
        "arc_id": "geometry-0",
        "source": "geometry",
        "vertices": list(edge),
        "edges": [list(edge)],
        "closed": False,
        "length": float(np.linalg.norm(
            mesh.vertices[edge[1]] - mesh.vertices[edge[0]]
        )),
        "confidence": 1.0,
        "incident_faces": list(mesh.edge_face_ids[edge]),
        "patches": [0],
        "fit_error": {"rms_normalized": 0.0, "normal_p95_deg": 0.0, "bic": 0.0},
        "evidence": {"fixture": True},
    }
    graph = {
        "schema_version": "trimesh2quad.geometry_structural_graph.v1",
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
        "arcs": [arc],
        "candidate_edges": [list(edge)],
    }
    graph_path = tmp_path / "geometry.json"
    write_json(graph_path, graph)
    miq = tmp_path / "miq"
    qex = tmp_path / "qex"
    miq.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    qex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    miq.chmod(0o755)
    qex.chmod(0o755)
    spec = {
        "schema_version": SUITE_SCHEMA,
        "mesh_id": "model4_tri.obj",
        "dataset_split": "development",
        "mesh": str(mesh_path),
        "seed": 3627473,
        "primary_step": 1500,
        "grid_res": 2,
        "field_base": str(base),
        "field_base_report": str(base_report),
        "field_geometry": str(geometry),
        "field_geometry_report": str(geometry_report),
        "geometry_graph": str(graph_path),
        "miq_executable": str(miq),
        "qex_executable": str(qex),
        "near_zero_threshold": 1e-5,
        "surface_p95_threshold": 1e-3,
        "surface_max_threshold": 1e-2,
        "alignment_penalties": [1.0, 4.0, 16.0],
        "backend_timeout_seconds": 30,
        "terminal_fields": {
            "base": str(terminal_base),
            "base_report": str(terminal_base_report),
            "geometry": str(terminal_geometry),
            "geometry_report": str(terminal_geometry_report),
        },
    }
    return spec


def _complete_result(graph):
    complete = copy.deepcopy(graph)
    complete["schema_version"] = "trimesh2quad.complete_structural_graph.v1"
    complete["geometry_arc_count"] = sum(
        arc["source"] == "geometry" for arc in complete["arcs"]
    )
    complete["field_arc_count"] = sum(
        arc["source"] == "field" for arc in complete["arcs"]
    )
    complete["singularity_audit"] = {
        "miq_cross_validation": {
            "support_match": True,
            "residue_mismatches": [],
            "exact_match": True,
        }
    }
    return {
        "field_arcs": {
            "schema_version": "trimesh2quad.field_arcs.v1",
            "index_base": 0,
            "mesh": complete["mesh"],
            "arcs": [],
        },
        "complete_graph": complete,
    }


def _install_mocks(
    monkeypatch, calls, *, fail_base_completion=False, infra=False,
    selection_failure=None, reference_mismatch=None,
    completion_cross_mismatch=False,
):
    def reference_record():
        return {
            "returncode": 0,
            "timed_out": False,
            "compatibility_key": [0, 0, 0, 0, -1.0],
            "uv_diagnostics": {
                "zero_count": 0,
                "flip_count": 0,
                "near_zero_count": 0,
                "p01_normalized_absolute_area": 1.0,
            },
            "uv_diagnostic_error": None,
        }

    def fake_evaluate(
        mesh, pd1, pd2, output, miq, qex, *, structural_edges,
        p95_threshold, max_threshold,
    ):
        output = Path(output)
        if infra:
            raise OSError("mock launch failure")
        calls.append(("evaluate", output.parents[0].name, structural_edges))
        output.mkdir()
        reference = output / "reference_no_external_graph"
        reference.mkdir()
        (reference / "miq_singularities_detailed.txt").write_text(
            "0 0 0\n", encoding="utf-8"
        )
        reference = reference_record()
        if output.parents[0].name == reference_mismatch:
            reference["compatibility_key"] = [0, 0, 0, 0, -0.5]
        report = {
            "all_gates_passed": True,
            "qex_error": None,
            "reference_miq": reference,
            "candidate_miq": reference,
        }
        write_json(output / "evaluation.json", report)
        return report

    completion_count = {"value": 0}

    def fake_complete(
        mesh, field, graph, *, config, backend_singularities,
    ):
        completion_count["value"] += 1
        reference_arm = Path(backend_singularities).parents[2].name
        calls.append(("complete", reference_arm, str(backend_singularities)))
        assert Path(backend_singularities).is_file()
        assert tuple(config.alignment_penalties) == ALIGNMENT_PENALTIES
        if fail_base_completion and completion_count["value"] == 1:
            raise FieldCompletionError("mock scientific completion failure")
        result = _complete_result(graph)
        if completion_cross_mismatch:
            result["complete_graph"]["singularity_audit"][
                "miq_cross_validation"
            ]["exact_match"] = False
        return result

    def fake_selection(mesh, graph, pd1, pd2, output, config):
        output = Path(output)
        calls.append(("select", output.parents[0].name, id(graph)))
        output.mkdir()
        if output.parents[0].name == selection_failure:
            report = {
                "success": False,
                "failure": "mock scientific selection failure",
                "reference": reference_record(),
            }
            write_json(output / "compatibility_report.json", report)
            return report
        selected = copy.deepcopy(graph)
        selected["schema_version"] = (
            "trimesh2quad.selected_structural_graph.v1"
        )
        geometry_count = sum(
            arc["source"] == "geometry" for arc in selected["arcs"]
        )
        field_count = sum(
            arc["source"] == "field" for arc in selected["arcs"]
        )
        selected.update({
            "input_geometry_arc_count": geometry_count,
            "input_field_arc_count": field_count,
            "geometry_arc_count": geometry_count,
            "field_arc_count": field_count,
            "selection": {
                "success": True,
                "input_geometry_arc_count": geometry_count,
                "input_field_arc_count": field_count,
                "selected_geometry_arc_count": geometry_count,
                "selected_field_arc_count": field_count,
            },
        })
        write_json(output / "selected_structural_graph.json", selected)
        write_edges(output / "selected_hard_edges.txt", graph_edges(selected))
        report = {
            "success": True, "failure": None,
            "reference": reference_record(),
        }
        write_json(output / "compatibility_report.json", report)
        return report

    monkeypatch.setattr(suite_module, "evaluate_backend", fake_evaluate)
    monkeypatch.setattr(suite_module, "complete_field_graph", fake_complete)
    monkeypatch.setattr(suite_module, "run_selection", fake_selection)


def test_protocol_constants_arm_mapping_dag_and_cli():
    validate_protocol_invariants()
    assert PAIRED_SEEDS == (3627473, 98765, 12345)
    assert tuple(PRIMARY_ARMS) == (
        "Baseline", "GeoInit", "GeometryOnly", "Complete-AllHard",
        "Complete-Selected", "Full",
    )
    assert tuple(TERMINAL_ARMS) == ("Baseline", "GeoInit", "Full")
    assert (
        PRIMARY_ARMS["Complete-AllHard"]["graph"]
        == PRIMARY_ARMS["Complete-Selected"]["graph"]
    )
    assert PROTOCOL_DAG["primary.complete.base"] == ("primary.Baseline",)
    args = build_parser().parse_args(
        ["run-suite", "--spec", "suite.json", "--output", "suite-output"]
    )
    assert args.command == "run-suite"
    assert args.spec == "suite.json"
    assert args.output == "suite-output"


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seed", 1, "seed"),
        ("primary_step", 1499, "primary_step"),
        ("grid_res", 1, "grid_res"),
        ("dataset_split", "holdout", "dataset_split"),
        ("alignment_penalties", [1.0, 2.0, 3.0], "alignment_penalties"),
    ],
)
def test_frozen_protocol_rejected_before_path_access(key, value, message):
    spec = {
        "schema_version": SUITE_SCHEMA,
        "mesh_id": "model4_tri.obj",
        "dataset_split": "development",
        "mesh": "/missing/mesh",
        "seed": 3627473,
        "primary_step": 1500,
        "grid_res": 2,
        "field_base": "/missing/base",
        "field_base_report": "/missing/base-report",
        "field_geometry": "/missing/geometry",
        "field_geometry_report": "/missing/geometry-report",
        "geometry_graph": "/missing/graph",
        "miq_executable": "/missing/miq",
        "qex_executable": "/missing/qex",
        "near_zero_threshold": 1e-5,
        "surface_p95_threshold": 1e-3,
        "surface_max_threshold": 1e-2,
        "alignment_penalties": [1.0, 4.0, 16.0],
        "backend_timeout_seconds": 30,
        "terminal_fields": {
            "base": "/missing/terminal-base",
            "base_report": "/missing/terminal-base-report",
            "geometry": "/missing/terminal-geometry",
            "geometry_report": "/missing/terminal-geometry-report",
        },
    }
    spec[key] = value
    with pytest.raises(ContractError, match=message):
        validate_suite_spec(spec)


def test_suite_requires_all_four_provenance_reports(tmp_path):
    spec = _fixture(tmp_path)
    del spec["field_base_report"]
    with pytest.raises(ContractError, match="field_base_report"):
        validate_suite_spec(spec)


def test_suite_rejects_field_or_provenance_mismatch(tmp_path):
    spec = _fixture(tmp_path)
    report_path = Path(spec["field_geometry_report"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    del report["geometry_initialization"]
    write_json(report_path, report)
    with pytest.raises(ContractError, match="geometry initialization evidence"):
        validate_suite_spec(spec)

    other = tmp_path / "other"
    other.mkdir()
    spec = _fixture(other)
    with Path(spec["field_base"]).open("ab") as target:
        target.write(b"tampered")
    with pytest.raises(ContractError, match="field SHA256"):
        validate_suite_spec(spec)


def test_suite_requires_true_automatic_terminal_provenance(tmp_path):
    spec = _fixture(tmp_path)
    report_path = Path(spec["terminal_fields"]["base_report"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["termination"] = "fixed_steps"
    report["research_provenance"].update({
        "termination": "fixed_steps",
        "field_state": "fixed_steps_terminal",
        "automatic_terminal": False,
    })
    write_json(report_path, report)
    with pytest.raises(ContractError, match="automatic terminal"):
        validate_suite_spec(spec)


def test_mocked_suite_preserves_pairing_order_and_terminal_scope(
    tmp_path, monkeypatch
):
    spec = _fixture(tmp_path, terminal=True)
    calls = []
    _install_mocks(monkeypatch, calls)
    output = tmp_path / "suite"
    report = run_paired_backend_suite(spec, output)

    assert report["success"]
    assert [row["name"] for row in report["primary_arms"]] == list(PRIMARY_ARMS)
    assert [row["name"] for row in report["terminal_arms"]] == list(TERMINAL_ARMS)
    assert calls[0][:2] == ("evaluate", "Baseline")
    assert calls[1][:2] == ("evaluate", "GeoInit")
    assert calls[2][0:2] == ("complete", "Baseline")
    assert calls[3][0:2] == ("complete", "GeoInit")
    for row in report["primary_arms"]:
        expected = "base" if row["name"] in {
            "Baseline", "GeometryOnly", "Complete-AllHard", "Complete-Selected"
        } else "geometry"
        assert row["field"] == expected
        assert row["field_adapter"] == f"shared/primary/fields/{expected}"
    sharing = report["sharing_invariants"]
    assert sharing["complete_allhard_selected_same_graph"]
    assert sharing["complete_allhard_graph_sha256"]
    assert (
        sharing["complete_allhard_graph_sha256"]
        == sharing["complete_selected_graph_sha256"]
    )
    assert (output / "suite_report.json").is_file()
    assert report["arm_count"] == 9
    assert report["terminal_executed"] is True
    assert report["inputs"]["field_base_report"]["sha256"]
    assert report["shared"]["primary"]["field_adapters"]["base"]["pd1_sha256"]
    with pytest.raises(FileExistsError):
        run_paired_backend_suite(spec, output)


def test_scientific_completion_failure_is_published_and_other_arms_continue(
    tmp_path, monkeypatch
):
    spec = _fixture(tmp_path)
    calls = []
    _install_mocks(monkeypatch, calls, fail_base_completion=True)
    output = tmp_path / "suite-failed-completion"
    report = run_paired_backend_suite(spec, output)

    by_name = {row["name"]: row for row in report["primary_arms"]}
    assert not report["success"]
    assert report["completion_failure_count"] == 1
    assert by_name["Complete-AllHard"]["status"] == "skipped_dependency"
    assert by_name["Complete-Selected"]["status"] == "skipped_dependency"
    assert by_name["GeometryOnly"]["status"] == "passed"
    assert by_name["Full"]["status"] == "passed"
    completion = json.loads(
        (
            output
            / "shared/primary/completion/base/completion_report.json"
        ).read_text(encoding="utf-8")
    )
    assert not completion["success"]
    assert completion["failure_type"] == "FieldCompletionError"


def test_completion_cross_validation_mismatch_is_not_consumable(
    tmp_path, monkeypatch
):
    spec = _fixture(tmp_path)
    calls = []
    _install_mocks(monkeypatch, calls, completion_cross_mismatch=True)
    output = tmp_path / "suite-cross-mismatch"
    report = run_paired_backend_suite(spec, output)
    assert not report["success"]
    assert report["completion_failure_count"] == 3
    completion = json.loads((
        output / "shared/primary/completion/base/completion_report.json"
    ).read_text(encoding="utf-8"))
    assert completion["success"] is False
    assert completion["failure_type"] == "FieldCompletionError"
    assert "exact match" in completion["failure"]
    assert completion["complete_graph"] is None


def test_selection_failure_publishes_no_graph_and_later_arms_continue(
    tmp_path, monkeypatch
):
    spec = _fixture(tmp_path)
    calls = []
    _install_mocks(monkeypatch, calls, selection_failure="GeometryOnly")
    output = tmp_path / "suite-failed-selection"
    report = run_paired_backend_suite(spec, output)
    by_name = {row["name"]: row for row in report["primary_arms"]}
    assert by_name["GeometryOnly"]["status"] == "scientific_failure"
    assert by_name["GeometryOnly"]["selected_graph"] is None
    assert not (
        output
        / "arms/primary/GeometryOnly/selection/selected_structural_graph.json"
    ).exists()
    assert by_name["Complete-AllHard"]["status"] == "passed"
    assert by_name["Complete-Selected"]["status"] == "passed"
    assert by_name["Full"]["status"] == "passed"


def test_repeated_no_graph_reference_mismatch_is_scientific_failure(
    tmp_path, monkeypatch
):
    spec = _fixture(tmp_path)
    calls = []
    _install_mocks(
        monkeypatch, calls, reference_mismatch="Complete-AllHard"
    )
    report = run_paired_backend_suite(spec, tmp_path / "suite-reference-mismatch")
    rows = {row["name"]: row for row in report["primary_arms"]}
    assert rows["Complete-AllHard"]["status"] == "scientific_failure"
    assert not rows["Complete-AllHard"]["reference_consistency"][
        "matches_first_no_graph_reference"
    ]
    assert rows["Complete-Selected"]["status"] == "passed"


def test_cli_suite_exit_classes(tmp_path, monkeypatch):
    spec = tmp_path / "suite.json"
    spec.write_text("{}\n", encoding="utf-8")
    argv = [
        "run-suite", "--spec", str(spec), "--output", str(tmp_path / "out")
    ]
    monkeypatch.setattr(
        suite_module,
        "run_paired_backend_suite",
        lambda spec, output: {"success": False},
    )
    with pytest.raises(SystemExit) as scientific:
        cli_main(argv)
    assert scientific.value.code == 4

    def infrastructure(spec, output):
        raise SuiteInfrastructureError("fixture")

    monkeypatch.setattr(
        suite_module, "run_paired_backend_suite", infrastructure
    )
    with pytest.raises(SystemExit) as transient:
        cli_main(argv)
    assert transient.value.code == 75

    def no_replace(spec, output):
        raise FileExistsError("fixture")

    monkeypatch.setattr(suite_module, "run_paired_backend_suite", no_replace)
    with pytest.raises(FileExistsError, match="fixture"):
        cli_main(argv)


def test_infrastructure_failure_rolls_back_atomic_suite(tmp_path, monkeypatch):
    spec = _fixture(tmp_path)
    calls = []
    _install_mocks(monkeypatch, calls, infra=True)
    output = tmp_path / "suite-infrastructure-failure"
    with pytest.raises(OSError, match="mock launch failure"):
        run_paired_backend_suite(spec, output)
    assert not os.path.lexists(output)
