from __future__ import annotations

import copy
import json

from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np


import structural_pipeline.experiments.observations as observations_module
from structural_pipeline.experiments.claims import DEVELOPMENT_MESH_IDS, SEEDS, TEST_MESH_IDS
from structural_pipeline.cli import build_parser
from structural_pipeline.core.io import ContractError, load_triangle_obj, sha256_file
from conftest import TETRA_FACES, TETRA_VERTICES, write_obj
from structural_pipeline.experiments.observations import (
    BUILD_AUDIT_SCHEMA,
    assemble_observation_documents,
    audit_arc_realization,
    compute_common_loss,
)


CHECKPOINTS = {
    "Baseline": ("step1500", "terminal"),
    "GeoInit": ("step1500", "terminal"),
    "GeometryOnly": ("step1500",),
    "Complete-AllHard": ("step1500",),
    "Complete-Selected": ("step1500",),
    "Full": ("step1500", "terminal"),
}


def _zero_structure():
    return {
        f"{scope}_{stage}_{quantity}": 0 if quantity == "arc_count" else 0.0
        for scope in ("field", "total")
        for stage in ("candidate", "retained", "realized")
        for quantity in ("arc_count", "length")
    }


def _gate():
    return {
        "gate1_passed": True,
        "gate2_passed": True,
        "gate3_passed": True,
        "all_gates_passed": True,
    }


def _cell(mesh, seed):
    split = "development" if mesh in DEVELOPMENT_MESH_IDS else "test"
    rows = {}
    for arm, checkpoints in CHECKPOINTS.items():
        for checkpoint in checkpoints:
            common = None
            if checkpoint == "terminal" and arm in {"Baseline", "GeoInit"}:
                common = {
                    "target_probe_loss": 0.05,
                    "reached": True,
                    "elapsed_seconds": 10.0 if arm == "Baseline" else 8.0,
                }
            rows[arm, checkpoint] = {
                "mesh": mesh,
                "split": split,
                "seed": seed,
                "arm": arm,
                "checkpoint": checkpoint,
                "training": {
                    "step": 1500 if checkpoint == "step1500" else 2000,
                    "elapsed_seconds": 20.0,
                    "probe_loss": 0.05,
                    "time_to_common_loss": common,
                },
                "gate": _gate(),
                "structure": _zero_structure(),
            }
    return rows, {"mesh": mesh, "split": split, "seed": seed}


def _matrix():
    rows, audits = [], []
    for mesh in (*DEVELOPMENT_MESH_IDS, *TEST_MESH_IDS):
        for seed in SEEDS:
            cell, audit = _cell(mesh, seed)
            rows.append(cell)
            audits.append(audit)
    return rows, audits


def _arc(arc_id, source, edges, length):
    vertices = [edges[0][0]] + [edge[1] for edge in edges]

    return {
        "arc_id": arc_id,
        "source": source,
        "vertices": vertices,
        "edges": [list(edge) for edge in edges],
        "closed": False,
        "length": length,
    }


def _write_training_fixture(tmp_path, role):
    root = tmp_path / role
    checkpoint_dir = root / "research_checkpoints" / "step_00001500"
    terminal_dir = root / "convergence_stop"
    checkpoint_dir.mkdir(parents=True)
    terminal_dir.mkdir(parents=True)
    mesh_path = write_obj(
        tmp_path / "model4_tri.obj", TETRA_VERTICES, TETRA_FACES
    )
    mesh = load_triangle_obj(mesh_path)
    reference = np.tile([1.0, 0.0, 0.0], (mesh.face_count, 1))
    parallel = np.abs(np.einsum("ij,ij->i", reference, mesh.face_normals)) > 0.8
    reference[parallel] = [0.0, 1.0, 0.0]
    alpha = reference - np.einsum(
        "ij,ij->i", reference, mesh.face_normals
    )[:, None] * mesh.face_normals
    alpha /= np.linalg.norm(alpha, axis=1)[:, None]
    field = np.concatenate((alpha, np.cross(mesh.face_normals, alpha)), axis=1)
    checkpoint_field = checkpoint_dir / "post_update_eval_cross_field.txt"
    terminal_field = terminal_dir / "final_post_update_eval_cross_field.txt"
    np.savetxt(checkpoint_field, field)
    np.savetxt(terminal_field, field)
    checkpoint_report = checkpoint_dir / "post_update_eval.json"
    terminal_report = terminal_dir / "final_post_update_eval.json"
    trace = root / "research_trace.jsonl"
    initialization = {"completed_updates": 3}
    angle = "random" if role == "baseline" else "geometry"
    checkpoint = {
        "schema_version": observations_module.CHECKPOINT_SCHEMA,
        "mode": "auto",
        "step": 1500,
        "completed_updates": 1500,
        "seed": 3627473,
        "mesh_sha256": mesh.sha256,
        "face_count": mesh.face_count,
        "grid_res": 2,
        "fixed_probe": {"uniform_final_weight_score": 0.04},
        "end_to_end_elapsed_seconds_at_probe": 8.1,
        "angle_init": angle,
        "field_state": "step_1500",
        "artifact_commit": {"status": "complete"},
        "cross_field": {
            "relative_path": observations_module.CHECKPOINT_FIELD.as_posix(),
            "rows": mesh.face_count,
            "columns": 6,
            "sha256": sha256_file(checkpoint_field),
        },
    }
    if role == "geometry":
        checkpoint["geometry_initialization"] = initialization
    checkpoint_report.write_text(json.dumps(checkpoint), encoding="utf-8")
    provenance = {
        "seed": 3627473,
        "mesh_sha256": mesh.sha256,
        "grid_res": 2,
        "angle_init": angle,
        "field_state": "automatic_terminal",
        "termination": "automatic",
        "automatic_terminal": True,
    }
    terminal = {
        "schema_version": 1,
        "mode": "auto",
        "termination": "automatic",
        "completed_updates": 1500,
        "fixed_steps": None,
        "final_probe": {"uniform_final_weight_score": 0.04},
        "end_to_end_elapsed_seconds": 10.0,
        "artifact_commit": {"status": "complete"},
        "terminal_cross_field": {
            "relative_path": observations_module.TERMINAL_FIELD.as_posix(),
            "rows": mesh.face_count,
            "columns": 6,
            "sha256": sha256_file(terminal_field),
        },
        "research_checkpoints": {
            "requested_steps": [1500],
            "published": {
                "1500": {
                    "field": str(checkpoint_field),
                    "report": str(checkpoint_report),
                }
            },
        },
        "research_trace": {
            "schema_version": observations_module.TRACE_SCHEMA,
            "path": str(trace),
        },
        "research_provenance": provenance,
    }
    if role == "geometry":
        terminal["geometry_initialization"] = initialization
        provenance["geometry_initialization"] = initialization
    terminal_report.write_text(json.dumps(terminal), encoding="utf-8")
    events = [
        {
            "sequence": 0,
            "event": "trace_start",
            "schema_version": observations_module.TRACE_SCHEMA,
            "metadata": {
                "data_path": str(mesh_path),
                "mesh_sha256": mesh.sha256,
                "checkpoint_steps": [1500],
                "elapsed_seconds_origin": "immediately after argument parsing",
            },
        },
        {"sequence": 1, "event": "automatic_probe", "step": 1500,
         "elapsed_seconds": 8.0,
         "probe": {"uniform_final_weight_score": 0.04}},
        {"sequence": 2, "event": "research_checkpoint", "step": 1500,
         "elapsed_seconds": 8.5, "field_path": str(checkpoint_field),
         "report_path": str(checkpoint_report)},
        {"sequence": 3, "event": "training_termination",
         "completed_updates": 1500, "elapsed_seconds": 10.5,
         "final_probe": {"uniform_final_weight_score": 0.04}},
        {"sequence": 4, "event": "final_artifacts",
         "elapsed_seconds": 10.6, "field_path": str(terminal_field),
         "report_path": str(terminal_report)},
    ]
    trace.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    return root, mesh, events

@pytest.mark.parametrize("role", ["baseline", "geometry"])
def test_training_evidence_strictly_binds_provenance_and_timed_trace(
    tmp_path, role
):
    root, mesh, events = _write_training_fixture(tmp_path, role)
    evidence = observations_module._read_training(
        root, role, mesh, 3627473
    )
    assert evidence["checkpoint"]["step"] == 1500
    assert evidence["terminal"]["step"] == 1500
    assert evidence["probe_series"][0]["elapsed_seconds"] == 8.0
    checkpoint_report = root / observations_module.CHECKPOINT_REPORT
    checkpoint = json.loads(checkpoint_report.read_text(encoding="utf-8"))
    checkpoint["field_state"] = "step_1499"
    checkpoint_report.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(ContractError, match="field_state"):
        observations_module._read_training(root, role, mesh, 3627473)
    checkpoint["field_state"] = "step_1500"
    checkpoint_report.write_text(json.dumps(checkpoint), encoding="utf-8")
    events[1].pop("elapsed_seconds")
    (root / observations_module.TRACE_FILE).write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="JSON number"):
        observations_module._read_training(root, role, mesh, 3627473)


def test_whole_arc_realization_requires_every_edge_and_all_gates():
    field = _arc("field-0", "field", [(0, 1), (1, 2)], 2.0)
    geometry = _arc("geometry-0", "geometry", [(2, 3)], 1.0)
    graph = {"arcs": [field, geometry]}

    partial, evidence = audit_arc_realization(
        graph, graph, [(0, 1), (2, 3)], all_gates_passed=True
    )
    assert partial["field_retained_arc_count"] == 1
    assert partial["field_realized_arc_count"] == 0
    assert partial["total_realized_arc_count"] == 1
    field_evidence = next(x for x in evidence["arcs"] if x["arc_id"] == "field-0")
    assert field_evidence["resolved_edge_count"] == 1
    assert not field_evidence["all_required_edges_resolved"]

    complete, _ = audit_arc_realization(
        graph, graph, [(0, 1), (1, 2), (2, 3)], all_gates_passed=True
    )
    assert complete["field_realized_arc_count"] == 1
    assert complete["field_realized_length"] == 2.0
    failed, _ = audit_arc_realization(
        graph, graph, [(0, 1), (1, 2), (2, 3)], all_gates_passed=False
    )
    assert failed["total_retained_arc_count"] == 2
    assert failed["total_realized_arc_count"] == 0


def test_whole_arc_audit_rejects_duplicates_and_mutated_retained_arc():
    graph = {"arcs": [_arc("field-0", "field", [(0, 1)], 1.0)]}
    with pytest.raises(ContractError, match="duplicates"):
        audit_arc_realization(
            graph, graph, [(0, 1), (0, 1)], all_gates_passed=True
        )
    changed = copy.deepcopy(graph)
    changed["arcs"][0]["edges"] = [[0, 2]]
    with pytest.raises(ContractError, match="changed edges"):
        audit_arc_realization(graph, changed, [], all_gates_passed=True)


def test_common_loss_uses_worse_best_and_first_timed_crossing():
    baseline = [
        {"step": 1000, "elapsed_seconds": 4.0, "probe_loss": 0.20},
        {"step": 1250, "elapsed_seconds": 6.0, "probe_loss": 0.08},
        {"step": 1500, "elapsed_seconds": 8.0, "probe_loss": 0.04},
    ]
    geometry = [
        {"step": 1000, "elapsed_seconds": 5.0, "probe_loss": 0.07},
        {"step": 1250, "elapsed_seconds": 7.0, "probe_loss": 0.03},
        {"step": 1500, "elapsed_seconds": 9.0, "probe_loss": 0.02},
    ]
    common = compute_common_loss(baseline, geometry)
    assert common["target_probe_loss"] == pytest.approx(0.04)
    assert common["baseline"]["elapsed_seconds"] == 8.0
    assert common["geometry"]["elapsed_seconds"] == 7.0
    missing_elapsed = copy.deepcopy(baseline)
    missing_elapsed[0].pop("elapsed_seconds")
    with pytest.raises(ContractError, match="JSON number"):
        compute_common_loss(missing_elapsed, geometry)


def test_assemble_generates_exact_strict_216_observations_and_audit():
    rows, audits = _matrix()
    document, audit = assemble_observation_documents(
        frozen_config_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
        cell_observations=rows,
        cell_audits=audits,
        source_spec_sha256="c" * 64,
    )
    assert len(document["observations"]) == 216
    assert audit["schema_version"] == BUILD_AUDIT_SCHEMA
    assert audit["cell_count"] == 24 and audit["observation_count"] == 216
    assert "every real OBJ edge" in audit["definitions"]["realized"]


def test_assemble_rejects_incomplete_or_contract_invalid_matrix():
    rows, audits = _matrix()
    with pytest.raises(ContractError, match="exactly 24"):
        assemble_observation_documents(
            frozen_config_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            cell_observations=rows[:-1],
            cell_audits=audits[:-1],
            source_spec_sha256=None,
        )
    rows, audits = _matrix()
    rows[0].pop(("Full", "terminal"))
    with pytest.raises(ContractError, match="nine observations"):
        assemble_observation_documents(
            frozen_config_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            cell_observations=rows,
            cell_audits=audits,
            source_spec_sha256=None,
        )
    rows, audits = _matrix()
    rows[0]["Baseline", "step1500"]["training"]["step"] = 1499
    with pytest.raises(ContractError, match="invalid step"):
        assemble_observation_documents(
            frozen_config_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            cell_observations=rows,
            cell_audits=audits,
            source_spec_sha256=None,
        )


def test_build_observations_cli_is_registered():
    args = build_parser().parse_args(
        ["build-observations", "--spec", "build.json", "--output", "observations"]
    )
    assert args.command == "build-observations"
    assert args.spec == "build.json" and args.output == "observations"

def _frozen(dataset_sha="d" * 64):
    document = {
        key: {}
        for key in observations_module.FROZEN_CONFIG_KEYS
        if key not in {"schema_version", "frozen_at_utc"}
    }
    document.update(
        schema_version=observations_module.FROZEN_CONFIG_SCHEMA,
        frozen_at_utc="2026-08-27T00:00:00Z",
    )
    document["dataset"] = {
        "manifest_sha256": dataset_sha,
        "development_meshes": list(DEVELOPMENT_MESH_IDS),
        "test_meshes": list(TEST_MESH_IDS),
        "seeds": list(SEEDS),
    }
    document["geometry"] = {"preset": "balanced"}
    document["training"] = {
        "grid_res": 2,
        "research_checkpoint_steps": [1500],
    }
    document["field_completion"] = {"alignment_penalties": [1.0, 4.0, 16.0]}
    document["backend"] = {
        "miq": {
            "mode": 3,
            "gsize": 16,
            "feature_angle_deg": 41.0,
            "miq_iter": 0,
            "direct_round": 0,
            "near_zero_threshold": 1e-5,
        },
        "qex": {"planarize": 0},
        "surface_thresholds": [1e-4, 1e-3],
    }
    return document


def test_frozen_protocol_rejects_seed_grid_and_sha_changes():
    dataset_sha = "d" * 64
    parsed = observations_module._validate_frozen(
        _frozen(dataset_sha), "f" * 64, dataset_sha
    )
    assert parsed["near_zero_threshold"] == 1e-5
    for mutate, match in (
        (lambda value: value["dataset"].update(seeds=[1, 2, 3]), "seeds"),
        (lambda value: value["training"].update(grid_res=1), "grid_res"),
        (lambda value: value["dataset"].update(manifest_sha256="e" * 64), "manifest"),
    ):
        value = _frozen(dataset_sha)
        mutate(value)
        with pytest.raises(ContractError, match=match):
            observations_module._validate_frozen(
                value, "f" * 64, dataset_sha
            )


def test_suite_protocol_rejects_mesh_seed_step_and_grid_mismatch():
    mesh = SimpleNamespace(
        sha256="a" * 64,
        vertex_count=4,
        face_count=4,
        edge_count=6,
        path=Path("model4_tri.obj"),
    )
    report = {
        "schema_version": observations_module.SUITE_REPORT_SCHEMA,
        "protocol": {
            "selected_seed": 3627473,
            "paired_seeds": list(SEEDS),
            "primary_step": 1500,
            "grid_res": 2,
            "development_mesh_ids": list(DEVELOPMENT_MESH_IDS),
            "test_mesh_ids": list(TEST_MESH_IDS),
            "alignment_penalties": [1.0, 4.0, 16.0],
            "miq": {
                "mode": 3, "gsize": 16, "feature_angle_deg": 41.0,
                "miq_iter": 0, "direct_round": 0,
                "near_zero_threshold": 1e-5,
            },
            "qex": {"planarize": 0},
            "surface_thresholds": [1e-4, 1e-3],
        },
        "mesh": {
            "sha256": mesh.sha256, "vertex_count": 4,
            "face_count": 4, "edge_count": 6,
        },
    }
    frozen = {"near_zero_threshold": 1e-5, "surface_thresholds": (1e-4, 1e-3)}
    observations_module._suite_protocol(
        report, "model4_tri.obj", "development", 3627473, mesh, frozen, "suite"
    )
    for key, value, match in (
        ("selected_seed", 1, "seed"),
        ("primary_step", 1499, "step/grid"),
        ("grid_res", 1, "step/grid"),
    ):
        changed = copy.deepcopy(report)
        changed["protocol"][key] = value
        with pytest.raises(ContractError, match=match):
            observations_module._suite_protocol(
                changed, "model4_tri.obj", "development", 3627473,
                mesh, frozen, "suite"
            )


def test_complete_graph_sha_and_field_sharing_mismatches_are_rejected():
    with pytest.raises(ContractError, match="complete graph SHA mismatch"):
        observations_module._complete_graph_sharing(
            {
                "complete_allhard_graph_sha256": "a" * 64,
                "complete_selected_graph_sha256": "b" * 64,
                "complete_allhard_selected_same_graph": True,
            },
            "sharing",
        )
    rows = []
    for name, definition in observations_module.PRIMARY_ARMS.items():
        rows.append({
            "name": name, "phase": "primary", **definition,
            "source_field_sha256": "a" * 64,
            "source_report_sha256": "c" * 64,
            "field_state": "step_1500",
            "pd1_sha256": "d" * 64,
            "pd2_sha256": "e" * 64,
            "status": "passed", "all_gates_passed": True,
        })
    with pytest.raises(ContractError, match="frozen field"):
        observations_module._arm_rows(
            rows, observations_module.PRIMARY_ARMS, "primary",
            {
                "base": {"field_sha256": "a" * 64, "report_sha256": "c" * 64,
                         "field_state": "step_1500"},
                "geometry": {"field_sha256": "b" * 64, "report_sha256": "c" * 64,
                             "field_state": "step_1500"},
            },
            "primary",
        )
