from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from structural_pipeline.core.io import (
    ContractError,
    atomic_output_dir,
    field_to_pd,
    load_triangle_obj,
    read_json,
    read_pd_file,
    validate_structural_graph,
    write_pd_files,
)
from structural_pipeline.core.mesh import load_triangle_mesh
from structural_pipeline.evaluation.uv import (
    compatibility_key,
    read_miq_uv,
    uv_diagnostics,
)

from conftest import TETRA_FACES, TETRA_VERTICES, write_obj


def test_historical_mesh_loader_is_only_a_canonical_alias():
    assert load_triangle_mesh is load_triangle_obj


def test_json_reader_rejects_nonstandard_nonfinite_constants(tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="non-standard"):
        read_json(path)


def test_obj_contract_rejects_orientation_conflict(tmp_path):
    faces = list(TETRA_FACES)
    faces[1] = tuple(reversed(faces[1]))
    path = write_obj(tmp_path / "bad.obj", TETRA_VERTICES, faces)
    with pytest.raises(ContractError, match="orientation"):
        load_triangle_obj(path)


def test_no_replace_atomic_publish(tmp_path):
    target = tmp_path / "published"
    with atomic_output_dir(target) as work:
        (work / "value.txt").write_text("first", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with atomic_output_dir(target):
            pass
    assert (target / "value.txt").read_text(encoding="utf-8") == "first"
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing-target", target_is_directory=True)
    with pytest.raises(FileExistsError):
        with atomic_output_dir(dangling):
            pass
    assert dangling.is_symlink()


def _valid_field(mesh):
    result = np.empty((mesh.face_count, 6))
    for i, normal in enumerate(mesh.face_normals):
        axis = np.array([1.0, 0.0, 0.0])
        if abs(float(normal @ axis)) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        alpha = np.cross(normal, axis)
        alpha /= np.linalg.norm(alpha)
        beta = np.cross(normal, alpha)
        result[i] = np.r_[alpha, beta]
    return result


def test_strict_field_to_pd_and_roundtrip(tetra_mesh, tmp_path):
    field = _valid_field(tetra_mesh)
    # Independent normalization is allowed, and a within-tolerance beta
    # perturbation must be preserved rather than silently reconstructed.
    perturbed = field.copy()
    perturbed[:, :3] *= 2.0
    perturbed[:, 3:] = 3.0 * (
        perturbed[:, 3:] + 1.0e-5 * field[:, :3]
    )
    pd1, pd2 = field_to_pd(tetra_mesh, perturbed)
    assert pd1.shape == (tetra_mesh.face_count, 4)
    assert pd2.shape == (tetra_mesh.face_count, 4)
    assert np.array_equal(pd1[:, 0], np.arange(tetra_mesh.face_count))
    assert np.allclose(np.linalg.norm(pd1[:, 1:], axis=1), 1)
    expected_beta = perturbed[:, 3:] / np.linalg.norm(
        perturbed[:, 3:], axis=1
    )[:, None]
    np.testing.assert_array_equal(pd2[:, 1:], expected_beta)
    assert not np.array_equal(pd2[:, 1:], field[:, 3:])
    manifest = write_pd_files(
        tetra_mesh, field, tmp_path / "PD1.txt", tmp_path / "PD2.txt"
    )
    assert manifest["validation"]["frame_absolute_tolerance"] == 2.0e-4
    assert "silently replaced" in manifest["validation"]["frame_policy"]
    assert read_pd_file(tmp_path / "PD1.txt", tetra_mesh.face_count).shape == (
        tetra_mesh.face_count,
        3,
    )
    damaged = field.copy()
    damaged[1, :3] = 0
    with pytest.raises(ContractError, match="zero"):
        field_to_pd(tetra_mesh, damaged)
    damaged = field.copy()
    damaged[1, 3:] = tetra_mesh.face_normals[1]
    with pytest.raises(ContractError, match="beta is not tangent"):
        field_to_pd(tetra_mesh, damaged)
    damaged = field.copy()
    damaged[1, 3:] = damaged[1, :3]
    with pytest.raises(ContractError, match="not orthogonal"):
        field_to_pd(tetra_mesh, damaged)
    damaged = field.copy()
    damaged[1, 3:] *= -1.0
    with pytest.raises(ContractError, match="face_normal cross alpha"):
        field_to_pd(tetra_mesh, damaged)


def test_graph_requires_real_ordered_unique_edges(tetra_mesh):
    edge = tetra_mesh.edges[0]
    graph = {
        "schema_version": "trimesh2quad.structural_graph.v1",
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
        "arcs": [{
            "arc_id": "geo-0",
            "source": "geometry",
            "vertices": list(edge),
            "edges": [list(edge)],
            "closed": False,
            "length": float(np.linalg.norm(
                tetra_mesh.vertices[edge[1]] - tetra_mesh.vertices[edge[0]]
            )),
            "confidence": 0.5,
            "incident_faces": list(tetra_mesh.edge_face_ids[edge]),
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
    normalized = validate_structural_graph(graph, tetra_mesh)
    assert normalized["arcs"][0]["mesh_edges"] == [list(edge)]
    counted = copy.deepcopy(graph)
    counted.update({
        "geometry_arc_count": 1,
        "field_arc_count": 0,
        "input_geometry_arc_count": 2,
        "input_field_arc_count": 0,
    })
    validate_structural_graph(counted, tetra_mesh)
    damaged = copy.deepcopy(counted)
    damaged["geometry_arc_count"] = 0
    with pytest.raises(ContractError, match="actual geometry arc count"):
        validate_structural_graph(damaged, tetra_mesh)
    damaged = copy.deepcopy(counted)
    damaged["input_geometry_arc_count"] = 0
    with pytest.raises(ContractError, match="cannot be smaller"):
        validate_structural_graph(damaged, tetra_mesh)
    damaged = copy.deepcopy(counted)
    damaged["field_arc_count"] = False
    with pytest.raises(ContractError, match="JSON integer"):
        validate_structural_graph(damaged, tetra_mesh)
    damaged = copy.deepcopy(graph)
    damaged["arcs"][0]["edges"] = [[0, 99]]
    with pytest.raises(ContractError):
        validate_structural_graph(damaged, tetra_mesh)
    damaged = copy.deepcopy(graph)
    damaged["index_base"] = 1
    with pytest.raises(ContractError, match="index_base"):
        validate_structural_graph(damaged, tetra_mesh)
    damaged = copy.deepcopy(graph)
    damaged["arcs"][0]["vertices"][0] = True
    with pytest.raises(ContractError, match="JSON integer"):
        validate_structural_graph(damaged, tetra_mesh)


def test_uv_zero_test_is_chart_translation_and_unused_vertex_invariant():
    uv = np.asarray([
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
        [1e8, 1e8], [1e8 + 1.0, 1e8], [1e8, 1e8 + 1.0],
        [1e20, -1e20],
    ])
    fuv = np.asarray([[0, 1, 2], [3, 4, 5]], dtype=int)
    diagnostics = uv_diagnostics(uv, fuv, near_zero_threshold=1e-5)
    assert diagnostics["zero_count"] == 0
    assert diagnostics["near_zero_count"] == 0
    assert diagnostics["p01_normalized_absolute_area"] == 1.0


def test_uv_diagnostics_are_scale_invariant():
    uv = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    fuv = np.asarray([[0, 1, 2], [1, 2, 3]], dtype=int)
    expected = uv_diagnostics(
        uv, fuv, near_zero_threshold=1e-5, face_adjacency=((1,), (0,))
    )
    for scale in (1e-8, 1e8):
        actual = uv_diagnostics(
            uv * scale,
            fuv,
            near_zero_threshold=1e-5,
            face_adjacency=((1,), (0,)),
        )
        for key in (
            "zero_count", "near_zero_count", "flip_count",
            "zero_face_ids", "near_zero_face_ids", "flip_face_ids",
        ):
            assert actual[key] == expected[key]
        assert np.isclose(
            actual["p01_normalized_absolute_area"],
            expected["p01_normalized_absolute_area"],
        )


def test_uv_zero_flip_and_strict_header(tmp_path):
    uv = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    fuv = np.asarray([[0, 1, 2], [1, 2, 3]], dtype=int)
    diag = uv_diagnostics(uv, fuv, near_zero_threshold=1e-5, face_adjacency=((1,), (0,)))
    assert diag["zero_count"] == 0
    assert diag["flip_count"] == 1
    assert diag["local_orientation_flip_pairs"] == [[0, 1]]
    assert compatibility_key(diag, miq_failed=False)[:4] == (0, 0, 1, 0)

    (tmp_path / "uv.txt").write_text("4 2\n0 0\n1 0\n0 1\n1 1\n", encoding="utf-8")
    (tmp_path / "fuv.txt").write_text("2 3\n0 1 2\n1 2 3\n", encoding="utf-8")
    parsed_uv, parsed_fuv = read_miq_uv(
        tmp_path / "uv.txt", tmp_path / "fuv.txt", face_count=2
    )
    assert parsed_uv.shape == (4, 2) and parsed_fuv.shape == (2, 3)
    (tmp_path / "fuv_bad.txt").write_text("2 3\n0 1 2\n1 1 3\n", encoding="utf-8")
    with pytest.raises(ContractError, match="repeated"):
        read_miq_uv(tmp_path / "uv.txt", tmp_path / "fuv_bad.txt", face_count=2)


def test_uv_diagnostics_rejects_finite_inputs_that_overflow():
    uv = np.asarray([
        [1e308, 1e308],
        [-1e308, 1e308],
        [1e308, -1e308],
    ])
    fuv = np.asarray([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(ContractError, match="signed-area.*non-finite"):
        uv_diagnostics(uv, fuv, near_zero_threshold=1e-5)
