from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from structural_pipeline.initialization.geometry import (
    GEO_INIT_SCHEMA_VERSION,
    build_face_connection_laplacian,
    face_connection_phase,
    generate_geometry_initialization,
    load_geo_init_npz,
    write_geo_init_outputs,
)
from structural_pipeline.core.mesh import load_triangle_mesh
from structural_pipeline.geometry.graph import extract_geometry_graph


REPO_ROOT = Path(__file__).resolve().parents[1]


class GeoInitTests(unittest.TestCase):
    def _cube(self, directory: Path):
        path = directory / "cube.obj"
        path.write_text(
            trimesh.exchange.obj.export_obj(trimesh.creation.box()),
            encoding="utf-8",
        )
        mesh = load_triangle_mesh(path)
        graph = extract_geometry_graph(mesh, "balanced", compute_stability=False)
        return path, mesh, graph

    def test_connection_is_reciprocal_and_laplacian_hermitian(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, _ = self._cube(Path(directory))
            edge, incidences = next(iter(mesh.edge_faces.items()))
            face_i, face_j = incidences[0][0], incidences[1][0]
            forward = face_connection_phase(mesh, face_i, face_j, edge)
            backward = face_connection_phase(mesh, face_j, face_i, edge)
            self.assertAlmostEqual(abs(forward), 1.0)
            self.assertAlmostEqual(abs(forward - np.conj(backward)), 0.0)
            laplacian = build_face_connection_laplacian(mesh)
            np.testing.assert_allclose(
                laplacian.toarray(),
                laplacian.toarray().conj().T,
                atol=1.0e-12,
            )

    def test_world_field_contract_and_geometry_alignment(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, graph = self._cube(Path(directory))
            result = generate_geometry_initialization(
                mesh, graph, connection_weight=100.0
            )
            self.assertEqual(result.field.shape, (mesh.n_faces, 6))
            alpha, beta = result.field[:, :3], result.field[:, 3:]
            np.testing.assert_allclose(np.linalg.norm(alpha, axis=1), 1.0, atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm(beta, axis=1), 1.0, atol=1e-10)
            np.testing.assert_allclose(
                np.einsum("ij,ij->i", alpha, mesh.face_normals), 0.0, atol=1e-10
            )
            np.testing.assert_allclose(
                beta, np.cross(mesh.face_normals, alpha), atol=1e-10
            )
            self.assertEqual(result.diagnostics["constraint_face_count"], mesh.n_faces)
            self.assertLess(
                result.diagnostics["constraint_cross_error_max_deg"], 1.0e-8
            )

    def test_geometry_graph_contract_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, graph = self._cube(Path(directory))
            damaged = copy.deepcopy(graph)
            damaged["index_base"] = 1
            with self.assertRaisesRegex(ValueError, "index_base"):
                generate_geometry_initialization(mesh, damaged)
            damaged = copy.deepcopy(graph)
            damaged["arcs"][0]["mesh_vertices"] = list(
                reversed(damaged["arcs"][0]["vertices"])
            )
            with self.assertRaisesRegex(ValueError, "conflicting"):
                generate_geometry_initialization(mesh, damaged)

    def test_connection_laplacian_gauge_invariance(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, graph = self._cube(Path(directory))
            original = generate_geometry_initialization(mesh, graph)
            delta = np.linspace(-0.31, 0.47, mesh.n_faces)
            cosine, sine = np.cos(delta)[:, None], np.sin(delta)[:, None]
            rotated_u = cosine * mesh.tangent_u + sine * mesh.tangent_v
            rotated_v = -sine * mesh.tangent_u + cosine * mesh.tangent_v
            rotated_mesh = replace(mesh, tangent_u=rotated_u, tangent_v=rotated_v)
            rotated = generate_geometry_initialization(rotated_mesh, graph)
            transformed_back = rotated.z4 * np.exp(4.0j * delta)
            np.testing.assert_allclose(transformed_back, original.z4, atol=2.0e-9)

    def test_unconstrained_component_has_audited_gauge(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, graph = self._cube(Path(directory))
            empty_graph = copy.deepcopy(graph)
            empty_graph["arcs"] = []
            empty_graph["candidate_edges"] = []
            result = generate_geometry_initialization(mesh, empty_graph)
            self.assertEqual(result.diagnostics["constraint_face_count"], 0)
            self.assertEqual(result.diagnostics["unconstrained_component_count"], 1)
            self.assertTrue(np.all(np.isfinite(result.field)))
            np.testing.assert_allclose(result.confidence, 0.0, atol=1.0e-12)

    def test_zero_confidence_arcs_are_skipped_deterministically(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            _, mesh, graph = self._cube(Path(directory))
            zero_graph = copy.deepcopy(graph)
            for arc in zero_graph["arcs"]:
                arc["confidence"] = 0.0
            empty_graph = copy.deepcopy(graph)
            empty_graph["arcs"] = []
            empty_graph["candidate_edges"] = []

            first = generate_geometry_initialization(mesh, zero_graph)
            second = generate_geometry_initialization(mesh, zero_graph)
            empty = generate_geometry_initialization(mesh, empty_graph)

            self.assertEqual(first.diagnostics["constraint_face_count"], 0)
            self.assertEqual(first.diagnostics["positive_confidence_arc_count"], 0)
            self.assertEqual(
                first.diagnostics["zero_confidence_arc_count"],
                len(zero_graph["arcs"]),
            )
            np.testing.assert_array_equal(first.field, second.field)
            np.testing.assert_array_equal(first.field, empty.field)
            np.testing.assert_array_equal(first.confidence, empty.confidence)
    def test_npz_json_face_order_sha_and_no_replace(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            directory = Path(directory)
            path, mesh, graph = self._cube(directory)
            result = generate_geometry_initialization(mesh, graph)
            output = write_geo_init_outputs(
                mesh,
                result,
                directory / "geo_init",
                parameters={"research_test": True},
            )
            metadata = json.loads(
                (output / "geometry_init.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["schema_version"], GEO_INIT_SCHEMA_VERSION)
            self.assertEqual(metadata["mesh"]["sha256"], mesh.sha256)
            self.assertEqual(metadata["field"]["shape"], [mesh.n_faces, 6])
            loaded = load_geo_init_npz(output / "geometry_init.npz", mesh=mesh)
            np.testing.assert_array_equal(loaded.field, result.field)
            with np.load(output / "geometry_init.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(
                    archive["face_order"], np.arange(mesh.n_faces)
                )
                self.assertEqual(str(archive["mesh_sha256"].item()), mesh.sha256)
                payload = {name: np.asarray(archive[name]) for name in archive.files}
            payload["constrained"] = payload["constrained"].astype(np.float64)
            corrupt = directory / "corrupt_geometry_init.npz"
            np.savez_compressed(corrupt, **payload)
            with self.assertRaisesRegex(ValueError, "boolean"):
                load_geo_init_npz(corrupt)
            with self.assertRaises(FileExistsError):
                write_geo_init_outputs(mesh, result, output)

            changed = directory / "changed.obj"
            changed.write_text(path.read_text(encoding="utf-8") + "# hash change\n")
            changed_mesh = load_triangle_mesh(changed)
            with self.assertRaisesRegex(ValueError, "does not belong"):
                load_geo_init_npz(output / "geometry_init.npz", mesh=changed_mesh)


if __name__ == "__main__":
    unittest.main()
