from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from structural_pipeline.geometry.graph import (
    PRESET_CONFIGS,
    PRIMITIVE_EFFECTIVE_DOF,
    _area_stratified_sample,
    extract_geometry_graph,
    fit_best_primitive,
    fit_cylinder,
    segment_geometry,
    write_geometry_outputs,
)
from structural_pipeline.core.mesh import MeshContractError, load_triangle_mesh


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [
        *(f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n" for v in vertices),
        *(
            "f " + " ".join(str(int(index) + 1) for index in face) + "\n"
            for face in faces
        ),
    ]
    path.write_text("".join(lines), encoding="utf-8")


def _export(path: Path, mesh: trimesh.Trimesh) -> None:
    path.write_text(trimesh.exchange.obj.export_obj(mesh), encoding="utf-8")


def _closed_irregular_cylinder(path: Path) -> tuple[int, Path]:
    """Closed cylinder-like fixture with many tiny faces in a narrow bump."""

    dense = np.linspace(-0.08, 0.08, 49)
    sparse = np.linspace(0.08, 2.0 * np.pi - 0.08, 25)
    angles = np.unique(np.mod(np.concatenate((dense, sparse)), 2.0 * np.pi))
    angles.sort()
    wrapped = (angles + np.pi) % (2.0 * np.pi) - np.pi
    radius = 1.0 + 0.18 * np.exp(-((wrapped / 0.045) ** 4))
    count = len(angles)
    vertices = []
    for z in (-1.0, 1.0):
        vertices.extend(
            (r * np.cos(angle), r * np.sin(angle), z)
            for angle, r in zip(angles, radius, strict=True)
        )
    vertices.extend(((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)))
    bottom_center, top_center = 2 * count, 2 * count + 1
    faces = []
    for index in range(count):
        following = (index + 1) % count
        faces.extend(
            (
                (index, following, count + following),
                (index, count + following, count + index),
                (bottom_center, following, index),
                (top_center, count + index, count + following),
            )
        )
    _write_obj(path, np.asarray(vertices), np.asarray(faces))
    return count, path


def _closed_tangent_plane_cylinder(path: Path) -> tuple[int, int, Path]:
    """Extruded convex profile with C1 plane/cylinder lateral junctions."""

    arc_count = 25
    angles = np.linspace(-np.pi, 0.0, arc_count)
    boundary = [(np.cos(angle), np.sin(angle)) for angle in angles]
    boundary.extend(((1.0, 1.5), (-1.0, 1.5)))
    count = len(boundary)
    vertices = [(*point, -0.5) for point in boundary]
    vertices.extend((*point, 0.5) for point in boundary)
    vertices.extend(((0.0, 0.5, -0.5), (0.0, 0.5, 0.5)))
    bottom_center, top_center = 2 * count, 2 * count + 1
    faces = []
    for index in range(count):
        following = (index + 1) % count
        faces.extend(
            (
                (index, following, count + following),
                (index, count + following, count + index),
            )
        )
    for index in range(count):
        following = (index + 1) % count
        faces.append((bottom_center, following, index))
        faces.append((top_center, count + index, count + following))
    _write_obj(path, np.asarray(vertices), np.asarray(faces))
    return arc_count, count, path


class MeshContractTests(unittest.TestCase):
    def test_face_order_and_deterministic_topology(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            source_mesh = trimesh.creation.icosphere(subdivisions=1)
            path = Path(directory) / "sphere.obj"
            _export(path, source_mesh)
            first = load_triangle_mesh(path)
            second = load_triangle_mesh(path)
            np.testing.assert_array_equal(first.faces, source_mesh.faces)
            np.testing.assert_array_equal(first.faces, second.faces)
            np.testing.assert_array_equal(first.face_neighbors, second.face_neighbors)
            self.assertTrue(np.all(first.face_neighbors >= 0))
            self.assertTrue(all(len(uses) == 2 for uses in first.edge_faces.values()))

    def test_rejects_boundary_and_orientation_error(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            directory = Path(directory)
            open_path = directory / "open.obj"
            _write_obj(
                open_path,
                np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
                np.asarray([[0, 1, 2]], dtype=int),
            )
            with self.assertRaisesRegex(MeshContractError, "boundary"):
                load_triangle_mesh(open_path)

            cube = trimesh.creation.box()
            bad_faces = cube.faces.copy()
            bad_faces[0] = bad_faces[0, ::-1]
            bad_path = directory / "bad_orientation.obj"
            _write_obj(bad_path, cube.vertices, bad_faces)
            with self.assertRaisesRegex(MeshContractError, "orientation"):
                load_triangle_mesh(bad_path)


class GeometryTests(unittest.TestCase):
    def test_presets_are_frozen(self) -> None:
        values = [
            (item.seed_dihedral_deg, item.rms_bbox, item.normal_p95_deg)
            for item in PRESET_CONFIGS
        ]
        self.assertEqual(
            values,
            [(8.0, 5.0e-4, 8.0), (15.0, 1.0e-3, 12.0), (25.0, 2.0e-3, 20.0)],
        )

    def test_area_stratification_and_effective_bic_dof_contract(self) -> None:
        indices, weights = _area_stratified_sample(
            np.asarray([1.0, 3.0, 6.0]), 10
        )
        np.testing.assert_array_equal(indices, np.arange(3))
        np.testing.assert_allclose(weights / weights[0], [1.0, 3.0, 6.0])
        self.assertAlmostEqual(float(np.sum(weights)), 3.0)

        indices, weights = _area_stratified_sample(
            np.asarray([1.0, 9.0]), 10
        )
        np.testing.assert_array_equal(indices, [0, 1])
        np.testing.assert_allclose(weights / weights[0], [1.0, 9.0])
        self.assertAlmostEqual(float(np.sum(weights)), 2.0)

        indices, weights = _area_stratified_sample(
            np.asarray([1.0, 9.0, 1.0, 9.0]), 3
        )
        np.testing.assert_array_equal(indices, [1, 3])
        np.testing.assert_array_equal(weights, [2.0, 1.0])
        self.assertAlmostEqual(float(np.sum(weights)), 3.0)
        self.assertEqual(
            PRIMITIVE_EFFECTIVE_DOF,
            {"plane": 3, "cylinder": 5, "cone": 6},
        )

    def test_curved_fit_respects_highly_nonuniform_face_area(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            path = Path(directory) / "irregular_cylinder.obj"
            ring_count, _ = _closed_irregular_cylinder(path)
            mesh = load_triangle_mesh(path)
            side_faces = [
                4 * index + offset
                for index in range(ring_count)
                for offset in (0, 1)
            ]
            side_areas = mesh.face_areas[side_faces]
            self.assertGreater(float(np.max(side_areas) / np.min(side_areas)), 20.0)
            fit = fit_cylinder(mesh, side_faces)
            self.assertEqual(fit.surface_type, "cylinder")
            # The dense bump occupies little surface area and must not dominate
            # merely because it contains many tiny triangles.
            self.assertLess(abs(float(fit.parameters["radius"]) - 1.0), 0.04)

    def test_invalid_low_dihedral_tangent_composite_is_split(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            path = Path(directory) / "tangent_plane_cylinder.obj"
            arc_count, ring_count, _ = _closed_tangent_plane_cylinder(path)
            mesh = load_triangle_mesh(path)
            segmentation = segment_geometry(mesh, "balanced")

            cylinder_face = 2 * (arc_count // 2)
            tangent_plane_face = 2 * (arc_count - 1)
            seam_edge = tuple(sorted((arc_count - 1, ring_count + arc_count - 1)))
            seam_uses = mesh.edge_faces[seam_edge]
            seam_angle = float(
                mesh.face_dihedral_deg[seam_uses[0][0], seam_uses[0][1]]
            )
            self.assertLess(seam_angle, 15.0)
            self.assertGreater(segmentation.invalid_initial_patch_count, 0)
            self.assertGreater(
                segmentation.post_split_patch_count,
                segmentation.initial_patch_count,
            )
            self.assertNotEqual(
                int(segmentation.face_patch_ids[cylinder_face]),
                int(segmentation.face_patch_ids[tangent_plane_face]),
            )
            self.assertTrue(all(fit.is_valid(PRESET_CONFIGS[1]) for fit in segmentation.fits))
            surface_types = {fit.surface_type for fit in segmentation.fits}
            self.assertIn("plane", surface_types)
            self.assertIn("cylinder", surface_types)

    def test_cube_segmentation_real_edge_arcs_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            directory = Path(directory)
            path = directory / "cube.obj"
            _export(path, trimesh.creation.box())
            mesh = load_triangle_mesh(path)
            segmentation = segment_geometry(mesh, "balanced")
            self.assertEqual(len(segmentation.patch_faces), 6)
            self.assertEqual({fit.surface_type for fit in segmentation.fits}, {"plane"})

            graph = extract_geometry_graph(mesh, "balanced")
            self.assertEqual(len(graph["arcs"]), 12)
            self.assertEqual(len(graph["candidate_edges"]), 12)
            self.assertEqual(len(set(map(tuple, graph["candidate_edges"]))), 12)
            for arc in graph["arcs"]:
                self.assertEqual(arc["arc_id"], arc["id"])
                self.assertEqual(len(arc["mesh_edges"]), len(arc["mesh_vertices"]) - 1)
                self.assertFalse(arc["closed"])
                self.assertEqual(len(arc["edge_incident_faces"]), len(arc["mesh_edges"]))
                self.assertGreaterEqual(arc["confidence"], 0.0)
                self.assertLessEqual(arc["confidence"], 1.0)
                for edge in map(tuple, arc["mesh_edges"]):
                    self.assertIn(edge, mesh.edge_faces)

            output = write_geometry_outputs(mesh, graph, directory / "geometry")
            self.assertEqual(
                {item.name for item in output.iterdir()},
                {
                    "geometry_structural_graph.json",
                    "geometry_candidate_edges.txt",
                    "face_patch_ids.txt",
                    "geometry_arcs.obj",
                },
            )
            loaded = json.loads(
                (output / "geometry_structural_graph.json").read_text(encoding="utf-8")
            )
            self.assertEqual(loaded["mesh"]["sha256"], mesh.sha256)
            with self.assertRaises(FileExistsError):
                write_geometry_outputs(mesh, graph, output)

    def test_plane_cylinder_cone_bic_choice_and_closed_arcs(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            directory = Path(directory)
            cube_path = directory / "cube.obj"
            cylinder_path = directory / "cylinder.obj"
            cone_path = directory / "cone.obj"
            _export(cube_path, trimesh.creation.box())
            _export(
                cylinder_path,
                trimesh.creation.cylinder(radius=1.0, height=2.0, sections=32),
            )
            _export(
                cone_path,
                trimesh.creation.cone(radius=1.0, height=2.0, sections=32),
            )
            cube = load_triangle_mesh(cube_path)
            cylinder = load_triangle_mesh(cylinder_path)
            cone = load_triangle_mesh(cone_path)

            cube_patch = np.flatnonzero(cube.face_normals[:, 0] > 0.9)
            cylinder_side = np.flatnonzero(np.abs(cylinder.face_normals[:, 2]) < 0.95)
            cone_side = np.flatnonzero(np.abs(cone.face_normals[:, 2]) < 0.95)
            self.assertEqual(fit_best_primitive(cube, cube_patch).surface_type, "plane")
            self.assertEqual(
                fit_best_primitive(cylinder, cylinder_side).surface_type, "cylinder"
            )
            self.assertEqual(fit_best_primitive(cone, cone_side).surface_type, "cone")

            graph = extract_geometry_graph(cylinder, "balanced")
            closed = [arc for arc in graph["arcs"] if arc["closed"]]
            self.assertEqual(len(closed), 2)
            for arc in closed:
                self.assertEqual(arc["mesh_vertices"][0], arc["mesh_vertices"][-1])
                self.assertEqual(len(arc["mesh_edges"]), len(arc["mesh_vertices"]) - 1)


if __name__ == "__main__":
    unittest.main()
