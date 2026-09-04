"""Synthetic CPU tests for direction-field audit and completion."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import structural_pipeline.field.graph as field_module
from structural_pipeline.field.graph import (
    FieldCompletionError,
    TraceConfig,
    audit_singularities,
    build_field_topology,
    complete_field_graph,
    cross_validate_miq_singularities,
    normalize_cross_field,
    write_field_outputs,
)


def tetra_mesh():
    vertices = np.array(
        [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0],
         [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]], dtype=np.float64)
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    return {"vertices": vertices, "faces": faces}


def octa_mesh():
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
         [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    faces = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
         [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int64)
    return {"vertices": vertices, "faces": faces}


def seeded_octa_field():
    mesh = octa_mesh()
    topology = build_field_topology(mesh)
    tangent_u, tangent_v = [], []
    for normal in topology.normals:
        reference = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        first = reference - normal * np.dot(reference, normal)
        first /= np.linalg.norm(first)
        tangent_u.append(first)
        tangent_v.append(np.cross(normal, first))
    tangent_u, tangent_v = np.asarray(tangent_u), np.asarray(tangent_v)
    angles = np.random.default_rng(10).uniform(-np.pi, np.pi, topology.n_faces)
    alpha = np.cos(angles)[:, None] * tangent_u + np.sin(angles)[:, None] * tangent_v
    beta = np.cross(topology.normals, alpha)
    return mesh, topology, np.concatenate((alpha, beta), axis=1)


def tangent_field(topology):
    alpha = []
    for normal in topology.normals:
        reference = (
            np.array([1.0, 0.0, 0.0])
            if abs(normal[0]) < 0.8
            else np.array([0.0, 1.0, 0.0])
        )
        direction = reference - normal * np.dot(reference, normal)
        direction /= np.linalg.norm(direction)
        alpha.append(direction)
    alpha = np.asarray(alpha)
    beta = np.cross(topology.normals, alpha)
    return np.concatenate((alpha, beta), axis=1)


def empty_geometry(face_count):
    return {
        "schema_version": "trimesh2quad.geometry_structural_graph.v1",
        "index_base": 0,
        "mesh": {"vertex_count": 6, "face_count": face_count},
        "face_patch_ids": [0] * face_count,
        "patches": [{"patch_id": 0}],
        "arcs": [],
        "candidate_edges": [],
        "diagnostics": {"runtime": {"primitive_fitting_call_count": 7}},
    }


class FieldContractTests(unittest.TestCase):
    def test_strict_f_by_six_contract_and_tangent_projection(self):
        mesh = tetra_mesh()
        topology = build_field_topology(mesh)
        raw = np.concatenate((
            np.tile([[1.0, 0.0, 0.0]], (topology.n_faces, 1)),
            np.tile([[0.0, 1.0, 0.0]], (topology.n_faces, 1))), axis=1)
        normalized = normalize_cross_field(topology, raw)
        self.assertEqual(normalized.as_array().shape, (topology.n_faces, 6))
        np.testing.assert_allclose(np.linalg.norm(normalized.alpha, axis=1), 1.0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(normalized.beta, axis=1), 1.0, atol=1e-14)
        np.testing.assert_allclose(np.sum(normalized.alpha * topology.normals, axis=1), 0.0, atol=1e-14)
        np.testing.assert_allclose(normalized.beta, np.cross(topology.normals, normalized.alpha), atol=1e-14)
        for malformed in (raw[:-1], raw[:, :5]):
            with self.assertRaises(FieldCompletionError):
                normalize_cross_field(topology, malformed)
        nonfinite = raw.copy(); nonfinite[1, 2] = np.nan
        with self.assertRaises(FieldCompletionError):
            normalize_cross_field(topology, nonfinite)
        zero_alpha = raw.copy(); zero_alpha[0, :3] = 0.0
        with self.assertRaises(FieldCompletionError):
            normalize_cross_field(topology, zero_alpha)
        zero_beta = raw.copy(); zero_beta[0, 3:] = 0.0
        with self.assertRaises(FieldCompletionError):
            normalize_cross_field(topology, zero_beta)
        normal_alpha = raw.copy(); normal_alpha[0, :3] = topology.normals[0]
        with self.assertRaises(FieldCompletionError):
            normalize_cross_field(topology, normal_alpha)

    def test_parallel_transport_and_quarter_gauge_invariance(self):
        mesh, topology, raw = seeded_octa_field()
        for (source, target), rotation in topology.face_transport.items():
            np.testing.assert_allclose(rotation @ topology.normals[source], topology.normals[target], atol=2e-14)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-14)
            self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=13)
        normalized = normalize_cross_field(topology, raw)
        original = audit_singularities(topology, normalized, rounding_margin_threshold_deg=0.0)
        gauges = np.arange(topology.n_faces) % 4
        gauged_alpha = np.stack([
            field_module._branch_vector(normalized, face, int(gauges[face]))
            for face in range(topology.n_faces)])
        gauged_beta = np.cross(topology.normals, gauged_alpha)
        changed = audit_singularities(
            topology, np.concatenate((gauged_alpha, gauged_beta), axis=1),
            rounding_margin_threshold_deg=0.0)
        original_residue = {item["vertex"]: item["index_mod4"] for item in original.singularities}
        changed_residue = {item["vertex"]: item["index_mod4"] for item in changed.singularities}
        self.assertEqual(original_residue, changed_residue)

    def test_signed_residue_branch_counts_and_residue_two_policy(self):
        _, topology, raw = seeded_octa_field()
        normalized = normalize_cross_field(topology, raw)
        audit = audit_singularities(topology, normalized, rounding_margin_threshold_deg=0.0)
        by_vertex = {item["vertex"]: item for item in audit.singularities}
        self.assertEqual(by_vertex[0]["index_mod4"], 3)
        self.assertEqual(by_vertex[0]["signed_quarter_numerator"], -1)
        self.assertEqual(by_vertex[0]["branch_count"], 5)
        self.assertEqual(by_vertex[2]["index_mod4"], 1)
        self.assertEqual(by_vertex[2]["signed_quarter_numerator"], 1)
        self.assertEqual(by_vertex[2]["branch_count"], 3)
        self.assertEqual(by_vertex[1]["index_mod4"], 2)
        self.assertIsNone(by_vertex[1]["signed_quarter_numerator"])
        self.assertIsNone(by_vertex[1]["branch_count"])
        self.assertFalse(by_vertex[1]["traceable"])
        patch_ids = np.zeros(topology.n_faces, dtype=np.int64)
        self.assertEqual(len(field_module._separatrix_ports(topology, normalized, by_vertex[0], patch_ids)), 5)
        self.assertEqual(len(field_module._separatrix_ports(topology, normalized, by_vertex[2], patch_ids)), 3)
        self.assertEqual(field_module._separatrix_ports(topology, normalized, by_vertex[1], patch_ids), [])
        for record in audit.singularities:
            self.assertIn("incident_terms", record)
            self.assertIn("minimum_incident_rounding_boundary_margin_degrees", record)

    def test_miq_cross_validation_reports_support_and_residue(self):
        _, topology, raw = seeded_octa_field()
        audit = audit_singularities(topology, raw, rounding_margin_threshold_deg=0.0)
        expected = {item["vertex"]: item["index_mod4"] for item in audit.singularities}
        rows = [[vertex, int(vertex in expected), expected.get(vertex, 0)] for vertex in range(topology.n_vertices)]
        report = cross_validate_miq_singularities(audit, rows)
        self.assertTrue(report["exact_match"])
        rows[0][2] = (rows[0][2] + 1) % 4
        report = cross_validate_miq_singularities(audit, rows)
        self.assertFalse(report["exact_match"])
        self.assertEqual(report["residue_mismatches"][0]["vertex"], 0)


class CompletionTests(unittest.TestCase):
    def make_result(self):
        mesh, topology, raw = seeded_octa_field()
        graph = empty_geometry(topology.n_faces)
        result = complete_field_graph(mesh, raw, graph, config=TraceConfig(
            min_open_edges=1, rounding_margin_threshold_deg=0.0))
        return mesh, topology, result

    def test_lifted_traces_are_atomic_real_edges_and_persistent(self):
        _, topology, result = self.make_result()
        tracing = result["field_arcs"]["tracing"]
        runtime = result["complete_graph"]["diagnostics"]["runtime"]
        self.assertEqual(runtime["primitive_fitting_call_count"], 7)
        self.assertGreaterEqual(runtime["field_audit_elapsed_seconds"], 0.0)
        self.assertGreaterEqual(runtime["field_tracing_elapsed_seconds"], 0.0)
        self.assertGreaterEqual(
            runtime["field_completion_total_elapsed_seconds"],
            runtime["field_audit_elapsed_seconds"],
        )
        self.assertEqual(tracing["port_count"], 14)
        self.assertGreater(tracing["accepted_arc_count"], 0)
        # Residue-2 vertex 1 is a legal endpoint, but never launches a port.
        self.assertNotIn(1, {port["source_vertex"] for port in tracing["ports"]})
        real_edges = set(topology.edge_occurrences)
        for arc in result["field_arcs"]["arcs"]:
            vertices = arc["mesh_vertices"]
            edges = [tuple(edge) for edge in arc["mesh_edges"]]
            self.assertEqual(len(edges), len(vertices) - 1)
            unique_vertices = vertices[:-1] if arc["closed"] else vertices
            self.assertEqual(len(unique_vertices), len(set(unique_vertices)))
            self.assertEqual(arc["closed"], vertices[0] == vertices[-1])
            self.assertTrue(all(edge in real_edges for edge in edges))
            self.assertTrue(all(edge == tuple(sorted(edge)) for edge in edges))
            self.assertTrue(all(
                edge == tuple(sorted((vertices[index], vertices[index + 1])))
                for index, edge in enumerate(edges)))
            self.assertEqual(arc["source"], "field")
            self.assertEqual(arc["patches"], [0])
            self.assertIn("incident_faces", arc)
            persistence = arc["evidence"]["persistence"]
            self.assertGreaterEqual(persistence["endpoint_agreement_count"], 2)
            self.assertEqual(len(persistence["penalty_traces"]), 3)
            self.assertGreaterEqual(arc["confidence"], 0.0)
            self.assertLessEqual(arc["confidence"], 1.0)
        claimed_edges = set()
        claimed_nonjunction_vertices = set()
        junctions = {
            item["vertex"]
            for item in result["field_arcs"]["singularity_audit"]["singularities"]
        }
        for arc in result["field_arcs"]["arcs"]:
            edges = {tuple(edge) for edge in arc["mesh_edges"]}
            self.assertFalse(edges & claimed_edges)
            claimed_edges.update(edges)
            vertices = set(arc["mesh_vertices"])
            self.assertFalse((vertices & claimed_nonjunction_vertices) - junctions)
            claimed_nonjunction_vertices.update(vertices)

    def test_real_lifted_tracer_closes_a_long_simple_source_loop(self):
        topology = build_field_topology(tetra_mesh())
        normalized = normalize_cross_field(topology, tangent_field(topology))
        start = 0
        second = int(topology.vertex_neighbors[start][0])
        support_face = field_module._incident_edge_faces(
            topology, start, second
        )[0]
        direction = topology.vertices[second] - topology.vertices[start]
        direction /= np.linalg.norm(direction)
        branch, score = field_module._nearest_branch(
            normalized, support_face, direction
        )
        port = {
            "port_id": "loop-fixture",
            "source_vertex": start,
            "next_vertex": second,
            "support_face": support_face,
            "branch": branch,
            "patch": 0,
            "initial_alignment": score,
        }
        config = TraceConfig(
            min_open_edges=1, min_loop_edges=4,
            max_hops=8, max_states=10000,
        )
        trace = field_module._lifted_dijkstra(
            topology, normalized, port,
            np.zeros(topology.n_faces, dtype=np.int64),
            set(), set(), 1.0, config,
        )
        self.assertIsNotNone(trace)
        self.assertEqual(trace.vertices[0], trace.vertices[-1])
        self.assertGreaterEqual(len(trace.vertices) - 1, config.min_loop_edges)
        self.assertEqual(
            len(trace.vertices[:-1]), len(set(trace.vertices[:-1]))
        )
        self.assertEqual(
            field_module._valid_trace(topology, trace, set(), config),
            (True, None),
        )

    def test_history_sensitive_multilabel_keeps_costlier_feasible_path(self):
        vertices = np.array([
            [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0], [0.0, 4.0, 0.0],
            [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
        ])
        edge_faces = {
            (0, 1): 0, (1, 2): 0, (2, 4): 0,
            (1, 3): 1, (3, 4): 1, (4, 5): 1,
            (2, 5): 1, (2, 6): 1,
        }
        neighbors = [set() for _ in range(len(vertices))]
        occurrences = {}
        for (first, second), face in edge_faces.items():
            neighbors[first].add(second)
            neighbors[second].add(first)
            occurrences[(first, second)] = ((face, 0, first, second),)
        topology = field_module.FieldTopology(
            vertices=vertices,
            faces=np.array([[0, 1, 2], [1, 3, 4]], dtype=np.int64),
            normals=np.array([[0.0, 0.0, 1.0]] * 2),
            face_areas=np.ones(2), face_centers=np.zeros((2, 3)),
            edge_occurrences=occurrences,
            face_neighbors=np.full((2, 3), -1, dtype=np.int64),
            face_transport={},
            vertex_faces=tuple(() for _ in vertices),
            vertex_neighbors=tuple(tuple(sorted(row)) for row in neighbors),
            boundary_vertices=np.ones(len(vertices), dtype=bool),
            bbox_diagonal=5.0,
        )
        field = field_module.NormalizedCrossField(
            alpha=np.array([[1.0, 0.0, 0.0]] * 2),
            beta=np.array([[0.0, 1.0, 0.0]] * 2),
            validation={},
        )
        port = {
            "source_vertex": 0, "next_vertex": 1,
            "support_face": 0, "branch": 0, "patch": 0,
        }

        def transport(
            topology, field, source_face, target_face, vertex, branch, patch_ids
        ):
            if vertex == 2 and source_face == 0 and target_face == 1:
                return None
            return branch, [source_face, target_face]

        config = TraceConfig(
            min_open_edges=1, min_loop_edges=20,
            max_hops=12, max_states=1000,
        )
        with mock.patch.object(
            field_module, "_transport_branch_around_vertex", transport
        ):
            trace = field_module._lifted_dijkstra(
                topology, field, port, np.zeros(2, dtype=np.int64),
                {6}, set(), 1.0, config,
            )
            bounded_out = field_module._lifted_dijkstra(
                topology, field, port, np.zeros(2, dtype=np.int64),
                {6}, set(), 1.0,
                TraceConfig(
                    min_open_edges=1, min_loop_edges=20,
                    max_hops=12, max_states=1,
                ),
            )
        self.assertIsNotNone(trace)
        self.assertEqual(trace.vertices[-1], 6)
        self.assertLess(trace.vertices.index(5), trace.vertices.index(2))
        self.assertIn(3, trace.vertices)
        self.assertIsNone(bounded_out)

    def test_shared_subpath_rejects_whole_candidate_and_closed_contract(self):
        mesh, topology, raw = seeded_octa_field()
        graph = empty_geometry(topology.n_faces)
        singularities = (
            {"vertex": 0}, {"vertex": 4}, {"vertex": 5},
        )
        audit = field_module.SingularityAudit(
            mismatch_mod4=np.zeros((topology.n_faces, 3), dtype=np.int64),
            nearest_quarters=np.zeros((topology.n_faces, 3), dtype=np.int64),
            residual_degrees=np.zeros((topology.n_faces, 3)),
            rounding_margin_degrees=np.zeros((topology.n_faces, 3)),
            singularities=singularities,
            summary={"convention": "fixture"},
        )

        def ports(topology, field, singularity, patch_ids):
            source = singularity["vertex"]
            if source not in (0, 4):
                return []
            return [{
                "port_id": f"v{source}_p0", "source_vertex": source,
                "next_vertex": 2, "support_face": 0,
                "branch": 0, "patch": 0, "initial_alignment": 1.0,
            }]

        def trace(topology, field, port, patch_ids, targets, geometry, penalty, config):
            vertices = (
                (0, 2, 1, 3, 0)
                if port["source_vertex"] == 0
                else (4, 2, 1, 5)
            )
            count = len(vertices) - 1
            return field_module._Trace(
                vertices, (0,) * count, (0,) * count,
                float(count), float(penalty), (0.0,) * count,
            )

        with mock.patch.object(field_module, "audit_singularities", return_value=audit), \
                mock.patch.object(field_module, "_separatrix_ports", ports), \
                mock.patch.object(field_module, "_lifted_dijkstra", trace):
            result = complete_field_graph(
                mesh, raw, graph,
                config=TraceConfig(
                    min_open_edges=1, min_loop_edges=4,
                    rounding_margin_threshold_deg=0.0,
                ),
            )
        arcs = result["field_arcs"]["arcs"]
        self.assertEqual(len(arcs), 1)
        self.assertTrue(arcs[0]["closed"])
        self.assertEqual(arcs[0]["mesh_vertices"], [0, 2, 1, 3, 0])
        rejected = result["field_arcs"]["tracing"]["rejections"]
        conflict = next(row for row in rejected if row["reason"] == "field_arc_conflict")
        self.assertEqual(conflict["conflict"]["policy"], "reject_candidate_whole_arc")
        self.assertIn([1, 2], conflict["conflict"]["shared_mesh_edges"])
        self.assertEqual(
            set(map(tuple, result["complete_graph"]["candidate_edges"])),
            {(0, 2), (1, 2), (1, 3), (0, 3)},
        )

    def test_trace_rejection_covers_self_intersection_short_loop_and_geometry_overlap(self):
        topology = build_field_topology(tetra_mesh())
        config = TraceConfig(min_open_edges=1, min_loop_edges=4)
        trace_type = field_module._Trace
        short_loop = trace_type((0, 1, 2, 0), (0, 0, 0), (0, 0, 0), 1.0, 1.0, (0.0, 0.0, 0.0))
        self.assertEqual(field_module._valid_trace(topology, short_loop, set(), config), (False, "short_loop"))
        self_crossing = trace_type((0, 1, 3, 1, 2), (0, 0, 0, 0), (0, 0, 0, 0), 1.0, 1.0, (0.0,) * 4)
        self.assertEqual(field_module._valid_trace(topology, self_crossing, set(), config), (False, "self_intersection"))
        path = trace_type((0, 1, 3), (0, 1), (0, 0), 1.0, 1.0, (0.0, 0.0))
        geometry_edges = {(0, 1)}
        strict = TraceConfig(min_open_edges=1, max_geometry_overlap_fraction=0.25)
        self.assertEqual(field_module._valid_trace(topology, path, geometry_edges, strict), (False, "long_geometry_overlap"))

    def test_required_outputs_are_atomic_and_no_replace(self):
        mesh, _, result = self.make_result()
        repository = Path(__file__).resolve().parents[1]
        scratch = Path(tempfile.mkdtemp(prefix=".field-test-", dir=repository))
        output = scratch / "bundle"
        try:
            paths = write_field_outputs(mesh, result, output)
            self.assertEqual(set(paths), {
                "field_arcs.json", "complete_structural_graph.json",
                "complete_candidate_edges.txt", "complete_graph.obj"})
            for path in paths.values():
                self.assertTrue(Path(path).is_file())
            field_json = json.loads((output / "field_arcs.json").read_text(encoding="utf-8"))
            complete_json = json.loads((output / "complete_structural_graph.json").read_text(encoding="utf-8"))
            self.assertEqual(field_json["schema_version"], "trimesh2quad.field_arcs.v1")
            self.assertEqual(complete_json["schema_version"], "trimesh2quad.complete_structural_graph.v1")
            self.assertIn("# OBJ indices below are one-based", (output / "complete_graph.obj").read_text())
            with self.assertRaises(FieldCompletionError):
                write_field_outputs(mesh, result, output)
        finally:
            shutil.rmtree(scratch)


if __name__ == "__main__":
    unittest.main()
