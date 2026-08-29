"""Geometry-guided harmonic initialization of a face-based 4-RoSy field."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from ..core.io import (
    ensure_new_output,
    load_triangle_obj,
    rename_directory_noreplace,
    validate_structural_graph,
)
from ..core.mesh import Edge, TriangleMesh, canonical_edge
from ..geometry.graph import GEOMETRY_SCHEMA_VERSION, validate_geometry_graph


GEO_INIT_SCHEMA_VERSION = "trimesh2quad.geometry_init.v1"


@dataclass(frozen=True)
class GeometryConstraints:
    target_z4: np.ndarray
    confidence: np.ndarray
    constrained: np.ndarray
    evidence_count: np.ndarray


@dataclass(frozen=True)
class GeoInitResult:
    field: np.ndarray
    z4: np.ndarray
    confidence: np.ndarray
    constrained: np.ndarray
    constraint_target_z4: np.ndarray
    diagnostics: dict[str, Any]


def _unit_complex(value: complex) -> complex:
    magnitude = abs(value)
    if magnitude <= 1.0e-15:
        raise ValueError("cannot normalize a zero complex direction")
    return value / magnitude


def face_connection_phase(
    mesh: TriangleMesh, face_i: int, face_j: int, edge: Edge
) -> complex:
    """Coordinate phase carrying a tangent direction from face j to face i.

    Unfolding two adjacent triangles keeps their common edge fixed.  Therefore
    the coordinates of one canonical edge tangent provide a robust, exactly
    reciprocal connection without selecting a dihedral-angle branch.
    """

    edge = canonical_edge(*edge)
    incidences = mesh.edge_faces.get(edge)
    if incidences is None or {item[0] for item in incidences} != {face_i, face_j}:
        raise ValueError(f"faces {face_i}/{face_j} are not incident to edge {edge}")
    tangent = mesh.vertices[edge[1]] - mesh.vertices[edge[0]]
    tangent /= np.linalg.norm(tangent)
    coordinate_i = complex(
        float(np.dot(tangent, mesh.tangent_u[face_i])),
        float(np.dot(tangent, mesh.tangent_v[face_i])),
    )
    coordinate_j = complex(
        float(np.dot(tangent, mesh.tangent_u[face_j])),
        float(np.dot(tangent, mesh.tangent_v[face_j])),
    )
    return _unit_complex(coordinate_i) * np.conj(_unit_complex(coordinate_j))


def _dual_connections(
    mesh: TriangleMesh,
) -> list[tuple[int, int, Edge, float, complex]]:
    result: list[tuple[int, int, Edge, float, complex]] = []
    scale = max(mesh.bbox_diagonal, 1.0e-15)
    for edge, incidences in mesh.edge_faces.items():
        if len(incidences) != 2:
            continue
        face_i, face_j = sorted((incidences[0][0], incidences[1][0]))
        edge_length = float(
            np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]])
        )
        center_distance = float(
            np.linalg.norm(mesh.face_centers[face_i] - mesh.face_centers[face_j])
        )
        weight = edge_length / max(center_distance, scale * 1.0e-12)
        phase4 = face_connection_phase(mesh, face_i, face_j, edge) ** 4
        result.append((face_i, face_j, edge, weight, _unit_complex(phase4)))
    return result


def build_face_connection_laplacian(mesh: TriangleMesh) -> csr_matrix:
    """Hermitian connection Laplacian for complex fourth-power directions."""

    rows: list[int] = []
    cols: list[int] = []
    values: list[complex] = []
    for face_i, face_j, _, weight, phase4 in _dual_connections(mesh):
        rows.extend((face_i, face_j, face_i, face_j))
        cols.extend((face_i, face_j, face_j, face_i))
        values.extend((weight, weight, -weight * phase4, -weight * np.conj(phase4)))
    return coo_matrix(
        (np.asarray(values, dtype=np.complex128), (rows, cols)),
        shape=(mesh.n_faces, mesh.n_faces),
    ).tocsr()


def _directed_arc_tangents(
    mesh: TriangleMesh, arc: dict[str, Any]
) -> list[tuple[Edge, np.ndarray]]:
    vertices = [int(value) for value in arc.get("mesh_vertices", arc.get("vertices", []))]
    edges = [
        canonical_edge(int(value[0]), int(value[1]))
        for value in arc.get("mesh_edges", arc.get("edges", []))
    ]
    if len(edges) != len(vertices) - 1:
        raise ValueError(f"arc {arc.get('arc_id', arc.get('id'))} chain mismatch")
    directed: list[tuple[Edge, np.ndarray]] = []
    for index, edge in enumerate(edges):
        if edge != canonical_edge(vertices[index], vertices[index + 1]):
            raise ValueError(f"arc {arc.get('arc_id', arc.get('id'))} edge mismatch")
        tangent = mesh.vertices[vertices[index + 1]] - mesh.vertices[vertices[index]]
        length = float(np.linalg.norm(tangent))
        if length <= 1.0e-15:
            raise ValueError("geometry arc contains a zero-length edge")
        directed.append((edge, tangent / length))
    return directed


def build_geometry_constraints(
    mesh: TriangleMesh, geometry_graph: dict[str, Any]
) -> GeometryConstraints:
    """Project geometry arc tangents and aggregate them in fourth-power space."""

    validate_geometry_graph(mesh, geometry_graph)
    geometry_graph = validate_structural_graph(
        geometry_graph,
        load_triangle_obj(mesh.path),
    )
    sums = np.zeros(mesh.n_faces, dtype=np.complex128)
    total_weight = np.zeros(mesh.n_faces, dtype=np.float64)
    max_confidence = np.zeros(mesh.n_faces, dtype=np.float64)
    evidence_count = np.zeros(mesh.n_faces, dtype=np.int64)

    for arc in geometry_graph.get("arcs", []):
        if arc.get("source") != "geometry":
            continue
        confidence = float(arc.get("confidence", 0.0))
        if not np.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
            raise ValueError("geometry arc confidence must be finite and in [0,1]")
        if confidence == 0.0:
            # A conservative confidence of zero means there is no usable
            # geometric evidence.  Such arcs must not become hidden gauges.
            continue
        for edge, tangent in _directed_arc_tangents(mesh, arc):
            edge_length = float(
                np.linalg.norm(mesh.vertices[edge[1]] - mesh.vertices[edge[0]])
            )
            weight = edge_length * confidence
            for incidence in mesh.edge_faces[edge]:
                face = int(incidence[0])
                projected = tangent - np.dot(tangent, mesh.face_normals[face]) * mesh.face_normals[face]
                projected_norm = float(np.linalg.norm(projected))
                if projected_norm <= 1.0e-14:
                    continue
                projected /= projected_norm
                coordinate = complex(
                    float(np.dot(projected, mesh.tangent_u[face])),
                    float(np.dot(projected, mesh.tangent_v[face])),
                )
                z4 = _unit_complex(coordinate) ** 4
                sums[face] += weight * z4
                total_weight[face] += weight
                max_confidence[face] = max(max_confidence[face], confidence)
                evidence_count[face] += 1

    magnitudes = np.abs(sums)
    constrained = (total_weight > 0.0) & (magnitudes > 1.0e-14 * total_weight)
    target = np.ones(mesh.n_faces, dtype=np.complex128)
    target[constrained] = sums[constrained] / magnitudes[constrained]
    coherence = np.zeros(mesh.n_faces, dtype=np.float64)
    coherence[constrained] = magnitudes[constrained] / total_weight[constrained]
    confidence = np.clip(max_confidence * coherence, 0.0, 1.0)
    return GeometryConstraints(target, confidence, constrained, evidence_count)


def _component_labels(mesh: TriangleMesh) -> tuple[int, np.ndarray]:
    rows: list[int] = []
    cols: list[int] = []
    for face_i, face_j, _, _, _ in _dual_connections(mesh):
        rows.extend((face_i, face_j))
        cols.extend((face_j, face_i))
    adjacency = coo_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(mesh.n_faces, mesh.n_faces),
    ).tocsr()
    return connected_components(adjacency, directed=False, return_labels=True)


def solve_harmonic_z4(
    mesh: TriangleMesh,
    target_z4: np.ndarray,
    confidence: np.ndarray,
    *,
    connection_weight: float = 100.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Soft-Dirichlet harmonic extension in the face connection Laplacian."""

    target = np.asarray(target_z4, dtype=np.complex128)
    confidence = np.asarray(confidence, dtype=np.float64)
    mesh.assert_face_array(target, name="target_z4")
    mesh.assert_face_array(confidence, name="constraint confidence")
    if not np.all(np.isfinite(target.real)) or not np.all(np.isfinite(target.imag)):
        raise ValueError("target_z4 contains non-finite values")
    if not np.all(np.isfinite(confidence)) or np.any(confidence < 0.0):
        raise ValueError("constraint confidence must be finite and non-negative")
    if not np.isfinite(connection_weight) or connection_weight <= 0.0:
        raise ValueError("connection_weight must be finite and positive")
    target_magnitude = np.abs(target)
    active = confidence > 0.0
    if np.any(active & (target_magnitude <= 1.0e-15)):
        raise ValueError("active fourth-power constraints must be non-zero")
    target = target.copy()
    target[active] /= target_magnitude[active]

    laplacian = build_face_connection_laplacian(mesh)
    lambdas = connection_weight * confidence
    rhs = lambdas.astype(np.complex128) * target
    component_count, labels = _component_labels(mesh)
    fallback_faces: list[int] = []
    # A component without geometry arcs has a free gauge.  Pin its minimum face
    # extremely weakly and record this instead of returning a singular solve.
    gauge = max(float(laplacian.diagonal().real.max(initial=1.0)), 1.0) * 1.0e-10
    for component in range(component_count):
        component_faces = np.flatnonzero(labels == component)
        if not np.any(active[component_faces]):
            anchor = int(component_faces[0])
            lambdas[anchor] += gauge
            rhs[anchor] += gauge
            fallback_faces.append(anchor)

    system = laplacian + diags(lambdas.astype(np.complex128), format="csr")
    solution = np.asarray(spsolve(system, rhs), dtype=np.complex128)
    if solution.shape != (mesh.n_faces,):
        raise RuntimeError("harmonic solver returned the wrong shape")
    magnitudes = np.abs(solution)
    if (
        not np.all(np.isfinite(solution.real))
        or not np.all(np.isfinite(solution.imag))
        or np.any(magnitudes <= 1.0e-14)
    ):
        raise RuntimeError("harmonic solver produced non-finite or zero directions")
    solution /= magnitudes

    connection_energy = 0.0
    for face_i, face_j, _, weight, phase4 in _dual_connections(mesh):
        connection_energy += weight * abs(solution[face_i] - phase4 * solution[face_j]) ** 2
    residual_angles = np.zeros(mesh.n_faces, dtype=np.float64)
    residual_angles[active] = np.degrees(
        np.abs(np.angle(solution[active] * np.conj(target[active]))) / 4.0
    )
    diagnostics: dict[str, Any] = {
        "connection_weight": float(connection_weight),
        "component_count": int(component_count),
        "unconstrained_component_count": len(fallback_faces),
        "fallback_anchor_faces": fallback_faces,
        "constraint_face_count": int(np.count_nonzero(active)),
        "connection_energy": float(connection_energy),
        "constraint_cross_error_mean_deg": (
            float(np.average(residual_angles[active], weights=confidence[active]))
            if np.any(active)
            else None
        ),
        "constraint_cross_error_max_deg": (
            float(np.max(residual_angles[active])) if np.any(active) else None
        ),
    }
    return solution, diagnostics


def z4_to_world_field(mesh: TriangleMesh, z4: np.ndarray) -> np.ndarray:
    z4 = np.asarray(z4, dtype=np.complex128)
    mesh.assert_face_array(z4, name="z4")
    if not np.all(np.isfinite(z4.real)) or not np.all(np.isfinite(z4.imag)):
        raise ValueError("z4 contains non-finite values")
    if np.any(np.abs(z4) <= 1.0e-15):
        raise ValueError("z4 contains zero directions")
    theta = np.angle(z4) / 4.0
    alpha = np.cos(theta)[:, None] * mesh.tangent_u + np.sin(theta)[:, None] * mesh.tangent_v
    alpha /= np.linalg.norm(alpha, axis=1)[:, None]
    beta = np.cross(mesh.face_normals, alpha)
    beta /= np.linalg.norm(beta, axis=1)[:, None]
    field = np.column_stack((alpha, beta))
    if field.shape != (mesh.n_faces, 6) or not np.all(np.isfinite(field)):
        raise RuntimeError("failed to construct a finite F x 6 world field")
    return field



def _propagate_confidence(
    mesh: TriangleMesh,
    constraints: GeometryConstraints,
    connection_weight: float,
) -> np.ndarray:
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for face_i, face_j, _, weight, _ in _dual_connections(mesh):
        rows.extend((face_i, face_j, face_i, face_j))
        cols.extend((face_i, face_j, face_j, face_i))
        values.extend((weight, weight, -weight, -weight))
    laplacian = coo_matrix(
        (values, (rows, cols)), shape=(mesh.n_faces, mesh.n_faces)
    ).tocsr()
    lambdas = connection_weight * constraints.confidence
    rhs = lambdas * constraints.confidence
    component_count, labels = _component_labels(mesh)
    gauge = max(float(laplacian.diagonal().max(initial=1.0)), 1.0) * 1.0e-10
    for component in range(component_count):
        component_faces = np.flatnonzero(labels == component)
        if not np.any(constraints.constrained[component_faces]):
            anchor = int(component_faces[0])
            lambdas[anchor] += gauge
    result = np.asarray(
        spsolve(laplacian + diags(lambdas, format="csr"), rhs),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(result)):
        raise RuntimeError("confidence harmonic extension produced non-finite values")
    return np.clip(result, 0.0, 1.0)


def generate_geometry_initialization(
    mesh: TriangleMesh,
    geometry_graph: dict[str, Any],
    *,
    connection_weight: float = 100.0,
) -> GeoInitResult:
    """Generate an F x 6 world-space unit cross field in original face order."""

    constraints = build_geometry_constraints(mesh, geometry_graph)
    z4, diagnostics = solve_harmonic_z4(
        mesh,
        constraints.target_z4,
        constraints.confidence,
        connection_weight=connection_weight,
    )
    field = z4_to_world_field(mesh, z4)
    confidence = _propagate_confidence(mesh, constraints, connection_weight)
    diagnostics.update(
        {
            "arc_count": int(len(geometry_graph.get("arcs", []))),
            "positive_confidence_arc_count": int(sum(
                float(arc.get("confidence", 0.0)) > 0.0
                for arc in geometry_graph.get("arcs", [])
                if arc.get("source") == "geometry"
            )),
            "zero_confidence_arc_count": int(sum(
                float(arc.get("confidence", 0.0)) == 0.0
                for arc in geometry_graph.get("arcs", [])
                if arc.get("source") == "geometry"
            )),
            "constraint_evidence_count": int(np.sum(constraints.evidence_count)),
            "confidence_min": float(np.min(confidence)),
            "confidence_mean": float(np.mean(confidence)),
            "confidence_max": float(np.max(confidence)),
        }
    )
    return GeoInitResult(
        field=field,
        z4=z4,
        confidence=confidence,
        constrained=constraints.constrained,
        constraint_target_z4=constraints.target_z4,
        diagnostics=diagnostics,
    )


generate_geo_init = generate_geometry_initialization


def validate_geo_init_result(mesh: TriangleMesh, result: GeoInitResult) -> None:
    field = np.asarray(result.field, dtype=np.float64)
    if field.shape != (mesh.n_faces, 6):
        raise ValueError(
            f"geometry field must have shape ({mesh.n_faces}, 6), got {field.shape}"
        )
    if not np.all(np.isfinite(field)):
        raise ValueError("geometry field contains non-finite values")
    alpha, beta = field[:, :3], field[:, 3:]
    if not np.allclose(np.linalg.norm(alpha, axis=1), 1.0, atol=1.0e-9):
        raise ValueError("geometry alpha directions are not unit length")
    if not np.allclose(np.linalg.norm(beta, axis=1), 1.0, atol=1.0e-9):
        raise ValueError("geometry beta directions are not unit length")
    if not np.allclose(
        np.einsum("ij,ij->i", alpha, mesh.face_normals), 0.0, atol=1.0e-9
    ):
        raise ValueError("geometry alpha directions are not face tangent")
    expected_beta = np.cross(mesh.face_normals, alpha)
    if not np.allclose(beta, expected_beta, atol=1.0e-9):
        raise ValueError("geometry beta must equal face_normal cross alpha")
    z4 = np.asarray(result.z4)
    confidence = np.asarray(result.confidence)
    constrained = np.asarray(result.constrained)
    target = np.asarray(result.constraint_target_z4)
    for name, values in (
        ("z4", z4),
        ("confidence", confidence),
        ("constrained", constrained),
        ("constraint_target_z4", target),
    ):
        if values.shape != (mesh.n_faces,):
            raise ValueError(
                f"{name} must have exact shape ({mesh.n_faces},), got {values.shape}"
            )
    if constrained.dtype != np.bool_:
        raise ValueError("geometry constrained mask must have boolean dtype")
    for name, values in (("z4", z4), ("constraint_target_z4", target)):
        if not np.iscomplexobj(values):
            raise ValueError(f"{name} must use a complex dtype")
        if not np.all(np.isfinite(values.real) & np.isfinite(values.imag)):
            raise ValueError(f"{name} contains non-finite values")
        if not np.allclose(np.abs(values), 1.0, atol=1.0e-9):
            raise ValueError(f"{name} values must be unit complex directions")
    if not np.issubdtype(confidence.dtype, np.floating):
        raise ValueError("geometry confidence must use a floating dtype")
    if not np.all(np.isfinite(confidence)):
        raise ValueError("geometry confidence contains non-finite values")
    if np.any(confidence < 0.0) or np.any(confidence > 1.0):
        raise ValueError("geometry confidence is outside [0,1]")


def write_geo_init_outputs(
    mesh: TriangleMesh,
    result: GeoInitResult,
    output_dir: str | Path,
    *,
    parameters: dict[str, Any] | None = None,
) -> Path:
    """Publish NPZ, JSON metadata and an inspectable F x 6 text field."""

    validate_geo_init_result(mesh, result)
    target = ensure_new_output(output_dir)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    try:
        np.savez_compressed(
            temporary / "geometry_init.npz",
            schema_version=np.asarray(GEO_INIT_SCHEMA_VERSION),
            mesh_sha256=np.asarray(mesh.sha256),
            face_count=np.asarray(mesh.n_faces, dtype=np.int64),
            vertex_count=np.asarray(mesh.n_vertices, dtype=np.int64),
            face_order=np.arange(mesh.n_faces, dtype=np.int64),
            field=np.asarray(result.field, dtype=np.float64),
            confidence=np.asarray(result.confidence, dtype=np.float64),
            constrained=np.asarray(result.constrained, dtype=np.bool_),
            z4=np.asarray(result.z4, dtype=np.complex128),
            constraint_target_z4=np.asarray(
                result.constraint_target_z4, dtype=np.complex128
            ),
        )
        np.savetxt(
            temporary / "geometry_init_field.txt",
            result.field,
            fmt="%.17g",
        )
        metadata: dict[str, Any] = {
            "schema_version": GEO_INIT_SCHEMA_VERSION,
            "mesh": {
                "path": str(mesh.path),
                "sha256": mesh.sha256,
                "vertex_count": mesh.n_vertices,
                "face_count": mesh.n_faces,
                "face_order": "obj",
            },
            "source_graph_schema_version": GEOMETRY_SCHEMA_VERSION,
            "field": {
                "npz": "geometry_init.npz",
                "txt": "geometry_init_field.txt",
                "shape": [mesh.n_faces, 6],
                "dtype": "float64",
                "coordinates": "world",
                "face_order": "obj",
                "columns": [
                    "alpha_x",
                    "alpha_y",
                    "alpha_z",
                    "beta_x",
                    "beta_y",
                    "beta_z",
                ],
            },
            "confidence": {
                "npz_key": "confidence",
                "shape": [mesh.n_faces],
                "range": [0.0, 1.0],
                "constrained_mask_key": "constrained",
            },
            "parameters": {
                "connection_weight": result.diagnostics["connection_weight"],
                **(parameters or {}),
            },
            "diagnostics": result.diagnostics,
        }
        (temporary / "geometry_init.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if target.exists():
            raise FileExistsError(f"output directory appeared during write: {target}")
        rename_directory_noreplace(temporary, target)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return target


write_geometry_init_outputs = write_geo_init_outputs


def load_geo_init_npz(
    path: str | Path,
    *,
    mesh: TriangleMesh | None = None,
) -> GeoInitResult:
    """Strict reader used by integration tests and downstream adapters."""

    source = Path(path).expanduser().resolve(strict=True)
    required = {
        "schema_version", "mesh_sha256", "face_count", "vertex_count",
        "face_order", "field", "confidence", "constrained", "z4",
        "constraint_target_z4",
    }
    with np.load(source, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"geometry initialization is missing keys: {missing}")
        schema_array = np.asarray(archive["schema_version"])
        sha_array = np.asarray(archive["mesh_sha256"])
        face_count_array = np.asarray(archive["face_count"])
        vertex_count_array = np.asarray(archive["vertex_count"])
        if schema_array.shape != () or sha_array.shape != ():
            raise ValueError("schema_version and mesh_sha256 must be scalars")
        schema = str(schema_array.item())
        if schema != GEO_INIT_SCHEMA_VERSION:
            raise ValueError(f"unsupported geometry initialization schema {schema!r}")
        mesh_sha = str(sha_array.item())
        if len(mesh_sha) != 64 or any(
            character not in "0123456789abcdef" for character in mesh_sha
        ):
            raise ValueError("geometry initialization mesh SHA256 is malformed")
        for name, value in (
            ("face_count", face_count_array),
            ("vertex_count", vertex_count_array),
        ):
            if value.shape != () or not np.issubdtype(value.dtype, np.integer):
                raise ValueError(f"{name} must be an integer scalar")
        face_count = int(face_count_array.item())
        vertex_count = int(vertex_count_array.item())
        if face_count <= 0 or vertex_count <= 0:
            raise ValueError("mesh counts must be positive")
        face_order = np.asarray(archive["face_order"])
        if (
            face_order.shape != (face_count,)
            or not np.issubdtype(face_order.dtype, np.integer)
            or not np.array_equal(face_order, np.arange(face_count))
        ):
            raise ValueError("geometry initialization face order is not identity")
        field = np.asarray(archive["field"])
        confidence = np.asarray(archive["confidence"])
        constrained = np.asarray(archive["constrained"])
        z4 = np.asarray(archive["z4"])
        target = np.asarray(archive["constraint_target_z4"])

    if field.shape != (face_count, 6) or field.dtype != np.float64:
        raise ValueError("geometry initialization field must be exact F x 6 float64")
    if not np.all(np.isfinite(field)):
        raise ValueError("geometry initialization field contains non-finite values")
    alpha, beta = field[:, :3], field[:, 3:]
    if not np.allclose(np.linalg.norm(alpha, axis=1), 1.0, atol=1.0e-9):
        raise ValueError("geometry initialization alpha is not unit length")
    if not np.allclose(np.linalg.norm(beta, axis=1), 1.0, atol=1.0e-9):
        raise ValueError("geometry initialization beta is not unit length")
    if not np.allclose(np.einsum("ij,ij->i", alpha, beta), 0.0, atol=1.0e-9):
        raise ValueError("geometry initialization directions are not orthogonal")
    if confidence.shape != (face_count,) or confidence.dtype != np.float64:
        raise ValueError("geometry confidence must be exact F float64")
    if (
        not np.all(np.isfinite(confidence))
        or np.any(confidence < 0.0)
        or np.any(confidence > 1.0)
    ):
        raise ValueError("geometry confidence is invalid")
    if constrained.shape != (face_count,) or constrained.dtype != np.bool_:
        raise ValueError("geometry constrained mask must be exact F boolean")
    for name, values in (("z4", z4), ("constraint_target_z4", target)):
        if values.shape != (face_count,) or values.dtype != np.complex128:
            raise ValueError(f"{name} must be exact F complex128")
        if (
            not np.all(np.isfinite(values.real) & np.isfinite(values.imag))
            or not np.allclose(np.abs(values), 1.0, atol=1.0e-9)
        ):
            raise ValueError(f"{name} must contain finite unit complex values")
    result = GeoInitResult(
        field=field,
        z4=z4,
        confidence=confidence,
        constrained=constrained,
        constraint_target_z4=target,
        diagnostics={
            "loaded_from": str(source),
            "mesh_sha256": mesh_sha,
            "vertex_count": vertex_count,
            "face_count": face_count,
        },
    )
    if mesh is not None:
        if (
            mesh.sha256 != mesh_sha
            or mesh.n_faces != face_count
            or mesh.n_vertices != vertex_count
        ):
            raise ValueError("geometry initialization does not belong to this mesh")
        validate_geo_init_result(mesh, result)
    return result
