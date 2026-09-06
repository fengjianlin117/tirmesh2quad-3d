"""Budgeted log-density solve with whole-arc integer-capacity penalties."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from weak_layout_pipeline.pipeline.mesh import Mesh, edge_topology, triangle_geometry
from weak_layout_pipeline.structural_lines.evidence import (
    arc_capacity,
    corridor_conflicts,
)

SOLVER_ITERATIONS = 5
CURVATURE_LOG_AMPLITUDE = 0.25
MINIMUM_CORRIDOR_CAPACITY = 2.0


def _dual_laplacian(
    mesh: Mesh, areas: np.ndarray, strength: float
) -> tuple[sparse.csr_matrix, list[tuple[int, int, tuple[int, int]]]]:
    _, adjacency = edge_topology(mesh)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    diagonal = np.zeros(mesh.face_count)
    for left, right, _ in adjacency:
        weight = strength * 0.5 * float(areas[left] + areas[right])
        diagonal[left] += weight
        diagonal[right] += weight
        rows.extend((left, right))
        cols.extend((right, left))
        data.extend((-weight, -weight))
    rows.extend(range(mesh.face_count))
    cols.extend(range(mesh.face_count))
    data.extend(diagonal.tolist())
    return (
        sparse.csr_matrix(
            (data, (rows, cols)), shape=(mesh.face_count, mesh.face_count)
        ),
        adjacency,
    )


def curvature_base(mesh: Mesh) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a mild, area-centered base independent of triangle edge scale."""

    normals, areas, _ = triangle_geometry(mesh)
    _, adjacency = edge_topology(mesh)
    variation = np.zeros(mesh.face_count)
    counts = np.zeros(mesh.face_count)
    for left, right, _ in adjacency:
        angle = float(
            np.arccos(np.clip(np.dot(normals[left], normals[right]), -1.0, 1.0))
        )
        variation[left] += angle
        variation[right] += angle
        counts[left] += 1.0
        counts[right] += 1.0
    variation = np.divide(
        variation,
        np.maximum(counts, 1.0),
        out=np.zeros_like(variation),
    )
    finite = variation[np.isfinite(variation)]
    if len(finite) == 0:
        return np.zeros(mesh.face_count), {"source": "uniform_unreliable_curvature"}
    percentiles = np.asarray(np.percentile(finite, [10.0, 90.0]), dtype=float)
    low, high = float(percentiles[0]), float(percentiles[1])
    if high <= low + 1.0e-10:
        return np.zeros(mesh.face_count), {
            "source": "uniform_low_curvature_dynamic_range",
            "p10": float(low),
            "p90": float(high),
        }
    normalized = np.clip((variation - low) / (high - low), 0.0, 1.0)
    centered = normalized - float(np.dot(areas, normalized) / areas.sum())
    return CURVATURE_LOG_AMPLITUDE * centered, {
        "source": "area_centered_normal_variation",
        "p10": float(low),
        "p90": float(high),
        "log_amplitude": CURVATURE_LOG_AMPLITUDE,
        "uses_input_triangle_edge_length": False,
    }


def _project_gradation(
    values: np.ndarray,
    adjacency: list[tuple[int, int, tuple[int, int]]],
    log_limit: float,
) -> np.ndarray:
    output = values.copy()
    for _ in range(64):
        worst = 0.0
        for left, right, _ in adjacency:
            difference = output[left] - output[right]
            excess = abs(difference) - log_limit
            if excess > 0.0:
                correction = 0.5 * excess * np.sign(difference)
                output[left] -= correction
                output[right] += correction
                worst = max(worst, excess)
        if worst <= 1.0e-11:
            break
    return output


def project_constraints(
    values: np.ndarray,
    areas: np.ndarray,
    adjacency: list[tuple[int, int, tuple[int, int]]],
    *,
    budget: float,
    density_min: float,
    density_max: float,
    max_neighbor_ratio: float,
) -> np.ndarray:
    """Project bounds, exact exponential area budget, and gradation."""

    lower = math.log(density_min)
    upper = math.log(density_max)
    output = np.clip(np.asarray(values, dtype=float), lower, upper)
    for _ in range(12):
        output = _project_gradation(output, adjacency, math.log(max_neighbor_ratio))
        low_shift, high_shift = -40.0, 40.0
        for _ in range(100):
            shift = 0.5 * (low_shift + high_shift)
            candidate = np.clip(output + shift, lower, upper)
            actual = float(np.dot(areas, np.exp(2.0 * candidate)))
            if actual > budget:
                high_shift = shift
            else:
                low_shift = shift
        output = np.clip(output + 0.5 * (low_shift + high_shift), lower, upper)
    return output


def _capacity_rows(
    mesh: Mesh,
    selected: list[dict[str, Any]],
    u: np.ndarray,
    h0: float,
    targets: Mapping[str, int] | None,
) -> tuple[sparse.csr_matrix, np.ndarray, dict[str, int], list[dict[str, Any]]]:
    incidents, _ = edge_topology(mesh)
    rho = np.exp(u)
    matrix_rows: list[int] = []
    matrix_cols: list[int] = []
    matrix_values: list[float] = []
    rhs: list[float] = []
    chosen_targets: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for row_index, row in enumerate(selected):
        identifier = str(row["arc_id"])
        capacity = arc_capacity(mesh, row["arc"], rho, h0, incidents)
        target = int(
            targets[identifier]
            if targets is not None and identifier in targets
            else capacity["target_integer"]
        )
        chosen_targets[identifier] = target
        fixed_residual = abs(float(capacity["value"]) - target)
        linear_at_u = 0.0
        for item in capacity["face_weights"]:
            face = int(item["face_id"])
            coefficient = float(item["arc_length_share"]) * rho[face] / h0
            matrix_rows.append(row_index)
            matrix_cols.append(face)
            matrix_values.append(coefficient)
            linear_at_u += coefficient * u[face]
        rhs.append(target - float(capacity["value"]) + linear_at_u)
        records.append(
            {
                "arc_id": identifier,
                "state": row["state"],
                **{
                    key: value
                    for key, value in capacity.items()
                    if key != "face_weights"
                },
                "target_integer": target,
                "absolute_residual": fixed_residual,
                "normalized_residual": min(1.0, 2.0 * fixed_residual),
            }
        )
    matrix = sparse.csr_matrix(
        (matrix_values, (matrix_rows, matrix_cols)),
        shape=(len(selected), mesh.face_count),
    )
    return matrix, np.asarray(rhs, dtype=float), chosen_targets, records


def _capacity_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    residuals = np.asarray(
        [float(row["absolute_residual"]) for row in records], dtype=float
    )
    return {
        "arc_count": len(records),
        "mean_absolute_residual": float(residuals.mean()) if len(residuals) else 0.0,
        "max_absolute_residual": float(residuals.max()) if len(residuals) else 0.0,
        "arcs": records,
    }


def _write_size_ply(path: Path, mesh: Mesh, rho: np.ndarray) -> None:
    low, high = float(rho.min()), float(rho.max())
    scale = np.zeros_like(rho) if high <= low else (rho - low) / (high - low)
    colors = np.column_stack(
        (255.0 * scale, 48.0 * np.ones_like(scale), 255.0 * (1.0 - scale))
    ).astype(int)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(
            f"element vertex {mesh.vertex_count}\nproperty float x\nproperty float y\nproperty float z\n"
        )
        stream.write(
            f"element face {mesh.face_count}\nproperty list uchar int vertex_indices\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for point in mesh.vertices:
            stream.write(f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g}\n")
        for face, color in zip(mesh.faces, colors):
            stream.write(
                f"3 {face[0]} {face[1]} {face[2]} {color[0]} {color[1]} {color[2]}\n"
            )


def solve_constrained_size_field(
    mesh: Mesh,
    selection: Mapping[str, Any],
    *,
    h0: float,
    config: Any,
    output_dir: str | Path | None = None,
    initial_u: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve five fixed linearization/projection steps; never call MIQ."""

    if h0 <= 0.0 or not math.isfinite(h0):
        raise ValueError("h0 must be positive and finite")
    density_min, density_max, max_neighbor_ratio = map(
        float, config.density_constraints
    )
    normals, areas, _ = triangle_geometry(mesh)
    del normals
    laplacian, adjacency = _dual_laplacian(mesh, areas, float(config.lambda_smoothness))
    u_geo, geometry_base = curvature_base(mesh)
    budget = float(areas.sum())
    u = project_constraints(
        u_geo if initial_u is None else np.asarray(initial_u, dtype=float),
        areas,
        adjacency,
        budget=budget,
        density_min=density_min,
        density_max=density_max,
        max_neighbor_ratio=max_neighbor_ratio,
    )
    selected = [dict(row) for row in selection.get("selected_arcs", ())]
    initial_matrix, _, targets, initial_records = _capacity_rows(
        mesh, selected, u, h0, None
    )
    del initial_matrix
    best_u = u.copy()
    best_capacity_residual = float(
        _capacity_summary(initial_records)["mean_absolute_residual"]
    )
    enforce_nonincrease = initial_u is None
    iteration_reports: list[dict[str, Any]] = []
    base_matrix = sparse.diags(areas, format="csr") + laplacian
    base_rhs = areas * u_geo

    for iteration in range(SOLVER_ITERATIONS):
        capacity_matrix, capacity_rhs, _, before_records = _capacity_rows(
            mesh, selected, u, h0, targets
        )
        matrix = base_matrix + float(config.lambda_integer) * (
            capacity_matrix.T @ capacity_matrix
        )
        rhs = base_rhs + float(config.lambda_integer) * (
            capacity_matrix.T @ capacity_rhs
        )

        # Close disjoint structural corridors receive a lower-density-size
        # target.  The exact budget projection decides whether that target is
        # globally feasible; the second graph-selection pass rejects residual
        # conflicts instead of growing density without bound.
        current_size = h0 / np.exp(u)
        conflicts = corridor_conflicts(
            mesh,
            selected,
            current_size,
            minimum_capacity=MINIMUM_CORRIDOR_CAPACITY,
        )
        corridor_diagonal = np.zeros(mesh.face_count)
        corridor_rhs = np.zeros(mesh.face_count)
        for row in selected:
            values = conflicts.get(str(row["arc_id"]), ())
            if not values:
                continue
            capacity = min(float(item["capacity"]) for item in values)
            if capacity <= 0.0:
                continue
            raise_by = math.log(MINIMUM_CORRIDOR_CAPACITY / capacity)
            record = arc_capacity(mesh, row["arc"], np.exp(u), h0)
            for face_row in record["face_weights"]:
                face = int(face_row["face_id"])
                weight = float(config.lambda_integer) * areas[face]
                corridor_diagonal[face] += weight
                corridor_rhs[face] += weight * min(
                    u[face] + raise_by, math.log(density_max)
                )
        if np.any(corridor_diagonal):
            matrix = matrix + sparse.diags(corridor_diagonal, format="csr")
            rhs = rhs + corridor_rhs

        candidate = np.asarray(spsolve(matrix.tocsc(), rhs), dtype=float)
        candidate = project_constraints(
            candidate,
            areas,
            adjacency,
            budget=budget,
            density_min=density_min,
            density_max=density_max,
            max_neighbor_ratio=max_neighbor_ratio,
        )
        _, _, _, after_records = _capacity_rows(mesh, selected, candidate, h0, targets)
        after_residual = float(
            _capacity_summary(after_records)["mean_absolute_residual"]
        )
        selected_as_best = (
            enforce_nonincrease and after_residual < best_capacity_residual - 1.0e-15
        )
        if selected_as_best:
            best_u = candidate.copy()
            best_capacity_residual = after_residual
        iteration_reports.append(
            {
                "iteration": iteration + 1,
                "capacity_before": _capacity_summary(before_records),
                "capacity_after": _capacity_summary(after_records),
                "corridor_conflict_pair_entries": sum(map(len, conflicts.values())),
                "max_log_density_step": float(np.max(np.abs(candidate - u))),
                "selected_as_best_feasible_capacity_iterate": selected_as_best,
            }
        )
        u = candidate

    if enforce_nonincrease:
        u = best_u
    rho = np.exp(u)
    size = h0 / rho
    _, _, _, final_records = _capacity_rows(mesh, selected, u, h0, targets)
    max_ratio = max(
        (
            max(rho[left], rho[right]) / min(rho[left], rho[right])
            for left, right, _ in adjacency
        ),
        default=1.0,
    )
    report = {
        "schema_version": "weak-layout.constrained-size-field.v2",
        "variable": "u=log(rho), h=h0*exp(-u)",
        "objective": "area base + dual smoothness + selected-arc integer capacity",
        "output_iterate_policy": (
            "minimum mean integer-capacity residual among all feasible projected iterates, including initialization"
            if enforce_nonincrease
            else "fifth projected joint-objective iterate for graph-dependent final refinement"
        ),
        "geometry_base": geometry_base,
        "h0": h0,
        "config": {
            "lambda_smoothness": float(config.lambda_smoothness),
            "lambda_integer": float(config.lambda_integer),
            "density_constraints": list(map(float, config.density_constraints)),
            "solver_iterations": SOLVER_ITERATIONS,
            "minimum_corridor_capacity": MINIMUM_CORRIDOR_CAPACITY,
        },
        "budget": {
            "target": budget,
            "actual": float(np.dot(areas, rho * rho)),
            "relative_error": float(abs(np.dot(areas, rho * rho) - budget) / budget),
        },
        "bounds": {
            "rho_minimum_allowed": density_min,
            "rho_maximum_allowed": density_max,
            "rho_minimum_realized": float(rho.min()),
            "rho_maximum_realized": float(rho.max()),
        },
        "gradation": {
            "maximum_neighbor_ratio_allowed": max_neighbor_ratio,
            "maximum_neighbor_ratio_realized": float(max_ratio),
        },
        "capacity_initial": _capacity_summary(initial_records),
        "capacity_final": _capacity_summary(final_records),
        "iterations": iteration_reports,
    }
    if output_dir is not None:
        target = Path(output_dir)
        if target.exists():
            raise FileExistsError(f"size-field output exists: {target}")
        target.mkdir(parents=True)
        np.savetxt(target / "face_log_density.txt", u, fmt="%.15g")
        np.savetxt(target / "face_density.txt", rho, fmt="%.15g")
        np.savetxt(target / "face_size.txt", size, fmt="%.15g")
        (target / "size_field.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with (target / "face_values.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["face_id", "u_geo", "u", "rho", "target_size"])
            for face in range(mesh.face_count):
                writer.writerow([face, u_geo[face], u[face], rho[face], size[face]])
        _write_size_ply(target / "size_field.ply", mesh, rho)
    return {
        "u": u,
        "rho": rho,
        "size": size,
        "u_geo": u_geo,
        "report": report,
    }


__all__ = [
    "SOLVER_ITERATIONS",
    "curvature_base",
    "project_constraints",
    "solve_constrained_size_field",
]
