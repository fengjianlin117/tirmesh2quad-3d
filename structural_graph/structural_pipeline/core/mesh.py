"""Canonical triangle-mesh API.

The implementation lives in :mod:`structural_pipeline.core.io` so every
pipeline stage parses and validates an OBJ with the same contract. Historical
``TriangleMesh`` names remain aliases, not a second mesh representation.
"""

from __future__ import annotations

from typing import Iterable

from .io import (
    ContractError,
    Edge,
    EdgeUse,
    Mesh,
    canonical_edge,
    load_triangle_obj,
)

TriangleMesh = Mesh
MeshContractError = ContractError
load_triangle_mesh = load_triangle_obj
load_obj_mesh = load_triangle_obj


def mesh_edges_from_vertex_path(
    vertices: Iterable[int], *, closed: bool
) -> list[Edge]:
    """Return the canonical real-edge sequence of a vertex chain."""

    ordered = [int(vertex) for vertex in vertices]
    if closed and ordered and ordered[0] != ordered[-1]:
        ordered.append(ordered[0])
    return [
        canonical_edge(ordered[index], ordered[index + 1])
        for index in range(max(0, len(ordered) - 1))
    ]


__all__ = [
    "Edge",
    "EdgeUse",
    "Mesh",
    "TriangleMesh",
    "MeshContractError",
    "canonical_edge",
    "load_triangle_obj",
    "load_triangle_mesh",
    "load_obj_mesh",
    "mesh_edges_from_vertex_path",
]
