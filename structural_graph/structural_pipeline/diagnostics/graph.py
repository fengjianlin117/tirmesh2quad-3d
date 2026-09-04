"""Scale-free, schema-independent Structural Graph diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from ..core.io import Mesh, atomic_output_dir, canonical_edge, validate_structural_graph, write_json


def topology_diagnostics(
    edges: Iterable[tuple[int, int]], *, mesh_edge_count: int
) -> dict[str, Any]:
    canonical = {canonical_edge(*edge) for edge in edges}
    adjacency: dict[int, set[int]] = defaultdict(set)
    for first, second in canonical:
        adjacency[first].add(second)
        adjacency[second].add(first)
    remaining = set(adjacency)
    component_edge_counts: list[int] = []
    while remaining:
        seed = min(remaining)
        vertices = {seed}
        queue = deque([seed])
        while queue:
            vertex = queue.popleft()
            for neighbor in adjacency[vertex]:
                if neighbor not in vertices:
                    vertices.add(neighbor)
                    queue.append(neighbor)
        remaining.difference_update(vertices)
        component_edge_counts.append(
            sum(len(adjacency[vertex]) for vertex in vertices) // 2
        )
    degrees = Counter(len(neighbors) for neighbors in adjacency.values())
    components = len(component_edge_counts)
    return {
        "edge_count": len(canonical),
        "covered_vertex_count": len(adjacency),
        "connected_component_count": components,
        "component_edge_counts": sorted(component_edge_counts, reverse=True),
        "cycle_rank": len(canonical) - len(adjacency) + components,
        "maximum_degree": max(degrees, default=0),
        "degree_histogram": {
            str(degree): count for degree, count in sorted(degrees.items())
        },
        "degree_ge_4_vertex_count": sum(
            count for degree, count in degrees.items() if degree >= 4
        ),
        "structural_edge_ratio": (
            0.0 if mesh_edge_count <= 0 else len(canonical) / mesh_edge_count
        ),
    }


def _arc_id(arc: Mapping[str, Any]) -> str:
    return str(arc.get("arc_id", arc.get("id")))


def _arc_edges(arc: Mapping[str, Any]) -> list[tuple[int, int]]:
    return [
        canonical_edge(int(edge[0]), int(edge[1]))
        for edge in arc.get("edges", arc.get("mesh_edges", ()))
    ]


def _preset_support(arc: Mapping[str, Any]) -> tuple[int | None, float | None]:
    evidence = arc.get("evidence")
    support = evidence.get("preset_support") if isinstance(evidence, Mapping) else None
    if not isinstance(support, Mapping) or not support:
        return None, None
    values = [value for value in support.values() if type(value) is bool]
    if len(values) != len(support):
        return None, None
    count = sum(values)
    return count, count / len(values)


def _dihedral_angles(mesh: Mesh, edges: Iterable[tuple[int, int]]) -> list[float]:
    result = []
    for edge in edges:
        faces = mesh.edge_face_ids.get(edge, ())
        if len(faces) != 2:
            continue
        cosine = float(np.dot(mesh.face_normals[faces[0]], mesh.face_normals[faces[1]]))
        result.append(math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
    return result


def _structural_score(
    *, source: str, confidence: float, support_fraction: float | None,
    length_normalized: float, dihedral_p95: float,
) -> float:
    length_term = min(max(length_normalized / 0.02, 0.0), 1.0)
    if source == "field":
        return float(np.clip(0.80 * confidence + 0.20 * length_term, 0.0, 1.0))
    stability = confidence if support_fraction is None else support_fraction
    dihedral_term = min(max(dihedral_p95 / 30.0, 0.0), 1.0)
    return float(np.clip(
        0.30 * confidence + 0.35 * stability
        + 0.20 * length_term + 0.15 * dihedral_term,
        0.0, 1.0,
    ))


def analyze_structural_graph(
    mesh: Mesh,
    graph: Mapping[str, Any],
    *,
    decisions: Mapping[str, Mapping[str, Any]] | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyze any v1 geometry/complete/selected graph with one contract."""

    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    patches = {
        int(patch["patch_id"]): patch
        for patch in normalized["patches"]
    }
    total_area = float(np.sum(mesh.face_areas))
    all_edges = {
        edge for arc in normalized["arcs"] for edge in _arc_edges(arc)
    }
    adjacency: dict[int, set[int]] = defaultdict(set)
    for first, second in all_edges:
        adjacency[first].add(second)
        adjacency[second].add(first)

    arc_rows: list[dict[str, Any]] = []
    for arc in normalized["arcs"]:
        arc_id = _arc_id(arc)
        edges = _arc_edges(arc)
        areas = [
            float(patches[patch_id].get("area", 0.0))
            for patch_id in arc["patches"]
            if patch_id in patches
            and isinstance(patches[patch_id].get("area"), (int, float))
        ]
        angles = _dihedral_angles(mesh, edges)
        p95 = float(np.percentile(angles, 95.0)) if angles else 0.0
        support_count, support_fraction = _preset_support(arc)
        length = float(arc["length"])
        length_normalized = length / mesh.bbox_diagonal
        confidence = float(arc["confidence"])
        score = _structural_score(
            source=str(arc["source"]),
            confidence=confidence,
            support_fraction=support_fraction,
            length_normalized=length_normalized,
            dihedral_p95=p95,
        )
        endpoint_vertices = (
            []
            if bool(arc["closed"])
            else [int(arc["vertices"][0]), int(arc["vertices"][-1])]
        )
        decision = dict((decisions or {}).get(arc_id, {}))
        if (
            not decision
            and normalized["schema_version"]
            == "trimesh2quad.selected_structural_graph.v1"
        ):
            decision = {
                "retained": True,
                "stage": "miq-compatibility-selection",
                "reason": "present_in_selected_graph",
            }
        elif not decision:
            decision = {
                "retained": None,
                "stage": "candidate-graph",
                "reason": "not_yet_selected_or_rejected",
            }
        arc_rows.append({
            "arc_id": arc_id,
            "source": arc["source"],
            "edge_count": len(edges),
            "length": length,
            "length_normalized_by_bbox_diagonal": length_normalized,
            "patch_ids": [int(value) for value in arc["patches"]],
            "patch_areas": areas,
            "min_patch_area_fraction": (
                None if not areas or total_area <= 0.0 else min(areas) / total_area
            ),
            "dihedral_deg": {
                "mean": float(np.mean(angles)) if angles else 0.0,
                "p95": p95,
                "max": max(angles, default=0.0),
            },
            "confidence": confidence,
            "preset_support_count": support_count,
            "preset_support_fraction": support_fraction,
            "closed": bool(arc["closed"]),
            "endpoint_degrees": [len(adjacency[vertex]) for vertex in endpoint_vertices],
            "singleton_arc": len(edges) == 1,
            "structural_score": score,
            "retained": decision.get("retained"),
            "decision_stage": decision.get("stage"),
            "decision_reason": decision.get("reason"),
        })

    topology = topology_diagnostics(all_edges, mesh_edge_count=mesh.edge_count)
    singleton_count = sum(row["singleton_arc"] for row in arc_rows)
    source_counts = Counter(row["source"] for row in arc_rows)
    embedded_runtime = normalized.get("runtime")
    if not isinstance(embedded_runtime, Mapping):
        raw_diagnostics = normalized.get("diagnostics")
        embedded_runtime = (
            raw_diagnostics.get("runtime", {})
            if isinstance(raw_diagnostics, Mapping)
            else {}
        )
    embedded_runtime = dict(embedded_runtime)
    selection = normalized.get("selection")
    if isinstance(selection, Mapping):
        for key in ("miq_evaluation_call_count", "elapsed_seconds"):
            if key in selection:
                runtime_key = (
                    "selection_elapsed_seconds"
                    if key == "elapsed_seconds"
                    else key
                )
                embedded_runtime.setdefault(runtime_key, selection[key])
    graph_diagnostics = {
        "schema_version": "trimesh2quad.graph_diagnostics.v2",
        "graph_schema_version": normalized["schema_version"],
        "mesh": mesh.audit(),
        "patch_count": len(normalized["patches"]),
        "arc_count": len(arc_rows),
        "unique_candidate_edge_count": len(all_edges),
        "singleton_arc_count": singleton_count,
        "singleton_arc_fraction": (
            0.0 if not arc_rows else singleton_count / len(arc_rows)
        ),
        "total_structural_length": float(sum(row["length"] for row in arc_rows)),
        "geometry_arc_count": source_counts["geometry"],
        "field_arc_count": source_counts["field"],
        **topology,
        "runtime": dict(runtime or embedded_runtime),
    }
    return graph_diagnostics, arc_rows


def summary_markdown(graph: Mapping[str, Any]) -> str:
    runtime = graph.get("runtime", {})
    lines = [
        "# Structural Graph summary",
        "",
        f"- Graph schema: `{graph['graph_schema_version']}`",
        f"- Patches / arcs / edges: {graph['patch_count']} / {graph['arc_count']} / {graph['unique_candidate_edge_count']}",
        f"- Singleton arcs: {graph['singleton_arc_count']} ({100.0 * graph['singleton_arc_fraction']:.2f}%)",
        f"- Edge ratio: {100.0 * graph['structural_edge_ratio']:.2f}%",
        f"- Components / cycle rank: {graph['connected_component_count']} / {graph['cycle_rank']}",
        f"- Maximum degree / degree >= 4 vertices: {graph['maximum_degree']} / {graph['degree_ge_4_vertex_count']}",
        f"- Geometry / field arcs: {graph['geometry_arc_count']} / {graph['field_arc_count']}",
        f"- Total structural length: {graph['total_structural_length']:.9g}",
        "",
        "## Runtime",
        "",
    ]
    if runtime:
        lines.extend(
            f"- {key}: {json.dumps(value, sort_keys=True)}"
            for key, value in sorted(runtime.items())
        )
    else:
        lines.append("- No runtime evidence was embedded in the input graph.")

    sparse = graph.get("sparsified_output")
    if isinstance(sparse, Mapping):
        sparse_edge_count = sparse.get(
            "unique_candidate_edge_count", sparse.get("edge_count", 0)
        )
        lines.extend([
            "",
            "## Sparsified output",
            "",
            f"- Arcs / edges: {sparse['arc_count']} / {sparse_edge_count}",
            f"- Edge ratio: {100.0 * sparse['structural_edge_ratio']:.2f}%",
            f"- Components / cycle rank: {sparse['connected_component_count']} / {sparse['cycle_rank']}",
            f"- Maximum degree / degree >= 4 vertices: {sparse['maximum_degree']} / {sparse['degree_ge_4_vertex_count']}",
        ])
        reasons = sparse.get("rejection_reason_counts", {})
        if isinstance(reasons, Mapping) and reasons:
            lines.extend([
                "",
                "### Rejected arcs",
                "",
                *(f"- {key}: {value}" for key, value in sorted(reasons.items())),
            ])
    return "\n".join(lines) + "\n"


def write_diagnostics(
    output_dir: str | Path,
    graph_diagnostics: Mapping[str, Any],
    arc_diagnostics: Iterable[Mapping[str, Any]],
) -> Path:
    with atomic_output_dir(output_dir) as work:
        write_json(work / "graph_diagnostics.json", graph_diagnostics)
        write_json(
            work / "arc_diagnostics.json",
            {
                "schema_version": "trimesh2quad.arc_diagnostics.v2",
                "arcs": list(arc_diagnostics),
            },
        )
        (work / "summary.md").write_text(
            summary_markdown(graph_diagnostics), encoding="utf-8"
        )
    return Path(output_dir).resolve()


__all__ = [
    "analyze_structural_graph",
    "summary_markdown",
    "topology_diagnostics",
    "write_diagnostics",
]
