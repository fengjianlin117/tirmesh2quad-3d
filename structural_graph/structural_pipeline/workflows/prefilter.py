"""Cheap whole-arc pruning before external MIQ compatibility checks.

The complete graph remains immutable candidate evidence.  This module only
chooses which atomic arcs are worth presenting to the considerably more
expensive MIQ selector.  Decisions are deterministic and are recorded with
the selected graph; no arc is clipped into disconnected edge fragments.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Mapping

from ..core.io import Mesh, graph_edges, validate_structural_graph
from ..diagnostics.graph import analyze_structural_graph, topology_diagnostics


@dataclass(frozen=True)
class PrefilterConfig:
    """Conservative, scale-free budgets for a backend hard-feature graph."""

    minimum_preset_support: int = 2
    minimum_field_confidence: float = 0.50
    minimum_single_edge_field_confidence: float = 0.75
    micro_patch_max_faces: int = 2
    micro_patch_max_area_fraction: float = 0.005
    max_vertex_degree: int = 3
    max_edge_fraction: float = 0.18
    minimum_edge_budget: int = 32
    max_cycle_rank_fraction: float = 0.05
    minimum_cycle_rank_budget: int = 8
    minimum_component_edge_count: int = 3
    preserve_mandatory: bool = False

    def validate(self) -> None:
        if type(self.preserve_mandatory) is not bool:
            raise ValueError("preserve_mandatory must be a boolean")
        if not 1 <= self.minimum_preset_support <= 3:
            raise ValueError("minimum_preset_support must be in [1,3]")
        for label, value in (
            ("minimum_field_confidence", self.minimum_field_confidence),
            (
                "minimum_single_edge_field_confidence",
                self.minimum_single_edge_field_confidence,
            ),
            ("micro_patch_max_area_fraction", self.micro_patch_max_area_fraction),
            ("max_edge_fraction", self.max_edge_fraction),
            ("max_cycle_rank_fraction", self.max_cycle_rank_fraction),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be finite and in [0,1]")
        for label, value in (
            ("micro_patch_max_faces", self.micro_patch_max_faces),
            ("max_vertex_degree", self.max_vertex_degree),
            ("minimum_edge_budget", self.minimum_edge_budget),
            ("minimum_cycle_rank_budget", self.minimum_cycle_rank_budget),
            ("minimum_component_edge_count", self.minimum_component_edge_count),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")


def _arc_id(arc: Mapping[str, Any]) -> str:
    return str(arc.get("arc_id", arc.get("id")))


def _arc_edges(arc: Mapping[str, Any]) -> set[tuple[int, int]]:
    return {
        (min(int(edge[0]), int(edge[1])), max(int(edge[0]), int(edge[1])))
        for edge in arc.get("edges", arc.get("mesh_edges", ()))
    }


def graph_topology(
    edges: Iterable[tuple[int, int]], *, mesh_edge_count: int
) -> dict[str, Any]:
    """Compatibility wrapper around the unified v2 topology diagnostics."""

    result = topology_diagnostics(edges, mesh_edge_count=mesh_edge_count)
    return {
        **result,
        "component_count": result["connected_component_count"],
        "max_degree": result["maximum_degree"],
        "mesh_edge_fraction": result["structural_edge_ratio"],
    }


def _edge_components(
    edges: Iterable[tuple[int, int]],
) -> list[set[tuple[int, int]]]:
    canonical = {
        (min(int(edge[0]), int(edge[1])), max(int(edge[0]), int(edge[1])))
        for edge in edges
    }
    incident: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for edge in canonical:
        incident[edge[0]].add(edge)
        incident[edge[1]].add(edge)
    components: list[set[tuple[int, int]]] = []
    remaining = set(canonical)
    while remaining:
        seed = min(remaining)
        component = {seed}
        queue = deque(seed)
        while queue:
            vertex = queue.popleft()
            for edge in incident[vertex]:
                if edge not in component:
                    component.add(edge)
                    queue.extend(edge)
        remaining.difference_update(component)
        components.append(component)
    return components


def _preset_support(arc: Mapping[str, Any]) -> int | None:
    evidence = arc.get("evidence")
    if not isinstance(evidence, Mapping):
        return None
    support = evidence.get("preset_support")
    if not isinstance(support, Mapping) or not support:
        return None
    values = [value for value in support.values() if type(value) is bool]
    if len(values) != len(support):
        return None
    return sum(values)


def _patch_evidence(graph: Mapping[str, Any]) -> tuple[dict[int, dict[str, float]], float]:
    records: dict[int, dict[str, float]] = {}
    for raw in graph.get("patches", ()):  # Old fixtures may only carry patch_id.
        if not isinstance(raw, Mapping) or type(raw.get("patch_id")) is not int:
            continue
        faces = raw.get("face_ids")
        area = raw.get("area")
        records[int(raw["patch_id"])] = {
            "face_count": float(len(faces)) if isinstance(faces, list) else math.inf,
            "area": (
                float(area)
                if isinstance(area, (int, float)) and math.isfinite(float(area))
                else math.inf
            ),
        }
    finite_areas = [item["area"] for item in records.values() if math.isfinite(item["area"])]
    return records, float(sum(finite_areas))


def _touches_micro_patch(
    arc: Mapping[str, Any],
    patches: Mapping[int, Mapping[str, float]],
    total_area: float,
    config: PrefilterConfig,
) -> bool:
    for patch_id in arc.get("patches", ()):  # Field arcs normally name one patch.
        record = patches.get(int(patch_id))
        if record is None:
            continue
        if record["face_count"] <= config.micro_patch_max_faces:
            return True
        if (
            total_area > 0.0
            and math.isfinite(record["area"])
            and record["area"] / total_area <= config.micro_patch_max_area_fraction
        ):
            return True
    return False


def _priority(arc: Mapping[str, Any]) -> tuple[float, float, int, float, str]:
    support = _preset_support(arc)
    confidence = float(arc["confidence"])
    reliability = confidence if support is None else support / 3.0
    return (
        -reliability,
        -confidence,
        -len(_arc_edges(arc)),
        -float(arc["length"]),
        _arc_id(arc),
    )


def _rejection(arc: Mapping[str, Any], reason: str, **evidence: Any) -> dict[str, Any]:
    return {
        "arc_id": _arc_id(arc),
        "reason": reason,
        "stage": "topology-prefilter-v1",
        "evidence": evidence,
        "arc": dict(arc),
    }


def prefilter_structural_arcs(
    mesh: Mesh,
    graph: Mapping[str, Any],
    config: PrefilterConfig | None = None,
) -> dict[str, Any]:
    """Select a bounded, coherent whole-arc seed set without invoking MIQ."""

    chosen = config or PrefilterConfig()
    chosen.validate()
    normalized = validate_structural_graph(
        graph, mesh, require_unique_global_edges=False
    )
    arcs = list(normalized["arcs"])
    _, diagnostic_rows = analyze_structural_graph(mesh, normalized)
    scores = {
        row["arc_id"]: float(row["structural_score"])
        for row in diagnostic_rows
    }
    patches, total_area = _patch_evidence(normalized)
    rejected: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    mandatory_ids = {
        _arc_id(arc)
        for arc in arcs
        if chosen.preserve_mandatory
        and (
            "mandatory" in str(arc.get("constraint", "")).lower()
            or bool(
                arc.get("evidence", {}).get("mandatory_origin")
                if isinstance(arc.get("evidence"), Mapping)
                else False
            )
        )
    }

    for arc in arcs:
        if _arc_id(arc) in mandatory_ids:
            eligible.append(arc)
            continue
        edges = _arc_edges(arc)
        confidence = float(arc["confidence"])
        support = _preset_support(arc)
        micro_patch = _touches_micro_patch(
            arc, patches, total_area, chosen
        )
        if arc["source"] == "geometry":
            if (
                len(edges) == 1
                and support is not None
                and support < chosen.minimum_preset_support
            ):
                rejected.append(_rejection(
                    arc,
                    "unstable_single_edge_geometry_fragment",
                    preset_support=support,
                    minimum_preset_support=chosen.minimum_preset_support,
                    touches_micro_patch=micro_patch,
                ))
                continue
            if (
                bool(arc["closed"])
                and len(edges) <= 3
                and support is not None
                and support < 3
            ):
                rejected.append(_rejection(
                    arc,
                    "short_unstable_geometry_cycle",
                    edge_count=len(edges),
                    preset_support=support,
                ))
                continue
        else:
            if confidence < chosen.minimum_field_confidence:
                rejected.append(_rejection(
                    arc,
                    "low_confidence_field_arc",
                    confidence=confidence,
                    threshold=chosen.minimum_field_confidence,
                ))
                continue
            if (
                len(edges) == 1
                and confidence < chosen.minimum_single_edge_field_confidence
            ):
                rejected.append(_rejection(
                    arc,
                    "weak_single_edge_field_fragment",
                    confidence=confidence,
                    threshold=chosen.minimum_single_edge_field_confidence,
                ))
                continue
        eligible.append(arc)

    edge_budget = min(
        mesh.edge_count,
        max(
            chosen.minimum_edge_budget,
            int(math.floor(chosen.max_edge_fraction * mesh.edge_count)),
        ),
    )
    cycle_budget = max(
        chosen.minimum_cycle_rank_budget,
        int(math.floor(chosen.max_cycle_rank_fraction * mesh.vertex_count)),
    )
    kept_ids: set[str] = set(mandatory_ids)
    kept_edges: set[tuple[int, int]] = {
        edge
        for arc in arcs
        if _arc_id(arc) in mandatory_ids
        for edge in _arc_edges(arc)
    }
    for arc in sorted(
        eligible,
        key=lambda item: (-scores[_arc_id(item)], _priority(item)),
    ):
        arc_id = _arc_id(arc)
        if arc_id in kept_ids:
            continue
        trial_edges = kept_edges | _arc_edges(arc)
        topology = graph_topology(trial_edges, mesh_edge_count=mesh.edge_count)
        reason: str | None = None
        if topology["edge_count"] > edge_budget:
            reason = "edge_budget"
        elif topology["max_degree"] > chosen.max_vertex_degree:
            reason = "vertex_degree_budget"
        elif topology["cycle_rank"] > cycle_budget:
            reason = "cycle_rank_budget"
        if reason is not None:
            rejected.append(_rejection(
                arc,
                reason,
                trial_topology=topology,
                edge_budget=edge_budget,
                max_vertex_degree=chosen.max_vertex_degree,
                cycle_rank_budget=cycle_budget,
            ))
            continue
        kept_ids.add(arc_id)
        kept_edges = trial_edges

    # A hard feature should describe a line network, not an isolated mesh edge
    # or the boundary of one triangulation face.  Prune those components only
    # after whole-arc budgeting so no surviving arc is ever clipped.
    arcs_by_id = {_arc_id(arc): arc for arc in arcs}
    triangle_boundaries = {
        frozenset(
            {
                (min(int(face[0]), int(face[1])), max(int(face[0]), int(face[1]))),
                (min(int(face[1]), int(face[2])), max(int(face[1]), int(face[2]))),
                (min(int(face[2]), int(face[0])), max(int(face[2]), int(face[0]))),
            }
        )
        for face in mesh.faces
    }
    fragment_edges: set[tuple[int, int]] = set()
    fragment_reasons: dict[frozenset[tuple[int, int]], str] = {}
    for component in _edge_components(kept_edges):
        frozen = frozenset(component)
        owners = [
            arcs_by_id[arc_id]
            for arc_id in kept_ids
            if _arc_edges(arcs_by_id[arc_id]) & component
        ]
        # Graphs produced before preset-stability evidence existed remain
        # backward compatible; MIQ still decides their isolated arcs.
        if any(
            arc["source"] == "geometry" and _preset_support(arc) is None
            for arc in owners
        ):
            continue
        if len(component) == 1:
            fragment_edges.update(component)
            fragment_reasons[frozen] = "isolated_single_edge_component"
        elif len(component) < chosen.minimum_component_edge_count:
            fragment_edges.update(component)
            fragment_reasons[frozen] = "isolated_short_component"
        elif len(component) == 3 and frozen in triangle_boundaries:
            fragment_edges.update(component)
            fragment_reasons[frozen] = "isolated_triangle_component"
    if fragment_edges:
        for arc_id in sorted(kept_ids):
            if arc_id in mandatory_ids:
                continue
            arc = arcs_by_id[arc_id]
            edges = _arc_edges(arc)
            touched = [
                (component, reason)
                for component, reason in fragment_reasons.items()
                if edges & set(component)
            ]
            if not touched:
                continue
            reason = touched[0][1]
            rejected.append(_rejection(
                arc,
                reason,
                component_edges=[list(edge) for edge in sorted(touched[0][0])],
            ))
            kept_ids.remove(arc_id)
        kept_edges = {
            edge
            for arc_id in kept_ids
            for edge in _arc_edges(arcs_by_id[arc_id])
        }

    reason_counts = Counter(item["reason"] for item in rejected)
    for item in rejected:
        item["structural_score"] = scores[item["arc_id"]]
    input_edges = graph_edges(normalized)
    return {
        "schema_version": "trimesh2quad.structural_prefilter.v1",
        "policy": "stable-whole-arc-topology-budget-v1",
        "config": asdict(chosen),
        "budgets": {
            "edge_count": edge_budget,
            "max_vertex_degree": chosen.max_vertex_degree,
            "cycle_rank": cycle_budget,
            "mandatory_arc_count": len(mandatory_ids),
        },
        "input_arc_count": len(arcs),
        "eligible_arc_count": len(eligible),
        "kept_arc_count": len(kept_ids),
        "rejected_arc_count": len(rejected),
        "kept_arc_ids": sorted(kept_ids),
        "kept_structural_scores": {
            arc_id: scores[arc_id] for arc_id in sorted(kept_ids)
        },
        "rejected_arc_ids": [item["arc_id"] for item in rejected],
        "rejection_reason_counts": dict(sorted(reason_counts.items())),
        "input_topology": graph_topology(
            input_edges, mesh_edge_count=mesh.edge_count
        ),
        "output_topology": graph_topology(
            kept_edges, mesh_edge_count=mesh.edge_count
        ),
        "rejected": rejected,
    }


__all__ = ["PrefilterConfig", "graph_topology", "prefilter_structural_arcs"]
