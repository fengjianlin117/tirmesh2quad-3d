"""Mandatory-first sparse forward batch MIQ selection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping

from ..core.io import Mesh, validate_structural_graph
from ..evaluation.gates import gate1
from ..evaluation.uv import compatibility_key_json


def arc_id(arc: Mapping[str, Any]) -> str:
    return str(arc.get("arc_id", arc.get("id")))


def is_mandatory(arc: Mapping[str, Any]) -> bool:
    constraint = str(arc.get("constraint", "candidate")).lower()
    return constraint in {"mandatory", "hard_mandatory", "hard", "user_mandatory"}


def is_user_mandatory(arc: Mapping[str, Any]) -> bool:
    constraint = str(arc.get("constraint", "candidate")).lower()
    evidence = arc.get("evidence", {})
    origin = evidence.get("mandatory_origin") if isinstance(evidence, Mapping) else None
    return constraint == "user_mandatory" or origin in {"user", "external"}


def utility(arc: Mapping[str, Any]) -> tuple[float, float, int, str]:
    evidence = arc.get("evidence", {})
    boundary = evidence.get("region_pair_boundary", {}) if isinstance(evidence, Mapping) else {}
    score = float(boundary.get("utility", arc.get("confidence", 0.0))) if isinstance(boundary, Mapping) else float(arc.get("confidence", 0.0))
    return (
        score,
        float(arc.get("confidence", 0.0)),
        len(arc.get("mesh_edges", arc.get("edges", []))),
        arc_id(arc),
    )


def build_conflict_graph(arcs: Mapping[str, Mapping[str, Any]]) -> dict[str, set[str]]:
    """Preindex mesh features once and emit a cheap static conflict graph."""

    conflicts = {identifier: set() for identifier in arcs}
    edge_index: dict[tuple[int, int], list[str]] = defaultdict(list)
    port_index: dict[str, list[str]] = defaultdict(list)
    endpoint_index: dict[int, list[str]] = defaultdict(list)
    for identifier, arc in arcs.items():
        for value in arc.get("mesh_edges", arc.get("edges", [])):
            edge_index[tuple(sorted(map(int, value)))].append(identifier)
        evidence = arc.get("evidence", {})
        port = evidence.get("port", {}) if isinstance(evidence, Mapping) else {}
        if isinstance(port, Mapping) and port.get("port_id") is not None:
            port_index[str(port["port_id"])].append(identifier)
        vertices = arc.get("mesh_vertices", arc.get("vertices", []))
        if vertices:
            endpoint_index[int(vertices[0])].append(identifier)
            endpoint_index[int(vertices[-1])].append(identifier)

    def clique(values: Iterable[str]) -> None:
        ordered = sorted(set(values))
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                conflicts[left].add(right)
                conflicts[right].add(left)

    for values in edge_index.values():
        clique(values)
    for values in port_index.values():
        clique(values)
    # More than three optional arcs competing for an ordinary endpoint is a
    # capacity conflict.  Mandatory arcs are handled by the baseline.
    for values in endpoint_index.values():
        if len(set(values)) > 3:
            clique(values)
    return conflicts


def nonconflicting_batches(
    ordered_ids: Iterable[str], conflicts: Mapping[str, set[str]]
) -> list[list[str]]:
    batches: list[list[str]] = []
    for identifier in ordered_ids:
        for batch in batches:
            if all(other not in conflicts[identifier] for other in batch):
                batch.append(identifier)
                break
        else:
            batches.append([identifier])
    return batches


def select_forward_batches(
    mesh: Mesh,
    graph: Mapping[str, Any],
    reference: Any,
    evaluate: Callable[[set[str]], Any],
    *,
    initial_arc_ids: Iterable[str] | None = None,
    soft_call_budget: int = 15,
    max_batch_split_depth: int = 6,
) -> dict[str, Any]:
    normalized = validate_structural_graph(graph, mesh, require_unique_global_edges=False)
    arcs = {arc_id(arc): arc for arc in normalized["arcs"]}
    allowed = set(arcs) if initial_arc_ids is None else set(initial_arc_ids)
    mandatory = {identifier for identifier, arc in arcs.items() if is_mandatory(arc)}
    allowed.update(mandatory)
    optional = allowed - mandatory
    if reference.returncode != 0 or reference.diagnostics is None:
        return {
            "success": False,
            "failure": "reference MIQ failed; no compatibility comparison is valid",
            "kept_arc_ids": sorted(mandatory),
            "rejected": [],
            "iterations": [],
            "final_evaluation": None,
            "policy": "mandatory-forward-batch-v2",
        }

    calls = 0
    iterations: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    def run(ids: set[str], event: str, batch: list[str]) -> tuple[Any, bool]:
        nonlocal calls
        evaluation = reference if not ids else evaluate(ids)
        if ids:
            calls += 1
        gate = gate1(reference.diagnostics, evaluation.diagnostics, miq_returncode=evaluation.returncode)
        iterations.append(
            {
                "event": event,
                "batch_arc_ids": list(batch),
                "selected_arc_ids": sorted(ids),
                "gate1": gate,
                "compatibility_key": compatibility_key_json(evaluation.key),
                "evaluation_directory": evaluation.directory.name,
            }
        )
        return evaluation, bool(gate["passed"])

    baseline, baseline_passed = run(set(mandatory), "mandatory-baseline", sorted(mandatory))
    if not baseline_passed:
        automatic = sorted(identifier for identifier in mandatory if not is_user_mandatory(arcs[identifier]))
        return {
            "success": False,
            "failure": "mandatory-only graph failed MIQ",
            "failure_reason": "auto_mandatory_conflict" if automatic else "user_mandatory_conflict",
            "auto_mandatory_conflict_arc_ids": automatic,
            "kept_arc_ids": sorted(mandatory),
            "rejected": rejected,
            "iterations": iterations,
            "final_evaluation": baseline,
            "policy": "mandatory-forward-batch-v2",
            "miq_search_call_count": calls,
        }

    conflicts = build_conflict_graph({identifier: arcs[identifier] for identifier in allowed})
    ordered = sorted(optional, key=lambda identifier: utility(arcs[identifier]), reverse=True)
    batches = nonconflicting_batches(ordered, conflicts)
    selected = set(mandatory)
    final = baseline

    def add_batch(batch: list[str], depth: int) -> None:
        nonlocal final
        if not batch:
            return
        if calls >= soft_call_budget:
            for identifier in batch:
                rejected.append({"arc_id": identifier, "reason": "soft_miq_call_budget"})
            return
        compatible = [
            identifier
            for identifier in batch
            if not (conflicts[identifier] & selected)
        ]
        for identifier in set(batch) - set(compatible):
            rejected.append({"arc_id": identifier, "reason": "static_conflict_graph"})
        if not compatible:
            return
        evaluation, passed = run(selected | set(compatible), "forward-batch", compatible)
        if passed:
            selected.update(compatible)
            final = evaluation
            return
        if len(compatible) == 1 or depth >= max_batch_split_depth:
            reason = (
                "forward_batch_miq_conflict"
                if len(compatible) == 1
                else "max_batch_split_depth"
            )
            for identifier in compatible:
                rejected.append(
                    {
                        "arc_id": identifier,
                        "reason": reason,
                        "arc": arcs[identifier],
                    }
                )
            return
        middle = len(compatible) // 2
        add_batch(compatible[:middle], depth + 1)
        add_batch(compatible[middle:], depth + 1)

    for batch in batches:
        add_batch(batch, 0)

    # Non-monotonicity guard: independently verify the exact final graph.
    final, final_passed = run(selected, "final-primary-validation", sorted(selected))
    return {
        "success": final_passed,
        "failure": None if final_passed else "final forward-selected graph failed validation",
        "kept_arc_ids": sorted(selected),
        "rejected": rejected,
        "iterations": iterations,
        "final_evaluation": final,
        "policy": "mandatory-forward-batch-v2",
        "miq_search_call_count": calls,
        "soft_call_budget": soft_call_budget,
        "soft_budget_exceeded": calls > soft_call_budget,
        "static_conflict_edge_count": sum(map(len, conflicts.values())) // 2,
        "batch_count": len(batches),
        "candidate_to_selected_ratio": len(allowed) / max(len(selected), 1),
    }
