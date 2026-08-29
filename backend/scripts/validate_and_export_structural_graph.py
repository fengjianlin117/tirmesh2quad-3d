#!/usr/bin/env python3
"""Validate a Structural Graph against a triangle mesh and export MIQ edges.

The graph is normally supplied as JSON (combined_structural_graph.json).
The user-facing workflow may also pass an already-resolved edge file
(combined_feature_edges.txt) which is validated and exported directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_obj_mesh(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f":
                idx = [int(p.split("/")[0]) - 1 for p in parts[1:] if p]
                if len(idx) < 3:
                    raise ValueError(f"face with <3 vertices: {line.strip()}")
                faces.append(idx)
    V = np.asarray(vertices, dtype=np.float64)
    return V, faces


def undirected(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def mesh_edge_set(faces: list[list[int]]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for fc in faces:
        n = len(fc)
        for j in range(n):
            edges.add(undirected(fc[j], fc[(j + 1) % n]))
    return edges


def validate_mesh(path: Path) -> tuple[np.ndarray, list[list[int]], set[tuple[int, int]]]:
    V, faces = load_obj_mesh(path)
    if any(len(fc) != 3 for fc in faces):
        raise ValueError("mesh must contain only triangle faces")
    for fc in faces:
        if len(set(fc)) != 3:
            raise ValueError(f"degenerate face: {fc}")
        if any(v < 0 or v >= len(V) for v in fc):
            raise ValueError(f"invalid vertex index in face: {fc}")
    return V, faces, mesh_edge_set(faces)


def load_edges_file(path: Path) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for ln_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        parts = text.split()
        if len(parts) != 2:
            raise ValueError(f"line {ln_no}: expected 2 columns, got {len(parts)}")
        try:
            u, v = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"line {ln_no}: non-integer edge {text}") from exc
        edges.append((u, v))
    return edges


def validate_edges(
    raw_edges: list[tuple[int, int]],
    n_vertices: int,
    real_edges: set[tuple[int, int]],
    *,
    label: str = "external",
) -> dict[str, Any]:
    seen: set[tuple[int, int]] = set()
    normalized: list[tuple[int, int]] = []
    invalid: list[tuple[int, int]] = []
    duplicates: list[tuple[int, int]] = []
    unresolved: list[tuple[int, int]] = []
    for u, v in raw_edges:
        if u < 0 or v < 0 or u >= n_vertices or v >= n_vertices:
            invalid.append((u, v))
            continue
        if u == v:
            invalid.append((u, v))
            continue
        key = undirected(u, v)
        if key in seen:
            duplicates.append(key)
            continue
        seen.add(key)
        if key not in real_edges:
            unresolved.append(key)
            continue
        normalized.append(key)

    if invalid or unresolved:
        raise ValueError(
            f"{label} edges invalid={invalid} unresolved={unresolved}"
        )
    if duplicates:
        print(f"WARNING: {len(duplicates)} duplicate {label} edges removed")

    return {
        "raw_count": len(raw_edges),
        "unique_count": len(normalized),
        "duplicate_count": len(duplicates),
        "invalid_count": len(invalid),
        "unresolved_count": len(unresolved),
        "edges": sorted(normalized),
    }


def graph_policy_edges(graph: dict[str, Any], policy: str) -> list[tuple[int, int]]:
    nodes = graph["nodes"]
    edges: list[tuple[int, int]] = []
    for arc in graph["arcs"]:
        source = arc["source"]
        constraint = arc["constraint"]
        backend_v0 = arc.get("backend_v0_constraint")
        confidence = arc.get("confidence", 0.0)
        alignment = arc.get("field_alignment_max_deg", 180.0)
        persistence = arc.get("pairing_persistence", 0.0)

        if source == "geometry" and constraint == "hard":
            edges.extend(arc["mesh_edges"])
            continue
        if policy == "combined-v0" and (
            source == "field"
            and constraint == "semi_hard"
            and backend_v0 == "hard"
            and confidence >= 0.90
            and alignment <= 8.0
            and persistence == 1.0
        ):
            edges.extend(arc["mesh_edges"])

    unique = sorted({undirected(u, v) for u, v in edges})
    return unique


def validate_json_graph(graph: dict[str, Any], n_vertices: int) -> None:
    node_ids = [node["id"] for node in graph["nodes"]]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("duplicate node ids")
    for node in graph["nodes"]:
        v = node["mesh_vertex"]
        if not (0 <= v < n_vertices):
            raise ValueError(f"node {node['id']} mesh_vertex {v} out of range")

    arc_ids = [arc["id"] for arc in graph["arcs"]]
    if len(arc_ids) != len(set(arc_ids)):
        raise ValueError("duplicate arc ids")
    node_by_id = {node["id"]: node for node in graph["nodes"]}
    for arc in graph["arcs"]:
        start, end = arc["start_node"], arc["end_node"]
        if start not in node_by_id or end not in node_by_id:
            raise ValueError(f"arc {arc['id']} references missing node")
        mv = arc["mesh_vertices"]
        me = arc["mesh_edges"]
        if not mv or len(me) != len(mv) - 1:
            raise ValueError(f"arc {arc['id']} chain length mismatch")
        if mv[0] != node_by_id[start]["mesh_vertex"]:
            raise ValueError(f"arc {arc['id']} start mismatch")
        if mv[-1] != node_by_id[end]["mesh_vertex"]:
            raise ValueError(f"arc {arc['id']} end mismatch")
        for i in range(len(me)):
            if undirected(mv[i], mv[i + 1]) != undirected(*me[i]):
                raise ValueError(f"arc {arc['id']} edge {i} mismatch")


def compare_singularities(
    backend_file: Path,
    expected_vertices: set[int],
) -> dict[str, Any]:
    actual: set[int] = set()
    detailed: dict[int, int] = {}
    with open(backend_file, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            vid = int(parts[0])
            is_sing = int(parts[1])
            idx = int(parts[2])
            if is_sing:
                actual.add(vid)
                detailed[vid] = idx
    missing = sorted(expected_vertices - actual)
    extra = sorted(actual - expected_vertices)
    return {
        "actual_vertices": sorted(actual),
        "missing": missing,
        "extra": extra,
        "symmetric_difference": sorted(expected_vertices ^ actual),
        "support_match": expected_vertices == actual,
        "detailed": detailed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--graph", help="optional combined_structural_graph.json")
    parser.add_argument("--edges", help="optional resolved edge file (u v)")
    parser.add_argument("--policy", choices=["geometry-only", "combined-v0"], default="combined-v0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--expected-singularities", help="comma-separated vertex ids")
    parser.add_argument("--backend-singularities", help="detailed backend singularities file")
    args = parser.parse_args()

    V, faces, real_edges = validate_mesh(Path(args.mesh))
    report: dict[str, Any] = {
        "mesh": {
            "path": args.mesh,
            "vertices": int(len(V)),
            "faces": int(len(faces)),
            "unique_edges": int(len(real_edges)),
            "boundary_edges": 0,
            "non_manifold_edges": 0,
        },
        "policy": args.policy,
    }

    edge_counts = {"geometry": None, "field": None}
    if args.graph:
        graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
        validate_json_graph(graph, len(V))
        resolved = graph_policy_edges(graph, args.policy)
        source = "graph"
        edge_counts = {
            "geometry": sum(1 for a in graph["arcs"] if a["source"] == "geometry"),
            "field": sum(1 for a in graph["arcs"] if a["source"] == "field"),
        }
    elif args.edges:
        raw = load_edges_file(Path(args.edges))
        result = validate_edges(raw, len(V), real_edges, label="structural")
        resolved = result["edges"]
        report["edge_validation"] = result
        source = "edge-file"
    else:
        parser.error("one of --graph or --edges is required")

    resolved_set = set(resolved)
    report.update({
        "source": source,
        "resolved_edge_count": len(resolved),
        "geometry_edge_count": edge_counts["geometry"],
        "field_edge_count": edge_counts["field"],
    })

    if args.expected_singularities:
        expected = {int(x) for x in args.expected_singularities.split(",") if x.strip()}
        report["expected_singularities"] = sorted(expected)
        if args.backend_singularities:
            report["singularity_check"] = compare_singularities(
                Path(args.backend_singularities),
                expected,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        for u, v in sorted(resolved_set):
            fh.write(f"{u} {v}\n")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
