"""macro-arc 聚合：把 atomic arcs 合并成少量宏观结构线（待办 §阶段1）。

**为什么需要**：现有 geometry tracing 以 patch pair 为单位并在局部 junction 处切分，
一条视觉上连续的结构会因曲面分割、primitive 类型变化或微小节点被拆成许多短弧。
实测（model4 complete graph，49 条弧）：

- 26 条只有 1 条网格边；
- 这些单边弧确实首尾相接成链（`[2,3] [3,4] [4,5] [5,6] …`），
  但**每个中间顶点的度数都是 3~5**（还有别的弧碰到同一个点），
  全图只有 3 个度数为 2 的端点。

所以「只在度=2 的节点合并」在真实数据上近乎无效。这里改用
**切向连续性驱动的互最佳配对**：在共享端点处比较两条弧的向外切向
（平滑延续要求 `angle(t_i, t_j) ≈ 180°`，折角 `deviation = 180° - angle`），
按折角升序贪心配对，且要求配对是双方的互最佳；度数过高的节点视为真正的
junction，不跨越它合并。

**合并门**（都可配置）：

1. 折角 `deviation ≤ max_turn_deg`；
2. 二面角连续：接缝处两条弧的网格边二面角**符号相同**且跳变不超过阈值；
3. primitive 连续：两条弧的 `patch_surface_types` 有交集（或其一未知）；
4. branch 连续：沿弧把 cross-field branch transport 到端点后，两条弧仍属于
   同一个 `u`/`v` 族（更弱者不需合并，直接判不合并）。

**输出**是一个与输入同 schema 的 graph（`arcs` 换成 macro arcs），每个 macro arc
带 `child_arc_ids`，因此可以直接喂给现有 `compute_arc_evidence` → `selection`。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from weak_layout_pipeline.structural_lines.evidence import arc_edges, arc_vertices

SCHEMA = "weak-layout.macro-candidates.v1"
GRAPH_SCHEMA = "weak-layout.atomic-graph.v1"


@dataclass(frozen=True)
class MacroConfig:
    """聚合控制组。默认值来自 model4 上的实测，改动需重新验证。"""

    max_turn_deg: float = 35.0
    tangent_span_edges: int = 2
    max_junction_degree: int = 4
    require_dihedral_sign: bool = True
    max_dihedral_jump_deg: float = 35.0
    require_primitive_continuity: bool = True
    require_branch_family: bool = True
    candidate_cap: int = 24
    nms_overlap_ratio: float = 0.6
    min_macro_edges: int = 1


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return None
    return vector / norm


def _end_tangent(
    vertices: list[int], mesh_vertices: np.ndarray, end: int, span: int
) -> np.ndarray | None:
    """Outward tangent at an arc end (points away from the end vertex)."""

    if len(vertices) < 2:
        return None
    if end == 0:
        anchor = mesh_vertices[vertices[0]]
        probe = mesh_vertices[vertices[min(span, len(vertices) - 1)]]
    else:
        anchor = mesh_vertices[vertices[-1]]
        probe = mesh_vertices[vertices[max(0, len(vertices) - 1 - span)]]
    return _unit(probe - anchor)


def _edge_dihedral(mesh_faces: np.ndarray, mesh_vertices: np.ndarray, u: int, v: int) -> float | None:
    """Signed dihedral (degrees) across mesh edge (u, v), None if not interior."""

    incident = [
        face for face in np.flatnonzero(np.any(mesh_faces == u, axis=1))
        if v in mesh_faces[face]
    ]
    if len(incident) != 2:
        return None
    normals = []
    for face in incident:
        tri = mesh_vertices[mesh_faces[face]]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        unit = _unit(normal)
        if unit is None:
            return None
        normals.append(unit)
    cosine = float(np.clip(np.dot(normals[0], normals[1]), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(cosine)))
    # 凸凹判定必须与 (u, v) 的标号方向无关：若改用共享边方向定号，相邻两条边
    # 的标号方向相反就会让符号交替翻转（实测链上出现 +90, -94, +94, -93 …）。
    # 这里用对侧顶点相对另一面平面的位置来定号：面法向朝外时，
    # 对侧顶点落在该面下方 => 凸脊。
    other = next(int(w) for w in mesh_faces[incident[1]] if w not in (u, v))
    signed_height = float(np.dot(normals[0], mesh_vertices[other] - mesh_vertices[u]))
    if abs(signed_height) <= 1e-12:
        return 0.0
    sign = 1.0 if signed_height < 0.0 else -1.0
    return sign * angle


def _branch_family(
    field: Any, faces: np.ndarray, vertices: np.ndarray, end_vertex: int,
    neighbour_vertex: int, tangent: np.ndarray,
) -> str | None:
    """Which of the two cross-field families (u / v) the end tangent follows."""

    if field is None:
        return None
    incident = [
        int(face) for face in np.flatnonzero(np.any(faces == end_vertex, axis=1))
        if neighbour_vertex in faces[face]
    ]
    votes: list[float] = []
    for face in incident:
        pd1 = field.pd1[face]
        pd2 = field.pd2[face]
        votes.append(abs(float(np.dot(tangent, pd1))) - abs(float(np.dot(tangent, pd2))))
    if not votes:
        return None
    mean = float(np.mean(votes))
    if abs(mean) <= 1e-9:
        return None
    return "u" if mean > 0 else "v"


class _Arc:
    __slots__ = ("index", "raw", "vertices", "edges", "closed", "tangents")

    def __init__(self, index: int, raw: Mapping[str, Any], mesh_vertices: np.ndarray, span: int):
        self.index = index
        self.raw = dict(raw)
        self.vertices = arc_vertices(raw)
        self.edges = arc_edges(raw)
        self.closed = bool(raw.get("closed", False)) or (
            len(self.vertices) > 2 and self.vertices[0] == self.vertices[-1]
        )
        self.tangents = {
            0: _end_tangent(self.vertices, mesh_vertices, 0, span),
            1: _end_tangent(self.vertices, mesh_vertices, 1, span),
        }


def _pair_is_continuable(
    left: _Arc, left_end: int, right: _Arc, right_end: int,
    mesh_faces: np.ndarray, mesh_vertices: np.ndarray, field: Any,
    config: MacroConfig,
) -> tuple[bool, str, dict[str, float]]:
    """Apply the merge gates; return (ok, reason, measurements)."""

    t_left = left.tangents[left_end]
    t_right = right.tangents[right_end]
    if t_left is None or t_right is None:
        return False, "degenerate_end_tangent", {}
    cosine = float(np.clip(np.dot(t_left, t_right), -1.0, 1.0))
    deviation = 180.0 - float(np.degrees(np.arccos(cosine)))
    measurements = {"turn_deviation_deg": deviation}
    if deviation > config.max_turn_deg:
        return False, "turn_angle", measurements

    left_neighbour = (
        left.vertices[1] if left_end == 0 else left.vertices[-2]
    )
    right_neighbour = (
        right.vertices[1] if right_end == 0 else right.vertices[-2]
    )
    node = left.vertices[0] if left_end == 0 else left.vertices[-1]

    left_dihedral = _edge_dihedral(mesh_faces, mesh_vertices, node, left_neighbour)
    right_dihedral = _edge_dihedral(mesh_faces, mesh_vertices, node, right_neighbour)
    if left_dihedral is not None and right_dihedral is not None:
        measurements["dihedral_left_deg"] = left_dihedral
        measurements["dihedral_right_deg"] = right_dihedral
        if config.require_dihedral_sign and (left_dihedral * right_dihedral) < 0.0:
            return False, "dihedral_sign_flip", measurements
        if abs(left_dihedral - right_dihedral) > config.max_dihedral_jump_deg:
            return False, "dihedral_jump", measurements

    if config.require_primitive_continuity:
        left_types = set(map(str, left.raw.get("patch_surface_types", ())))
        right_types = set(map(str, right.raw.get("patch_surface_types", ())))
        if left_types and right_types and not (left_types & right_types):
            return False, "primitive_discontinuity", measurements

    if config.require_branch_family:
        left_family = _branch_family(field, mesh_faces, mesh_vertices, node, left_neighbour, t_left)
        right_family = _branch_family(field, mesh_faces, mesh_vertices, node, right_neighbour, t_right)
        if left_family and right_family:
            measurements["branch_left"] = left_family
            measurements["branch_right"] = right_family
            if left_family != right_family:
                return False, "branch_family_mismatch", measurements

    return True, "continuable", measurements


def _chain_through(
    start: int, partner: dict[int, dict[int, tuple[int, int]]], consumed: set[int]
) -> list[tuple[int, int]]:
    """Full chain containing ``start``; each entry is ``(arc_index, entry_end)``.

    ``partner[arc][end] = (other_arc, other_end)`` is a matching on arc *ends*, so
    the traversal alternates: leave ``arc`` through ``end``, arrive at ``other_arc``
    through ``other_end``, then leave it through ``1 - other_end``.
    """

    consumed.add(start)

    forward: list[tuple[int, int]] = []
    arc, leave = start, 1
    while True:
        nxt = partner.get(arc, {}).get(leave)
        if nxt is None:
            break
        arc, entry = nxt[0], nxt[1]
        if arc in consumed:
            break
        consumed.add(arc)
        forward.append((arc, entry))
        leave = 1 - entry

    backward: list[tuple[int, int]] = []
    arc, leave = start, 0
    while True:
        nxt = partner.get(arc, {}).get(leave)
        if nxt is None:
            break
        arc, entry = nxt[0], nxt[1]
        if arc in consumed:
            break
        consumed.add(arc)
        backward.append((arc, entry))
        leave = 1 - entry

    # 反向走时弧 X 是「由端 e 进入、朝 1-e 走」；链反转后 X 要反着走，
    # 因此进入端必须翻成 1-e，否则相邻两段的首尾顶点对不上。
    return [(arc, 1 - entry) for arc, entry in reversed(backward)] + [(start, 0)] + forward


def _build_chains(
    arc_count: int, partner: dict[int, dict[int, tuple[int, int]]]
) -> list[list[tuple[int, int]]]:
    """Walk the endpoint matching into ordered chains of ``(arc_index, entry_end)``."""

    consumed: set[int] = set()
    chains: list[list[tuple[int, int]]] = []
    # Chain ends first (arcs with an unpaired end), so chains come out complete.
    for arc in range(arc_count):
        if arc in consumed or len(partner.get(arc, {})) == 2:
            continue
        chains.append(_chain_through(arc, partner, consumed))
    # Anything left is a pure cycle of arcs.
    for arc in range(arc_count):
        if arc not in consumed:
            chains.append(_chain_through(arc, partner, consumed))
    return [chain for chain in chains if chain]


def _merge_chain(
    chain: list[tuple[int, int]], arcs: list[_Arc]
) -> dict[str, Any]:
    """Fuse a chain of atomic arcs into one macro arc."""

    raw = arcs[chain[0][0]].raw
    mesh_vertices: list[int] = []
    mesh_edges: list[tuple[int, int]] = []
    child_ids: list[str] = []
    surface_types: set[str] = set()
    patches: set[int] = set()
    confidences: list[float] = []
    lengths: list[float] = []
    for index, entry_end in chain:
        arc = arcs[index]
        # entry_end 来自端点匹配，直接给出遍历方向，不需要靠顶点重合作猜测。
        vertices = arc.vertices if entry_end == 0 else list(reversed(arc.vertices))
        if mesh_vertices and vertices and mesh_vertices[-1] == vertices[0]:
            mesh_vertices.extend(vertices[1:])
        else:
            mesh_vertices.extend(vertices)
        for edge in arc.edges:
            if edge not in mesh_edges:
                mesh_edges.append(edge)
        child_ids.append(str(arc.raw.get("arc_id", arc.raw.get("id", index))))
        surface_types.update(map(str, arc.raw.get("patch_surface_types", ())))
        patches.update(int(p) for p in arc.raw.get("patches", ()))
        confidences.append(float(arc.raw.get("confidence", 0.0)))
        lengths.append(float(arc.raw.get("length", 0.0)))

    macro_id = f"macro-{child_ids[0]}" if len(child_ids) == 1 else f"macro-{child_ids[0]}+{len(child_ids)-1}"
    return {
        "arc_id": macro_id,
        "id": macro_id,
        "source": str(raw.get("source", "geometry")),
        "constraint": str(raw.get("constraint", "")),
        "closed": False,
        "confidence": float(min(confidences)) if confidences else 0.0,
        "length": float(sum(lengths)),
        "vertices": mesh_vertices,
        "mesh_vertices": mesh_vertices,
        "edges": [list(edge) for edge in mesh_edges],
        "mesh_edges": [list(edge) for edge in mesh_edges],
        "patches": sorted(patches),
        "patch_surface_types": sorted(surface_types),
        "child_arc_ids": child_ids,
        "child_arc_count": len(child_ids),
        "atomic_edge_count": sum(len(arcs[i].edges) for i, _ in chain),
        "evidence": {
            "atomic_arc_count": len(child_ids),
            "min_child_confidence": float(min(confidences)) if confidences else 0.0,
            "aggregated_from": "macro_candidates.aggregate_macro_arcs",
        },
    }


def aggregate_macro_arcs(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    graph: Mapping[str, Any],
    *,
    field: Any | None = None,
    config: MacroConfig | None = None,
) -> dict[str, Any]:
    """Aggregate atomic arcs into macro arcs; returns a graph-shaped payload."""

    settings = config or MacroConfig()
    arcs = [
        _Arc(index, raw, mesh_vertices, settings.tangent_span_edges)
        for index, raw in enumerate(graph.get("arcs", ()))
    ]

    # 端点 -> 该端点上的 (arc_index, end)
    incident: dict[int, list[tuple[int, int]]] = {}
    for arc in arcs:
        if arc.closed or len(arc.vertices) < 2:
            continue
        incident.setdefault(arc.vertices[0], []).append((arc.index, 0))
        incident.setdefault(arc.vertices[-1], []).append((arc.index, 1))

    blocked: dict[str, int] = {}
    candidates: list[tuple[float, int, int, int, int, dict[str, float]]] = []
    for node, ends in sorted(incident.items()):
        if len(ends) < 2:
            continue
        if len(ends) > settings.max_junction_degree:
            blocked["junction_degree"] = blocked.get("junction_degree", 0) + 1
            continue
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                left_index, left_end = ends[a]
                right_index, right_end = ends[b]
                if left_index == right_index:
                    continue
                ok, reason, measurements = _pair_is_continuable(
                    arcs[left_index], left_end, arcs[right_index], right_end,
                    mesh_faces, mesh_vertices, field, settings,
                )
                if not ok:
                    blocked[reason] = blocked.get(reason, 0) + 1
                    continue
                candidates.append(
                    (measurements["turn_deviation_deg"], left_index, left_end,
                     right_index, right_end, measurements)
                )

    # 互最佳：按折角升序贪心，每个端点最多用一次。
    candidates.sort(key=lambda item: (item[0], item[1], item[3]))
    used: set[tuple[int, int]] = set()
    # 端点上的无向匹配：partner[arc][end] = (other_arc, other_end)。
    # 用有向的 "successor" 会出错——配对的左右是任意的，两个弧可能同时指向
    # 第三条弧的同一端，链就会走断（实测 model4 只合出成对、走不出长链）。
    partner: dict[int, dict[int, tuple[int, int]]] = {}
    pairings: list[dict[str, Any]] = []
    for deviation, left_index, left_end, right_index, right_end, measurements in candidates:
        left_key = (left_index, left_end)
        right_key = (right_index, right_end)
        if left_key in used or right_key in used:
            continue
        used.add(left_key)
        used.add(right_key)
        partner.setdefault(left_index, {})[left_end] = (right_index, right_end)
        partner.setdefault(right_index, {})[right_end] = (left_index, left_end)
        pairings.append(
            {
                "left": str(arcs[left_index].raw.get("arc_id")),
                "right": str(arcs[right_index].raw.get("arc_id")),
                "node": int(
                    arcs[left_index].vertices[0] if left_end == 0
                    else arcs[left_index].vertices[-1]
                ),
                **measurements,
            }
        )

    chains = _build_chains(len(arcs), partner)
    merged_indices = {index for chain in chains for index, _ in chain if len(chain) > 1}
    macros: list[dict[str, Any]] = []
    for chain in chains:
        if len(chain) == 1:
            index = chain[0][0]
            if index in merged_indices:
                continue
            raw = dict(arcs[index].raw)
            raw.setdefault("arc_id", raw.get("id", f"arc-{index}"))
            raw["child_arc_ids"] = [str(raw["arc_id"])]
            raw["child_arc_count"] = 1
            raw["atomic_edge_count"] = len(arcs[index].edges)
            macros.append(raw)
        else:
            macros.append(_merge_chain(chain, arcs))

    macros = [m for m in macros if len(m.get("mesh_edges", ())) >= settings.min_macro_edges]
    macros, suppressed = _suppress_overlaps(macros, settings.nms_overlap_ratio)
    macros.sort(key=lambda m: (-len(m.get("mesh_edges", ())), str(m["arc_id"])))
    capped = macros[: settings.candidate_cap]

    return {
        "schema_version": SCHEMA,
        "source_graph_schema": str(graph.get("schema_version", GRAPH_SCHEMA)),
        "config": {
            "max_turn_deg": settings.max_turn_deg,
            "tangent_span_edges": settings.tangent_span_edges,
            "max_junction_degree": settings.max_junction_degree,
            "require_dihedral_sign": settings.require_dihedral_sign,
            "max_dihedral_jump_deg": settings.max_dihedral_jump_deg,
            "require_primitive_continuity": settings.require_primitive_continuity,
            "require_branch_family": settings.require_branch_family,
            "candidate_cap": settings.candidate_cap,
            "nms_overlap_ratio": settings.nms_overlap_ratio,
            "min_macro_edges": settings.min_macro_edges,
        },
        "atomic_arc_count": len(arcs),
        "macro_arc_count": len(macros),
        "candidate_arc_count": len(capped),
        "merged_arc_count": len(merged_indices),
        "pairings": pairings,
        "blocked_reasons": dict(sorted(blocked.items())),
        "suppressed_overlaps": suppressed,
        # 与输入同 schema：可直接喂给 compute_arc_evidence / select_arcs
        "arcs": capped,
        "mesh": graph.get("mesh"),
        "singularity_audit": graph.get("singularity_audit"),
        "index_base": graph.get("index_base"),
    }


def _suppress_overlaps(
    macros: list[dict[str, Any]], ratio: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop a macro arc that is largely covered by a longer one (NMS)."""

    ordered = sorted(macros, key=lambda m: (-len(m.get("mesh_edges", ())), str(m["arc_id"])))
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    kept_edges: list[set[tuple[int, int]]] = []
    for macro in ordered:
        edges = {tuple(map(int, edge)) for edge in macro.get("mesh_edges", ())}
        if not edges:
            continue
        covered = False
        for other in kept_edges:
            overlap = len(edges & other) / len(edges)
            if overlap >= ratio:
                suppressed.append(
                    {"arc_id": macro["arc_id"], "overlap_ratio": round(overlap, 4)}
                )
                covered = True
                break
        if not covered:
            kept.append(macro)
            kept_edges.append(edges)
    return kept, suppressed


def validate_macro_arcs(
    graph: Mapping[str, Any], result: Mapping[str, Any]
) -> list[str]:
    """Check the todo §阶段1 acceptance invariants; returns a list of problems."""

    problems: list[str] = []
    atomic_edges: dict[str, set[tuple[int, int]]] = {}
    mesh_edge_set: set[tuple[int, int]] = set()
    for arc in graph.get("arcs", ()):
        identifier = str(arc.get("arc_id", arc.get("id")))
        edges = {tuple(sorted(map(int, e))) for e in arc.get("mesh_edges", ())}
        atomic_edges[identifier] = edges
        mesh_edge_set |= edges
    # every mesh edge of the input graph must be known, so union checks are meaningful
    for macro in result.get("arcs", ()):
        identifier = str(macro.get("arc_id"))
        edges = [tuple(sorted(map(int, e))) for e in macro.get("mesh_edges", ())]
        edge_set = set(edges)
        if len(edge_set) != len(edges):
            problems.append(f"{identifier}: duplicate mesh_edges")
        children = [str(c) for c in macro.get("child_arc_ids", ())]
        if not children:
            problems.append(f"{identifier}: empty child_arc_ids")
            continue
        union: set[tuple[int, int]] = set()
        for child in children:
            child_edges = atomic_edges.get(child)
            if child_edges is None:
                problems.append(f"{identifier}: unknown child arc {child}")
                continue
            union |= child_edges
        if union != edge_set:
            missing = len(union - edge_set)
            extra = len(edge_set - union)
            problems.append(
                f"{identifier}: edge union mismatch with children "
                f"(missing {missing}, extra {extra})"
            )
        # chain continuity: consecutive vertices must be joined by a listed edge
        vertices = [int(v) for v in macro.get("mesh_vertices", ())]
        if len(vertices) >= 2:
            for u, v in zip(vertices, vertices[1:]):
                if (min(u, v), max(u, v)) not in edge_set:
                    problems.append(
                        f"{identifier}: vertices {u}->{v} are not joined by a listed edge"
                    )
                    break
            interior = vertices[1:-1]
            if len(set(interior)) != len(interior):
                problems.append(f"{identifier}: chain revisits an interior vertex")
    return problems


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field", help="F x 6 cross field; omit when using --pd1/--pd2")
    parser.add_argument("--pd1", help="indexed F x 4 direction field (alpha)")
    parser.add_argument("--pd2", help="indexed F x 4 direction field (beta)")
    parser.add_argument("--candidate-cap", type=int, default=MacroConfig.candidate_cap)
    parser.add_argument("--max-turn-deg", type=float, default=MacroConfig.max_turn_deg)
    parser.add_argument(
        "--max-junction-degree", type=int, default=MacroConfig.max_junction_degree
    )
    args = parser.parse_args(argv)

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from weak_layout_pipeline.direction_field.adapter import load_direction_field
    from weak_layout_pipeline.pipeline.mesh import load_obj

    mesh = load_obj(args.mesh)
    vertices, faces = _mesh_arrays(mesh)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    if args.pd1 and args.pd2:
        field = load_direction_field(mesh, args.pd1, args.pd2)
    elif args.field:
        field = load_direction_field(mesh, args.field)
    else:
        field = None
    result = aggregate_macro_arcs(
        vertices, faces, graph, field=field,
        config=MacroConfig(
            candidate_cap=args.candidate_cap,
            max_turn_deg=args.max_turn_deg,
            max_junction_degree=args.max_junction_degree,
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"atomic {result['atomic_arc_count']} -> macro {result['macro_arc_count']} "
        f"(merged {result['merged_arc_count']}, candidate pool {result['candidate_arc_count']})"
    )
    print(f"blocked: {result['blocked_reasons']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
