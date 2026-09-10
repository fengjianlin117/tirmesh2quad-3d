"""待办 §阶段1 的验收测试：合并门、链不变量、确定性、候选池。"""

from __future__ import annotations

import numpy as np
import pytest

from weak_layout_pipeline.structural_lines.macro_candidates import (
    MacroConfig,
    aggregate_macro_arcs,
    validate_macro_arcs,
)


def _strip(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Flat two-row strip; bottom-row edges are the crease we chain along."""

    vertices = np.array(
        [[i, 0.0, 0.0] for i in range(n + 1)] + [[i, 1.0, 0.0] for i in range(n + 1)],
        dtype=float,
    )
    faces = []
    for i in range(n):
        low_left, low_right = i, i + 1
        high_left, high_right = i + n + 1, i + 1 + n + 1
        faces.append([low_left, low_right, high_right])
        faces.append([low_left, high_right, high_left])
    return vertices, np.array(faces, dtype=np.int64)


def _single_edge_arcs(edges) -> dict:
    return {
        "arcs": [
            {
                "arc_id": f"a{i:02d}",
                "source": "geometry",
                "confidence": 1.0,
                "closed": False,
                "length": 1.0,
                "constraint": "candidate",
                "vertices": list(edge),
                "mesh_vertices": list(edge),
                "edges": [list(edge)],
                "mesh_edges": [list(edge)],
                "patches": [0],
                "patch_surface_types": ["plane"],
                "evidence": {},
            }
            for i, edge in enumerate(edges)
        ]
    }


def _config(**overrides) -> MacroConfig:
    base = {"candidate_cap": 10**6, "max_turn_deg": 35.0}
    base.update(overrides)
    return MacroConfig(**base)


class TestChainMerging:
    def test_collinear_single_edge_arcs_merge_into_one_chain(self):
        vertices, faces = _strip(6)
        edges = [(i, i + 1) for i in range(6)]
        result = aggregate_macro_arcs(
            vertices, faces, _single_edge_arcs(edges), field=None, config=_config()
        )
        assert result["macro_arc_count"] == 1
        macro = result["arcs"][0]
        assert macro["child_arc_count"] == 6
        assert len(macro["mesh_edges"]) == 6
        assert [int(v) for v in macro["mesh_vertices"]] == list(range(7))

    def test_right_angle_corner_is_not_merged(self):
        vertices, faces = _strip(6)
        # 第二条弧折 90 度（沿 y 方向），折角 90 > 阈值
        arcs = _single_edge_arcs([(0, 1), (1, 2)])
        arcs["arcs"][1]["vertices"] = [1, 7]
        arcs["arcs"][1]["mesh_vertices"] = [1, 7]
        arcs["arcs"][1]["mesh_edges"] = [[1, 7]]
        result = aggregate_macro_arcs(
            vertices, faces, arcs, field=None, config=_config(max_turn_deg=35.0)
        )
        assert result["macro_arc_count"] == 2
        assert result["blocked_reasons"].get("turn_angle", 0) >= 1

    def test_high_degree_junction_blocks_merging(self):
        vertices, faces = _strip(6)
        arcs = _single_edge_arcs([(0, 1), (1, 2), (1, 7)])
        result = aggregate_macro_arcs(
            vertices, faces, arcs, field=None, config=_config(max_junction_degree=2)
        )
        assert result["blocked_reasons"].get("junction_degree", 0) >= 1
        assert result["macro_arc_count"] == 3


class TestInvariants:
    @pytest.mark.parametrize("n", [2, 5, 9])
    def test_validation_passes_on_merged_chains(self, n):
        vertices, faces = _strip(n)
        graph = _single_edge_arcs([(i, i + 1) for i in range(n)])
        result = aggregate_macro_arcs(
            vertices, faces, graph, field=None, config=_config()
        )
        assert validate_macro_arcs(graph, result) == []

    def test_child_edge_union_equals_macro_edges(self):
        vertices, faces = _strip(6)
        graph = _single_edge_arcs([(i, i + 1) for i in range(6)])
        result = aggregate_macro_arcs(
            vertices, faces, graph, field=None, config=_config()
        )
        by_id = {a["arc_id"]: a for a in graph["arcs"]}
        macro = result["arcs"][0]
        union = {
            tuple(sorted(map(int, e)))
            for child in macro["child_arc_ids"]
            for e in by_id[child]["mesh_edges"]
        }
        assert union == {tuple(sorted(map(int, e))) for e in macro["mesh_edges"]}

    def test_validator_flags_a_deliberately_broken_chain(self):
        vertices, faces = _strip(6)
        graph = _single_edge_arcs([(i, i + 1) for i in range(6)])
        result = aggregate_macro_arcs(
            vertices, faces, graph, field=None, config=_config()
        )
        broken = {"arcs": [dict(result["arcs"][0])]}
        broken["arcs"][0]["mesh_edges"] = broken["arcs"][0]["mesh_edges"][:2]
        problems = validate_macro_arcs(graph, broken)
        assert any("edge union mismatch" in p for p in problems)


class TestDeterminism:
    def test_repeated_runs_are_identical(self):
        vertices, faces = _strip(7)
        graph = _single_edge_arcs([(i, i + 1) for i in range(7)])
        first = aggregate_macro_arcs(vertices, faces, graph, field=None, config=_config())
        second = aggregate_macro_arcs(vertices, faces, graph, field=None, config=_config())
        assert [a["arc_id"] for a in first["arcs"]] == [a["arc_id"] for a in second["arcs"]]
        assert first["pairings"] == second["pairings"]
        assert first["arcs"] == second["arcs"]


class TestCandidatePool:
    def test_candidate_cap_truncates_but_reports_full_count(self):
        vertices, faces = _strip(20)
        graph = _single_edge_arcs([(i, i + 1) for i in range(2)])
        graph["arcs"].extend(
            _single_edge_arcs([(i, i + 1) for i in range(10, 20)])["arcs"]
        )
        for index, arc in enumerate(graph["arcs"]):
            arc["arc_id"] = f"arc-{index:03d}"
        result = aggregate_macro_arcs(
            vertices, faces, graph, field=None, config=_config(candidate_cap=2)
        )
        assert result["candidate_arc_count"] == 2
        assert len(result["arcs"]) == 2
        assert result["macro_arc_count"] >= result["candidate_arc_count"]

    def test_fully_overlapping_arc_is_suppressed(self):
        vertices, faces = _strip(4)
        arcs = _single_edge_arcs([(0, 1), (1, 2), (2, 3)])
        duplicate = dict(arcs["arcs"][0])
        duplicate["arc_id"] = "dup"
        arcs["arcs"].append(duplicate)
        result = aggregate_macro_arcs(
            vertices, faces, arcs, field=None, config=_config(nms_overlap_ratio=0.5)
        )
        assert any(row["arc_id"] == "dup" for row in result["suppressed_overlaps"])
