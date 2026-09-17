from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from weak_layout_pipeline.experiments.structural_line_gain.candidates import (
    audit_candidate_arc,
    sample_candidates,
    selection_for_ids,
)
from weak_layout_pipeline.experiments.structural_line_gain.evaluation import (
    build_evaluation_frame,
    distance_to_segments,
    verify_constraint_effect,
)
from weak_layout_pipeline.experiments.structural_line_gain.runner import (
    _comparison,
)
from weak_layout_pipeline.pipeline.mesh import Mesh


def _mesh() -> Mesh:
    return Mesh(
        vertices=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        ),
        faces=np.asarray(
            [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            dtype=int,
        ),
    )


def test_audit_candidate_arc_checks_continuity_and_real_edges() -> None:
    mesh = _mesh()
    valid = audit_candidate_arc(
        mesh,
        {
            "mesh_vertices": [0, 1, 2],
            "mesh_edges": [[0, 1], [1, 2]],
            "closed": False,
        },
    )
    assert valid["valid_for_backend"]
    assert valid["continuous"]
    assert valid["edge_face_counts"] == {"0:1": 2, "1:2": 2}

    invalid = audit_candidate_arc(
        mesh,
        {
            "mesh_vertices": [0, 1, 2],
            "mesh_edges": [[0, 1], [0, 2]],
            "closed": False,
        },
    )
    assert not invalid["valid_for_backend"]
    assert "declared_traced_edge_mismatch" in invalid["reasons"]


def _candidate(index: int, *, rejected: bool) -> dict[str, object]:
    return {
        "arc_id": f"arc-{index:03d}",
        "source": "geometry" if index % 2 else "field",
        "length": float(index + 1),
        "utility": float(20 - index),
        "audit": {"valid_for_backend": True},
        "filter_decisions": {
            "old_heuristic_rejected": rejected,
            "rejections": [{"stage": "test", "reason": "test"}] if rejected else [],
        },
    }


def test_sampling_is_deterministic_and_covers_rejected(tmp_path: Path) -> None:
    complete = tmp_path / "research" / "candidates" / "m" / "complete" / "x.json"
    complete.parent.mkdir(parents=True)
    complete.write_text("{}", encoding="utf-8")
    pool = {
        "complete_graph": str(complete),
        "model_id": "m",
        "arcs": [_candidate(i, rejected=(i < 4)) for i in range(25)],
    }
    first = sample_candidates(pool, seed=0, limit=10)
    second = sample_candidates(pool, seed=0, limit=10)
    assert first == second
    assert first["sample_count"] == 10
    assert first["old_rejected_in_sample_count"] == 3


def test_selection_for_ids_serializes_edges() -> None:
    pool = {
        "arcs": [
            {
                "arc_id": "a",
                "source": "geometry",
                "constraint": "candidate",
                "confidence": 1.0,
                "closed": False,
                "mesh_vertices": [0, 1],
                "mesh_edges": [[1, 0]],
                "utility": 2.0,
            }
        ]
    }
    selection = selection_for_ids(pool, ["a"], stage="test")
    assert selection["selected_arc_ids"] == ["a"]
    assert selection["hard_edges"] == [[0, 1]]


def test_evaluation_frame_uses_fixed_arc_corridor() -> None:
    mesh = _mesh()
    frame = build_evaluation_frame(
        mesh,
        [
            {
                "arc_id": "a",
                "mesh_vertices": [0, 1],
                "mesh_edges": [[0, 1]],
                "closed": False,
            }
        ],
        gsize=1.0,
        local_radius_h0=0.1,
    )
    assert frame.source_local_masks["a"].sum() > 0
    distances = distance_to_segments(
        np.asarray([[0.5, 0.0, 0.0], [0.5, 2.0, 0.0]]),
        *frame.candidate_segments["a"],
    )
    assert math.isclose(float(distances[0]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(distances[1]), 2.0, abs_tol=1e-12)


def test_constraint_effect_verification(tmp_path: Path) -> None:
    mesh = _mesh()
    (tmp_path / "miq_resolved_structural_edges.txt").write_text(
        "0 1\n", encoding="utf-8"
    )
    (tmp_path / "miq_resolved_hard_features.tsv").write_text(
        "face_id\tlocal_edge_id\tu\tv\n0\t2\t0\t1\n1\t0\t0\t1\n",
        encoding="utf-8",
    )
    report = verify_constraint_effect(
        mesh=mesh, expected_edges=[(1, 0)], miq_directory=tmp_path
    )
    assert report["effective"]
    assert report["resolved_face_local_count"] == 2


def test_comparison_marks_quad_count_confounding() -> None:
    reference = {
        "backend_acceptable": True,
        "global_surface": {"symmetric": {"rms": 0.01, "p95": 0.02}},
        "evaluation": {
            "topology": {"quad_count": 100},
            "quality": {
                "scaled_jacobian_min": 0.5,
                "scaled_jacobian_p05": 0.8,
                "planarity_p95": 0.1,
            },
        },
        "candidate_local_metrics": {
            "a": {"symmetric": {"rms": 0.01}},
        },
    }
    trial = {
        **reference,
        "global_surface": {"symmetric": {"rms": 0.005, "p95": 0.01}},
        "evaluation": {
            "topology": {"quad_count": 80},
            "quality": {
                "scaled_jacobian_min": 0.5,
                "scaled_jacobian_p05": 0.8,
                "planarity_p95": 0.1,
            },
        },
    }
    comparison = _comparison(
        trial,
        reference,
        affected_ids=["a"],
        baseline_quad_count=100,
        noise={"primary_rms": 0.0},
        confound_fraction=0.05,
        practical_relative_threshold=0.01,
    )
    assert comparison["quad_count_confounded"]
    assert comparison["effect"] == "acceptable_quad_count_confounded"
