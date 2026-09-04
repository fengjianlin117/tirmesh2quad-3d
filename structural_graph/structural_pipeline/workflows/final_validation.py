"""Tiered multi-gsize validation for one final selected graph."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ..core.io import Mesh, atomic_output_dir, write_json
from ..evaluation.gates import gate1, gate2, gate3, quality_metrics
from .backend import QExConfig, run_qex_only
from .selection import MIQConfig, run_miq_only


def final_gsizes(primary: int) -> tuple[int, ...]:
    if type(primary) is not int or primary <= 0:
        raise ValueError("primary gsize must be positive")
    return tuple(dict.fromkeys(max(1, int(round(primary * factor))) for factor in (0.8, 1.0, 1.25)))


def validate_final_graph(
    mesh: Mesh,
    pd1_path: str | Path,
    pd2_path: str | Path,
    structural_edges: Sequence[tuple[int, int]],
    output_dir: str | Path,
    miq_config: MIQConfig,
    qex_config: QExConfig,
    *,
    p95_threshold: float,
    max_threshold: float,
) -> dict[str, Any]:
    """Run adjacent-gsize MIQ gates and QEx exactly once at primary gsize."""

    reports: list[dict[str, Any]] = []
    qex_calls = 0
    with atomic_output_dir(output_dir) as work:
        primary_candidate = None
        for gsize in final_gsizes(miq_config.gsize):
            config = replace(miq_config, gsize=gsize)
            root = work / f"gsize_{gsize}"
            root.mkdir()
            reference = run_miq_only(
                mesh, pd1_path, pd2_path, root / "reference", config, edges=None
            )
            candidate = run_miq_only(
                mesh,
                pd1_path,
                pd2_path,
                root / "candidate",
                config,
                edges=structural_edges,
            )
            first = gate1(
                reference.diagnostics,
                candidate.diagnostics,
                miq_returncode=candidate.returncode,
            )
            reports.append(
                {
                    "gsize": gsize,
                    "factor": gsize / miq_config.gsize,
                    "gate1": first,
                    "reference": reference.run_record,
                    "candidate": candidate.run_record,
                }
            )
            if gsize == miq_config.gsize:
                primary_candidate = candidate
        primary_report = next(item for item in reports if item["gsize"] == miq_config.gsize)
        qex_report: dict[str, Any] | None = None
        if primary_report["gate1"]["passed"] and primary_candidate is not None:
            qex = run_qex_only(
                mesh, primary_candidate.directory / "miq", work / "qex_primary", qex_config
            )
            qex_calls = 1
            second = (
                gate2(mesh, qex.quad_path)
                if qex.returncode == 0 and qex.quad_path is not None
                else {"passed": False, "reasons": ["QEx failed"]}
            )
            third = (
                gate3(
                    mesh,
                    qex.quad_path,
                    p95_threshold=p95_threshold,
                    max_threshold=max_threshold,
                )
                if second["passed"] and qex.quad_path is not None
                else {"passed": False, "reasons": ["Gate 2 did not authorize Gate 3"]}
            )
            qex_report = {
                "run": qex.run_record,
                "gate2": second,
                "gate3": third,
                "quality": (
                    quality_metrics(qex.quad_path) if qex.quad_path is not None else None
                ),
            }
        report = {
            "schema_version": "trimesh2quad.final_multigsize_validation.v2",
            "primary_gsize": miq_config.gsize,
            "gsize_reports": reports,
            "all_miq_gsizes_passed": all(item["gate1"]["passed"] for item in reports),
            "miq_call_count": 2 * len(reports),
            "qex_call_count": qex_calls,
            "qex_primary": qex_report,
        }
        write_json(work / "final_validation.json", report)
    return report
