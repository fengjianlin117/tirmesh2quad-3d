#!/usr/bin/env python3
"""尺寸感知的**配对对照**：空间尺寸场到底有没有传到后端输出上。

待办 §阶段4 的验收项「尺寸变化能被 MIQ 输出的局部 quad scale 感知」是一条
**管道连通性**检查，不是质量主张——要证的是「请求的密度确实反映在输出四边形的大小上」。

单看一个有空间场的运行是不够的：`evaluate.size_response_metrics` 已经对每次运行
都算了 `ratio_median` / `spearman(log rho, -log 边长)` / 三分位中位边长，但**没有对照**。
均匀尺寸场运行自身的 `rho ≡ 1`，三分位退化、spearman 恒为 `None`，没法与空间场运行
在同一批空间区域里比。

本脚本补上这个对照：

1. 读一个已有的**空间场运行**（Ours），拿它的入选弧、`h0`、后端可执行文件；
2. 用**同一批入选弧 + uniform 尺寸场**（`rho ≡ 1`，即消融里的 B3）真跑一次 MIQ/QEx；
3. 两次运行都用 Ours 的 `rho` 作为**参考场**分箱，报同一批空间区域里的中位边长。

判读：若尺寸场生效，Ours 的中位边长应随 `rho` 单调**下降**，而 uniform 对照应当**基本持平**。
若对照也在飘，说明观察到的是网格/后端的整体倾向，不是尺寸场。

用法（PYTHONPATH 含仓库根）：

    python -m weak_layout_pipeline.scripts.size_response \
        --run /root/code/research_runs/pilot/model4_closure_wired \
        --out /root/code/research_runs/pilot/size_response.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from weak_layout_pipeline.direction_field.adapter import load_direction_field
from weak_layout_pipeline.pipeline.attempts import run_attempt
from weak_layout_pipeline.pipeline.evaluate import _edge_samples, size_response_metrics
from weak_layout_pipeline.pipeline.mesh import load_obj


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_run_inputs(run: Path) -> dict:
    """把一个已有 run 目录还原成 ``run_attempt`` 需要的输入。"""

    manifest = _read_json(run / "input_manifest.json")
    report = _read_json(run / "pipeline_report.json")
    config = _read_json(run / "config.json")
    h0 = float(report["h0"])
    mesh = load_obj(Path(manifest["mesh"]["path"]))
    pd1 = run / "structural_graph" / "field_adapter" / "PD1.txt"
    pd2 = run / "structural_graph" / "field_adapter" / "PD2.txt"
    field = load_direction_field(mesh, pd1, pd2)
    return {
        "mesh": mesh,
        "mesh_path": Path(manifest["mesh"]["path"]),
        "pd1_path": pd1,
        "pd2_path": pd2,
        "field": field,
        "miq_executable": manifest["miq"]["path"],
        "qex_executable": manifest["qex"]["path"],
        "h0": h0,
        "gsize": float(config["gsize"]),
    }


def _accepted_rho(run: Path, face_count: int) -> np.ndarray:
    """运行结束时**生效的**密度（调和后），落盘在 ``size_field/reconciled``。"""

    reconciled = run / "size_field" / "reconciled" / "face_density.txt"
    if reconciled.is_file():
        return np.loadtxt(reconciled)
    return np.loadtxt(run / "size_field" / "final" / "face_density.txt")


def _quality_of(attempt: dict) -> dict:
    """从一次 attempt 里取质量与失败类别（口径与 pipeline 一致）。"""

    evaluation = attempt.get("evaluation") or {}
    quality = evaluation.get("quality") or {}
    return {
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "quad_count": (evaluation.get("topology") or {}).get("quad_count"),
        "failure_categories": list(attempt.get("failure_categories", ())),
    }


def _quality_of_run(run: Path) -> dict:
    """已有 run 的最终指标（``metrics.json``）。"""

    evaluation = _read_json(run / "metrics.json").get("evaluation") or {}
    quality = evaluation.get("quality") or {}
    return {
        "scaled_jacobian_min": quality.get("scaled_jacobian_min"),
        "scaled_jacobian_p05": quality.get("scaled_jacobian_p05"),
        "planarity_p95": quality.get("planarity_p95"),
        "quad_count": (evaluation.get("topology") or {}).get("quad_count"),
        "failure_categories": list(evaluation.get("failure_categories", ())),
    }


def _quad_of(run: Path) -> Path:
    for candidate in (
        run / "final" / "quad.obj",
        run / "backend" / "primary" / "quad.obj",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no quad.obj under {run}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run", type=Path, required=True, help="空间尺寸场运行目录")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--work", type=Path, default=None, help="uniform 对照的落盘目录"
    )
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)

    run = args.run.resolve()
    inputs = _load_run_inputs(run)
    mesh = inputs["mesh"]
    h0 = inputs["h0"]
    work = args.work or (run / "size_response_control")
    work.mkdir(parents=True, exist_ok=True)

    selection = _read_json(run / "final_selection.json")
    arc_ids = [str(identifier) for identifier in selection.get("selected_arc_ids", ())]

    # --- Ours：运行结束时生效的空间密度 -------------------------------------
    ours_rho = _accepted_rho(run, mesh.face_count)
    ours_size = ours_rho * h0
    ours_quad = load_obj(_quad_of(run), require_triangles=False)

    # --- 对照：uniform 尺寸场下跑两次，只差弧集合 ----------------------------
    # B3 = 同一批入选弧 + uniform 尺寸场；B0 = 无弧 + uniform 尺寸场。
    # 两者相减就是**准入弧本身的贡献**，两者与 Ours 相对照就是**尺寸场的贡献**。
    uniform_dir = work / "uniform_density"
    uniform_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(uniform_dir / "face_density.txt", np.ones(mesh.face_count), fmt="%.17g")
    uniform_rho = np.ones(mesh.face_count)
    uniform_size = uniform_rho * h0

    def _twin(name: str, twin_selection: dict) -> dict:
        return run_attempt(
            name=name,
            output=work,
            mesh_path=inputs["mesh_path"],
            pd1_path=inputs["pd1_path"],
            pd2_path=inputs["pd2_path"],
            field=inputs["field"],
            selection=twin_selection,
            size_result={
                "directory": str(uniform_dir),
                "rho": uniform_rho,
                "size": uniform_size,
            },
            h0=h0,
            gsize=inputs["gsize"],
            miq_executable=inputs["miq_executable"],
            qex_executable=inputs["qex_executable"],
            timeout_seconds=args.timeout,
        )

    no_arc_selection = dict(selection)
    no_arc_selection.update(
        {
            "stage": "B0_no_arcs",
            "selected_arcs": [],
            "selected_arc_ids": [],
            "selected_arc_count": 0,
            "hard_edges": [],
        }
    )
    b0 = _twin("B0_no_arcs_uniform_size", no_arc_selection)
    twin = _twin("B3_arcs_uniform_size", selection)
    uniform_quad = load_obj(
        Path(twin["backend_dir"]) / "quad.obj", require_triangles=False
    )

    # --- 配对：两次运行都用 Ours 的 rho 分箱 ---------------------------------
    ours = size_response_metrics(
        mesh, ours_quad, ours_rho, ours_size, reference_rho=ours_rho
    )
    control = size_response_metrics(
        mesh, uniform_quad, uniform_rho, uniform_size, reference_rho=ours_rho
    )

    def _medians(report: dict) -> list[float | None]:
        return [row["median_edge_length"] for row in report["density_regions"]]

    ours_medians = _medians(ours)
    control_medians = _medians(control)
    ours_span = (
        None
        if any(value is None for value in ours_medians)
        else float(ours_medians[0] - ours_medians[-1])
    )
    control_span = (
        None
        if any(value is None for value in control_medians)
        else float(control_medians[0] - control_medians[-1])
    )

    payload = {
        "schema_version": "weak-layout.size-response.v1",
        "question": (
            "does the requested spatial density show up in the output quad scale?"
        ),
        "source_run": str(run),
        "selection": {
            "selected_arc_ids": arc_ids,
            "selected_arc_count": len(arc_ids),
        },
        "h0": h0,
        "gsize": inputs["gsize"],
        "regions_binned_by": "the spatial run's rho (shared by both runs)",
        "rho_range": [
            float(ours_rho.min()),
            float(ours_rho.max()),
        ],
        "spatial_run": {
            "role": "Ours (admitted arcs + reconciled spatial size)",
            "rho_min": float(ours_rho.min()),
            "rho_max": float(ours_rho.max()),
            "median_edge_length_by_region": ours_medians,
            "median_edge_length_drop_low_to_high": ours_span,
            "spearman_reference_rho_vs_negative_log_edge_length": ours.get(
                "spearman_reference_rho_vs_negative_log_edge_length"
            ),
            "ratio_median": ours["ratio_median"],
            "log_ratio_rmse": ours["log_ratio_rmse"],
        },
        "uniform_control": {
            "role": "B3 (same admitted arcs + uniform size, rho == 1)",
            "median_edge_length_by_region": control_medians,
            "median_edge_length_drop_low_to_high": control_span,
            "spearman_reference_rho_vs_negative_log_edge_length": control.get(
                "spearman_reference_rho_vs_negative_log_edge_length"
            ),
            "ratio_median": control["ratio_median"],
            "log_ratio_rmse": control["log_ratio_rmse"],
            "backend_dir": twin["backend_dir"],
            "failure_categories": list(twin["failure_categories"]),
            "quality": (twin.get("evaluation") or {}).get("quality"),
        },
        "no_arc_control": {
            "role": "B0 (no arcs + uniform size)",
            "backend_dir": b0["backend_dir"],
            "failure_categories": list(b0["failure_categories"]),
            "quality": (b0.get("evaluation") or {}).get("quality"),
            "size_fidelity": (b0.get("evaluation") or {}).get("size_fidelity"),
        },
        # 消融：同一份评估代码、同一 gsize，只改「有没有弧」与「尺寸场是否空间化」
        "ablation": {
            "B0_no_arcs_uniform_size": _quality_of(b0),
            "B3_arcs_uniform_size": _quality_of(twin),
            "Ours_arcs_spatial_size": _quality_of_run(run),
        },
        "density_regions": ours["density_regions"],
    }
    # --- 分箱可用性守卫（关键）----------------------------------------------
    # 三分位只有在参考 rho 真的铺得开时才有意义。实测 model_tri 的调和后 rho
    # 几乎恒定（245 条边里 163 条落在 0.008 宽的区间内），这时「各箱中位边长」
    # 的差异**不跟着 rho 走**，`responds` 会给出假阳性。
    # 所以显式算出铺展度与相邻分位间隔，并把不可用的情形标出来。
    reference_values = ours_rho[_edge_samples(mesh, ours_quad)[2]]
    p05, p95 = (float(v) for v in np.percentile(reference_values, [5, 95]))
    bin_edges = [row["rho_range"][0] for row in ours["density_regions"]] + [
        ours["density_regions"][-1]["rho_range"][1]
    ]
    adjacent_gaps = [bin_edges[i + 1] - bin_edges[i] for i in range(len(bin_edges) - 1)]
    # 中间两个分位挤在一起时，箱之间的 rho 差异小于 1%，箱中位边长差异无法归因给 rho。
    separated = (
        min(adjacent_gaps) > 0.01 * max(abs(p95), 1e-30) if adjacent_gaps else False
    )
    payload["binning_quality"] = {
        "reference_rho_p05": p05,
        "reference_rho_p95": p95,
        "reference_rho_p95_minus_p05": p95 - p05,
        "tercile_edges": bin_edges,
        "min_adjacent_bin_gap": min(adjacent_gaps) if adjacent_gaps else None,
        "regions_well_separated": bool(separated),
    }
    payload["responds"] = (
        separated
        and ours_span is not None
        and control_span is not None
        and ours_span > 0.0
        and ours_span > control_span
    )
    payload["note"] = (
        "responds 要求**分箱本身可用**（regions_well_separated），否则参考 rho 近乎恒定、"
        "各箱中位边长的差异并不跟着 rho 走，会给出假阳性。它只表示「空间运行的边长落差"
        "大于 uniform 对照」，是**管道连通性**证据，不是质量主张。"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
