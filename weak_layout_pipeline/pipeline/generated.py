"""End-to-end pipeline starting from a mesh and a raw F x 6 cross field."""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from structural_graph.structural_pipeline.core.io import (
    load_field_array,
    load_structural_graph,
    load_triangle_obj,
    write_json,
    write_pd_files,
)
from structural_graph.structural_pipeline.field.graph import (
    TraceConfig,
    complete_field_graph,
    write_field_outputs,
)
from structural_graph.structural_pipeline.geometry.graph import (
    extract_geometry_graph,
    write_geometry_outputs,
)
from structural_graph.structural_pipeline.workflows.sparsify import (
    sparsify_structural_graph,
    write_sparsify_outputs,
)
from structural_graph.structural_pipeline.workflows.prefilter import PrefilterConfig
from weak_layout_pipeline.backend.runner import sha256
from weak_layout_pipeline.pipeline.auto_gsize import (
    AutoGSizePolicy,
    run_auto_gsize_search,
)
from weak_layout_pipeline.pipeline.run import run_pipeline
from weak_layout_pipeline.size_field.adaptive import SizeFieldConfig


GENERATED_GRAPH_PRESETS = ("strict", "balanced", "permissive")


def generate_structural_graph(
    *,
    mesh_path: str | Path,
    raw_field_path: str | Path,
    output_dir: str | Path,
    geometry_preset: str = "permissive",
    alignment_penalties: tuple[float, float, float] = (1.0, 4.0, 16.0),
    backend_singularities: str | Path | None = None,
    arc_evidence_mode: str = "patch-pair-v1",
    preserve_mandatory: bool = False,
) -> dict[str, object]:
    """Generate, complete, and sparsify a fresh Structural Graph.

    No pre-existing complete or selected graph is accepted by this API.  The
    returned graph is deliberately a candidate graph: compatibility is judged
    later by the density-aware full pipeline, not by the legacy uniform MIQ
    selector.
    """

    if geometry_preset not in GENERATED_GRAPH_PRESETS:
        raise ValueError(f"unknown geometry preset: {geometry_preset}")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"structural graph output exists: {output}")
    output.mkdir(parents=True)
    mesh_file = Path(mesh_path).resolve(strict=True)
    field_file = Path(raw_field_path).resolve(strict=True)
    mesh = load_triangle_obj(
        mesh_file,
        require_closed=arc_evidence_mode != "per-arc-v2",
    )
    raw_field = load_field_array(field_file)

    started = time.perf_counter()
    adapter_dir = output / "field_adapter"
    adapter_dir.mkdir()
    adapter_manifest = write_pd_files(
        mesh,
        raw_field,
        adapter_dir / "PD1.txt",
        adapter_dir / "PD2.txt",
    )
    adapter_manifest.update(
        {
            "source_field": str(field_file),
            "source_field_sha256": sha256(field_file),
            "mesh": str(mesh_file),
            "mesh_sha256": mesh.sha256,
        }
    )
    write_json(adapter_dir / "adapter_manifest.json", adapter_manifest)

    geometry_dir = output / "geometry"
    geometry_graph = extract_geometry_graph(
        mesh,
        geometry_preset,
        compute_stability=True,
        geometry_mode="audit",
        cache_dir=output / "cache" / "geometry",
        arc_evidence_mode=arc_evidence_mode,
    )
    write_geometry_outputs(mesh, geometry_graph, geometry_dir)

    complete_dir = output / "complete"
    completion = complete_field_graph(
        mesh,
        raw_field,
        geometry_graph,
        config=TraceConfig(
            alignment_penalties=tuple(float(value) for value in alignment_penalties),
            diagnostic_level="summary",
            require_closed_mesh=arc_evidence_mode != "per-arc-v2",
        ),
        backend_singularities=backend_singularities,
        cache_dir=output / "cache" / "completion",
    )
    write_field_outputs(mesh, completion, complete_dir)

    sparse_dir = output / "sparse"
    # The Structural Graph CLI intentionally treats JSON as the contract
    # boundary between stages.  Reloading here applies the same JSON key
    # normalization (notably for diagnostic maps) as ``complete`` followed by
    # ``sparsify`` on the command line.
    completed_graph = load_structural_graph(
        complete_dir / "complete_structural_graph.json",
        mesh,
        require_unique_global_edges=False,
    )
    sparse = sparsify_structural_graph(
        mesh,
        completed_graph,
        PrefilterConfig(preserve_mandatory=preserve_mandatory),
    )
    write_sparsify_outputs(sparse, sparse_dir)
    sparse_graph = sparse["sparse_graph"]
    graph_path = sparse_dir / "sparsified_structural_graph.json"
    manifest: dict[str, object] = {
        "schema_version": "weak-layout.generated-structural-graph.v1",
        "source_policy": "fresh mesh plus raw F x 6 field; no pre-existing graph",
        "geometry_preset": geometry_preset,
        "arc_evidence_mode": arc_evidence_mode,
        "preserve_mandatory": preserve_mandatory,
        "alignment_penalties": list(alignment_penalties),
        "mesh": str(mesh_file),
        "mesh_sha256": mesh.sha256,
        "raw_field": str(field_file),
        "raw_field_sha256": sha256(field_file),
        "pd1": str((adapter_dir / "PD1.txt").resolve()),
        "pd2": str((adapter_dir / "PD2.txt").resolve()),
        "geometry_graph": str((geometry_dir / "geometry_structural_graph.json").resolve()),
        "complete_graph": str((complete_dir / "complete_structural_graph.json").resolve()),
        "sparse_graph": str(graph_path.resolve()),
        "geometry_arc_count": int(sparse_graph.get("geometry_arc_count", 0)),
        "field_arc_count": int(sparse_graph.get("field_arc_count", 0)),
        "sparse_arc_count": len(sparse_graph.get("arcs", [])),
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "generation_manifest.json", manifest)
    return manifest


def run_generated_pipeline(
    *,
    mesh_path: str | Path,
    raw_field_path: str | Path,
    output_dir: str | Path,
    miq_executable: str | Path,
    qex_executable: str | Path,
    geometry_preset: str = "permissive",
    field_mode: str = "original",
    fitting: bool = False,
    size_config: SizeFieldConfig | None = None,
    gsize_policy: AutoGSizePolicy | None = None,
    timeout_seconds: int = 7200,
    backend_singularities: str | Path | None = None,
    gate_profile: str = "moderate",
) -> dict[str, object]:
    """Run the current generated-graph, adaptive-size, auto-gsize pipeline."""

    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    output.mkdir(parents=True)
    started = time.perf_counter()
    generation = generate_structural_graph(
        mesh_path=mesh_path,
        raw_field_path=raw_field_path,
        output_dir=output / "structural_graph",
        geometry_preset=geometry_preset,
        backend_singularities=backend_singularities,
    )
    graph_path = Path(str(generation["sparse_graph"]))
    pd1_path = Path(str(generation["pd1"]))
    pd2_path = Path(str(generation["pd2"]))
    mesh = load_triangle_obj(mesh_path)
    config = size_config or SizeFieldConfig()

    def run_candidate(gsize: int, attempt_dir: Path) -> dict[str, object]:
        return run_pipeline(
            mesh_path=mesh_path,
            pd1_path=pd1_path,
            pd2_path=pd2_path,
            graph_path=graph_path,
            gsize=gsize,
            output_dir=attempt_dir,
            miq_executable=miq_executable,
            qex_executable=qex_executable,
            size_mode="full",
            constraint_mode="role-aware",
            field_mode=field_mode,
            fitting=fitting,
            size_config=config,
            timeout_seconds=timeout_seconds,
            gate_profile=gate_profile,
        )

    search = run_auto_gsize_search(
        face_count=mesh.face_count,
        output_dir=output / "gsize_search",
        run_candidate=run_candidate,
        policy=gsize_policy or AutoGSizePolicy(),
    )
    final: dict[str, Any] | None = None
    if search["chosen"] is not None:
        chosen = search["chosen"]
        attempt = Path(str(chosen["attempt_dir"]))
        fitted_quad = attempt / "fitting" / "quad_final.obj"
        source_quad = fitted_quad if fitted_quad.is_file() else attempt / "backend" / "quad.obj"
        final_dir = output / "final"
        final_dir.mkdir()
        shutil.copy2(source_quad, final_dir / "quad.obj")
        shutil.copy2(attempt / "result.json", final_dir / "result.json")
        final = {
            "gsize": int(chosen["gsize"]),
            "quad_count": int(chosen["quad_count"]),
            "source_attempt": str(attempt.resolve()),
            "source_quad": str(source_quad.resolve()),
            "quad": str((final_dir / "quad.obj").resolve()),
            "result": str((final_dir / "result.json").resolve()),
        }
        write_json(final_dir / "manifest.json", final)

    report = {
        "schema_version": "weak-layout.generated-adaptive-pipeline.v1",
        "success": bool(search["success"]),
        "input_policy": "mesh plus raw field; Structural Graph is regenerated",
        "structural_graph": generation,
        "adaptive_backend": {
            "miq_executable": str(Path(miq_executable).resolve(strict=True)),
            "qex_executable": str(Path(qex_executable).resolve(strict=True)),
            "size_mode": "full",
            "density_argument": "each attempt's size_field/face_density.txt",
            "constraint_mode": "role-aware",
            "gate_profile": gate_profile,
        },
        "gsize": {
            "mode": "automatic quality-gated search",
            "policy": asdict(gsize_policy or AutoGSizePolicy()),
            "report": str((output / "gsize_search" / "auto_gsize.json").resolve()),
            "chosen": search["chosen"],
        },
        "final": final,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "pipeline_report.json", report)
    return report


__all__ = [
    "GENERATED_GRAPH_PRESETS",
    "generate_structural_graph",
    "run_generated_pipeline",
]
