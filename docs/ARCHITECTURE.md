# Architecture

## Dependency direction

```text
neurcross (field producer; can run independently)

structural_graph/core
  -> geometry, field
  -> workflows
  -> evaluation, experiments

weak_layout_pipeline/direction_field, structural_lines, size_field
  -> weak_layout_pipeline/pipeline
  -> weak_layout_pipeline/backend
  -> external MIQ/QEx executables
```

Dependencies point toward contracts and numerical kernels, never back from a
lower layer into an experiment script. The current joint orchestrator may use
Structural Graph, but Structural Graph must not import the weak-layout package.

## Production stages

1. `neurcross/` produces one `F x 6` field row per input triangle.
2. `structural_graph.geometry` extracts geometry arcs and their evidence.
3. `structural_graph.field` validates the field and completes field arcs.
4. `structural_graph.workflows.sparsify` emits a candidate graph; it does not
   decide the final weak layout.
5. `weak_layout_pipeline.structural_lines` computes per-arc evidence and selects
   mandatory/optional whole arcs.
6. `weak_layout_pipeline.size_field` solves bounded, budgeted log density.
7. `weak_layout_pipeline.pipeline.joint` coordinates the two graph-size passes.
8. `weak_layout_pipeline.pipeline.attempts` owns one MIQ/QEx/evaluation attempt.
9. `weak_layout_pipeline.pipeline.reporting` owns reproducibility metadata and
   index updates, not algorithm decisions.

## Public interfaces

- `weak_layout_pipeline.pipeline.cli`: production joint CLI;
- `weak_layout_pipeline.pipeline.joint.run_joint_pipeline`: Python API;
- `structural_pipeline` CLI: Structural Graph stages and diagnostics;
- `backend/scripts/run_backend.sh`: frozen backend wrapper.

Files or functions prefixed with `_` are implementation details. Compatibility
aliases may remain for frozen experiment scripts, but new code should import the
named public functions from their owning module.

## Data contracts

- Mesh input: triangle OBJ with stable face order.
- Field input: finite `F x 6` text matching that face order.
- Graph input: whole arcs with explicit mesh vertices and edges.
- Size input to MIQ: one positive density value per input face.
- Experiment output: a newly created immutable directory with hashes, commands,
  logs, intermediate selections/size fields, metrics, and `final/quad.obj`.

Generated data is not source code. It belongs in external `data/`,
`research_runs/`, or another explicitly configured artifact root.

## Legacy boundary

Automatic gsize search, three-role hard/soft/guide classification, local field
reconciliation, fitting, and single-signal size ablations remain only for
reproduction. They must be selected explicitly and must not leak back into the
default joint path.
