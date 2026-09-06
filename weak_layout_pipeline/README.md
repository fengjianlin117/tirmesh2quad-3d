# Weak-Layout Adaptive Pipeline

This directory is an independent adaptive meshing implementation. Its current
entry point imports the repository's Structural Graph generator but does not
modify that module or the frozen legacy backend.

## Pipeline

```text
triangle OBJ + raw NeurCross F x 6 field
  -> current Structural Graph geometry extraction (permissive by default)
  -> field-arc completion and whole-arc sparsification
  -> strict field adapter / optional local reconciliation
  -> semantic arc roles
  -> area-budgeted scalar size field
  -> quality-gated automatic gsize search
  -> role-aware adaptive MIQ (face_density.txt is a required backend input)
  -> frozen QEx
  -> conservative surface-constrained fitting with rollback
  -> strict evaluation gates
```

The generated graph is evaluated by the complete density-aware backend. The
legacy uniform-MIQ Structural Graph selector is not used as a prerequisite,
because it cannot observe the adaptive size field.

The default constraint policy sends only `hard_feature` edges to MIQ.
`soft_structure` and `field_guide` affect size/field/fitting without becoming
rigid MIQ constraints. `--constraint-mode legacy-all-hard` is retained only for
equivalence and ablation experiments.

## Reproduce

From `/mnt/data2/trimesh2quad`:

```bash
export PYTHONPATH="$PWD"
bash weak_layout_pipeline/backend/build_backend.sh
bash weak_layout_pipeline/scripts/run_all.sh \
  research_runs/2026-09-05_weak_layout_adaptive_replay
```

## Current end-to-end entry point

Run one model from its mesh and raw `F x 6` field. Do not pass an existing graph
or a fixed gsize:

```bash
export PYTHONPATH="$PWD"
.venv/bin/python -m weak_layout_pipeline.pipeline.cli \
  --mesh data/model_tri_test.obj \
  --field /path/to/final_cross_field.txt \
  --geometry-preset permissive \
  --miq weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex backend/src/backend/full_miq/run_qex_from_miq \
  --out research_runs/my_generated_adaptive_run
```

The final mesh is published as `final/quad.obj`. The output also retains the
fresh geometry/complete/sparse graphs, every gsize attempt, its per-face
`size_field/face_density.txt`, exact backend argv, hashes, and quality gates.

Optional `--field-mode local-reconcile` and `--fit` apply reconciliation and
rollback-protected fitting to every evaluated candidate. A custom automatic
search policy can be supplied with `--gsize-policy policy.json`.

## Legacy fixed-input compatibility

The old explicit mode remains available for reproducing earlier experiments:

```bash
.venv/bin/python -m weak_layout_pipeline.pipeline.cli \
  --mesh data/model4_tri.obj \
  --pd1 research_runs/2026-09-04_structural_graph_v2_performance/after/pd/PD1.txt \
  --pd2 research_runs/2026-09-04_structural_graph_v2_performance/after/pd/PD2.txt \
  --graph research_runs/2026-09-04_structural_graph_v2_performance/final/selection/selected_structural_graph.json \
  --gsize 38 --size-mode full --constraint-mode role-aware \
  --miq weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex backend/src/backend/full_miq/run_qex_from_miq \
  --out /tmp/model4-weak-layout
```

This mode requires all of `--pd1`, `--pd2`, `--graph`, and `--gsize`. It is not
the default current workflow. Output paths must not already exist, so
experiments cannot silently overwrite evidence.

## Tests

```bash
PYTHONPATH="$PWD" .venv/bin/pytest -q weak_layout_pipeline/tests
```

The completed run, exact argv records, binary hashes, and reports are in
`/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive`.

The complete Chinese implementation and experiment report is available at
[`docs/EXPERIMENT_REPORT_ZH.md`](docs/EXPERIMENT_REPORT_ZH.md). It also records
the gsize/quad-count comparison caveat and the limits of the current Model4-only
validation.
