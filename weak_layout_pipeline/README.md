# Weak-Layout Adaptive Pipeline

This directory is an independent research implementation. It does not import or
modify `neurcross/`, `structural_graph/`, or `backend/`.

## Pipeline

```text
triangle OBJ + NeurCross PD1/PD2 + selected_structural_graph.json
  -> direction-field audit / optional local reconciliation
  -> semantic arc roles
  -> area-budgeted scalar size field
  -> role-aware adaptive MIQ
  -> frozen QEx
  -> conservative surface-constrained fitting with rollback
  -> strict evaluation gates
```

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

Run one model:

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

`--field-mode local-reconcile` enables the narrow-band fourfold complex solve;
`--fit` enables fitting and automatic rollback. Output paths must not already
exist, so experiments cannot silently overwrite evidence.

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
