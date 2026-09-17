# Weak-Layout Joint Graph–Size Pipeline

The default workflow keeps the input cross field fixed and jointly chooses a
sparse, realizable structural skeleton and a constrained scalar size field.
Structural arcs are candidates for a weak layout; they need not form closed
patches or a complete layout.

## Default data flow

```text
triangle OBJ + fixed raw F x 6 field
  -> geometry and field whole-arc candidates
  -> per-arc geometry/persistence/field evidence
  -> mandatory-first initial whole-arc selection
  -> constrained log-density solve
  -> one size-realizability selection update
  -> final constrained log-density solve
  -> density-aware MIQ + frozen QEx exactly once
  -> at most one conservative conflicting-optional-arc fallback
  -> signed quality and category-specific evaluation gates
```

`geometry` and `field` identify evidence sources only. There are two selection
states: `mandatory` and `optional`. Every selected arc in either state is
written to the backend hard-edge file. Mandatory arcs are never deleted.

The default method does not call automatic gsize search, local field
reconciliation, fitting, the three-role classifier, or the legacy
`G+S+J+F` density formula.

## Run one model

From a checkout of `feature/weak-layout-adaptive-pipeline`:

```bash
export PYTHONPATH="$PWD"
.venv/bin/python -m weak_layout_pipeline.pipeline.cli \
  --mesh data/model_tri_test.obj \
  --field /path/to/final_cross_field.txt \
  --target-quads 320 \
  --miq weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex backend/src/backend/full_miq/run_qex_from_miq \
  --out research_runs/2026-09-06_model-tri-test_ours_<run-id>
```

Use `--gsize` instead of `--target-quads` when a backend resolution is already
fixed. Exactly one is required. The output directory must not exist.

The six numerical control groups are centralized in
`pipeline.joint.JointConfig`; the checked-in defaults are in
`configs/default.json`.

## Output contract

Every joint run records:

```text
config.json                 git_state.json
environment.json            input_manifest.json
commands.sh                 pipeline_report.json
arc_evidence.json           initial_selection.json
final_selection.json        size_field/{initial,final,...}/
backend/{primary,fallback}/ metrics.json
runtime.json                failures.json
visualizations/             summary.md
stdout.log                  stderr.log
```

The report contains evidence and mandatory reasons for every arc, both
selection passes, rejection reasons, integer capacities and residuals, the
size-field change, exact backend argv and hashes, backend call count, fallback
status, and categorized failures. Direct children of `research_runs/` are also
appended to `research_runs/EXPERIMENT_INDEX.csv`.

## Evaluation profiles

The evaluator has two named profiles:

- `moderate` is the default for research trials. It keeps topology, finite
  geometry, inversion, UV, and basic quality checks, while allowing coarse
  surface approximation and treating structural coverage as a diagnostic
  rather than a veto.
- `strict` retains the release thresholds for surface distance, planarity,
  field alignment, and structural coverage.

Every run records both its selected profile result and the strict result.
The CLI exposes the choice through `--gate-profile`.

## Frozen comparisons

`scripts/run_joint_experiments.py` runs without resolution search:

- B0: fixed field + uniform size + no graph;
- B1: fixed field + initial fixed graph + uniform size;
- B2: fixed field + initial fixed graph + constrained size;
- Ours: two-pass joint graph selection + constrained size.

```bash
.venv/bin/python -m weak_layout_pipeline.scripts.run_joint_experiments \
  --manifest /path/to/cases.json \
  --research-root /mnt/data2/trimesh2quad/research_runs \
  --miq /mnt/data2/trimesh2quad/weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex /mnt/data2/trimesh2quad/backend/src/backend/full_miq/run_qex_from_miq
```

Each case supplies `model`, `mesh`, `field`, and a list of explicit `targets`.
The suite writes same-resolution, nearest matched-count, Pareto,
retriangulation, field-arc, historical-arc, and negative-result records.

## Legacy and ablation paths

The earlier generated adaptive pipeline remains available only when explicitly
requested:

```bash
.venv/bin/python -m weak_layout_pipeline.pipeline.cli \
  --legacy-auto-gsize \
  --mesh data/model_tri_test.obj \
  --field /path/to/final_cross_field.txt \
  --miq weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex backend/src/backend/full_miq/run_qex_from_miq \
  --out research_runs/legacy_reproduction_<run-id>
```

The old fixed `--pd1 --pd2 --graph --gsize` form is also retained. Its role
classification, local reconcile, fitting, ablation size modes, automatic
gsize utilities, and old density defaults remain in their original modules.
The old density config was moved to `configs/legacy_adaptive.json`.

## Tests

```bash
PYTHONPATH="$PWD:$PWD/structural_graph" \
  .venv/bin/pytest -q weak_layout_pipeline/tests

.venv/bin/python structural_graph/tests/run_pytest.py structural_graph/tests -q
```
