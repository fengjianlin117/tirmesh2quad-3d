# Structural-Line Gain Experiment

This experiment measures whether the repository's automatically generated
whole-arc candidates improve an MIQ/QEx result after being admitted to the
backend.

It keeps the following controls fixed:

- input direction field;
- backend `gsize`;
- QEx planarization settings;
- random seed and deterministic candidate sampling;
- CPU-only execution with one OpenMP/BLAS thread per trial.

The driver:

1. reuses `generate_structural_graph()` for geometry/field arc extraction and
   whole-arc merge;
2. preserves the complete candidate pool, the topology prefilter, the static
   whole-arc selection, and the existing forward-batch MIQ selection;
3. samples at most 20 valid candidates before looking at backend gain;
4. runs the empty baseline, the three legacy bundles, every sampled single arc,
   and a fixed-order admission comparison that cannot use measured benefit;
5. stores every constraint set, exact command, MIQ/QEx logs, result mesh,
   legality checks, global double-sampled surface distances, per-candidate
   fixed-region distances, and runtime;
6. builds aggregate CSV, JSONL, plots, and `summary.md`.

Run:

```bash
PYTHONPATH="$PWD:$PWD/structural_graph" \
python3 -m weak_layout_pipeline.scripts.run_structural_line_gain \
  --data-root /path/to/test-data \
  --out /path/to/new/result-directory \
  --miq backend/src/backend/full_miq/run_miq_from_field_full \
  --qex /path/to/run_qex_from_miq
```

Rebuild only the aggregate report from immutable per-case records:

```bash
PYTHONPATH="$PWD:$PWD/structural_graph" \
python3 -m weak_layout_pipeline.scripts.run_structural_line_gain \
  --out /path/to/existing/result-directory \
  --miq backend/src/backend/full_miq/run_miq_from_field_full \
  --qex /path/to/run_qex_from_miq \
  --summarize-only
```

`backend_acceptable` means that MIQ/QEx exited normally, every requested mesh
edge resolved to the expected face-local constraints, and the output passed
closed manifold pure-quad and non-inverted-corner checks. The repository's
stricter surface, UV, structure, and quality gates remain recorded separately.
Measured benefit is always reported separately from acceptance.
