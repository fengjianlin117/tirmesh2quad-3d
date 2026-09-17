# Evaluation and Gate Inventory

This document separates hard validity checks from quality objectives.  The
default research profile is `moderate`; `strict` is retained for final release
comparisons.

## Backend execution

Hard checks:

- MIQ exits with status zero;
- QEx exits with status zero;
- every requested structural edge exists in the input mesh and is passed to
  MIQ as the expected face-local hard feature;
- the result mesh can be parsed and is finite.

## MIQ UV compatibility

The existing forward selector uses:

- near-zero UV thresholds from `(1e-6, 1e-5, 1e-4)`, currently `1e-5`;
- no newly introduced zero-area UV faces relative to the reference when
  comparing MIQ-only candidates;
- no UV orientation flips;
- a soft call budget of `15` and a hard warning threshold of `20`.

These checks describe MIQ compatibility, not final quad quality.

## Topology and hard geometry validity

The following are hard checks in the production evaluator:

- an all-quadrilateral output;
- one connected surface component;
- closed boundary for the current closed-input workflow;
- manifold edges and vertices;
- no repeated, duplicate, degenerate, or self-intersecting faces;
- robust signed scaled Jacobian minimum greater than zero;
- exact structural constraints applied to the expected mesh edges.

`validity` in the evaluation report is deliberately independent from the
quality thresholds below.

## Surface approximation

Distances are normalized by the input bounding-box diagonal and measured in
both directions.

| Profile | Symmetric P95 | Symmetric max |
|---|---:|---:|
| `strict` | `1e-3` | `1e-2` |
| `moderate` | `2e-2` | `5e-2` |

The strict thresholds are release-level targets.  They are not suitable as
universal backend-validity checks for coarse outputs: all three current empty
baselines exceed the strict P95.

## Quad quality

| Profile | SJ min | SJ P05 | Planarity P95 |
|---|---:|---:|---:|
| `strict` | `> 0` | `>= 0.25` | `<= 0.15` |
| `moderate` | `> 0` | `>= 0.20` | `<= 0.35` |

Planarity is the maximum vertex distance to the centroid-aligned Newell plane,
divided by the quad mean edge length.  SJ is the robust signed corner
Jacobian, using the intrinsic quad orientation and nearby source normals.

## Field alignment

| Profile | Mean quad-edge field error |
|---|---:|
| `strict` | `<= 15 degrees` |
| `moderate` | `<= 25 degrees` |

## Structural coverage

The old evaluator required every structural role to have at least `90%` of its
sampled points within `h0` of an output quad edge.  That is an optimization
objective, not a geometric-validity condition.

- `strict`: enforce coverage `>= 0.90`;
- `moderate`: report coverage but do not use it as a veto.

## Structural candidate generation and selection

Current topology-prefilter defaults:

- preset support `>= 2`;
- field confidence `>= 0.50`;
- single-edge field confidence `>= 0.75`;
- micro-patch suppression at `<= 2` faces or `<= 0.5%` area;
- structural vertex degree `<= 3`;
- structural edge fraction `<= 18%`;
- minimum edge budget `32`;
- cycle-rank fraction `<= 5%`;
- minimum component size `3` edges.

The static whole-arc selector additionally uses:

- structural vertex degree `<= 4`;
- edge fraction `<= 18%`;
- cycle fraction `<= 2.5%`;
- positive whole-arc utility.

These are candidate-budget controls, not final mesh-quality gates.

## Gain experiment

- Quad-count confounding threshold: absolute change `> 5%`.
- Practical error-change threshold: `1%` of the relevant reference scale.
- Candidate-local evaluation radius: `1.5 * h0`.
- Backend timeout: `30 seconds` in the current restart.
- Baseline repeats: `3`.

## Automatic gsize search

The default search now uses the moderate research thresholds:

- SJ P05 `>= 0.20`;
- planarity P95 `<= 0.35`;
- field mean error `<= 25 degrees`;
- structural coverage `>= 0.75`.
