# Experiment Results

Run root: `/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive`

## Scope and provenance

The server's monorepo `.git` directory contains no `HEAD`; consequently the
requested `git status`, `git rev-parse HEAD`, and `git diff --stat` returned
128/128/129. Their stdout/stderr are retained in `baseline_hashes.json`.
Independent SHA-256 manifests covered all 299 baseline files before and after;
verification reports no added, missing, or changed baseline file.

Eight triangle meshes are present, but only Model4 currently has all four
required assets (mesh, PD1/PD2, selected graph, gsize). The all-model experiment
therefore has one eligible model. Its selected graph has 40 geometry arcs, all
mandatory hard features (109 unique edges); it contains no selected soft or
field-guide arc. Those two code paths are covered by deterministic tests but
cannot be claimed as real-data evidence from this snapshot.

## Uniform and synthetic checks

Uniform equivalence passed, including exact MIQ topology arrays and permutation-
equivalent QEx connectivity. The synthetic subdivided closed cube used rho 1 on
one region and rho 2 on another with a transition. Median output edge lengths
were 0.139171 and 0.115604 respectively; high/low ratio was 0.8307, confirming a
denser response.

## Model4 ablation

| Run | Description | Pass | Quads | Surface P95 / max (bbox) | Jacobian P05 | Size Spearman | Field mean deg |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 | role-aware uniform | yes | 1338 | 3.585e-4 / 3.718e-3 | 0.8247 | n/a | 7.332 |
| M1 | geometry-only | yes | 1329 | 4.157e-4 / 3.722e-3 | 0.8046 | 0.4118 | 7.571 |
| M2 | structure-only | yes | 1199 | 4.673e-4 / 2.968e-3 | 0.8113 | 0.7232 | 7.901 |
| M3 | field-only | yes | 1326 | 3.865e-4 / 3.659e-3 | 0.8177 | 0.4178 | 7.156 |
| M4 | full adaptive | yes | 1199 | 4.623e-4 / 2.958e-3 | 0.8107 | 0.6713 | 7.974 |
| M5 | M4 + local reconcile | yes | 1273 | 4.148e-4 / 2.416e-3 | 0.8464 | 0.7206 | 6.889 |
| M6 | M4 + safe fitting | yes (rollback) | 1199 | 4.623e-4 / 2.958e-3 | 0.8107 | 0.6713 | 7.974 |

All M0-M6 MIQ/QEx return codes are zero; each has zero near-zero UV faces,
zero orientation flips, 16 singularities, and closed/connected edge- and
vertex-manifold pure-quad topology. M5 reduced seam entries from 118 to 114.

Three parameter trials preceded freezing. Balanced and strong produced surface
max errors `1.208e-2` and `1.174e-2`, failing the `1e-2` gate. Mild produced
`2.958e-3` and was frozen as the global default; no model-specific tuning follows.

## All-model table

For the single eligible Model4: A0 legacy field-only failed the frozen surface
gates (P95 `2.996e-3`, max `1.272e-2`); A1 legacy all-hard, A2 role-aware
uniform, A3 full adaptive, and A4 full adaptive plus safe fitting passed. Thus
new-pipeline model success is 1/1 for A2, A3, and A4; configuration success is
4/5 when the deliberately retained failing legacy A0 is included.

M5 is the current best default execution mode because it passes all gates and
improves field error, Jacobian P05, surface max, and size response over M4.
Fitting remains opt-in and safe: the current candidate was rolled back because
alignment did not improve and maximum surface error increased.

## Binary and source hashes

| Artifact | SHA-256 |
|---|---|
| new `run_weak_layout_miq` | `8d3a7a84c4f6ddd509ee2ed7a5c72c9cbd8bb26466de81f3a4bab867162bd86c` |
| new backend C++ source | `a589a447950dce94300f879b8e2ad0ef72a567d1744b68b55e1ea834cb94a5b7` |
| frozen legacy MIQ | `8aaaebc980a04f14ac626eaadf0a0c5d76c3a8b50b0eea989078d73d6bd7e3b5` |
| frozen QEx | `e2dadc38d871d41ec964297ae980d345dd6a4a3e0099ea51b7e91877f098f25d` |

Detailed metrics are in `model4_ablation.csv`, `all_models.csv`, and
`all_results.json`; gate failures and exact reproduction locations are in
`failure_cases.md` and `commands.sh`.
