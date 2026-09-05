# Role-Aware Adaptive MIQ Backend

`run_weak_layout_miq` accepts:

```text
mesh.obj PD1.txt PD2.txt face_density.txt output_prefix gsize [hard_feature_edges.txt]
```

It follows the frozen backend's frame normalization, combing, mismatch,
singularity, and seam construction. Density does not participate in these
topological steps. Immediately after obtaining the combed frame it applies:

```cpp
X1c.row(face) *= density(face);
X2c.row(face) *= density(face);
```

libigl MIQ uses these vectors directly in the Poisson RHS, so this realizes the
spatial target gradient `g_f=g_global*rho_f` while preserving seamless and
integer constraints. Only `hard_feature` face-local edges are passed as
`hardFeatures` in the default role-aware mode.

QEx remains the frozen executable at
`/mnt/data2/trimesh2quad/backend/src/backend/full_miq/run_qex_from_miq`.
Every run stores argv, stdout, stderr, elapsed time, and SHA-256 of inputs and
binaries.

## Uniform proof

With Model4, rho exactly one, all 109 selected edges hard, and gsize 38:

- mismatch, seams, singularities, FUV: exactly equal;
- UV maximum absolute difference: `4.974e-14`;
- QEx geometry/connectivity: equal after vertex permutation, nearest vertex
  maximum distance `1.453e-12`;
- both outputs: 1,340 vertices, 1,338 pure quads, closed/connected/manifold,
  Euler characteristic 2.

The machine-readable proof is `uniform_equivalence.json` in the experiment root.

