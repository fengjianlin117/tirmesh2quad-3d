# Weak-Layout Method

## Contracts and frozen inputs

OBJ faces are read in file order. Indexed PD files must contain every face id
exactly once in the same order. Each direction is checked for finite, nonzero
values, projected into its triangle tangent plane, normalized, and completed to
an orthonormal frame. The selected graph is consumed as-is; no graph extraction
or reselection occurs.

Every semantic arc preserves its id, source, ordered vertices and mesh edges,
endpoints/closure when present, confidence, constraint/evidence, and incident
faces. Geometry arcs carrying mandatory, sharp, or hard evidence become
`hard_feature`; other geometry arcs become `soft_structure`; field-derived arcs
become `field_guide`.

## Graph-field compatibility

For each structural edge tangent and each incident face the implementation
measures

```text
min(angle(t,+/-PD1), angle(t,+/-PD2)) in [0,45] degrees.
```

Reports contain weighted mean, median, P95, maximum, preferred branch, branch
consistency, low-alignment length/fraction, source, confidence, and per-face
errors. Model4's mean of arc means is 12.400 degrees.

## Optional local reconciliation

In a two-ring structural band, directions are represented by `z=exp(i*4*theta)`.
A sparse complex system combines observation fidelity, face-adjacency transport,
and graph-tangent targets. Solutions are normalized back to the unit circle and
converted to tangent frames. Faces outside the band are byte-preserved.

For Model4, 338 faces (198 seed faces) were eligible. Mean/P95/max changes were
3.167/13.146/25.571 degrees. Backend diagnostics provide the before/after
topological audit: singularities stayed at 16, seam entries changed 118 to 114,
and no UV orientation flips were introduced in the final frozen-default run.

## Fitting and rollback

Quad-edge chains are matched to hard/soft arcs with spatial, tangent, and length
costs. High-cost or disconnected matches are skipped. Each conservative update
combines structural targets, cross-field direction targets, local `h(x)` edge
length targets, best-fit quad planes, and umbrella smoothing. Every iteration is
projected back to the input triangle surface.

The candidate is accepted only if topology remains valid, surface error does not
regress, scaled Jacobian and planarity stay safe, and structural alignment
improves. Model4 matched 38/40 arcs; the candidate did not improve structural
alignment and increased maximum surface error, so rollback correctly published
`quad_pre_fit.obj` as `quad_final.obj`.

