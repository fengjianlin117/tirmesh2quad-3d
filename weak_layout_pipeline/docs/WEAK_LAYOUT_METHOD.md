# Weak-Layout Joint Method

## Fixed contracts

OBJ faces and raw `F x 6` field rows retain file order. The field adapter only
projects and normalizes the supplied field; the default method never optimizes
or locally reconciles it. The adaptive MIQ and QEx binaries are fixed inputs.

## Candidate evidence

Geometry extraction, singularity/separatrix completion, and whole-arc topology
prefiltering are reused. The v2 geometry API traces independent arcs before it
computes evidence. Each geometry arc receives length-weighted mean and P90
dihedral, sharp-length fraction, cross-preset persistence, primitive transition,
and normalized length. A patch-pair maximum angle is not used for mandatory
classification.

Field compatibility is the length-weighted fourfold tangent error

```text
min(angle(t,+/-PD1), angle(t,+/-PD2)) / 45 degrees.
```

There are only two selection states. User boundaries, open boundaries, and
sustained macroscopic cross-preset-stable sharp arcs are mandatory. Every other
geometry or field arc is optional. Source is evidence provenance, not a backend
role.

## Two deterministic selection passes

Optional utility is

```text
geometry quality
+ lambda_persistence * persistence
- lambda_field * normalized field error
- lambda_realizability * realizability error.
```

Selection is whole-arc and mandatory-first. It enforces unique structural mesh
edges, legal intersections, maximum structural degree, an edge budget, and a
cycle-rank budget. No selection pass calls MIQ.

The first pass omits size realizability. After the initial size solve, each arc
receives an integer-capacity residual and continuous-polyline corridor-conflict
evidence. The optional set is selected once more; then the final size field is
solved. All final mandatory and optional edges are exported to MIQ as hard
features.

MIQ/QEx is called once normally. If backend or strict evaluation fails, one
lowest-utility conflicting optional arc may be removed, the size field is
resolved, and MIQ/QEx may be called once more. There is no unbounded search.

## Evaluation

Scaled Jacobian uses a signed corner cross product relative to the nearest
source-surface normal, so inverted and concave corners are negative. Structural
distance is measured from samples on source arc segments to continuous output
quad-edge segments. Size fidelity compares each unique output edge length with
the target size of its nearest source face.

Failures are reported separately as topology, surface, UV, structure, field,
quality, MIQ, or QEx failures.

## Historical paths

`roles.py`, `adaptive.py`, `auto_gsize.py`, local reconciliation, fitting, and
the legacy fixed-input CLI remain available for reproducing earlier experiments.
They are not imported by the default joint algorithm.
