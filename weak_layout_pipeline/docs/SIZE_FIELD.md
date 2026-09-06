# Constrained Scalar Size Field

The default solver stores

```text
u_f = log(rho_f)
h_f = h0 * exp(-u_f)
```

and minimizes an area-weighted geometry base, dual-face smoothness, and
selected-arc integer-capacity residuals:

```text
sum_f A_f (u_f-u_geo,f)^2
+ lambda_s sum_(f,g) w_fg (u_f-u_g)^2
+ lambda_i sum_a dist(integral_a exp(u)/h0 ds, positive integers)^2.
```

`u_geo` is a mild area-centered normal-variation estimate. If its robust
dynamic range is unreliable, the solver records that fact and uses a uniform
base. It does not use the input triangle edge length as a local target-size
signal. Direction-field inconsistency is handled by arc utility, not hidden by
local refinement.

Five fixed iterations freeze each arc's nearest positive integer capacity,
linearize the exponential capacity, solve one sparse quadratic system, and
project to:

```text
sum_f A_f exp(2 u_f) = sum_f A_f
rho_min <= exp(u_f) <= rho_max
exp(abs(u_f-u_g)) <= neighbor_ratio.
```

Close disjoint selected arcs add a two-cell minimum corridor-capacity target.
If the fixed budget cannot realize the corridor, the second selection pass
rejects the lower-utility optional arc. Density is never increased without the
global budget constraint.

The current six control groups are:

| Control | Default |
|---|---:|
| persistence weight | 0.35 |
| field-error weight | 0.75 |
| realizability weight | 0.85 |
| smoothness weight | 0.25 |
| integer-capacity weight | 1.25 |
| density constraints `(min,max,neighbor)` | `(0.55,1.80,1.35)` |

Each solve writes exact budget/bound/gradation diagnostics, per-iteration
capacity changes, per-arc final target integers and residuals, face values, and
a PLY visualization. `adaptive.py` and `configs/legacy_adaptive.json` retain the
old `G+S+J+F` formula solely for historical reproduction.
