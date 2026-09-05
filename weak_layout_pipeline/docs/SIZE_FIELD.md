# Adaptive Scalar Size Field

The field stores one positive target size `h_f` and density `rho_f=h0/h_f` per
input face. `rho>1` is denser and `rho<1` is coarser.

`h0` is the robust median edge length of the valid uniform quad mesh for the
same model/gsize. If absent, the explicit fallback is
`sqrt(surface_area/target_quad_count)`.

The raw log density is

```text
s_raw = alpha_G G + alpha_S S + alpha_J J + alpha_F F + s_spacing
rho_raw = exp(s_raw)
```

`G` combines normal variation, dihedral angle, a curvature proxy, and inverse
local edge scale. `S` combines face-dual geodesic distance to all three roles,
junction/arc density, and distinct-semantic-arc spacing. If two distinct arcs
have local spacing `w`, `s_spacing` enforces the soft cap `h <= w/m`. `F`
combines transported fourfold variation, fast variation, per-face graph-field
error, and face-dual distance to audited singularities.

The sparse smoother solves

```text
min_s sum_f A_f (s_f-s_raw_f)^2
    + lambda sum_(f,g) w_fg (s_f-s_g)^2.
```

Log-space pair projection enforces neighbor ratio limits. A monotone bisection
shift then satisfies the clamped area budget exactly:

```text
sum_f A_f rho_f^2 = sum_f A_f.
```

Frozen defaults, selected before the all-model pass, are:

| Parameter | Value |
|---|---:|
| alpha_G / alpha_S / alpha_J / alpha_F | 0.45 / 0.55 / 0.35 / 0.30 |
| smoothing lambda | 0.30 |
| rho min / max | 0.55 / 1.80 |
| maximum neighbor ratio | 1.35 |
| hard / soft / guide decay (bbox) | 0.06 / 0.10 / 0.14 |
| minimum layers between distinct arcs | 3 |

Model4 used `h0=0.0795434491`, with budget ratio 1.0. The final density range
and realized neighbor ratio are recorded in each `size_field.json`.

