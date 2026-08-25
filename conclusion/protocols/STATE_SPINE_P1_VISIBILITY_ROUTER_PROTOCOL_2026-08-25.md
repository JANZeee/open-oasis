# P1 — Conservative Voxel-Correspondence Router

**Date:** 2026-08-25
**Status before Dev generation:** Train-only preflight passed; Dev result not yet read.

## Question

Can a geometry-derived *binary* reference-routing mask reduce the destroyed-state
seam of the existing version-matched map route, without letting reference
content leak beyond the locally locked latent support?

This is a routing experiment, not a Visual Coupler experiment. OASIS and VAE
remain frozen; no parameters are trained or changed.

## Fixed mechanism

For each query, retain the existing H15 pure-yaw-warped, lifecycle-version
matched reference latent. Replace only the map support with a conservative
binary token gate. A token is eligible only when its fixed 4x4 sub-token rays:

1. intersect the authoritative counterfactual target AABB;
2. resolve, after that AABB, to a mapped query-side visible surface (or to the
   present target cell); and
3. reproject to a matching first-hit voxel in the selected **source**
   surface-ROI label.

The gate requires at least four aperture samples and at least 75% agreement.
Partial tokens are rejected rather than fractionally blended. The existing
fractional H15 map alpha is retained *inside* accepted whole tokens only.

The source hit is projected from its ray/voxel-surface entrance point, not the
voxel centre. This correction was selected on H15 Train-RQ only after the
first centre-point implementation falsely rejected clean near-ground support.

## Conditions

All use the same frozen OASIS/VAE, DDIM10, prompt, State Spine action/state,
version-matched source, source-query yaw selector, epsilon, diffusion seed,
and two-stream outside lock.

| Condition | Difference |
|---|---|
| `frozen_oasis` | No map condition. |
| `current_binary_surface_map` | Recomputed H15 current version-matched map-only route. |
| `uniform_mass_attenuation` | Current map spatial support retained, with total alpha mass matched to P1. |
| `voxel_correspondence_router` | The fixed conservative binary token gate above. |
| `zero_map` | Same queue/path with a zero map; must be bitwise equal to frozen OASIS. |

No Visual Coupler, clean-x0 replacement, recursive bank write, generated-frame
memory, target RGB input, training, or mask/strength sweep is permitted.

## Data and information boundary

The one existing H15 Dev-R/Dev-E pair is a **reused development diagnostic**,
not a sealed test. It provides 12 fixed endpoints: lifecycle version
`v0/v1/v2` × evaluation yaw `-9/-3/+3/+9` degrees, with three fixed diffusion
seeds.

During generation, the program may read Dev-R RGB and sidecars, plus Dev-E
State Spine camera/action metadata and analytic projection. It may not open or
encode Dev-E RGB, use Dev-E sidecars/surface labels, or choose a configuration
after looking at Dev-E output. Every condition and seed must be written before
the separate scoring stage opens Dev-E RGB.

## Train-only preflight result

The final frozen router was preflighted on all 36 H15 Train-RQ pairs:

| Lifecycle | Mean trusted tokens | Range | Mean sample correspondence |
|---|---:|---:|---:|
| intact v0 | 18.50 | 14–23 | 98.2% |
| destroyed v1 | 17.00 | 12–20 | 91.3% |
| placed v2 | 18.50 | 14–23 | 98.2% |

This preflight reads no Dev/Test data and writes no checkpoint.

## Metrics and decision gate

Metrics are projection-defined RGB diagnostics: target ROI MAE, 0–5 px inner
boundary MAE, outer rings, far-outside paired change, p95/affected fraction,
support mass, and exact latent outside-lock equality. Seed-average first, then
evaluate the four yaw endpoints; seeds are not treated as independent scenes.

P1 may justify a future geometry-conditioned Coupler only when all apply:

1. `v1` inner-boundary MAE improves by **at least 5%** over
   `current_binary_surface_map` in at least **3/4** yaw endpoints;
2. `v0` and `v2` ROI and inner-boundary MAE are each no worse than **2%**;
3. far-outside paired change is at most **1/255** and every DDIM step is
   bitwise equal outside the locked latent support; and
4. `zero_map` is RGB- and latent-bitwise neutral.

A smaller directional effect is recorded as weak diagnostic evidence, not a
training GO. Any locality/control failure is a NO-GO.

## Scope statement

Even if it passes, P1 supports only fixed-scene, version-matched,
reference-conditioned **endpoint** routing at small yaw offsets. It does not
demonstrate learned 3-D memory, off-screen persistence, continuous rollout,
or broad scene generalization.
