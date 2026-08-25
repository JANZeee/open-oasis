# P0 — H15 Train-Only VAE Compositing Barrier Audit

**Date:** 2026-08-25
**Protocol:** `state_spine_h15_vae_compositing_barrier_audit_20260825`
**Final interpretation:** **PARTIAL MECHANISM SIGNAL; NOT A DEPLOYABLE VISUAL IMPROVEMENT**

## Question

H15's reference-conditioned Visual Coupler was locally safe but visually weak.
This audit asks whether the seam is primarily caused by composing the frozen
reference and frozen OASIS result in a coarse VAE latent grid, rather than by
state routing, reference geometry, or DDIM interaction.

It is not a Coupler training run and it does not claim an improved world model.

## Locked scope and information boundary

- Exactly **36 accepted H15 Train-RQ pairs**: 3 real Minecraft scenes
  (dirt, oak log, stone) × lifecycle `v0/v1/v2` × four query yaw offsets.
- Every pair uses a same-lifecycle, causal, pure-yaw reference.
- OASIS and VAE remained frozen; the Visual Coupler was disabled and no
  checkpoint was written.
- A frozen paired DDIM10 baseline was regenerated for each pair. This required
  approximately 720 frozen OASIS denoising forwards, but did not change its
  weights or state contract.
- H12, Dev, and Test were not accessed.
- H15's existing source-spec builder validates Train RGB dimensions. Full
  Train query RGB was loaded only after all candidate frames were written, for
  descriptive Train-only scoring; it was not used as a model condition or
  VAE-encoded.

## Fixed comparisons

Let `B` be the final paired frozen-OASIS latent, `R` the version-matched
pure-yaw reference latent, and `M0` the current H15 fractional map alpha.

| Condition | Definition | Role |
| --- | --- | --- |
| Current token mix | `(1-M0) B + M0 R` | Current latent-composition proxy. |
| Mass-matched support transition | Same ingredients with one fixed latent-support confidence profile | Exploratory mask-shape control; not a new parameter sweep. |
| Raw pixel/VAE oracle | Decode `B` and `R`, composite them in RGB with the current map alpha, then frozen-VAE encode/decode | Nonlocal diagnostic upper bound, not deployable. |
| Relocalized map / lock oracle | Insert the raw-oracle latent only into the current map support or the H15 map-plus-one-token lock support | Tests whether the oracle's boundary behavior survives the legal local support. |

The main composition metric is a four-neighbour **cross-boundary gradient
error** against the intended reference/base RGB composite. This is reported
alongside pixel MAE and Train-query scene fidelity. The analytic State Spine
projection mask is a diagnostic ROI, not an independent instance segmentation.

## Result

| Quantity | Result | Meaning |
| --- | ---: | --- |
| Raw pixel/VAE oracle cross-boundary reduction vs current token mix | **19.93%** | A real frozen-codec/compositing signal exists. |
| Pairs with better raw-oracle cross-boundary error | **35 / 36 (97.22%)** | The direction is not driven by one selected pair. |
| Lock-relocalized cross-boundary reduction vs current mix | **17.90%** | Most of the boundary-gradient signal survives token relocalization. |
| Retained fraction of raw-oracle boundary gain | **89.81%** | The support is not the only reason the raw oracle looks smoother. |
| Raw-oracle far-outside decoded change vs frozen base | **0.01644** (~4.19/255) | Raw pixel re-encoding is materially nonlocal and violates H15 locality. |
| Lock-relocalized far-outside decoded change vs frozen base | **0.00356** (~0.91/255) | Localized token splice is much safer. |
| Lock-relocalized Train-query ROI change vs current mix | **−18.02%** | Despite better composite boundary gradients, it is substantially less faithful to the actual Minecraft query RGB. |
| Fixed support-transition cross-boundary change vs current mix | **−0.25%** | No evidence that this one mask-shape change resolves the problem. |

The raw oracle passes the *predeclared boundary-only diagnostic* threshold
(at least 10% average reduction in at least 75% of pairs). It does **not** pass
an actionable visual-improvement standard because its scene fidelity regresses
substantially. The relocalized variant preserves much of the boundary metric
gain but retains the same Train-query ROI problem.

## What this does and does not establish

### Supported by this audit

1. The current fractional latent composition can contribute to a local
   cross-boundary artifact: a different pixel-composition / frozen-VAE route
   gives a large and consistent boundary-gradient change on the H15 Train-RQ
   diagnostic.
2. A raw RGB-composite re-encoding route is nonlocal, so it cannot simply
   replace the State Spine–controlled local latent contract.
3. The H15 seam cannot be explained **only** by the coarse VAE composition:
   improving the synthetic composition gradient does not recover the true
   Minecraft query image. Reference/view geometry, visibility, and/or
   interaction with the frozen DDIM trajectory still dominate actual fidelity.
4. Repeating an H15-style loss, kernel, gate, or width sweep is not justified
   by this result.

### Not established

- That RGB compositing followed by re-encoding would improve a held-out H15
  Dev/Test endpoint or a continuous OASIS rollout.
- That a larger Visual Coupler would fix the observed issue.
- That the current analytic ROI mask accurately measures all object boundaries.
- That the raw oracle is a valid inference method; it is explicitly an
  un-deployable Train-only diagnostic.

## Next branch

The next smallest justified experiment is **not another Coupler retrain**.
It should test a geometry/visibility-aware reference router under the existing
frozen map-only sampler:

1. Split the authoritative projection into `known visible support`, a narrow
   `depth/visibility boundary`, and `unknown/disoccluded` pixels.
2. Transport only the first region; leave unknown pixels to frozen OASIS.
3. Test a single fixed denoising-time injection schedule against the existing
   every-step map on an unused development capture.
4. Only if that map-only routing test improves both lifecycle states without
   leakage should a new geometry-aware residual Coupler be trained.

This directly follows the present evidence: P0 shows that local
compositing/harmonization matters, but the failed Train-query fidelity means
the dominant unresolved problem is still the correctness of the reference
content and where it should be trusted.

## Artifacts

- Machine-readable results:
  `outputs/state_spine_h15_vae_compositing_barrier_audit_r1/report.json`
- Per-pair generated diagnostics:
  `outputs/state_spine_h15_vae_compositing_barrier_audit_r1/generated/`
- Visual contact sheet:
  `outputs/state_spine_h15_vae_compositing_barrier_audit_r1/p0_vae_compositing_contact.png`
- Reproducible audit driver:
  `run_state_spine_h15_vae_compositing_barrier_audit.py`
