# Visual Coupler v8 Stage 5B feathered-support oracle lock

**Status:** locked before Stage-5B implementation or rollout
**Date:** 2026-07-29
**Parent result:** `NO_GO_V8_STAGE5A_FEASIBILITY`

## 1. Question

Stage 5A showed that hard target-latent replacement removes the target core
but worsens the 40-pixel boundary. Stage 5B changes exactly one mechanism:

> Replace the binary support write with a deterministic two-latent-cell
> feather while keeping the sample set, target latent, OASIS path, seeds and
> metrics fixed.

This is still a non-deployable Train-only target-latent oracle. It does not
train or evaluate a Visual Coupler.

## 2. Fixed alpha profile

Let `m` be the existing fractional 18x32 State Spine latent mask. Construct
two one-cell max-pool dilations `d1` and `d2`. The feather alpha is:

```text
alpha = m + (2/3) * clamp(d1 - m) + (1/3) * clamp(d2 - d1)
alpha = clamp(alpha, 0, 1) * declared_support
```

The corrected latent is:

```text
z_feather = z_sparse + alpha * (z_target - z_sparse)
```

No radius, coefficient, loss or threshold may be tuned after viewing results.

## 3. Fixed study

- exactly the same 24 destroyed Train samples as Stage 5A;
- `v7_t00`--`v7_t05`, right/left, ticks 288/318;
- DDIM10, sparse strength 0.85;
- seeds `2026072901` through `2026072924`;
- frozen OASIS/VAE and zero v7 gate;
- no optimizer update;
- no Dev/Test access.

Report Sparse, Stage-5A hard support and Feather under identical execution.
The rerun hard-support macro metrics must reproduce Stage 5A within `1e-4`.

## 4. Preregistered gate

Feather passes only if all checks hold:

1. ROI MAE improves at least 20% versus Sparse;
2. boundary MAE improves at least 3% versus Sparse;
3. Feather retains at least 75% of the Stage-5A hard-support ROI gain;
4. Feather boundary MAE improves at least 5% versus Hard support;
5. at least four of six scenes improve both ROI and boundary versus Sparse;
6. macro outside-support worsening is at most +2.0;
7. no scene outside-support worsening exceeds +5.0;
8. all values are finite and the hard-support reproducibility check passes.

If Stage 5B passes, it authorizes implementation of one minimal Train-only
zero-gated residual-head overfit smoke. It does not authorize Dev/Test or a
main training run. If it fails, do not train the residual head; revisit the
blend domain or VAE boundary mechanism under a new protocol.
