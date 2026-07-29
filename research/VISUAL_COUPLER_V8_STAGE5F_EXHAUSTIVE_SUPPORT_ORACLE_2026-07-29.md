# Visual Coupler v8 Stage 5F exhaustive-support oracle lock

**Status:** locked before Stage-5F implementation or optimization
**Date:** 2026-07-29
**Parent result:** `PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION` with a mandatory
post-result support-gap limitation

## 1. Problem

The Stage-5C oracle and Stage-5E distilled head leave a visible rectangular
tone/texture patch. A 24-sample read-only audit showed that the old ROI,
40-pixel boundary and outside regions omit `23.14%`–`35.66%` of declared
support (`32.99%` mean). The omitted region is the visible patch location.

Stage 5F asks:

> Can an exhaustive, non-overlapping RGB objective remove the object while
> preserving the remaining OASIS support interior and the frame outside it?

This remains a non-deployable Train-only per-sample oracle. It does not train a
Visual Coupler.

## 2. Single algorithm variable

Retain the Stage-5C bounded decoder-aware latent optimization but partition the
image exhaustively:

1. `roi`: destroyed Minecraft RGB target;
2. `boundary`: destroyed Minecraft RGB target;
3. `support_gap = support - roi - boundary`: preserve Sparse OASIS RGB;
4. `outside = image - support`: preserve Sparse OASIS RGB.

The objective is fixed as:

```text
loss = 1.0 * ROI_L1_to_Minecraft
     + 1.0 * Boundary_L1_to_Minecraft
     + 1.0 * SupportGap_L1_to_Sparse
     + 0.25 * Outside_L1_to_Sparse
     + 0.002 * mean(delta^2 inside support)
```

All regions are non-empty, mutually exclusive and cover every pixel. The
latent parameterization remains:

```text
delta = 2.5 * tanh(u)
z_out = z_sparse + declared_support * delta
```

## 3. Fixed execution

- first smoke pair: `v7_t00_right_tick288`, seed `2026072901`;
- if smoke passes, formal set: the same 24 Train-only views and seeds used by
  Stage 5C;
- Adam, learning rate 0.05, 48 steps, no weight decay;
- DDIM10, Sparse strength 0.85;
- OASIS and VAE frozen; v7 installed but frozen and gate zero;
- no Dev or sealed Test access.

## 4. Smoke gate

The single-pair smoke passes only if all checks hold:

1. ROI MAE improves at least 50% versus Sparse;
2. boundary MAE improves at least 30% versus Sparse;
3. full-support target MAE improves at least 20% versus Sparse;
4. support-gap target MAE worsens by at most +1.0 versus Sparse;
5. support-gap change from Sparse RGB is at most 2.0 MAE;
6. outside target MAE worsens by at most +1.0 versus Sparse;
7. objective decreases, gradients/values remain finite, delta is local and
   bounded, and all four regions form an exhaustive partition;
8. OASIS/VAE/v7 remain frozen and v7 gate remains zero.

## 5. Formal 24-sample gate

If smoke passes, the formal oracle passes only if:

1. macro ROI improves at least 50% versus Sparse;
2. macro boundary improves at least 30% versus Sparse;
3. macro full-support target MAE improves at least 20% versus Sparse;
4. macro support-gap target worsening is at most +1.0 and no scene exceeds
   +3.0;
5. macro support-gap change from Sparse is at most 2.0;
6. macro outside target worsening is at most +1.0 and no scene exceeds +3.0;
7. at least five of six scenes improve ROI, boundary and full-support target
   MAE while keeping support-gap worsening at most +1.0;
8. all 24 objectives decrease; all gradients/values are finite; every delta is
   exactly zero outside support and bounded by 2.5;
9. OASIS/VAE/v7 remain frozen, v7 gate is zero and Test remains sealed.

Passing authorizes a separately locked multi-sample delta-distillation study.
Failing blocks distillation of the current oracle targets; thresholds and loss
weights must not be changed after observing the result.
