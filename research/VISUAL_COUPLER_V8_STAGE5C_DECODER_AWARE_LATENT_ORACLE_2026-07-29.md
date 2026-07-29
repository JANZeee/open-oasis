# Visual Coupler v8 Stage 5C decoder-aware latent oracle lock

**Status:** locked before Stage-5C implementation or optimization
**Date:** 2026-07-29
**Parent result:** `NO_GO_V8_STAGE5B_FEATHERED_ORACLE`

## 1. Question

Stage 5B showed that deterministic feathering nearly removes the hard-support
penalty but still does not beat Sparse at the RGB boundary. The VAE encoder's
target latent is not guaranteed to be RGB-optimal after partial insertion.

Stage 5C asks:

> Does there exist a bounded local latent correction, found through the frozen
> VAE decoder, that improves both destroyed ROI and boundary while preserving
> the surrounding OASIS frame?

This is a per-sample non-deployable oracle. It does not train Visual Coupler or
modify OASIS/VAE.

## 2. Fixed parameterization

Starting from the Sparse final latent `z_sparse`, optimize an unconstrained
tensor `u`, initialized to zero:

```text
delta = 2.5 * tanh(u)
z = z_sparse + declared_support * delta
```

The support is the existing 18x32 nearest-neighbour expansion of the State
Spine object-plus-one-token support. Delta is exactly zero outside support and
has absolute magnitude at most 2.5.

The cached target latent is not used in the optimized path. It is used only to
reproduce the already locked Stage-5B feather diagnostic.

## 3. Fixed optimization

- optimizer: Adam;
- learning rate: 0.05;
- formal steps: 48;
- no weight decay;
- no gradient clipping unless a non-finite value occurs, which is a failure;
- VAE weights remain frozen but gradients flow through decode to `u`.

All RGB terms are means over their own region in `[0,1]` space:

```text
loss = ROI_L1_to_Minecraft
     + Boundary_L1_to_Minecraft
     + 0.25 * Outside_L1_to_sparse_RGB
     + 0.002 * mean(delta^2 inside support)
```

The outside term preserves the generated OASIS surroundings rather than
trying to reconstruct the full Minecraft frame from a local delta.

## 4. Smoke and formal sample set

First run one sample (`v7_t00_right_tick288`) for four steps. Smoke passes only
if:

- initial and final objectives are finite;
- every gradient is finite and the first gradient norm is positive;
- final objective is below initial objective;
- delta is zero outside support and bounded by 2.5;
- OASIS/VAE remain frozen and the v7 gate is zero.

If smoke passes, run the same 24 Train-only destroyed samples used by Stages
5A/5B:

- six Train scenes, right/left, ticks 288/318;
- DDIM10, sparse strength 0.85;
- seeds `2026072901` through `2026072924`;
- no Dev/Test access.

Report Sparse, the locked Stage-5B feather and the optimized decoder-aware
oracle. The feather rerun must reproduce Stage 5B within `1e-4`.

## 5. Preregistered formal gate

The decoder-aware oracle passes only if all checks hold:

1. ROI MAE improves at least 20% versus Sparse;
2. boundary MAE improves at least 5% versus Sparse;
3. it retains at least 75% of Stage-5B Feather's ROI gain;
4. boundary MAE improves at least 5% versus Feather;
5. at least four of six scenes improve both ROI and boundary versus Sparse;
6. macro outside-support MAE worsening is at most +2.0;
7. no scene outside-support worsening exceeds +5.0;
8. final objective is below initial objective for all 24 samples;
9. all values/gradients are finite, delta is bounded/local and Feather
   reproduces within `1e-4`.

If Stage 5C passes, it authorizes one minimal Train-only residual-head overfit
smoke whose target is the decoder-aware local correction. It does not
authorize Dev/Test or main training. If it fails, do not train the head; the
next mechanism must change support geometry or generation/decoder coupling.
