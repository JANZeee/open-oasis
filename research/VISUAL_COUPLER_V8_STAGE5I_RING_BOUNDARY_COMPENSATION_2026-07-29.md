# Visual Coupler v8 Stage 5I ring-local boundary compensation lock

**Status:** locked before Stage-5I implementation or optimization
**Date:** 2026-07-29
**Parent:** Stage 5H materially restores texture but fails its boundary gate and
leaves a faint vertical seam

## 1. Question

Stage 5H proves that current-OASIS texture is a useful fill target. Its core
result should not be discarded. Stage 5I asks:

> Can a second decoder-aware correction, restricted to the two-token ring
> around the object core, improve seam continuity without smoothing or changing
> the restored ROI texture?

## 2. Fixed two-stage mechanism

1. Reproduce Stage 5H exactly: 48-step context-texture fill inside declared
   support.
2. Freeze that latent and RGB result.
3. Build a two-token ring from the binary object latent mask using a 5x5
   dilation, subtract the core and intersect declared support.
4. Optimize a second correction only on that ring:

```text
seam_delta = 1.0 * tanh(u_seam) * two_token_ring
z_final = stopgrad(z_stage5h) + seam_delta
```

The second-stage objective is:

```text
1.0 * ROI_L1_to_frozen_Stage5H_RGB
+ 1.0 * Boundary_L1_to_context_texture_target
+ 1.0 * Gap_L1_to_Sparse
+ 0.25 * Outside_L1_to_Sparse
+ 0.002 * seam_delta_L2
```

## 3. Fixed execution

- same Stage-5H Train pair, seed, texture source and feather;
- Stage 5H reproduction: Adam 0.05, 48 steps;
- seam stage: Adam 0.05, 48 steps, maximum magnitude 1.0;
- ring expected from the audited pair: 64 latent cells;
- OASIS, VAE and v7 frozen; v7 gate zero;
- no Dev or sealed Test access.

## 4. Pass gate

Stage 5I passes numerically only if:

1. reproduced Stage-5H ROI, boundary, gap, outside and full-support metrics
   match the recorded report within `1e-4`;
2. seam-stage boundary MAE to texture target improves at least 15% versus
   reproduced Stage 5H;
3. ROI MAE to texture target worsens by at most +0.20;
4. final ROI remains closer to raw destroyed GT than intact RGB;
5. final texture total variation retains at least 95% of reproduced Stage 5H;
6. gap change from Sparse is at most 2.0 and outside change at most 1.0;
7. ring has exactly 64 cells, seam delta is exactly zero outside it and bounded
   by 1.0;
8. both objectives decrease, values/gradients remain finite and all frozen
   boundaries hold.

Numerical PASS still requires visual confirmation that the faint seam is
weaker without restoring the large rectangle. Failure does not authorize loss
weight or ring-radius tuning after seeing the result.
