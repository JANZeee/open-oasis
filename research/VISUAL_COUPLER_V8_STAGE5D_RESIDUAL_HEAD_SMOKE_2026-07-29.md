# Visual Coupler v8 Stage 5D residual-head smoke lock

**Status:** locked before Stage-5D implementation or training
**Date:** 2026-07-29
**Parent result:** `PASS_V8_STAGE5C_DECODER_ORACLE`

## 1. Question

Stage 5C established that a bounded latent correction found through the frozen
VAE decoder can substantially improve both destroyed-object ROI and boundary.
It did not establish that a shared neural module can predict such a correction.

Stage 5D therefore asks one deliberately narrow question:

> Can a small, zero-gated local residual head overfit one Train-only destroyed
> view using the same decoder-aware RGB objective, while remaining exactly
> neutral when its gate or State Spine support is zero?

This is a learnability smoke test, not a generalization, Dev-selection or main
training result.

## 2. Single algorithm variable

Add one residual head which reads only:

- the Sparse final OASIS/VAE latent;
- the declared State Spine support mask.

The head consists of a 3x3 input convolution, a depthwise 3x3 context
convolution and a 1x1 output convolution. Its correction is:

```text
delta = 2.5 * tanh(gate) * tanh(head(z_sparse, support)) * support
z_out = z_sparse + delta
```

The gate starts at exactly zero. The support multiplication is the final
operation. The module receives no Minecraft target RGB, target latent, scene ID
or oracle delta at inference. OASIS, VAE and the existing v7 Visual Coupler stay
frozen, with the v7 gate held at zero.

## 3. Fixed smoke budget

- Train-only pair: `v7_t00_right_tick288`;
- OASIS rollout seed: `2026072901`;
- sampler: DDIM10, Sparse reference strength 0.85;
- residual width: 32 channels;
- optimizer: Adam, learning rate 0.02, no weight decay;
- updates: 96;
- no gradient clipping unless a non-finite gradient occurs, which is failure;
- RGB objective and weights: identical to Stage 5C;
- no Dev or sealed Test access.

## 4. Preregistered pass gate

The smoke passes only if every check holds:

1. learned ROI MAE improves at least 25% versus Sparse;
2. learned boundary MAE improves at least 10% versus Sparse;
3. learned ROI and boundary gains each retain at least 35% of the corresponding
   Stage-5C per-sample oracle gain;
4. outside-support MAE worsening versus Sparse is at most +1.0;
5. the final training objective is at least 20% below the initial objective;
6. the first trainable gradient is positive and all values remain finite;
7. correction is exactly zero outside support and has absolute magnitude at
   most 2.5;
8. before training, zero gate and zero support are bitwise neutral;
9. OASIS/VAE/v7 remain frozen and the v7 gate remains zero;
10. residual-head parameters plus v7 Visual Coupler parameters remain below
    one million.

If Stage 5D passes, it authorizes a separately locked, small multi-sample
Train-only experiment. It does not authorize Dev/Test or a main result. If it
fails, stop before scaling training and inspect whether the head lacks useful
conditioning or capacity.
