# Visual Coupler v8 Stage 5E oracle-delta distillation lock

**Status:** locked before Stage-5E implementation or training
**Date:** 2026-07-29
**Parent results:** `PASS_V8_STAGE5C_DECODER_ORACLE`,
`NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE`

## 1. Question

Stage 5D showed that a 5,777-parameter local residual head can overfit one
Train view and recover most of the Stage-5C ROI/boundary gain, but direct RGB
training exceeded the outside-support RGB budget. Stage 5E tests one new
mechanism:

> Does directly distilling the Stage-5C decoder-optimal latent delta guide the
> same head to a safer solution than direct RGB optimization?

This is still a one-pair Train-only learnability diagnostic. It is not a
multi-sample, Dev, Test, transfer or deployment result.

## 2. Single changed variable

Keep the Stage-5D head architecture, initialization procedure, input, sample,
optimizer and budget unchanged. Replace the Stage-5D RGB objective with masked
latent MSE to a reproduced Stage-5C oracle delta:

```text
L_distill = mean_support((delta_head - stopgrad(delta_oracle))^2)
```

The oracle is regenerated with the locked Stage-5C 48-step decoder-aware
optimization and must reproduce its recorded RGB metrics within `1e-4`.

The head receives only the Sparse latent and State Spine support at inference.
It never receives target RGB, target latent or oracle delta at inference.

## 3. Fixed budget

- Train pair: `v7_t00_right_tick288`;
- rollout seed: `2026072901`;
- DDIM10 and Sparse strength 0.85;
- residual head: unchanged 16-channel input, width 32;
- optimizer: Adam, learning rate 0.02, no weight decay;
- updates: 96;
- no auxiliary RGB, perceptual, outside or regularization loss during head
  training;
- OASIS, VAE and v7 remain frozen; v7 gate remains zero;
- no Dev or sealed Test access.

## 4. Preregistered pass gate

Stage 5E passes only if every check holds:

1. regenerated oracle reproduces the recorded Stage-5C ROI, boundary and
   outside metrics within `1e-4`;
2. latent distillation MSE decreases at least 50% from the zero-delta start;
3. learned ROI MAE improves at least 25% versus Sparse;
4. learned boundary MAE improves at least 10% versus Sparse;
5. learned ROI and boundary gains each retain at least 35% of their Stage-5C
   oracle gains;
6. outside-support MAE worsening versus Sparse is at most +1.0;
7. the first gradient is positive and all values remain finite;
8. delta is exactly zero outside support and bounded by 2.5;
9. zero gate and zero support are bitwise neutral before and after training;
10. OASIS/VAE/v7 remain frozen, v7 gate remains zero, and the combined learned
    modules remain below one million parameters.

If Stage 5E passes, it authorizes a separately locked small multi-sample
Train-only distillation experiment. If it fails, do not scale distillation;
the next diagnosis must address missing conditioning or translation-equivariant
head capacity rather than tune thresholds after observing the result.
