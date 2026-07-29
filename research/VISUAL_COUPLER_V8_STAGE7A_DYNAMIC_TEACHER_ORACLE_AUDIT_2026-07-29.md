# Visual Coupler v8 Stage 7A dynamic teacher/oracle audit lock

## Question

Stage 6B/6C showed that a State Spine spatial blueprint has measurable value,
but the stable single-frame residual head still failed the complete wall and
boundary gate. Per the locked stopping rule, no more static head/loss/channel
micro-variants are allowed.

Stage 7A asks, before any temporal model is trained:

> Across moving return views, does a same-noise frozen-OASIS teacher define a
> bounded local destroyed-background correction that improves both each frame
> and the adjacent-frame visual change without unacceptable outside effects?

If this oracle is not valid, a short-temporal learner has no accepted target
and must not be trained.

## Data and sealed boundary

Reuse the accepted `PASS_V7_TEMPORAL_CACHE` only:

- Train scenes `v7_t00`–`v7_t05`;
- directions `left/right`;
- dynamic ticks `268/270/272/274`;
- 48 paired intact/destroyed views, 36 adjacent transitions;
- no Minecraft recapture;
- no Dev/Test path, metric, checkpoint selection, or threshold adjustment.

The scripted camera is represented by pose; cached action tensors are zero.
This is pose-conditioned dynamic-view evidence, not action-conditioned rollout
learning.

## Oracle construction

For every dynamic pair, use one locked deterministic noise seed:

1. run original frozen OASIS from the destroyed Minecraft RGB to obtain the
   full destroyed-prompt teacher;
2. run the existing Sparse OASIS path from the paired intact prompt with the
   State Spine state/reference inputs;
3. compute `teacher - sparse` in latent space;
4. clamp the delta to `[-2.5, 2.5]`;
5. apply it only inside the unchanged hard support;
6. decode the bounded local candidate with the frozen VAE.

Teacher latents/deltas are audit targets only and remain prohibited at
inference.

## Per-frame gates

Each of the 48 pairs must report:

- teacher vs Sparse outside MAE <= 2.0;
- teacher closer to destroyed than intact Minecraft RGB in the ROI;
- clipped supported latent fraction <= 5%;
- local candidate ROI error to teacher improves by >= 70% over Sparse;
- local candidate boundary error to teacher improves by >= 50%;
- local candidate outside change from Sparse <= 1.0;
- candidate closer to destroyed than intact Minecraft RGB in the ROI;
- delta bounded, finite, and exactly zero outside support.

Overall frame PASS requires at least 44/48 complete pair passes and all 16
`v7_t02/v7_t03` wall pairs to pass.

## Adjacent-frame gate

For each adjacent transition, over the union of the two pixel-space hard
supports, define the change-matching error:

```text
E_sparse = MAE[(Sparse_t - Sparse_t-1) - (Teacher_t - Teacher_t-1)]
E_local  = MAE[(Local_t  - Local_t-1)  - (Teacher_t - Teacher_t-1)]
gain     = 100 * (E_sparse - E_local) / E_sparse
```

Temporal PASS requires:

- macro change-matching gain >= 30%;
- at least 30/36 transitions have positive gain;
- each of the four wall scene-direction sequences has positive mean gain;
- all temporal metrics are finite.

Adjacent raw RGB MAE and p95/worst errors are reported as diagnostics, not used
to relax these gates after the run.

## Integrity

- OASIS and VAE frozen;
- disabled v7 Visual Coupler gate remains exactly zero;
- no learned parameters;
- exactly 48 pairs, 36 transitions and the locked scene/direction/tick set;
- Dev/Test remain sealed.

## Decision

- **PASS:** freeze the dynamic teacher cache and design one short-temporal
  Visual Coupler that reads only runtime-available previous Sparse latent /
  previous predicted delta plus current State Spine geometry.
- **NO_GO:** do not train a temporal head. Inspect teacher alignment, support
  projection or VAE boundary response; do not tune another static head.

## Claim boundary

Even a PASS is a Train-only, teacher-oracle feasibility result. It is not a
deployable Coupler, a closed-loop result, unseen-scene evidence, or general 3D
memory.
