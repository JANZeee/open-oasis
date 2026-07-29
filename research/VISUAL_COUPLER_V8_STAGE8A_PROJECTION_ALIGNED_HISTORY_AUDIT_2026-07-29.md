# Visual Coupler v8 Stage 8A projection-aligned history audit lock

## Question

Stage 7A2 showed that a bounded local destroyed-state teacher correction exists
at all dynamic camera ticks. Stage 7B showed that an unaligned
`Sparse_(t-1) - Sparse_t` history channel overfits one camera phase and damages
held ticks. Stage 8A asks one narrower question before any further training:

> Does object-centric 2D transport derived only from State Spine camera and
> voxel geometry make a previous local destroyed-state correction more similar
> to the current correction than leaving it at the previous image coordinates?

This is a no-training representation audit, not a learned persistence claim.

## Data boundary

- accepted Stage 7A2 sequence-shared-seed Train-only cache;
- six Train scenes, left/right trajectories;
- transitions 268→270, 270→272 and 272→274: 36 total;
- all ticks are used only for representation measurement, not optimization;
- no Dev/Test, Minecraft recapture, checkpoint selection or hyperparameter
  search.

The previous teacher delta is permitted only as an oracle audit target/source.
It is prohibited as a future runtime input. A later learned system would have
to transport its own previous predicted correction.

## Fixed candidates

For each transition, let `D_(t-1)` be the bounded local Stage 7A2 teacher delta
and `S_t` the current hard support.

1. **raw previous residual**:

   `R_raw = D_(t-1) * S_t`

2. **State Spine projection-aligned residual**:

   - project the authoritative target voxel cube with the previous and current
     State Spine camera;
   - map current latent cell centers into the previous projected cube box;
   - bilinearly sample `D_(t-1)` with zero padding;
   - apply current hard support and the existing ±2.5 bound.

3. **RGB-bbox diagnostic upper bound**:

   Use the fixed-scene RGB-difference boxes already stored by the Train cache
   for the same affine transport. This condition is evaluation-only and cannot
   satisfy or rescue the primary State Spine gate. It distinguishes geometric
   calibration error from failure of residual transport itself.

No optical flow, RGB appearance, current/future teacher, target image, learned
warper or trainable parameter enters the State Spine candidate.

## Metrics

Against current `D_t`, report per transition and macro:

- support-normalized direct delta MSE;
- support cosine similarity;
- optimal non-negative scalar-fit MSE as a diagnostic only;
- decoded RGB teacher ROI and boundary MAE;
- mask-outside change relative to current Sparse;
- pairwise wins and the four difficult wall sequence means;
- pure projection versus RGB-difference-box center/scale calibration errors.

## Pre-registered gates

### Latent alignment gates

- macro direct-delta MSE improves by at least 10% over raw transport;
- at least 24/36 transitions improve direct-delta MSE;
- macro support cosine increases by at least 0.02;
- all four wall scene-direction sequences have positive mean delta-MSE gain.

### Decoded RGB gates

- macro teacher-ROI MAE improves by at least 5% over raw transport;
- macro teacher-boundary MAE improves by at least 5%;
- State Spine transport wins ROI and boundary on at least 24/36 transitions
  each;
- all four wall scene-direction sequences have positive mean boundary gain.

### Integrity gates

- all deltas finite, bounded by 2.5 and exactly zero outside current support;
- identity-box warp is numerically identity within `1e-5`;
- OASIS and VAE remain frozen, v7 gate remains zero;
- no learned parameters, Dev or Test access.

## Decision

- **PASS:** all latent, RGB and integrity gates pass. The next allowed learned
  experiment is a capacity-matched head that receives the projection-aligned
  previous predicted residual; raw history remains its control.
- **PARTIAL:** all latent gates pass but one or more decoded RGB gates fail.
  Do not train yet; inspect VAE boundary sensitivity and projection calibration.
- **NO_GO:** any latent gate fails. Stop history-head training. If the RGB-bbox
  diagnostic succeeds, repair State Spine projection calibration; if it also
  fails, obtain actual continuous rollouts or richer object-coordinate data.

Thresholds are locked before formal metrics are computed.

## Claim boundary

Even PASS would establish only oracle residual transport within six fixed Train
scenes and short scripted camera motion. It would not prove a learned model,
closed-loop rollout, unseen-scene generalization, 3D memory or runtime access to
teacher deltas.
