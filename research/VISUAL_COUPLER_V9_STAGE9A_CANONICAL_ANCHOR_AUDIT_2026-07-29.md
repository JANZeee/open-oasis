# Visual Coupler v9 Stage 9A canonical-anchor audit lock

## Question

Stage 8A proved one-step State Spine alignment of an oracle residual. Stage 8B
showed that recursively predicting and transporting a residual accumulates
visual boundary errors. Stage 9A asks:

> Does a fixed object-coordinate canonical memory, re-rendered from the same
> anchor at every view, preserve a destroyed-state residual better than
> stepwise recursive warping?

This is a Train-only, no-training representation audit.

## Source and scope

- accepted Stage 7A2 sequence-shared-seed dynamic cache;
- six Train scenes, left/right trajectories, ticks 268/270/272/274;
- tick268 bounded local oracle residual is the only memory source;
- evaluation at ticks270/272/274, with tick274 as the primary long horizon;
- no Dev/Test, Minecraft recapture, optimization or hyperparameter search.

Oracle residuals are audit-only and inference-prohibited.

## Fixed canonical representation

- one memory per `scene_id × target_object × destroyed_version`;
- left and right tick268 residuals are each normalized to `16×12×12`, then
  averaged, so both directions share one memory;
- State Spine target-cube projection defines extraction and rendering boxes;
- every later frame renders directly from the same canonical memory;
- current hard support and ±2.5 bound are applied after rendering;
- canonical resolution is fixed at 12×12 and will not be selected by results.

## Conditions

1. **raw anchor:** direction-specific tick268 residual remains at old image
   coordinates;
2. **stepwise recursive warp:** direction-specific residual is warped
   268→270→272→274, using each intermediate result;
3. **direct anchor warp:** direction-specific tick268 residual is warped directly
   to each target tick; this is the geometric upper diagnostic;
4. **shared canonical memory:** the shared 12×12 scene memory is independently
   rendered at every target tick.

## Metrics

- target-delta MSE and support cosine;
- frozen-VAE RGB teacher ROI and boundary MAE;
- mask-outside change relative to Sparse;
- horizon curves, pairwise wins and four wall sequences;
- canonical tick268 round-trip error, bound and exact locality.

## Primary tick274 gates

- canonical boundary MAE improves >=10% over stepwise recursive warp;
- canonical ROI MAE improves >=5% over stepwise;
- canonical wins boundary on at least 9/12 pairs;
- all four wall pairs are no worse than stepwise and their macro boundary gain
  is positive;
- canonical boundary MAE is no more than 5% worse than direct-anchor warp;
- all values finite, bounded by 2.5 and exactly zero outside current support.

## Integrity

- exactly six direction-shared canonical memories and 36 evaluation rows;
- OASIS/VAE/v7 frozen, v7 gate zero;
- zero new trainable parameters;
- no Dev/Test access.

## Decision

- **PASS:** proceed to Stage 9B0 continuous OASIS action/context pilot;
- **NO_GO:** stop the canonical-memory branch and retain the existing fixed-scene
  keyframe/object transport path. Do not tune canonical resolution after seeing
  the result.

## Claim boundary

PASS would show only that a fixed oracle-derived object-coordinate memory avoids
some recursive resampling error in six fixed Train scenes. It would not prove a
learned memory, runtime teacher independence, continuous rollout or unseen-scene
generalization.
