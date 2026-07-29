# Visual Coupler v8 Stage 5R edge-aware frozen-VAE oracle lock

## Diagnosis and single variable

Stage 5Q passed t00 and t02. On t03 it improved target ROI MAE by 68.39%
and low-frequency structure MAE by 33.16%, but compressed the alternating
wall pattern into a broad brown band: boundary improvement was only 6.71% and
low-frequency Sobel error worsened by 6.11%.

Stage 5R changes exactly one algorithmic variable:

> Add a fixed low-frequency Sobel-magnitude matching term to the Stage-5Q
> latent oracle objective so the frozen VAE is penalized for averaging across
> material boundaries.

## Locked configuration

- same three Train samples: t00/t02/t03, right tick 318;
- same deterministic Sparse rollouts and unchanged Stage-5O targets;
- same 48 Adam steps, learning rate 0.05, maximum delta 2.5, latent support,
  RGB loss weights and preservation losses as Stage 5Q;
- added loss only: 0.5 times masked L1 between low-pass Sobel magnitudes of
  decoded RGB and the Stage-5O target over ROI plus boundary;
- low pass is Gaussian 9 x 9, sigma 1.5; grayscale weights are fixed
  Rec.601 coefficients; Sobel is 3 x 3;
- OASIS, VAE and Visual Coupler frozen; v7 gate zero;
- no Dev/Test access and no persistent model checkpoint.

The edge weight may not be changed after visual inspection.

## Gates

Use every Stage-5Q per-scene gate unchanged. All three scenes must pass. In
addition, Stage 5R must not reduce any scene's target-ROI improvement by more
than 5 percentage points relative to Stage 5Q.

## Decision

- **PASS:** generate a small, fixed Train oracle-delta set with this objective
  and test one learned local head.
- **NO_GO:** do not add more loss terms; conclude that the present target and
  18 x 32 frozen latent support are insufficient for reliable stripe-edge
  reconstruction, and turn to better OASIS-style destroyed supervision.

## Claim boundary

This remains a per-sample Train oracle. It tests feasibility, not learned
prediction or generalization.
