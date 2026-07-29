# Visual Coupler v8 Stage 5T local aligned-teacher transport lock

## Hypothesis

Stage 5S provides 12 same-noise, spatially aligned, OASIS-style destroyed
teachers from Train pairs. Stage 5T tests the simplest bounded latent target:

> Inside the existing State Spine full support, transport the aligned teacher
> minus Sparse latent difference; outside support, apply exactly zero delta.

This avoids Minecraft/OASIS style conflict and requires neither RGB compositing
nor per-sample optimization.

## Locked mechanism

- all 12 Stage-5S Train pairs, with no regeneration;
- raw delta: destroyed-teacher latent minus Sparse latent;
- clip each delta value to [-2.5, 2.5], matching the existing Visual Coupler
  bound;
- multiply by the locked full 9 x 16 support upsampled nearest to 18 x 32;
- decode Sparse plus bounded local delta with the frozen VAE;
- OASIS/VAE/v7 Coupler frozen, v7 gate zero;
- no training, no Dev/Test access.

## Per-sample gates

1. relative to Sparse, RGB MAE to the full teacher improves at least 70% in
   the object ROI and 50% on the locked boundary;
2. candidate outside-support RGB change relative to Sparse is at most 2.0;
3. candidate ROI is closer to destroyed Minecraft RGB than to intact RGB;
4. at most 5% of supported latent values require clipping;
5. latent delta is exactly zero outside support and all metrics are finite.

Stage 5T passes if at least 10 of 12 samples pass and all four t02/t03 wall
samples pass. Thresholds may not change after inspection.

## Decision

- **PASS:** use tick 288 as a small Train delta set and tick 318 as an
  intra-scene evaluation set for one learned local residual head.
- **NO_GO:** aligned teacher data is useful visually but cannot be localized
  under the current support/bound; revise the latent support mechanism before
  training.

## Claim boundary

This is an oracle-like Train transport audit. The teacher is unavailable at
inference and cannot be presented as learned Visual Coupler performance.
