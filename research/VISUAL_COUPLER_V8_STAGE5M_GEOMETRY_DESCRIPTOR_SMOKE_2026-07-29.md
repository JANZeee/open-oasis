# Visual Coupler v8 Stage 5M geometry-descriptor smoke lock

## Hypothesis

Stages 5K/5L fail specifically when a surviving wall is fully occluded by the
target. The current 64-D state provides no spatial behind-surface description.
Stage 5M tests the smallest possible side channel before changing collection:

> A target-centred authoritative descriptor of the first surviving block class
> and relative depth should help a local residual head distinguish empty
> background, a low stone wall and a striped dirt wall.

This is a Train-only mechanism smoke, not a full voxel projection. The
descriptor is reconstructed from the locked Minecraft arena blueprint and is
the information a future State Spine voxel raycast must provide at runtime.

## Locked samples and split

- scenes: t00/open, t02/low_wall and t03/stripe only;
- directions: left and right;
- Train input: tick 288 in both directions, six samples total;
- evaluation: tick 318 in both directions, six samples total;
- OASIS seeds: exactly the corresponding Stage-5C seed assignment;
- target: reproduced 48-step Stage-5C decoder-aware oracle delta;
- no Dev or sealed Test access.

The evaluation split is only an intra-scene time/pose check. It is not scene
generalisation.

## Geometry descriptor

Eight channels at the 18 x 32 latent grid:

1. six one-hot first-surviving block classes: air, grass, dirt, stone, wood,
   sand;
2. relative behind-surface depth divided by 16;
3. behind-surface-present flag.

The descriptor is written only in the authoritative target latent mask. For
open/side-pillar layouts the class is air and present=0. For low-wall/stripe
layouts the block and depth are derived from the locked `applyV7Arena` rules,
not from RGB, scene identity lookup or destroyed targets.

## Compared heads

- no-geometry baseline: the existing Stage-5D local residual head;
- geometry head: same width and depth, with the eight descriptor channels
  concatenated to latent plus support.

Both heads use width 32, 384 full-batch updates, Adam at 0.02, maximum latent
delta 2.5 and the same oracle-delta MSE. The geometry head must be exactly zero
for zero gate, zero support or zero geometry. OASIS, VAE and v7 remain frozen.

## Gates

Stage 5M passes only if the geometry head satisfies all of the following on the
six held tick-318 samples:

1. destroyed ROI MAE improves at least 20% over Sparse;
2. boundary MAE improves at least 10%;
3. outside worsening is at most 1.0;
4. t02 and t03 each improve ROI by at least 10%;
5. wall-scene ROI MAE is at least 5% lower than the no-geometry baseline;
6. training delta MSE falls at least 50%;
7. Stage-5C oracle reproduction is within 1e-4;
8. all neutrality, locality, finiteness, freezing and sub-million-parameter
   checks pass.

No threshold may be relaxed after execution. Failure means the compact
descriptor is insufficient; it does not justify a larger data collection.

## Claim boundary

A pass would show only that a tiny authoritative behind-surface descriptor is
useful within three already seen Train scenes. It would not establish general
3D memory, unseen-scene transfer or deployable geometry projection.
