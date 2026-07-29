# Visual Coupler v8 Stage 5O frequency-split supervision target lock

## Hypothesis

Stage 5N resolves five of six Train scenes but shifts the alternating material
phase in t03 because a full exemplar patch carries both structure and texture.
Stage 5O separates them:

> Preserve low-frequency geometry/material boundaries from paired Train
> destroyed RGB, harmonize them to current OASIS colour, and add only
> high-frequency residual texture from same-height current-OASIS patches.

This target is available only during supervised Train preparation. It is never
an inference input or a traditional output overlay.

## Locked construction

- six Train scenes, right tick 288;
- guide/base: paired destroyed RGB, affine-harmonized to Sparse OASIS using the
  locked Stage-5G 40-pixel band and slope/offset bounds;
- frequency split: Gaussian 9 x 9, sigma 1.5;
- base: low-pass harmonized destroyed RGB;
- source residual: current Sparse OASIS patch minus its own low pass;
- patch size 40, source/destination stride 20, support guard 20;
- source score: low-pass RGB L1 to the corresponding harmonized-guide patch
  divided by 25, plus high-frequency variation mismatch;
- one deterministic best source per tile, triangular overlap;
- final edit: locked 40-pixel ROI-boundary feather.

No scene/material id or manual selection enters the target. Thresholds may not
change after inspection.

## Gates

A scene passes if:

1. every tile has a source;
2. destroyed ROI MAE improves at least 30% over Sparse;
3. target ROI is closer to destroyed than intact;
4. edit-region texture variation is 0.75--1.50 times destroyed RGB;
5. outside ROI plus boundary is exactly unchanged;
6. all values are finite.

Stage 5O passes only if at least five of six scenes and both t02/t03 wall scenes
pass. A pass permits one t00/t02/t03 frozen-VAE oracle audit. A failure stops
this frequency-split target without parameter retuning.

## Claim boundary

A pass establishes only a better Train supervision target. It does not show
that a learned module can reproduce it or generalize to unseen scenes.
