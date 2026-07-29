# Visual Coupler v8 Stage 5N Train-GT-guided texture target lock

## Motivation

Stage 5M showed that a small multi-sample residual head can imitate
decoder-aware deltas, but both geometry and no-geometry heads inherit the
Stage-5C oracle's translucent rectangular texture. The compact geometry
descriptor adds only 0.85% wall ROI advantage and is not the main mechanism.

Stage 5N changes the supervision target rather than model capacity:

> During Train target construction only, use paired destroyed Minecraft RGB to
> identify the correct hidden structure, while taking final high-frequency
> texture patches from the current Sparse OASIS frame.

This is ordinary supervised use of Train ground truth. Destroyed RGB is not an
inference input and no evaluation/Dev/Test image is used to construct a target.

## Locked construction

- six Train scenes, right trajectory, tick 288;
- current image: saved Stage-5C Sparse OASIS RGB;
- structural guide: paired Train destroyed RGB;
- source patch: 40 x 40, same vertical position, outside full support plus a
  20-pixel guard band;
- destination and source stride: 20 pixels;
- score: source-to-guide RGB L1 divided by 25 plus relative texture-variation
  mismatch;
- one deterministic best source per destination tile;
- triangular overlap and locked 40-pixel ROI-boundary feather;
- target pixels always come from Sparse OASIS texture; guide pixels are never
  copied into the target.

No scene/material id or manual visual selection enters retrieval. No threshold
may be changed after inspection.

## Gates

A scene passes when:

1. every tile has a source;
2. target destroyed ROI MAE improves at least 20% over Sparse;
3. target ROI is closer to destroyed than intact;
4. target edit texture variation is 0.65--1.50 times destroyed RGB;
5. pixels outside ROI plus boundary are exactly unchanged;
6. all values are finite.

Stage 5N passes only if at least five of six scenes pass and both wall scenes
t02/t03 pass. A pass permits one frozen-VAE t00/t02/t03 texture-oracle audit;
a failure stops this target mechanism without threshold relaxation.

## Claim boundary

A pass establishes only that the existing Train pairs can supply a
semantically correct, OASIS-textured supervision target. It does not establish
inference-time access to GT, learned de-occlusion or generalisation.
