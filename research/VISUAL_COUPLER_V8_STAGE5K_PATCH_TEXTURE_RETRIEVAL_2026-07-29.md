# Visual Coupler v8 Stage 5K patch-texture retrieval lock

## Question

Stage 5H showed that a clean same-height OASIS patch can restore texture in the
destroyed region, but Stage 5J showed that one full 200 x 240 source window is
not available in most Train scenes. Stage 5K tests one narrower mechanism:

> Can overlapping clean 40 x 40 patches, retrieved from the same image row and
> outside the edit support, construct a texture target without a large copied
> rectangle or object contamination?

This is a target-construction audit only. It does not train a model and does not
use destroyed RGB, Dev or sealed Test data.

## Locked construction

- scenes: the six existing v7 Train scenes, right trajectory, tick 288;
- input: the saved Stage-5C Sparse OASIS RGB only;
- destination: the existing exhaustive support bounding box;
- patch size: 40 x 40 pixels;
- stride: 20 pixels;
- source candidates: same vertical position, horizontal stride 20;
- exclusion: source patch must be outside the destination support plus a
  20-pixel horizontal guard band;
- contamination rejection: pixel colour deviation from the per-row robust
  median above 25, with at most 5% rejected pixels per source patch;
- among valid candidates, rank by robust-row colour deviation and distance from
  the median candidate texture variation; deterministically cycle through the
  best three candidates across destination tiles;
- overlap: weighted triangular blending with a non-zero outer floor;
- final target: the same locked 40-pixel ROI-boundary feather used in Stage 5H.

No threshold may be changed after inspecting the result.

## Audit gates

The construction is accepted for a scene only if:

1. every destination tile has at least one valid source patch;
2. every selected patch has contamination fraction at most 5%;
3. texture total variation inside ROI plus boundary is 0.75--1.50 times the
   corresponding clean context-band variation;
4. the constructed target is finite and unchanged outside ROI plus boundary.

Stage 5K passes only if at least five of six Train scenes pass. A pass permits
one fixed-budget t00 latent oracle. A failure stops this mechanism; it must not
be rescued by post-hoc threshold relaxation.

## Claim boundary

This experiment can establish only that a deterministic, Train-only local
texture target can be constructed from the current OASIS frame. It does not
establish learned de-occlusion, scene generalisation or a deployable coupler.
