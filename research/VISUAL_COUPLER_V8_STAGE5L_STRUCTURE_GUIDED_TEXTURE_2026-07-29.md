# Visual Coupler v8 Stage 5L structure-guided texture lock

## Motivation

Stage 5K improved automatic texture construction from two to four of six Train
scenes, but its robust-row assumption erased a real background wall in t03.
The failure is structural: a row median cannot decide whether the surface
behind the destroyed object is sky, grass or another voxel wall.

Stage 5L changes one mechanism only:

> Use a local structure-only inpaint of the current Sparse OASIS frame as a
> guide for same-height patch retrieval, then copy texture from the current
> OASIS frame rather than using the smooth guide as the target.

The guide and source both come from the current Sparse OASIS RGB. Destroyed
Minecraft RGB is loaded only after construction for Train-only diagnostics; it
must not influence retrieval, thresholds or target pixels.

## Locked construction

- six existing v7 Train scenes, right trajectory, tick 288;
- ROI: existing authoritative changed mask;
- guide: OpenCV Telea inpaint, radius 7, applied to ROI only;
- source patch: 40 x 40 pixels at the same vertical position;
- destination stride: 20 pixels;
- source stride: 20 pixels;
- source exclusion: outside full support plus 20 pixels;
- source score: pixel L1 to the corresponding structure-guide patch divided by
  25, plus relative texture-variation mismatch;
- one best source per destination tile; deterministic tie break by source x;
- patch overlap: the locked triangular weight from Stage 5K;
- final edit: the locked 40-pixel ROI-boundary feather from Stage 5H.

No destroyed target, scene id, material id or visual selection enters the
construction. No threshold may be changed after viewing the result.

## Gates

A scene passes if:

1. every destination tile has a valid source;
2. target ROI MAE to the paired Train destroyed RGB improves over Sparse by at
   least 10%;
3. the target ROI is closer to destroyed than intact RGB;
4. target edit-region texture variation is 0.50--1.50 times destroyed RGB;
5. pixels outside ROI plus boundary remain exactly unchanged;
6. all values are finite.

Stage 5L passes only if at least five of six scenes pass. A pass permits one
fixed-budget t00 frozen-VAE latent oracle. A failure stops this RGB-guided
retrieval path without post-hoc threshold relaxation.

## Claim boundary

This is a Train-only target-construction audit, not learned de-occlusion or
scene generalisation. Telea is a structural guide only; its pixels are not used
as the final output or as a traditional overlay.
