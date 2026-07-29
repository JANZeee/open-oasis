# Visual Coupler v8 Stage 6A State-Spine blueprint projection audit

## Trigger

Stage 5Y showed that a 17x17 latent receptive field does not solve the hidden
background boundary. Stage 5Z showed that equalizing low-energy regional error
also fails and sacrifices the already learned deletion core. Loss tuning stops.

The next hypothesis is:

> Sparse OASIS context does not uniquely identify the material and spatial
> phase of surfaces hidden behind the target. A State Spine spatial geometry
> side channel is required.

## Why Stage 5M does not answer this question

Stage 5M used a hand-authored constant descriptor inside the target core, a
5x5 head, six Train samples, and Minecraft decoder-oracle targets. It did not
encode the spatial layout of a low wall or striped wall and did not use the
same-noise OASIS teacher introduced in Stage 5W.

The recorder contains a 5x7x7 `local_voxels` snapshot, but its z range ends at
the target block. The v7 low-wall and stripe surfaces are four blocks behind
the target, so they are absent from that snapshot. Stage 6A therefore uses the
already locked deterministic v7 arena blueprint as State Spine world state. No
RGB, teacher latent, Dev, or Test signal is used to construct geometry.

## Audit-only mechanism

For every one of the 72 accepted Stage 5W Train-scope pairs:

1. reconstruct the deterministic v7 arena voxels from scene layout, seed,
   target position, and the published `applyV7Arena` rules;
2. include the known superflat grass ground plane;
3. remove the destroyed target voxel;
4. project voxel cubes using the authoritative camera pose and a z-buffer;
5. calibrate the analytic projection with the existing State Spine target
   bounding box; this box is already an allowed runtime localization input;
6. rasterize six material channels (air, grass, dirt, stone, wood, sand),
   normalized depth, and a surface-present flag;
7. area-downsample from 360x640 to 18x32 and restrict it to the unchanged hard
   latent support.

The resulting 8-channel map is a conditioning input only. It is never used as
a rendered patch and cannot directly alter RGB or latent values.

## PASS gates

Stage 6A passes only if:

- exactly 60 Train and 12 intra-scene-evaluation maps are built;
- scene IDs are exactly `v7_t00`–`v7_t05`; no Dev/Test record is opened;
- all maps are finite and deterministic;
- material channels partition the hard support within `1e-5`;
- every channel is exactly zero outside hard support;
- the destroyed target voxel is absent from every reconstructed blueprint;
- analytic target-box calibration scale is within `[0.8, 1.2]` on both axes;
- low-wall core maps contain grass or stone;
- stripe core maps contain dirt or stone;
- the generated contact sheet confirms that wall phase and open-scene
  air/ground structure are spatial rather than constant scene labels.

The first eight checks are automatic. The final visual check is recorded as a
separate human/agent review and must be completed before Stage 6B training.

## Decision

- **PASS:** freeze the geometry cache and run one Stage 6B training experiment
  with the Stage 5Y head, original Stage 5X loss, data, seed, and budget; the
  only added variable is the 8-channel spatial geometry input.
- **NO_GO:** do not train. Expand the recorder voxel depth or add an explicit
  depth/instance capture before further model changes.

## Claim boundary

This audit validates a fixed-scene State Spine blueprint projection. It is not
learned 3D reconstruction, RGB-derived depth, or unseen-scene evidence.
