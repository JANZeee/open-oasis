# H10 — ground-view break/place data pilot

Status: `IN_PROGRESS`
Split: Dev-only pilot; no Train, Test, OASIS/VAE inference, or Visual Coupler training.

## Motivation

H9 established that the State Spine can replay a real Minecraft
`intact → destroyed → placed` lifecycle, but its historical target was
suspended and needed a one-block stone support anchor.  That is structurally
valid for the interaction contract, but visually weak for the next question:
what should the generator reconstruct after an object is removed?

H10 changes **only the capture geometry**.  The controlled target sits on a
continuous real grass plane.  The player stands on the same plane and aims
downward at the target.  When the object is broken, the directly visible
replacement is the grass top surface.  Normal Minecraft placement must hit
that surface's `up` face and restore exactly the target cell.

H9 artifacts remain immutable and are not mixed with H10.

## Fixed pilot contract

- Protocol: `state_spine_ground_placement_h10_20260809`.
- Source metadata: existing P4 Dev geometry `p4_d00/right`; it supplies only
  material/context metadata, not RGB supervision or a model reference bank.
- Target: `(8, -59, 16)`; real support/ground cell: `(8, -60, 16)` with block
  id `minecraft:grass_block`.
- Ground plane: a bounded `25 × 25` grass surface centred on the target,
  generated in the integrated Minecraft world.
- Camera: player feet at target height (standing on the grass top); initial
  centre ray hits the target's north face.  This creates a downward view of
  the target and adjacent ground.  The place tick directs the centre ray to
  the grass top face.
- Trajectory and timing: unchanged H9 `A → B → A → break → place → B → A`
  schedule; `destroy@160`, legal `use@170`.

## Pilot acceptance gate

The valid correct-tool break/place episode must have:

1. 280 recorded ticks and at least 138 RGB frames;
2. exactly `block_destroyed@160`, `block_placed@170`;
3. State Spine replay final state `(present=true, inventory=0, version=2)`;
4. a true pre-place centre ray to `(8, -60, 16)`, face `up`, block id
   `minecraft:grass_block`;
5. identical repeated state replays; and
6. a manual contact-sheet review confirming the target is visibly grounded and
   the camera contains its surrounding grass.

Failure stops H10 before any multi-scene collection, depth capture, or visual
training.  Passing only authorizes a separately planned Train-only capture.

## Invocation

```bash
.venv/bin/python run_minecraft_pose_h9a_placement_pilot.py --ground --pilot
```

This is an engine/state-data experiment.  It neither calls nor changes OASIS,
the VAE, or the Visual Coupler.
