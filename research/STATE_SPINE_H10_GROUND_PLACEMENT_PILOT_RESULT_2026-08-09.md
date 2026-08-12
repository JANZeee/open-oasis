# H10 result — grounded break/place pilot

Status: `PASS_H10_GROUND_PILOT`
Scope: one Dev-only real Minecraft engine capture; no OASIS/VAE inference and no Visual Coupler training.

## What changed from H9

H10 is an isolated replacement-data presentation, not a revision of H9.  The
target block at `(8, -59, 16)` now sits on a bounded, continuous real
`minecraft:grass_block` plane at `y=-60`; the player stands on that plane.
The initial camera pitch is `21.92°` downward, so both the target and the
nearby grass surface are visible.  The legal placement ray targets the grass
top face, rather than an H9-only stone support anchor.

## Result

The correct-tool `break → place` pilot recorded 280 ticks and 139 RGB frames,
with zero RGB drops.  All mandatory checks passed:

- pre-break centre ray hit the target stone block;
- exact engine events: `block_destroyed@160`, `block_placed@170`;
- pre-place centre ray hit `(8, -60, 16)`, face `up`, block id
  `minecraft:grass_block`;
- deterministic State Spine replay: final `(present=true, inventory=0,
  version=2)`; and
- three real-engine voxel sidecars were recorded for versions `v000`, `v001`,
  and `v002`.

The contact sheet confirms the requested visual form: the controlled block is
grounded and destruction exposes a visible grass surface.  It is an
engine-data check only, not evidence of Visual Coupler reconstruction quality.

## Artifacts

- Machine-readable plan: `outputs/state_spine_h10_ground_placement_pilot/plan.json`
- Machine-readable pilot report: `outputs/state_spine_h10_ground_placement_pilot/pilot_report.json`
- Engine contact sheet: `outputs/state_spine_h10_ground_placement_pilot/h10g_engine_contact.png`
- Raw session: `minecraft_recorder_mod/run/oasis_recorder/sessions/state_spine_h10_ground_placement_pilot/session_20260809T100942.348Z`

## Next gate

Do **not** train from this one Dev pilot.  First collect an H10 Train-only
pool with the same grounded geometry, including valid and counterfactual
break/place episodes.  Before any visual training, audit whether the exposed
grass occupies a sufficiently resolved target ROI and whether RGB, state
version and (if enabled) ray-depth frames remain aligned.
