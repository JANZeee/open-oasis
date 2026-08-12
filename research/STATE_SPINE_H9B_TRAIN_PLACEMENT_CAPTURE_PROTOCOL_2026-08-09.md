# H9-B — Train-only placement capture

Status: `IN_PROGRESS`
Prerequisite: `PASS_H9A_CAPTURE`.

## Purpose

Collect the smallest real Minecraft placement-state pool needed for a later, separately planned visual experiment. H9-B does **not** run OASIS or train the Visual Coupler.

## Data boundary

- Six existing P4 **Train** geometries (`p4_t00`–`p4_t05`), right trajectory only.
- No Dev, Test, P14, checkpoint selection, OASIS/VAE execution, or training.
- Each episode uses the already validated real support anchor under the target and records:
  `intact v000 → destroyed v001 → re-placed v002`.
- The target retains its source material and material-appropriate correct tool.

## Acceptance

Each of six episodes must have 280 ticks, sufficient RGB, exact break/use labels, exactly `block_destroyed@160` then `block_placed@170`, final State Spine `(present=true, inventory=0, version=2)`, a legal pre-place centre ray on the support’s `up` face, deterministic replays, and exactly three bounded scene-voxel sidecars `v000/v001/v002`.

Any failed episode stops the batch; no partial H9-B output is used for training.
