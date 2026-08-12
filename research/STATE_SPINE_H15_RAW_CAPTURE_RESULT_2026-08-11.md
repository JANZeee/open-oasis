# H15 Raw Minecraft Capture Result

**Date:** 2026-08-11
**Status:** `PASS_H15_RAW_TRAIN_RQ_AND_DEV_RE_CAPTURE`
**Scope:** fresh real-Minecraft data collection and raw QA only; no OASIS/VAE
call, latent cache, Visual Coupler training, H12 access, or Test access occurred.

## Accepted data

| Split | Sessions | Materials / role | Result |
| --- | ---: | --- | --- |
| Train-RQ | 3 | dirt, oak log, stone | PASS |
| Dev-R | 1 | immutable reference trajectory | PASS |
| Dev-E | 1 | world-reset evaluation trajectory | PASS |

Every accepted session contains a grounded single target with a real
`break -> place` transition. Raw State Spine replay verifies:

- target lifecycle `0 -> 1 -> 2`;
- inventory ledger `0 -> 1 -> 0`;
- exactly one destroy and one place event;
- correct pre-action ray/tool/slot receipts;
- one-cell voxel deltas `target -> air -> same target`;
- no paused tick, RGB drop, duplicate placement, or particle-instability
  failure;
- all declared source/query yaw anchors have matching RGB, voxel and
  surface-ROI records.

The Dev R/E pair is a distinct world-reset pair. Its raw calibration passed
same scene contract/fingerprint, separate sessions, central full-frame and
ROI alignment at `<= 8/255`, and projected target-mask IoU `>= 0.90`.

Machine-readable provenance:

- `outputs/state_spine_h15_boundary_residual_capture/plan.json`
- `outputs/state_spine_h15_boundary_residual_capture/report.json`
- `outputs/state_spine_h15_boundary_residual_capture/raw_qa/revision_2/`

## Rejected attempt retained for audit

The first revision-1 dirt Train capture completed its Minecraft interaction
contract but its destroyed anchors were offset from the fixed 14-tick
surface-ROI grid. It is retained under `plan.json -> superseded_attempts` and
is explicitly excluded from all H15 cache, training and evaluation inputs.

The correction was minimal: the H15 Train destroyed sweep start moved from
tick 240 to 246, aligning its stable anchors to the existing authoritative
surface-ROI cadence. The replacement revision-2 dirt session passed all raw
checks. This rejection is a collection-grid correction, not a model result.

## Next gate

Build a **Train-RQ-only** cache from the three accepted Train sessions, then
run H15's fixed 24-update smoke and 96-update main training. Dev-E RGB remains
unopened by these stages; it is only eligible for the separate post-generation
scorer after the checkpoint is frozen.
