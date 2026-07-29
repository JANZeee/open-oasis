# 2026-07-25 — Stage 1 protocol and lineage worklog

## Scope

Stage 1 was limited to read-only lineage auditing and preregistration. No
Minecraft data was collected, no model was trained, and no proposed Test RGB
was viewed.

## Findings

### Existing v5 data

- Core v5 Visual Coupler:
  - 160,593 parameters;
  - trained on 12 legacy v3 groups;
  - selected on 12 different legacy v3 groups;
  - did not use the eight v3 formal holdouts.
- The old 433-parameter corrector was trained and developed only on f02.
- The old 225-parameter adaptive scope was trained only on f02; its original
  evaluation status is `NO_GO_EVALUATION`.
- The earlier row-wise completion v6 was also fixed-f02 and `NO_GO`.

### Data qualification

- All legacy Train and validation scenes are development-only.
- f02 is development-only and heavily accessed.
- f05 is a retained negative-transfer diagnostic after the Phase-3 stone
  pilot.
- The remaining seven legacy formal holdouts were not used by the reported
  learned weights, but have already been collected and encoded into a formal
  latent cache. They are reserved for secondary stress tests, not the new
  primary Test claim.
- The primary v7 evidence therefore requires newly collected, scene-level
  Train/Dev/Test data.

### Capture capability

The current recorder provides RGB, camera pose/FOV, actions, State Spine
geometry, tracked voxel and events. It does not currently provide native depth,
semantic masks or instance masks. Counterfactual RGB-difference masks are the
current reliable mask source.

## Locked design

The new dataset contains 12 micro-scenes:

- 6 Train;
- 3 Dev;
- 3 sealed Test;
- dirt, stone and oak-log targets;
- open, side-pillar, low-wall and stripe layouts;
- near, middle and far distances;
- left and right fully-out-of-view trajectories;
- correct-tool, wrong-tool and no-attack branches.

Exactly one separate frontal destroyed-state calibration anchor is allowed per
scene. Evaluation trajectory frames may not be used as references.

The single algorithm hypothesis is a Geometry-Bounded Scene-Conditioned Visual
Coupler v7. It jointly reads current scene tokens, projected sparse memory,
State Spine lifecycle state and pose features. Its residual is hard-clipped to
the projected mask plus one latent-token ring. The old f02 corrector and scope
are disabled in the new primary method.

## Progression rule

Stage 2 is a one-scene collection pilot only. Batch collection is forbidden
until paired trajectories, event timing, masks and replay semantics pass.

The new Test set stays sealed unless:

1. collection succeeds;
2. a checkpoint is selected on Dev;
3. New Complete improves over Sparse-memory-only by at least 10% in macro ROI
   and boundary MAE under the full locked Dev gate;
4. checkpoint and evaluator hashes are recorded;
5. neutrality and State Spine checks pass.

## Artifacts

- `research/phase1_data_lineage_audit_v1.json`;
- `research/phase1_multiscene_split_v1.json`;
- `research/PHASE1_GEOMETRY_SCENE_COUPLER_PROTOCOL_2026-07-25.md`;
- this worklog.

## Stage 1 conclusion

Status: `PASS_STAGE1_PROTOCOL_LOCK`.

The next permitted action is Stage 2: implement only the minimum capture
changes required for one Train-role pilot scene, collect its paired branches,
and validate synchronization and masks. No batch collection or model training
should begin yet.
