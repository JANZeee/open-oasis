# 2026-07-28 — Stage 2 v7_t00 collection pilot

## Scope

Stage 2 was restricted to the locked Train-role micro-scene `v7_t00`:

- dirt target;
- open layout;
- 2.8 m eye-to-target distance;
- zero lateral offset;
- right and left 105° fully-out-of-view trajectories;
- correct-tool, wrong-tool and no-attack branches;
- one separate frontal destroyed-state calibration capture.

No Dev or Test scene was collected, viewed or encoded. No OASIS/VAE inference
or Visual Coupler training occurred.

## Minimal implementation

The existing recorder's legacy path was preserved. An isolated v7 protocol
branch was added because the legacy sequence destroyed the target before its
only turn, while the locked v7 sequence requires:

```text
intact → turn fully out → return to center → gated event
→ turn fully out again → offset revisit
```

The v7 branch records scripted attack intent without allowing Minecraft
creative-mode input handling to destroy the target in the wrong-tool control.
Only the correct-tool branch calls the real block-destruction path. The
recorder also synchronizes the selected shovel or pickaxe into the client
input snapshot.

New stage-specific entry points:

- `run_minecraft_collection_v7_stage2.py`;
- `validate_minecraft_v7_stage2.py`.

Core recorder changes were limited to:

- `minecraft_recorder_mod/build.gradle`;
- `minecraft_recorder_mod/src/client/java/ai/openoasis/recorder/InputSnapshot.java`;
- `minecraft_recorder_mod/src/client/java/ai/openoasis/recorder/OasisRecorderClient.java`;
- `minecraft_recorder_mod/src/client/java/ai/openoasis/recorder/RecorderSession.java`;
- `minecraft_recorder_mod/src/client/java/ai/openoasis/recorder/ScenarioRunner.java`.

## Retained first-attempt failure

The first complete seven-episode attempt passed trajectory, event, RGB and
paired-mask checks but failed `selected_tool_exact`: server-side inventory
assignment did not propagate into the client snapshot, which remained
`minecraft:air`.

This was treated as a real collection defect, not a threshold issue. The
failed report and plan are retained in:

- `outputs/minecraft_collection_v7_stage2_v7_t00_attempt1_tool_sync_fail/`.

The fix synchronizes the selected item on the client before each recorded
input snapshot. The entire pilot was then recollected; metadata was not
rewritten after capture.

## Accepted attempt

Status: `PASS_STAGE2_V7_T00_CAPTURE_PILOT`.

Captured:

- 6 evaluation episodes × 320 ticks = 1,920 ticks;
- 1 calibration episode × 60 ticks;
- 954 evaluation RGB frames and 29 calibration RGB frames (983 total);
- zero RGB drops in all seven episodes.

The isolated Loom logs contain expected development-profile Realms/player
certificate HTTP 401 messages. Collection runs on the local integrated server;
these online-service messages did not affect session completion, tick/RGB
alignment or any accepted check.

State and causal checks:

- correct-tool right/left: one `minecraft:dirt → minecraft:air` event at tick
  160, version `0 → 1`;
- wrong-tool right/left: attack intent at ticks 160–162, no destruction event;
- no-attack right/left: no attack and no destruction event;
- correct/no-attack/calibration tool: `minecraft:diamond_shovel`;
- wrong-tool control: `minecraft:diamond_pickaxe`;
- camera and player sequences are exactly equal across all three branches
  within each direction.

Trajectory checks:

- maximum target angle on both out-of-view segments: 104.65°;
- intact centered revisit angle: 0.37°;
- final offset revisit mean angle: 12.74°.

Counterfactual mask checks:

| direction | stable frames | mask fraction | temporal IoU |
|---|---:|---:|---:|
| right | 16 | 3.9826% | 1.000 |
| left | 16 | 3.9896% | 1.000 |

Pre-event and fully-out counterfactual MAE stayed below 0.0011, and the second
fully-out interval was pixel-identical between correct-tool and no-attack
branches.

## Manual visual review

The real Minecraft keyframes confirm:

- the target is completely outside the frame on both turns;
- the intact target returns before the event;
- destruction particles appear only in the correct-tool branch;
- the final destroyed revisit remains empty while the no-attack target remains
  visible;
- right/left paired masks are localized to the projected target.

The capture profile hides presentation HUD/hand. Tool identity is nevertheless
verified from synchronized input metadata. This is consistent with the system
boundary in which hand/tool/HUD are rendered by the separate traditional
presentation layer.

## Artifacts

- machine report:
  `outputs/minecraft_collection_v7_stage2_v7_t00/report.json`;
- resumable plan:
  `outputs/minecraft_collection_v7_stage2_v7_t00/plan.json`;
- paired masks:
  `outputs/minecraft_collection_v7_stage2_v7_t00/paired_masks/v7_t00/`;
- sparse calibration RGB:
  `outputs/minecraft_collection_v7_stage2_v7_t00/calibration/v7_t00_destroyed_frontal.png`;
- paired pilot video:
  `outputs/minecraft_collection_v7_stage2_v7_t00/v7_t00_real_minecraft_paired_pilot.mp4`;
- keyframe sheet:
  `outputs/minecraft_collection_v7_stage2_v7_t00/v7_t00_manual_review_keyframes.png`;
- manual review record:
  `outputs/minecraft_collection_v7_stage2_v7_t00/manual_visual_review.json`.

## Decision

Stage 2 passes. The collector now supports the locked causal sequence,
two-sided full exits, synchronized tool semantics, a separate sparse
calibration frame and stable paired masks on one Train scene.

This result validates the collection contract only. It does not validate the
v7 Visual Coupler hypothesis or authorize a scientific claim about
cross-scene transfer. The next stage may extend this exact frozen collection
contract to the remaining preregistered scenes; training must still wait until
the required collection set passes structural validation.
