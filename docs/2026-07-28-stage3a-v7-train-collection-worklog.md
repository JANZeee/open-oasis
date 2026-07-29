# 2026-07-28 — Stage 3A v7 Train collection

## Scope

Stage 3A extended the accepted `v7_t00` collection contract to the five
remaining locked Train scenes only:

| scene | material | layout | distance | lateral offset |
|---|---|---|---:|---:|
| `v7_t01` | dirt | side pillars | 4.2 m | -0.5 m |
| `v7_t02` | stone | low wall | 2.8 m | +0.5 m |
| `v7_t03` | stone | stripe | 4.2 m | 0.0 m |
| `v7_t04` | oak log | open | 3.5 m | -0.5 m |
| `v7_t05` | oak log | side pillars | 3.5 m | +0.5 m |

No Dev or sealed Test scene was collected or viewed. No OASIS/VAE inference,
latent encoding, Visual Coupler training or checkpoint selection occurred.

Each scene contains right/left trajectories crossed with correct-tool,
wrong-tool and no-attack branches, plus one separate frontal destroyed-state
calibration episode. The causal sequence is:

```text
intact → fully out of view → centered intact revisit → gated attack
→ fully out of view → offset destroyed/intact revisit
```

## Minimal implementation

The Stage-2 entry point and validator were generalized without changing the
accepted `v7_t00` contract:

- `run_minecraft_collection_v7_stage3_train.py` executes only the five
  remaining locked Train scenes;
- `validate_minecraft_v7_stage2.py` now accepts a scene ID and the additional
  material/layout/distance/lateral combinations;
- `ScenarioRunner` builds deterministic `open`, `side_pillars`, `low_wall` and
  `stripe` layouts;
- target-facing initial yaw accounts for nonzero lateral offsets;
- tool semantics are material-specific: shovel for dirt, pickaxe for stone,
  and axe for oak log.

The old Stage-2 plan remains compatible. Validation thresholds were not
relaxed.

## Retained failures and fixes

Two failures are kept as part of the record.

1. `v7_t01` initially failed before creating a session because a target with
   nonzero lateral offset was still entered with yaw 0°. The strict initial
   center-ray check correctly rejected it. Initial yaw was changed to face the
   target and the scene was recollected. No RGB or tick data existed before
   this failure.
2. The first `v7_t02` validation passed every state, tool, synchronization,
   RGB and mask check but failed a target-*voxel-center* angle proxy (1.60°).
   Minecraft actually aims at the visible north-face center, and every
   authoritative center ray during ticks 145–157 hit the target block. The
   proxy was replaced by the stricter direct recorded ray-hit requirement;
   neither data nor thresholds were changed.

Preserved evidence:

- `outputs/minecraft_collection_v7_stage3_train/failed_attempts/v7_t01_right_correct_tool_attack_initial_yaw_failure.log`;
- `outputs/minecraft_collection_v7_stage3_train/failed_attempts/v7_t02_proxy_angle_validator_fail.json`.

A final reproducibility check also found that the validator CLI mixed relative
and absolute paths when a relative `--output` was supplied. Both paths are now
resolved at entry. Historical `v7_t00` and all five Stage-3A scenes pass after
this path-only fix.

## Accepted result

Status: `PASS_STAGE3A_V7_TRAIN_COLLECTION`.

- 5 scenes;
- 35 episodes;
- 9,900 ticks;
- 4,915 RGB frames;
- 0 RGB drops.

In all ten correct-tool trajectories, exactly one target-to-air event occurs
at tick 160. All ten wrong-tool and all ten no-attack trajectories contain zero
destruction events. Camera and player paths match exactly inside each
counterfactual triplet.

| scene | correct tool | right mask | left mask | temporal IoU |
|---|---|---:|---:|---:|
| `v7_t01` | diamond shovel | 1.762% | 1.766% | 1.000 / 1.000 |
| `v7_t02` | diamond pickaxe | 3.371% | 3.343% | 1.000 / 1.000 |
| `v7_t03` | diamond pickaxe | 1.249% | 1.253% | 1.000 / 1.000 |
| `v7_t04` | diamond axe | 2.536% | 2.511% | 1.000 / 1.000 |
| `v7_t05` | diamond axe | 2.510% | 2.542% | 1.000 / 1.000 |

All masks remain within the locked 0.5%–15% image-area bound. Pre-event and
fully-out counterfactual MAE checks pass; the second fully-out interval is
pixel-identical in every scene.

## Manual visual review

The five-scene keyframe sheet confirms:

- each target is visible initially;
- each target fully leaves the image on both turns;
- the intact target returns before the event;
- correct-tool destruction produces material-appropriate particles;
- the final correct-tool revisit remains empty;
- layouts, materials and lateral offsets do not cross between scenes.

The comparison video places the right-turn correct-tool and no-attack
trajectories side by side. It is a visualization of real Minecraft source
capture, not an OASIS or Visual Coupler result.

## Artifacts

- aggregate report:
  `outputs/minecraft_collection_v7_stage3_train/report.json`;
- resumable locked plan:
  `outputs/minecraft_collection_v7_stage3_train/plan.json`;
- per-scene reports:
  `outputs/minecraft_collection_v7_stage3_train/scene_reports/`;
- paired masks:
  `outputs/minecraft_collection_v7_stage3_train/paired_masks/`;
- sparse calibration RGB:
  `outputs/minecraft_collection_v7_stage3_train/calibration/`;
- keyframe sheet:
  `outputs/minecraft_collection_v7_stage3_train/stage3a_train_keyframes.png`;
- correct-tool versus no-attack video:
  `outputs/minecraft_collection_v7_stage3_train/stage3a_train_correct_vs_no_attack.mp4`;
- machine-readable visual summary:
  `outputs/minecraft_collection_v7_stage3_train/visual_summary.json`.

The video is H.264/yuv420p at 960×310, 20 fps and 795 frames. Its verified
maximum first/last round-trip color MAE is 1.33.

## Decision

Stage 3A passes. Together with the accepted `v7_t00` pilot, all six locked
Train scenes now satisfy the collection and counterfactual-state contract.

This is **collection-contract evidence only**. It does not show that the
Geometry-Bounded Scene-Conditioned Visual Coupler transfers across materials
or scenes. The next valid stage is Train-only preprocessing/latent-cache
construction followed by a fixed-budget smoke run; Dev remains untouched
until a runnable training configuration exists, and sealed Test remains
inaccessible until checkpoint and evaluator lock.
