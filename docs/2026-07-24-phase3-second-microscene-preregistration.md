# 2026-07-24 — Phase 3 second-micro-scene preregistration

## Question

Can the already frozen State Spine–Visual Coupler stack reuse one sparse
per-scene destroyed-state calibration anchor in a second Minecraft micro-scene,
without any new training or time-aligned test-trajectory reference?

This is a test of **per-scene sparse calibration transfer**, not zero-shot
cross-scene, cross-material, or general 3D-memory capability.

## Locked scene and lineage

- Scene/group: `f05`, Minecraft stone target, `arena_variant0`.
- Data split: the existing `formal_holdout` group.
- The current core Visual Coupler checkpoint report lists `f05` among the
  formal holdouts and states that it was not used for training, validation,
  checkpoint selection, reference-corrector fitting, or adaptive-scope fitting.
- Frozen weights:
  - OASIS DiT and VAE;
  - Visual Coupler checkpoint
    `outputs/mask_aware_visible_context_v5_fold_b_to_a/onpolicy_multiview_adapter.pt`;
  - existing f02-fitted reference corrector and adaptive scope.
- No new training and no parameter update are allowed after this file is
  written.

## Allowed visual information

- One calibration input is allowed:
  `f05_break_revisit/rgb/frame_000026.png`, the frontal destroyed-state frame.
- It may be VAE-encoded once as the single destroyed lifecycle anchor.
- No time-aligned reference bank is allowed.
- No stable-revisit or intermediate f05 frame may be encoded or injected into
  OASIS.
- The paired intact/destroyed trajectory frames other than the calibration
  frame are scoring-only.
- The calibration frame is excluded from confirmatory trajectory scoring.

Because the anchor and scoring frames originate from the same formal-holdout
micro-scene, the result must be described as a **held-out micro-scene,
per-scene-calibrated pilot**, not fully independent post-selection Test GT.

## Locked trajectory and conditions

- Seed: `2026071502`.
- Sampler: existing DDIM10 path.
- Turn: `+105°` yaw and approximately `+4.7°` pitch, fully out of view.
- Return/revisit: `+18°` yaw and `+8°` pitch relative to the initial camera,
  matching the recorded f05 stable-revisit pose.
- State Spine target: stone (`block_id=3`), correct pickaxe hotbar slot `6`.
- Conditions:
  1. `sparse_memory_only`: State Spine plus the one sparse anchor, all learned
     visual modules disabled;
  2. `complete`: the identical sparse anchor plus the frozen Visual Coupler,
     reference corrector, and adaptive scope.
- Optional `state_only` output may be retained as a qualitative lower bound,
  but it is not required for the primary gate.

## Locked primary evaluation

Use the paired f05 intact/destroyed Minecraft RGB trajectory as held-out
rendered-world scoring data. Match by camera yaw/pitch and exclude the one
calibration source frame.

Primary metrics:

- destroyed ROI MAE;
- destroyed boundary-ring MAE;
- destroyed correct-state rate and resurrection rate;
- intact correct-state rate;
- outside-object MAE;
- maximum camera-pose match error;
- exact State Spine destruction event, inventory `{"3": 1}`, and version;
- zero-mask / zero-gate neutrality regression.

The old projected color-component detector is not a primary metric and must be
disabled for stone.

## Locked decision rule

`PASS_PHASE3_SECOND_MICROSCENE_PILOT` requires all of:

1. no time-aligned test-trajectory reference;
2. no new training and all existing visual weights frozen;
3. State Spine destroys exactly once and final inventory is exactly
   `{"3": 1}`;
4. maximum scoring pose mismatch is at most `5°`;
5. Complete destroyed correct-state rate is at least `0.80`;
6. Complete destroyed resurrection rate is at most `0.10`;
7. Complete improves destroyed ROI MAE over `sparse_memory_only` by at least
   `5%`;
8. Complete improves destroyed boundary MAE over `sparse_memory_only` by at
   least `5%`;
9. Complete minus `sparse_memory_only` outside-object MAE is at most `+5.0`;
10. zero-mask and zero-gate RGB/latent neutrality still pass.

Any failed item yields `NO_GO_PHASE3_SECOND_MICROSCENE_PILOT`. No threshold,
weight, gate, or scene-specific learned module may be tuned after observing the
result. A NO-GO result is retained and interpreted as evidence that the current
f02-fitted visual stack does not transfer cleanly under one-anchor calibration.

## Planned artifacts

- machine-readable report;
- sparse-memory-only versus complete world-video comparison;
- corresponding HUD/presentation comparison when informative;
- destroyed-revisit contact sheet;
- short worklog with an explicit PASS/NO-GO conclusion.
