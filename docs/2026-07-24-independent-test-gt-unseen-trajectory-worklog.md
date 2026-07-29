# 2026-07-24 — Independent Test GT and unseen-camera-trajectory evaluation

## Objective

Repair the principal evidence-independence weakness without retraining: score fixed-weight State Spine–Visual Coupler rollouts against Minecraft RGB that was never used for model input, latent/reference construction, checkpoint selection, or threshold selection, on an OASIS camera trajectory not used by the previous canonical evaluation.

## Independence audit

- The old `formal_holdout` and f02 RGB were not eligible as pristine Test GT because they had already appeared in prior experiments or reference construction.
- Two new Minecraft counterfactual groups (`it00`, `it01`) were collected after weights and references were fixed. Both passed triplet-level state, camera, RGB, negative-action, revisit, and mask validation.
- The evaluation mask is a per-pose intact-versus-destroyed Minecraft RGB difference mask. It is independent of the injected latent but is **not** a native instance mask.
- The new 20 × 0.29 OASIS trajectory is different from the old 19 × 0.30 trajectory. However, its full-system inference still builds a time-aligned f02 reference bank, so it is a new evaluated trajectory, not a reference-free trajectory.

## Original preregistered run

The reference-baseline and full-transport videos were generated with frozen existing weights. State Spine was exact in both. The independent visual direction was positive, but the run remained `NO_GO_PHASE0_INDEPENDENT_GT` because 3-tick Test-GT capture produced a 5.505° maximum nearest-pose mismatch, above the locked 5° limit. No threshold was changed.

## Confirmatory measurement repair

A second protocol was locked before capture. It reused the same generated videos, model weights, metric implementation, trajectory, and thresholds, changing only Test-GT RGB cadence from 3 ticks to 1 tick. The first dense triplet failed the unchanged pre-event visual-match gate because of a narrow horizon/chunk-render strip. That failure was preserved; the entire triplet was recollected with 160-tick startup warm-up and then passed with 238 RGB frames per episode and zero drops.

Dense confirmation reduced maximum pose mismatch to 2.545° and passed all locked checks. Full transport versus reference baseline produced:

- intact correct-state rate: 33.33% → 87.88%;
- intact ROI MAE: 54.14 → 31.74 (41.38% lower);
- destroyed ROI MAE: 22.88 → 17.94 (21.58% lower);
- destroyed resurrection: 0% for both;
- intact/destroyed mask-exterior MAE: lower by 2.65 / 1.50.

Visual inspection confirms better intact position/shape and no dirt-block resurrection, while also showing that destroyed-background grass texture remains noticeably blurry.

The new-trajectory Full Transport source run remains `NO_GO_LARGE_ANGLE_PILOT` under the older same-source internal protocol because its `outside_path_effect` was 5.990, just above that protocol's 5.0 limit. The independent-GT outside MAE nevertheless improves relative to baseline. These are not interchangeable metrics: the old value measures direct deviation from an internal baseline output, while the independent metric measures absolute error to separately rendered Minecraft GT. Both results are retained.

## Minimal regression

The repository environment does not contain `pytest`, so the existing standalone tests were executed directly. State schema, tool mapping, latent-reference neutrality, zero-gate/zero-mask locality, checkpoint restore, and sub-million parameter constraints all passed. The tested production variants report 160,593–160,594 Visual Coupler parameters; the complete system accounting remains 161,251 learned parameters including auxiliary corrector/scope modules.

## Conclusion and next gate

Phase 0 now has positive **confirmatory** independent-scoring evidence, while the original preregistered result remains recorded as NO-GO. The defensible statement is: independent rendered Test GT confirms that the complete fixed-scene transport system improves state-conditioned visual agreement on one newly evaluated camera trajectory. The next scientifically meaningful step is Phase 1: remove the time-aligned test-trajectory reference oracle using only sparse calibration anchors or a reference-free local completion mechanism, then evaluate at least two unseen trajectories against scoring-only Test GT.
