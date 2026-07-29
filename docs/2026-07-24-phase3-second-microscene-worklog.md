# 2026-07-24 — Phase 3 second-micro-scene worklog

## Objective

Test whether the already frozen f02-selected Visual Coupler stack adds a
repeatable cleanup gain beyond one sparse destroyed-state memory anchor in a
second formal-holdout Minecraft micro-scene.

The protocol was written before viewing f05 output:

- `docs/2026-07-24-phase3-second-microscene-preregistration.md`.

## Minimal implementation

- Generalized `load_fixed_scene()` to load either the existing train-pool f02
  scene or an existing formal-holdout group without changing the f02 default.
- Added group-specific target/tool semantics:
  - f02 dirt → block 2, shovel slot 4;
  - f05 stone → block 3, pickaxe slot 6.
- Allowed intact and destroyed arcs to use different revisit endpoints. The
  intact arc returns to the crosshair center for a valid attack; the destroyed
  arc returns to f05's recorded `+18°` yaw / `+8°` pitch pose.
- Generalized the existing scoring pose reconstruction and exact-inventory
  check. No metric formula or threshold was changed.
- Added one bounded Phase-3 scorer and two comparison videos.

No model was trained. OASIS, VAE, core Visual Coupler, corrector, and adaptive
scope stayed frozen.

## Runs

- Shared seed: `2026071502`.
- DDIM steps: 10.
- Turn: `+105°` yaw / `+4.732°` pitch, fully out of view.
- One f05 frontal destroyed calibration anchor.
- Conditions:
  - Sparse memory only: 0 learned visual parameters enabled;
  - Complete: 161,251 frozen learned visual parameters enabled.
- A non-oracle online-identity trajectory was generated only as the shared
  internal path baseline.

## Results

Aggregate status: **NO_GO_PHASE3_SECOND_MICROSCENE_PILOT**.

| metric | Sparse memory only | Complete |
|---|---:|---:|
| intact correct-state rate | 0.68 | 0.72 |
| destroyed correct-state rate | 1.00 | 1.00 |
| destroyed resurrection rate | 0.00 | 0.00 |
| destroyed ROI MAE | 39.38 | 41.21 |
| destroyed boundary MAE | 29.54 | 31.47 |
| destroyed outside MAE | 16.37 | 18.90 |

Complete versus Sparse memory only:

- destroyed ROI: **−4.65%** relative improvement (worse);
- destroyed boundary: **−6.54%** relative improvement (worse);
- destroyed outside MAE: `+2.53`;
- intact ROI: **−1.45%** relative improvement (worse).

The maximum generated-to-GT nearest-pose error was `6.74°`, above the locked
`5°` gate. This is retained as a protocol failure rather than repaired
post-hoc.

Both State Spine runs remained exact:

- one destruction event;
- final inventory exactly `{"3": 1}`;
- correct version progression;
- presentation/HUD isolation preserved.

Neutrality remained exact:

- zero-gate RGB frames bitwise equal;
- zero-gate latent maximum absolute difference `0.0`;
- zero-mask latent reference bitwise neutral.

## Manual review

The correct stone lifecycle is visible: the intact block returns, the pickaxe
attack destroys it once, and the block does not reappear at the destroyed
revisit. Visual quality does not transfer cleanly. Sparse memory leaves a
narrow semi-transparent rectangular remnant; Complete expands that repair into
a wider horizontal sky/grass blur. The paired Minecraft GT contains a clean
background at the same revisit pose.

## Interpretation and stop decision

The failure is not caused by State Spine logic and does not show that sparse
memory is useless. It specifically rejects the locked hypothesis that the
f02-fitted learned cleanup/scope gives at least 5% additional ROI and boundary
gain in f05.

No f05 threshold, gate, corrector, scope, or weight will be tuned using this
result. The paper-safe interpretation is:

> One-anchor State Spine-guided memory preserves the authoritative object
> lifecycle in a second calibrated micro-scene, but the current learned visual
> cleanup is scene-specific and does not yet provide a transferable quality
> gain.

If work continues, the scientifically clean options are either:

1. retain this as a cross-scene boundary result and keep the main claim fixed
   to f02; or
2. define a new train/calibration/test split across several micro-scenes and
   train a geometry-conditioned cleanup/scope module, with f05 remaining
   sealed from tuning.

More f05-specific loss/gate tuning is not justified.

## Artifacts

- `outputs/visual_coupler_phase3_second_microscene_f05_v1/report.json`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/summary.md`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/f05_sparse_vs_complete_world.mp4`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/f05_sparse_vs_complete_hud.mp4`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/f05_destroyed_revisit_contact.png`.
