# 2026-07-28 — Stage 3B v7 Train cache and smoke

## Scope

Stage 3B performed the two preregistered actions allowed after the six Train
micro-scenes passed collection validation:

1. construct the frozen-OASIS/VAE latent cache from `v7_t00`–`v7_t05`;
2. run exactly one eight-update Train-only Visual Coupler v7 smoke test.

No Dev or sealed Test path was opened, viewed, indexed or encoded. The smoke
run was not used to select a checkpoint, alter a loss weight or compare model
capacity.

The exact inference and training contract was written before cache encoding:

- `research/VISUAL_COUPLER_V7_METHOD_CONTRACT_2026-07-28.md`.

## Locked method

The new module is
`GeometryBoundedSceneConditionedVisualCoupler`. It jointly reads the current
noisy OASIS tokens, an aligned version-matched reference, visible local scene
context, eight State Spine object fields and six pose features. Its last
operation multiplies the residual by the deterministic projected-object
support plus one patch-token ring.

- Visual Coupler v7 parameters: **237,378**;
- OASIS and VAE: fully frozen;
- old fixed-f02 corrector, adaptive scope and row-wise v6 branch: disabled;
- reference projection: strength 0.85 at every DDIM10 step;
- supervised replay timesteps: 299 and 99;
- zero gate and zero mask/support: bitwise neutral in latent and RGB;
- no time-aligned evaluation-trajectory reference bank.

The destroyed reference is one separate frontal calibration anchor per Train
scene. The intact reference is the initial observed object state. Alignment is
deterministic latent crop/resize with bilinear interpolation and
`align_corners=False`; no learned or hidden rotation warp is used.

## Train-only cache

Status: `PASS_V7_TRAIN_CACHE`.

The cache contains:

- 6 Train scenes;
- 192 paired timepoints;
- 384 state records;
- 48 nominal four-frame stable sequences;
- 32 intact and 32 destroyed records per scene.

Tensor inventory:

| tensor | shape |
|---|---:|
| State Spine state | 384 × 64 |
| action | 384 × 25 |
| patch mask | 384 × 9 × 16 |
| latent mask | 384 × 18 × 32 |
| hard support | 384 × 9 × 16 |
| boundary ring | 384 × 9 × 16 |
| pose features | 384 × 6 |
| target latent | 384 × 16 × 18 × 32 |
| aligned reference latent | 384 × 16 × 18 × 32 |

Only 36 unique RGB files required VAE encoding because accepted stable frames
contain exact duplicates. Mean MPS encode time was 0.0733 s per unique image.
Across 12 recorded round-trip samples, maximum normalized RGB MAE was 0.04023.

Primary artifacts:

- `outputs/visual_coupler_v7_train_cache/report.json`;
- `outputs/visual_coupler_v7_train_cache/train_cache.pt`;
- `outputs/visual_coupler_v7_train_cache/train_manifest.jsonl`.

## Eight-update smoke

Status: `PASS_V7_SMOKE` for pipeline validity only.

The fixed run used:

- seed `2026072501`;
- 8 optimizer updates;
- one locked pair from each of the six Train scenes plus two left-turn pairs;
- AdamW, learning rate `5e-5`, no weight decay;
- locked loss weights `1.0 / 0.5 / 0.1 / 0.25 / 0.25`;
- DDIM10 rollouts and t=299/t=99 gradient replays.

All eight updates completed in 41.96 s of training-only time. Every loss and
gradient was finite, every gradient norm was positive, the trainable weights
changed, OASIS/VAE received no gradients, and the saved checkpoint passed a
strict fresh-module round trip.

The four Train-only RGB probes gave:

| diagnostic | mean ROI RGB MAE |
|---|---:|
| before the eight updates | 15.3502 |
| after the eight updates | 15.3535 |
| relative change | +0.0213% |

Manual inspection agrees with the metric: before and after are visually almost
indistinguishable. This is neither a meaningful gain nor a meaningful
regression. It is expected for an eight-update plumbing smoke and must not be
reported as learned transfer.

The nominal temporal term was exactly zero throughout the run. The selected
four-frame sequences are static stable endpoint duplicates, so adjacent state,
pose and target latents provide no temporal difference. The interface and
backward path were exercised, but this cache subset does not supply temporal
learning signal. This must be resolved or explicitly removed before claiming a
temporal-loss contribution.

Primary artifacts:

- `outputs/visual_coupler_v7_smoke/report.json`;
- `outputs/visual_coupler_v7_smoke/visual_coupler_v7_smoke.pt`;
- `outputs/visual_coupler_v7_smoke/train_only_rgb_ab.png`.

The smoke checkpoint is retained for reproducibility, not as a selected model.

## Retained execution issues

Two non-algorithmic issues occurred and were corrected without rerunning or
changing the training budget:

1. The first launch stopped before any optimizer update because the RGB
   diagnostic added an extra dimension to an already time-shaped latent mask.
   The diagnostic now reshapes the last 18×32 dimensions explicitly.
2. The completed run initially printed `FAIL` because the intentionally false
   field `dev_test_paths_indexed` was included in a generic `all()` pass
   aggregation. The field was changed to the equivalent positive assertion
   `dev_test_paths_not_indexed: true`. All numeric results and checkpoint bytes
   remained unchanged.

## Decision

Stage 3B passes its intended engineering and scientific-integrity gate:

- the six-scene Train cache is valid;
- the new 237,378-parameter module runs through frozen OASIS;
- hard support, freezing, gradients, checkpoint IO and bitwise neutrality are
  valid;
- the smoke does **not** establish visual improvement.

The next preregistered experiment is the 384-update Train-only run with
checkpoints at 96/192/288/384, followed by selection on three Dev scenes.
Before attributing any benefit to `L_temporal`, the main training inputs must
contain genuinely changing visible poses/targets; repeating static endpoint
frames would leave that term vacuous. This is a data-coverage correction, not
a reason to access sealed Test or start a parameter sweep.
