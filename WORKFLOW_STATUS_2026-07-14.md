# WorldBridge × OASIS workflow status — 2026-07-14

## Locked protocol

- OASIS and the VAE remain frozen; only the spatial Adapter is trained.
- Training groups: `g00–g07`.
- Development validation/checkpoint selection: `g08–g11`.
- Blind groups: `g12–g15`; their payloads have not been indexed or loaded.
- Inference distribution: exact DDIM10 (`99, 199, …, 999`) with an 8-frame
  context.
- RGB acceptance is separate from latent-state retrieval. Temporal rollout is
  not allowed until single-frame RGB passes.
- Provisional RGB floor: mean intact and destroyed target-mask MAE at most 20,
  with every destroyed group at most 20.

## Implemented model

The current invariant token-aware Adapter (`v3`) uses only Bridge fields that
describe the target object's visual state:

- target material one-hot (`20–25`);
- target present (`30`);
- break progress (`31`).

It intentionally excludes camera, projected screen coordinates, instance ID,
hit depth and state version. Unit tests verify that excluded nuisance fields do
not change the output, included object state does, checkpoint restore is exact,
and a zero mask remains bitwise neutral. The Adapter has 150,801 trainable
parameters.

## Completed controlled experiments

### 1. Token-aware invariant screen

Two train-only folds over `g00–g07` both passed:

| Fold | Overall retrieval | Destroyed | Intact | Minimum group |
|---|---:|---:|---:|---:|
| `g00–g03 → g04–g07` | 90.0% | 100.0% | 80.0% | 70.0% |
| `g04–g07 → g00–g03` | 95.0% | 92.5% | 97.5% | 85.0% |

Report: `outputs/token_aware_invariant_v3_balanced_screen/report.json`.

### 2. Formal cached DDIM10 training

The pre-registered `g00–g07 → g08–g11` run passed at epoch 20:

- validation masked-loss improvement: 36.664%;
- overall state retrieval: 87.5%;
- destroyed retrieval: 75.0%;
- intact retrieval: 100.0%;
- minimum group retrieval: 80.0%;
- train retrieval: 100.0%.

Checkpoint and report:

- `outputs/token_aware_invariant_v3_formal_ddim10/multigroup_adapter.pt`;
- `outputs/token_aware_invariant_v3_formal_ddim10/report.json`.

### 3. RGB A/B at the learned gate

This run was `NO_GO`. The zero mask remained RGB- and latent-bitwise neutral,
but all destroyed cases failed visually. The learned gate was too weak to
remove the block.

Report: `outputs/token_aware_invariant_v3_formal_rgb_ab/report.json`.

### 4. Gate sweep and fixed gate ×4

Gate ×4 made all intact/destroyed state comparisons point in the correct
direction, but the removed block became a pale blue/white translucent ghost.
The fixed-gate development result was still `NO_GO`:

- mean intact MAE: 14.44;
- mean destroyed MAE: 30.17;
- maximum destroyed MAE: 43.92.

Report: `outputs/token_aware_invariant_v3_formal_rgb_ab_gate4/report.json`.

### 5. Memory-bounded on-policy DDIM refinement

An exact-DDIM10 trajectory is first generated under `no_grad`; one sampled
trajectory state is then replayed with gradients. This keeps only one OASIS
graph in memory and fits the 16 GB M2 Pro. The full 160-step target-mask run
passed latent validation, but RGB remained `NO_GO`:

- latent final-x0 loss improvement: 29.889%;
- all development state/group retrievals: 100%;
- mean intact RGB MAE: 14.32;
- mean destroyed RGB MAE: 28.07;
- maximum destroyed RGB MAE: 31.24.

Artifacts:

- `outputs/token_aware_invariant_v3_onpolicy_mask_full160/report.json`;
- `outputs/token_aware_invariant_v3_onpolicy_mask_full160_rgb_ab/report.json`;
- `outputs/token_aware_invariant_v3_onpolicy_mask_full160_rgb_ab/heldout_rgb_ab_contact_sheet.png`;
- `outputs/token_aware_invariant_v3_onpolicy_mask_full160_rgb_ab/heldout_rgb_ab_demo.mp4`.

### 6. Decoded-pixel supervision pilot

A one-step memory probe first proved that backpropagation through the frozen VAE
decoder fits memory and does not create OASIS/VAE gradients. A locked 64-step
pilot then added target-mask decoded RGB L1 with weight 1.0.

Latent validation passed (23.459% final-x0 loss reduction and 100% state/group
retrieval), but RGB did not improve:

- mean intact RGB MAE: 12.60;
- mean destroyed RGB MAE: 30.14;
- maximum destroyed RGB MAE: 36.13;
- all 8 relative state comparisons win;
- zero-mask RGB and latent remain bitwise neutral.

The contact sheet confirms a translucent replacement/ghost rather than a clean
background reconstruction. This is worse than the 160-step latent-only result
(mean destroyed MAE 28.07), so a longer pixel-loss run is not justified.

Artifacts:

- `outputs/token_aware_invariant_v3_onpolicy_pixel_pilot64/report.json`;
- `outputs/token_aware_invariant_v3_onpolicy_pixel_pilot64/onpolicy_adapter.pt`;
- `outputs/token_aware_invariant_v3_onpolicy_pixel_pilot64_rgb_ab/report.json`;
- `outputs/token_aware_invariant_v3_onpolicy_pixel_pilot64_rgb_ab/heldout_rgb_ab_contact_sheet.png`;
- `outputs/token_aware_invariant_v3_onpolicy_pixel_pilot64_rgb_ab/heldout_rgb_ab_demo.mp4`.

### 7. Final-DDIM-step pixel supervision

The preceding pixel pilot cycled over all ten trajectory states, so only about
one tenth of its updates directly supervised the x0 that becomes the generated
frame. A controlled 64-step run changed only this choice and fixed every replay
to the final `t=99` DDIM state.

This improved RGB relative to the cycling pixel pilot, but remained `NO_GO`:

- latent final-x0 loss improvement: 5.839%;
- all development state/group retrievals: 100%;
- mean intact RGB MAE: 10.47;
- mean destroyed RGB MAE: 26.29;
- maximum destroyed RGB MAE: 45.73 (stone, `g10`).

The mean did not reach the pre-registered continuation threshold of 25.07, and
the maximum error became substantially worse. A training-group RGB diagnosis
gave mean destroyed MAE 16.29; the two training stone groups scored 13.37 and
22.24 while validation stone scored 45.73. This localizes the failure to
view/arena generalization rather than a complete inability to remove stone.

Artifacts:

- `outputs/token_aware_invariant_v3_finalstep_pixel_pilot64/report.json`;
- `outputs/token_aware_invariant_v3_finalstep_pixel_pilot64_rgb_ab/report.json`;
- `outputs/token_aware_invariant_v3_finalstep_pixel_pilot64_rgb_ab/heldout_rgb_ab_contact_sheet.png`;
- `outputs/token_aware_invariant_v3_finalstep_pixel_pilot64_rgb_train_diagnosis/report.json`.

### 8. Strict paired two-view cache

The source episodes already contained one additional independent view per group:
the final zero-action frame after destruction particles settle and before the
scripted turn begins. It was paired by transition index with the no-attack
episode and combined with the existing stable-revisit view.

Preparation passed:

- 24 independent paired views over `g00–g11`;
- 48 state samples and 45 unique RGB images;
- maximum paired RGB MAE outside the target mask: 0.112;
- minimum largest-difference-component fraction: 97.84%;
- frozen-VAE cache shape: `[48, 16, 18, 32]`;
- no `g12–g15` payload indexed.

Artifacts:

- `outputs/spatial_state_adapter_multiview_v1/preparation_report.json`;
- `outputs/spatial_state_adapter_multiview_v1/paired_view_contact_sheet.png`;
- `outputs/spatial_state_adapter_multiview_v1/multiview_manifest.jsonl`;
- `outputs/spatial_state_adapter_multiview_v1/multiview_latents.pt`;
- `outputs/spatial_state_adapter_multiview_v1/latent_encoding_report.json`.

### 9. Paired two-view final-step training

A fixed 128-step run preserved the previous eight updates per independent
training view while doubling training pairs from 8 to 16. It kept the same
formal checkpoint, gate, learning rate, pixel weight and final-step policy.

The run was `NO_GO` at the preregistered latent gate:

- final-x0 target-mask MSE increased 4.337% from its starting value;
- all eight development views still retrieved both states correctly (100%);
- all group margins remained positive; minimum group margin was 0.729;
- the failure is therefore reconstruction quality, not state-direction collapse.

Per the locked protocol, RGB generation and temporal rollout were skipped after
this latent gate failed. More steps or post-hoc threshold changes are not
permitted for this run.

Artifacts:

- `outputs/token_aware_invariant_v3_multiview_finalstep128/report.json`;
- `outputs/token_aware_invariant_v3_multiview_finalstep128/onpolicy_multiview_adapter.pt`.

## Current scientific conclusion

The current system has demonstrated that WorldBridge state can control the
correct local OASIS region, distinguish intact from destroyed state, and remain
exactly neutral when disabled. It has not demonstrated consistently correct
block removal on new views. The remaining error is not a state-recognition
failure: the Adapter strongly changes the correct tokens, but its independent
per-token transform does not reliably reconstruct the occluded ground from
neighboring scene evidence.

The best mean development RGB result is the final-step pixel pilot at 26.29,
but its worst group is 45.73. The more balanced 160-step latent-only checkpoint
has mean/max destroyed MAE 28.07/31.24. Neither reaches the relaxed local floor
of 20, so neither is accepted for temporal rollout.

## Stop condition and next stage

Do not spend more compute on the v3 per-token objective and do not open
`g12–g15`. The next controlled stage is an architecture screen, not another
longer fit:

1. add a small 3×3 token-mixing path in the Adapter bottleneck so target tokens
   can read a one-token halo of surrounding ground/context;
2. keep the invariant Bridge feature whitelist, frozen OASIS/VAE, exact zero
   gate, masked output and total parameters below one million;
3. prove bitwise zero-mask neutrality and nuisance-field invariance in unit
   tests before training;
4. choose the mixing bottleneck with train-only leave-group-out folds on
   `g00–g07`; do not tune it on the repeatedly observed development groups;
5. run one locked two-view `g08–g11` latent and RGB validation with the same
   absolute MAE floor and visual ghost check;
6. only after single-frame RGB passes, add the 8-frame-boundary rollout and
   turn-away/return memory test;
7. access `g12–g15` once, only after all design choices are frozen.

This changes the missing capability—local background communication—while
retaining the low-parameter and 16 GB deployment constraints.

## v4 architecture gate

The one-token-halo mixing Adapter (`token_mixing_invariant_v4`) is now
implemented. It preserves the v3 invariant state whitelist and strict masked
output, and adds a depthwise 3×3 plus pointwise mixer in the 64-dimensional
token bottleneck. The production model has 155,473 trainable parameters.

Unit and regression tests passed, including bitwise zero-gate neutrality,
strict mask localization, nuisance-field invariance, one-token receptive-field
limits, deterministic initialization and exact checkpoint restoration.

The pre-registered train-only two-fold screen over `g00–g07` passed in both
directions:

| Fold | Overall retrieval | Destroyed | Intact | Minimum group | Loss improvement |
|---|---:|---:|---:|---:|---:|
| `g00–g03 → g04–g07` | 85.0% | 97.5% | 72.5% | 60.0% | 0.881% |
| `g04–g07 → g00–g03` | 90.0% | 82.5% | 97.5% | 75.0% | 0.763% |

Report: `outputs/token_mixing_invariant_v4_balanced_screen/report.json`.
Neither fold indexed `g08–g15` payloads. Compared with v3, v4 has essentially
equal mean masked-loss improvement (0.822% versus 0.829%) and lower mean state
retrieval (87.5% versus 92.5%). It nevertheless qualifies for the single locked
development run because the screen cannot measure the intended RGB background
reconstruction benefit.

The locked formal v4 run uses `g00–g07` for training and `g08–g11` for
checkpoint selection, 20 epochs, eight updates per group, exact DDIM10,
state-balanced loss and rank loss on every update. Acceptance requires at least
5% masked-loss reduction, 80% mean retrieval, 70% minimum-group retrieval,
70% retrieval for each object state, positive margin for every group, and a
stronger effect inside the target mask. No threshold or hyperparameter may be
changed after this run begins. `g12–g15` remain blind.

## v4 formal outcomes

### Cached exact-DDIM10 latent gate

The locked formal run passed at epoch 20:

- masked-loss improvement: 37.772%;
- overall state retrieval: 91.25%;
- destroyed retrieval: 82.5%;
- intact retrieval: 100%;
- minimum group retrieval: 80%;
- training retrieval: 100%.

Artifacts:

- `outputs/token_mixing_invariant_v4_formal_ddim10/report.json`;
- `outputs/token_mixing_invariant_v4_formal_ddim10/multigroup_adapter.pt`.

### Single-view final RGB gate

The learned-gate RGB run was `NO_GO`:

- mean intact target-mask MAE: 12.99;
- mean destroyed target-mask MAE: 80.44;
- maximum destroyed target-mask MAE: 89.76;
- only four of eight individual state comparisons won;
- zero-mask RGB and latent remained bitwise neutral.

Visual inspection shows that the destroyed-state outputs remain almost
identical to the intact block, rather than producing only a pale residual. The
v4 result is effectively unchanged from v3 at its learned gate (v3 mean/max
destroyed MAE 80.14/89.37). Cached diffusion-space training therefore does not
exercise the new mixer strongly enough to alter the final DDIM frame.

Artifacts:

- `outputs/token_mixing_invariant_v4_formal_rgb_ab/report.json`;
- `outputs/token_mixing_invariant_v4_formal_rgb_ab/heldout_rgb_ab_contact_sheet.png`;
- `outputs/token_mixing_invariant_v4_formal_rgb_ab/heldout_rgb_ab_demo.mp4`.

### Paired two-view final-step refinement

The v4 Adapter was then tested under the exact fixed 128-state-update protocol
previously used for v3. The only model variable was the token-mixing
architecture. Checkpoint serialization was extended to preserve the v4 format;
the training objective and acceptance thresholds were unchanged.

This run was also `NO_GO`:

- step 64 final-x0 loss improvement: 3.614%;
- fixed step 128 improvement: 1.078% (required 5%);
- all state, group and paired-view retrievals: 100%;
- every group retained positive margin;
- v3 under the same protocol ended at -4.337%.

The mixer was not a dead branch: from the formal to the refined checkpoint, the
depthwise and pointwise mixer weights changed by 1.06% and 2.38% relative L2.
The improvement peaked midway and then regressed while per-example gradients
were clipped heavily. The evidence supports a modest architectural benefit but
an unstable small-data optimizer, not successful RGB reconstruction. Per the
locked protocol, no RGB or temporal rollout was run from this checkpoint.

Artifacts:

- `outputs/token_mixing_invariant_v4_multiview_finalstep128/report.json`;
- `outputs/token_mixing_invariant_v4_multiview_finalstep128/onpolicy_multiview_adapter.pt`.

All v4 runs kept `g12–g15` blind. The next controlled experiment should remain
inside `g00–g07`: accumulate the intact and destroyed members of each paired
view into one optimizer update, then screen the fixed update horizon in both
arena directions. This directly addresses the observed per-state gradient
variance without increasing model size or weakening the absolute RGB floor.
Only a train-only two-fold pass may authorize another single locked development
run; the blind set must remain closed.

## Reproducible entry points

- `train_spatial_adapter_multigroup_cached.py`: cached exact-DDIM10 training.
- `train_spatial_adapter_onpolicy_ddim.py`: memory-bounded on-policy DDIM and
  optional decoded-pixel supervision.
- `prepare_minecraft_spatial_adapter_multiview.py`: strict g00–g11 paired-view
  preparation and mask audit.
- `encode_minecraft_spatial_adapter_multiview_latents.py`: frozen-VAE paired
  cache encoding.
- `train_spatial_adapter_onpolicy_multiview.py`: fixed two-view final-step
  refinement and latent gate.
- `eval_spatial_adapter_rgb_ab.py`: RGB/latent neutrality and state A/B gate.
- `diagnose_spatial_adapter_multigroup_timesteps.py`: state/timestep diagnosis.
- `test_token_aware_spatial_state_adapter.py`: invariant Adapter tests.
- `test_token_mixing_spatial_state_adapter.py`: one-token-halo v4 tests.
- `test_spatial_adapter_onpolicy_ddim.py`: DDIM x0 reconstruction test.
- `test_spatial_adapter_multiview.py`: paired-view grouping and tensor contracts.

## v4.1 zero-residual paired optimization

The v4 mixer now zero-initializes its pointwise residual and can warm-start
from v3 with bitwise-identical output at a nonzero gate. Destroyed and intact
members of one paired view accumulate into one optimizer update, keeping one
gradient graph in memory at a time. Unit tests passed for exact v3-to-v4
equivalence, strict mask localization, checkpoint restore and the sub-million
parameter budget (155,473 parameters).

The preregistered train-only bidirectional screen passed. Both directions first
met every criterion at 192 state replays:

- g00-g03 -> g04-g07: 8.264% correct-x0 MSE reduction and 100% retrieval;
- g04-g07 -> g00-g03: 8.030% reduction, 93.75% overall retrieval, 100%
  destroyed retrieval and 87.5% intact retrieval;
- both directions also passed at 256, but the earliest-common policy locked
  the formal horizon at 192.

The single locked g00-g07 -> g08-g11 formal latent run was `NO_GO`. Retrieval
remained 100% for both states and every group, but correct-x0 MSE changed from
0.492115 to 0.513454, a 4.336% regression rather than the required 5%
improvement. g08, g10 and g11 improved slightly; the dirt group g09 degraded
enough to dominate the mean. RGB and temporal evaluation were therefore
skipped.

Artifacts:

- `outputs/token_mixing_invariant_v4_1_paired_screen/report.json`;
- `outputs/token_mixing_invariant_v4_1_formal_multiview/report.json`;
- `outputs/token_mixing_invariant_v4_1_formal_workflow/report.json`.

## Balanced-factorial controlled dataset v3

The v2 design confounded block material with camera/yaw and exposed each
material to only two training observation combinations. A new plan crossed
four materials with all four arenas, cameras, yaw offsets and pitch offsets,
using two replicates per arena/material. The split was locked before collection:
24 train-pool groups and eight formal-holdout groups, with two holdouts per
material.

All 96 real-Minecraft episodes and all 32 counterfactual triplets passed. Group
f29 initially failed because a left-edge startup render difference persisted
through tick 18; the run stopped fail-closed. Its failed sessions/report were
archived, then only f29 was recollected with warmup increased from 40 to 80
ticks. The unchanged validator then passed with pre-event high-amplitude
difference reduced from 1.175% to zero.

The built dataset contains 23,040 ticks, 7,584 RGB observations, 32 destroy
events, 1,536 stable state-supervision observations and zero RGB drops. Full
integrity validation passed all 20 checks, including image/source/voxel hashes,
tracked target state, exact paired camera/player trajectories, preregistered
split, privacy and counterfactual-mask agreement (minimum IoU 1.0).

Only the 24 train-pool groups have been prepared and VAE-encoded: 48 paired
views, 96 state samples and 78 unique RGB images, producing float32 latents of
shape `[96,16,18,32]`. The eight formal-holdout payloads remain unprepared and
unindexed. The next step is to make the trainer group IDs/cache source dynamic,
perform all architecture and horizon selection inside the train pool, then
open the independent holdout exactly once.

Artifacts:

- `outputs/minecraft_collection_v3/plan.json`;
- `datasets/minecraft_controlled_v3/dataset.json`;
- `datasets/minecraft_controlled_v3/validation.json`;
- `outputs/spatial_state_adapter_multiview_v3_train_pool/preparation_report.json`;
- `outputs/spatial_state_adapter_multiview_v3_train_pool/latent_encoding_report.json`;
- `outputs/spatial_state_adapter_multiview_v3_train_pool/multiview_latents.pt`.

## v4.2 balanced-factorial screen and formal result

The multiview trainer now discovers cache groups from its manifest and accepts
an explicit cache source and external-holdout contract. Training budgets are
normalized as optimizer updates per paired view rather than copying one total
step count between differently sized splits. The 24 train-pool groups were
partitioned into two 12-group folds with exactly matching material, arena,
replicate, camera, yaw and pitch marginals. The preregistered horizons were
four, eight and twelve updates per paired view (192/384/576 state replays per
screen direction).

The bidirectional train-pool screen passed and selected the earliest common
horizon, four updates per paired view:

- fold A -> B at 192 replays: 2.618% correct-x0 MSE reduction, 97.92% overall
  retrieval and 75% minimum group retrieval;
- fold B -> A at 192 replays: 3.617% reduction, 97.92% overall retrieval and
  75% minimum group retrieval;
- every group had a positive correct-state margin in both directions;
- the equivalent fixed budget for all 24 training groups was therefore locked
  at 384 state replays, not the screen's absolute 192.

Only after this selection was locked were the eight formal-holdout groups
prepared and encoded. Their 16 paired views and 32 state samples passed the
same mask/camera audit. The formal cache has 128 aligned records across 32
group-disjoint groups. A post-opening novelty audit found an important claim
limit: 16/32 holdout records are pixel-novel relative to the train cache, but
only 2/16 paired views have both state images pixel-novel. Identical backgrounds
arise when a destroyed block removes material identity, and identical intact
frames arise for repeated material/camera combinations. The split therefore
tests controlled compositional groups, not image-disjoint or new-scene
generalization.

The single locked 24-group -> 8-group formal latent run passed:

- exactly four optimizer updates per paired view / 384 state replays;
- correct-x0 MSE reduction: 3.450% (required 2%);
- aggregate, destroyed and intact state retrieval: 100%;
- minimum group retrieval: 100%;
- minimum group correct-state margin: 0.548;
- zero-mask Adapter behavior remained bitwise neutral.

The fixed checkpoint then underwent a preregistered 16-view same-noise RGB A/B
gate and received `NO_GO`:

- correct paired state won on 16/16 views;
- individual state won on 31/32 comparisons;
- mean intact target-mask MAE improved from the original OASIS baseline 14.33
  to 8.41;
- mean destroyed target-mask MAE improved from 70.17 to 20.99, narrowly above
  the fixed maximum of 20;
- worst destroyed MAE was 46.39 on `f31_stable_revisit`;
- both fully pixel-novel pairs had correct pair/state retrieval and mean
  destroyed MAE 10.91, but this subgroup is too small for acceptance;
- visual inspection shows a translucent rectangular remnant rather than clean
  background reconstruction, especially for large close-range masks.

Temporal evaluation was stopped fail-closed. The evidence now supports a
specific conclusion: v4.2 reliably learns object state direction and spatial
location and removes roughly 70% of the baseline destroyed-region error, but
does not yet perform complete background reconstruction. The next train-pool
experiment should target the remaining deletion error without using the opened
formal holdout for tuning: diagnose the persistently heavy global gradient
clipping, test destroyed-state-weighted supervision, and compare a larger
spatial context or multi-DDIM-step truncated loss. Any new variant requires a
new image/scene-disjoint Minecraft blind set for an uncontaminated final claim.

Artifacts:

- `outputs/token_mixing_invariant_v4_2_factorial_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_2_factorial_screen/report.json`;
- `outputs/spatial_state_adapter_multiview_v3_formal_holdout/preparation_report.json`;
- `outputs/spatial_state_adapter_multiview_v3_formal_holdout/latent_encoding_report.json`;
- `outputs/spatial_state_adapter_multiview_v3_formal_cache/merge_report.json`;
- `outputs/token_mixing_invariant_v4_2_formal_latent/formal_summary.json`;
- `outputs/token_mixing_invariant_v4_2_formal_latent/onpolicy_multiview_adapter.pt`;
- `outputs/token_mixing_invariant_v4_2_formal_rgb/report.json`;
- `outputs/token_mixing_invariant_v4_2_formal_rgb/formal_rgb_ab_contact_sheet.png`;
- `outputs/token_mixing_invariant_v4_2_formal_rgb/formal_rgb_ab_demo.mp4`.

## v4.3 destroyed-state weighted train-pool screen

Following the v4.2 RGB failure, the absolute RGB policy was relaxed only where
the local-device objective permits a small residual: mean intact/destroyed
target-mask MAE at most 25 instead of 20. State retrieval, zero-mask bitwise
neutrality and mask localization were unchanged. A separate worst-case
destroyed MAE ceiling of 45 prevented one severe view from being hidden by the
mean.

The only training change was a destroyed:intact loss ratio of 2:1. Pair loss
was divided by the total weight, so this changed the gradient direction without
increasing its overall scalar scale. Both balanced train-pool directions used
the already selected four updates per paired view / 192 state replays. The
opened v3 formal holdout was not indexed by this screen.

Both directions passed the latent and relative-state tests, but weighting was
slightly worse than the v4.2 equal-weight latent result:

- fold A -> B: 2.191% x0 MSE reduction versus v4.2's 2.618%;
- fold B -> A: 3.151% reduction versus v4.2's 3.617%;
- both retained 97.92% latent state retrieval.

RGB results were strong in the mean but not stable in the worst case:

- A -> B: 24/24 pair wins, 48/48 state wins, mean intact/destroyed MAE
  10.43/21.61 and maximum destroyed MAE 40.16 (`PASS`);
- B -> A: 24/24 pair wins, 48/48 state wins, mean intact/destroyed MAE
  10.41/22.87, but maximum destroyed MAE 51.80 (`NO_GO`);
- the failure was `f24_stable_revisit`, a fully pixel-novel close-range grass
  block. Visual inspection confirmed a large translucent sky/grass rectangle,
  not a harmless metric outlier.

The bidirectional screen is therefore `NO_GO`. Relaxing the maximum to 55 after
seeing the result would invalidate the preregistration and accept a visibly
damaging frame. Extra destroyed-state weight preserves state direction but does
not solve large-mask background reconstruction. The next candidate should
change one structural variable inside the train pool: either a wider spatial
context than the current 3x3 token mixer, or gradient-bearing supervision at
more than the final DDIM step. No new blind set should be collected until such
a candidate passes both train-pool directions.

Artifacts:

- `outputs/token_mixing_invariant_v4_3_destroyed_weight_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_3_destroyed_weight_screen/report.json`;
- `outputs/token_mixing_invariant_v4_3_destroyed_weight_screen/fold_a_to_b/rgb/report.json`;
- `outputs/token_mixing_invariant_v4_3_destroyed_weight_screen/fold_b_to_a/rgb/report.json`;
- `outputs/token_mixing_invariant_v4_3_destroyed_weight_screen/fold_b_to_a/rgb/f24_stable_revisit_generated_destroyed.png`.

## v4.4 two-token wide-context screen

The next isolated variable was spatial read context. The depthwise mixer grew
from 3x3 to 5x5, allowing each edited token to read a two-token halo while the
returned residual remained multiplied by the unchanged authoritative mask.
The change added only 1,024 parameters (155,473 -> 156,497). Unit tests proved
that two-away tokens affect the target residual, three-away tokens do not,
mask-external outputs remain bitwise zero, and a v3 warm-start is still bitwise
equivalent before training.

Training returned to equal destroyed/intact weights. Folds, four-pair-pass
budget, latent threshold and relaxed RGB policy were identical to v4.3, so the
only model variable was the 5x5 receptive field. Both train-pool directions
passed latent validation:

- fold A -> B: 2.536% x0 MSE reduction and 97.92% retrieval;
- fold B -> A: 3.450% reduction and 97.92% retrieval;
- these are effectively tied with the 3x3 equal-weight v4.2 results (2.618%
  and 3.617%), indicating no latent-consistency regression.

RGB again passed in one direction but failed the worst-case gate in the other:

- A -> B: 48/48 state wins, intact/destroyed mean MAE 9.57/21.98 and maximum
  destroyed MAE 40.57 (`PASS`);
- B -> A: 48/48 state wins, intact/destroyed mean MAE 9.45/23.00 and maximum
  destroyed MAE 51.49 (`NO_GO`);
- mask-internal effects remained more than 100x stronger than external effects,
  and zero-mask RGB/latent outputs remained bitwise neutral.

The wider context therefore improves intact reconstruction slightly and keeps
global consistency intact, but it does not remove the large close-range ghost.
The worst-case result is nearly identical to v4.3 (51.49 versus 51.80), so lack
of spatial neighbor access is not the primary bottleneck. The next justified
single-variable experiment is gradient-bearing supervision at an additional
earlier DDIM step; this costs more compute but does not require a wider write
mask or larger model. No new blind set was opened or collected.

Artifacts:

- `outputs/token_mixing_invariant_v4_4_wide_context_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_4_wide_context_screen/report.json`;
- `outputs/token_mixing_invariant_v4_4_wide_context_screen/fold_a_to_b/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_4_wide_context_screen/fold_b_to_a/rgb/formal_rgb_ab_demo.mp4`.

## v4.5 early-and-final DDIM supervision screen

The next isolated variable was denoising time. The 5x5 Adapter, strict write
mask, balanced folds, four-pair-pass budget, equal state weights and RGB gates
were unchanged. Each state replay retained the final `t=99` x0 loss and added
an equal-weight `t=299` x0 loss. The two OASIS graphs were replayed and
backpropagated sequentially, so peak graph memory remained bounded while
gradient forward compute doubled from 192 to 384 per direction.

Both directions passed latent validation:

- A -> B: 8.782% final-x0 MSE reduction and 97.92% retrieval;
- B -> A: 12.963% reduction and 97.92% retrieval.

RGB deletion improved materially in both directions:

- A -> B: intact/destroyed mean MAE 9.75/19.65 and maximum destroyed MAE
  38.07 (`PASS`), versus v4.4's 9.57/21.98/40.57;
- B -> A: intact/destroyed mean MAE 9.50/20.38 and maximum destroyed MAE
  46.64 (`NO_GO`), versus v4.4's 9.45/23.00/51.49;
- all 48/48 individual states and 24/24 pairs won in both directions;
- zero-mask RGB/latent neutrality and strict inside-over-outside localization
  remained intact.

The bidirectional result is still `NO_GO` because `f24_stable_revisit` exceeds
the locked worst-case limit of 45 by 1.64. Nevertheless this is the first
single-variable change that consistently reduces the close-range ghost in both
folds. Across the 48 evaluation views, destroyed MAE correlates strongly with
raw target-mask area (`r=0.735`), and the largest mask is the worst sample.

Artifacts:

- `outputs/token_mixing_invariant_v4_5_multistep_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_5_multistep_screen/report.json`;
- `outputs/token_mixing_invariant_v4_5_multistep_screen/fold_a_to_b/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_5_multistep_screen/fold_b_to_a/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_5_multistep_screen/fold_b_to_a/rgb/f24_stable_revisit_generated_destroyed.png`.

## v4.6b area-aware destroyed RGB loss screen

An initial v4.6 launch was stopped before validation because thresholds had
been calibrated from evaluator visualization masks, which are scaled to 0.3,
instead of raw binary training masks. This would have applied the maximum
weight to nearly every sample and violated the intended single-variable
contract. The aborted run is retained and explicitly marked; it is not used as
evidence.

Raw train-pool masks have mean area 0.0325–0.0871 with a clean gap between
0.0413 and 0.0732. The corrected v4.6b preregistered a destroyed-state RGB-only
multiplier that stays 1.0 through area 0.050, rises linearly, and reaches 2.0
at 0.085. Intact samples, latent loss, normal-size masks and every v4.5 setting
were unchanged. A smoke test confirmed multipliers of 1.0 for normal masks,
1.663 for a large initial view and 2.0 for the largest revisit view.

Both latent directions passed, and A -> B RGB improved slightly:

- A -> B: 8.787% latent reduction, 100% retrieval, intact/destroyed mean MAE
  9.76/19.49 and maximum destroyed MAE 37.98 (`PASS`);
- B -> A: 12.773% latent reduction, 97.92% retrieval, intact/destroyed mean
  MAE 9.54/20.46 and maximum destroyed MAE 46.68 (`NO_GO`).

The key B -> A worst case is effectively unchanged from v4.5 (46.68 versus
46.64), and direct visual comparison shows the same translucent sky/grass
rectangle. Area-aware loss weighting therefore does not solve the remaining
background inpainting failure. Further loss-weight tuning is stopped. The next
justified step is to collect targeted, scene-diverse close-range/large-mask
destroyed-and-intact pairs, including revisit views, while reserving a new
image/scene-disjoint set for final evaluation. The previously opened formal
holdout was not indexed by either screen.

Before paying the collection cost, one bounded code diagnostic remains
justified: after the first optimizer update the logged pre-clip gradient norm
is almost constant at 203.072 and the maximum element at 20.1888 across very
different samples. A per-parameter gradient attribution probe should determine
whether this is a legitimate dominant Adapter path or an accumulation/scaling
bug. It must not tune on validation RGB. If no implementation defect is found,
the data-coverage conclusion and targeted collection plan stand.

Artifacts:

- `outputs/token_mixing_invariant_v4_6_area_loss_screen/ABORTED.json`;
- `outputs/token_mixing_invariant_v4_6b_area_loss_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_6b_area_loss_screen/report.json`;
- `outputs/token_mixing_invariant_v4_6b_area_loss_screen/fold_a_to_b/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_6b_area_loss_screen/fold_b_to_a/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_6b_area_loss_screen/fold_b_to_a/rgb/f24_stable_revisit_generated_destroyed.png`.

## v4.7 frozen token-normalization screen

The bounded gradient attribution probe confirmed that the persistent global
clip was not an accumulation bug. After the first update, `token_norm.bias`
and `token_norm.weight` contributed L2 norms of 198.84 and 40.17 respectively
to a total norm of 203.07; together they accounted for approximately 99.8% of
the squared norm. State and spatial paths were therefore scaled to about
0.49% on nearly every update.

v4.7 changed one variable from v4.5: the 2,048 warm-started LayerNorm affine
parameters were frozen, leaving 154,449 of 156,497 Adapter parameters
trainable. A diagnostic smoke run moved the dominant gradient to
`state_net.0.weight`, reduced total norm from about 203 to 7.30–9.29 and raised
the global clip scale from about 0.0049 to 0.108–0.137. OASIS, the VAE, data,
DDIM timesteps, state weights, four-pair-pass budget and masks were unchanged.

Both latent directions passed and RGB improved slightly in both folds:

- A -> B: 8.835% latent reduction, 100% retrieval, intact/destroyed mean MAE
  9.60/19.51 and maximum destroyed MAE 37.97 (`PASS`);
- B -> A: 13.443% latent reduction, 97.92% retrieval, intact/destroyed mean
  MAE 9.39/20.18 and maximum destroyed MAE 46.35 (`NO_GO`);
- all pair/state direction, zero-mask neutrality and spatial-localization
  checks passed.

This is the best train-pool result so far, but the bidirectional screen remains
`NO_GO`: the same `f24_stable_revisit` translucent rectangle exceeds the
locked ceiling by 1.35. The optimization fix should be retained, but its small
visual gain (46.64 -> 46.35 versus v4.5) confirms that code-level clipping was
not the main remaining cause. The next stage is targeted data acquisition, not
another loss or receptive-field tweak: 16 new training groups with raw mask
fractions roughly 0.06–0.10 across four materials and multiple backgrounds,
plus eight preregistered image/scene-disjoint groups kept unencoded until model
selection is complete.

Artifacts:

- `outputs/token_mixing_invariant_v4_5_gradient_diagnostic.console.log`;
- `outputs/token_mixing_invariant_v4_7_frozen_norm_screen/preregistration.json`;
- `outputs/token_mixing_invariant_v4_7_frozen_norm_screen/report.json`;
- `outputs/token_mixing_invariant_v4_7_frozen_norm_screen/fold_a_to_b/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_7_frozen_norm_screen/fold_b_to_a/rgb/formal_rgb_ab_demo.mp4`;
- `outputs/token_mixing_invariant_v4_7_frozen_norm_screen/fold_b_to_a/rgb/f24_stable_revisit_generated_destroyed.png`.

## Fixed-scene State Spine–Visual Coupler continuation (2026-07-15)

The fixed `f02` closed loop established that the original v5 Visual Coupler
has a real state-conditioned effect, but its destroyed frame still contains a
visible translucent rectangular remnant.  A Coupler-off control restores the
full block, so the apparent deletion is neither a traditional overlay nor a
video edit.  Fixed-scene fine-tuning, exact rollout-context supervision,
row-wise visible-token completion and ten dense paired `f02` views did not
remove the remnant; the original v5 checkpoint remains the best checkpoint.

A final bounded data test asked whether a frozen original-OASIS rollout from
the destroyed Minecraft prompt could serve as an on-distribution de-occlusion
teacher for the matching intact-prompt rollout under the same seed and action
sequence.  Both key stages satisfied the locked outside-ROI MAE and translation
limits, but failed the preregistered phase-correlation response floor:

- immediate destroyed view: outside-expanded-ROI MAE `3.956`, translation
  `0.054 px`, phase response `0.451`;
- destroyed revisit: outside-expanded-ROI MAE `7.237`, translation `0.068 px`,
  phase response `0.441`.

The result is therefore `NO_GO_UNALIGNED`; no Visual Coupler training was run
and the rejected tensor payload was not retained.  Further Adapter variants
and weight tuning are stopped.  The next admissible input is a small set of
strictly paired, trajectory-level de-occlusion targets whose background is
registered to the exact OASIS rollout context.  The sealed blind data remains
untouched, and the final 20-episode claim evaluation remains blocked until the
visual pilot passes.

Artifacts:

- `outputs/state_spine_visual_coupler_fixed_f02_pilot_active/metrics.json`;
- `outputs/state_spine_visual_coupler_fixed_f02_pilot_off/metrics.json`;
- `outputs/visual_coupler_f02_aligned_teacher_pilot/report.json`;
- `outputs/visual_coupler_f02_aligned_teacher_pilot/intact_prompt_original_oasis.mp4`;
- `outputs/visual_coupler_f02_aligned_teacher_pilot/destroyed_prompt_teacher_oasis.mp4`.

## Masked latent-reference consistency pilot (2026-07-15)

Research on frozen diffusion control and video inpainting suggests that large
de-occlusions need sampling-time evidence propagation, not only a learned
deletion residual.  One bounded fixed-scene mechanism was therefore tested:
at each DDIM step, the Visual Coupler softly projected the clean `x0` estimate
inside the authoritative tombstone mask toward a time-aligned background
latent generated by frozen original OASIS.  It never composited RGB pixels.
The reference strength (`0.85`) and gates were fixed before execution.

The one-seed pilot is formally `NO_GO`: destroyed ROI MAE improved from
`12.556` to `11.085` (`11.71%`), below the preregistered `15%` requirement.
Immediate destroyed MAE improved to `9.654`, while revisit MAE remained
`12.517`.  The mechanism stayed local (maximum outside effect `1.279`), the
intact path was bitwise unchanged, State Spine remained correct, and OASIS/VAE
remained frozen.  The v5 Visual Coupler still has `160,593` parameters.

Visual inspection nevertheless shows that the large rectangular remnant is
mostly removed.  A clearly labelled post-hoc diagnostic found a `76.6%` and
`77.6%` ROI-MAE reduction relative to the OASIS-generated background teacher
at the immediate and revisit views.  This diagnostic does not override the
locked `NO_GO`; it indicates that the remaining Minecraft-GT MAE is partly a
teacher/style-domain mismatch rather than the original translucent block.
No strength sweep or 20-seed promotion was run.

Artifacts:

- `outputs/visual_coupler_f02_latent_reference_pilot/preregistration.json`;
- `outputs/visual_coupler_f02_latent_reference_pilot/report.json`;
- `outputs/visual_coupler_f02_latent_reference_pilot/posthoc_teacher_similarity.json`;
- `outputs/visual_coupler_f02_latent_reference_pilot/latent_reference_world.mp4`;
- `outputs/visual_coupler_f02_latent_reference_pilot/demo_latent_reference_visual_coupler.mp4`.

## Tiny shared reference corrector pilot (2026-07-15)

The next single-variable experiment retained the `0.85` masked latent-reference
mechanism and added a shared 433-parameter depthwise/pointwise corrector.  It
was trained for 32 updates on the immediate destroyed reference only; the
destroyed revisit reference was held out as the development view.  Frozen
OASIS, frozen VAE, the v5 Visual Coupler, State Spine and all inference settings
were unchanged.

The development gate passed before closed-loop generation:

- train reference Minecraft ROI L1: `0.03767 -> 0.02273`;
- held-out revisit reference ROI L1: `0.05285 -> 0.03438` (`34.95%` reduction);
- held-out outside-reference change: `0.00082` (limit `2.0`);
- zero gate and zero mask remained bitwise neutral.

The fixed one-seed closed-loop pilot then passed every preregistered check:

- v5 destroyed ROI MAE mean: `12.556`;
- corrected-reference destroyed ROI MAE mean: `6.653` (`47.01%` reduction);
- immediate/revisit destroyed ROI MAE: `5.540 / 7.767`;
- maximum outside effect versus v5: `1.429` (limit `5.0`);
- intact initial/revisit frames remained bitwise equal to v5;
- State Spine destruction, inventory `+1`, one destruction event and state
  version all passed;
- combined Visual Coupler parameters: `161,026`, below one million.

Visual inspection confirms that the large translucent rectangle is strongly
reduced without a traditional target-block overlay.  This result is still
limited to the current small-angle fixed trajectory.  It does **not** yet prove
the required large-angle sequence where the block fully leaves the OASIS frame,
returns intact before destruction, and remains absent after destruction.

Artifacts:

- `outputs/visual_coupler_f02_reference_corrector_pilot/preregistration.json`;
- `outputs/visual_coupler_f02_reference_corrector_pilot/report.json`;
- `outputs/visual_coupler_f02_reference_corrector_pilot/reference_corrector.pt`;
- `outputs/visual_coupler_f02_reference_corrector_pilot/corrected_reference_world.mp4`;
- `outputs/visual_coupler_f02_reference_corrector_pilot/demo_corrected_reference_visual_coupler.mp4`.

## Independent-seed and one-cell reference-halo check (2026-07-15)

The frozen 433-parameter corrector was next evaluated without retraining on
seed `2026071501`.  Its automatic metrics were strong: seed-matched v5
destroyed ROI MAE `23.052` fell to `6.342` (`72.49%`), outside effect was
`1.326`, the intact path was bitwise unchanged and State Spine passed.  Manual
visual review correctly overruled those metrics: a vertical white/brown object-
like remnant remained to the right of the authoritative tombstone ROI.  The
seed was therefore recorded as `NO_GO_VISUAL`, not PASS.

One final bounded variable enlarged only the latent background-reference mask
by one 18x32 latent cell.  State Spine geometry, the v5 mask, reference
strength, corrector and all weights remained unchanged.  It reduced the
largest high-error connected component from `1053` pixels to `267/306` and
kept outside effect at `2.288`, within the locked limit.  However, the full
31-frame contact sheet still shows thin vertical fragments during several
destroyed frames.  This run is also `NO_GO_VISUAL`; larger halo sweeps are
stopped to avoid mask-size tuning that could overwrite unrelated scene content.

Consequently, the seed-`2026071500` corrector pilot remains the best fixed-
trajectory showcase, while cross-seed visual robustness is unproven.  No
20-seed promotion or large-angle off-screen claim is authorized yet.

Artifacts:

- `outputs/visual_coupler_f02_reference_corrector_seed_2026071501/report.json`;
- `outputs/visual_coupler_f02_reference_corrector_seed_2026071501/demo_corrected_reference.mp4`;
- `outputs/visual_coupler_f02_reference_halo_seed_2026071501/report.json`;
- `outputs/visual_coupler_f02_reference_halo_seed_2026071501/demo_halo_reference.mp4`;
- `outputs/visual_coupler_f02_reference_halo_seed_2026071501/demo_contact_sheet.png`.

## Bounded adaptive reference scope (2026-07-15)

The fixed one-cell halo was replaced by one learned, bounded mechanism rather
than a mask-size sweep.  A 225-parameter scope network receives only the exact
State Spine tombstone and the channel-mean disagreement between the current
OASIS `x0` estimate and its clean OASIS background reference.  It may add
support within a 5x5 latent neighborhood (at most two 18x32 cells around the
exact tombstone), but cannot move the tombstone or affect a zero mask.  Seeds
`2026071500/1501` supplied four ordinary training states; seed `2026071502`
was generated only after the checkpoint and thresholds were fixed.

The 32-update training gate passed: mean expanded-region reduction was
`14.36%`, maximum outside change was `0.355/255`, zero-mask neutrality held,
and the learned support stayed inside its two-cell bound.  OASIS, VAE, v5 and
the 433-parameter reference corrector were frozen.  Total Visual Coupler-side
parameters are `161,251`.

On the new seed, destroyed ROI MAE fell from `21.208` to `10.212` (`51.85%`),
maximum outside effect was `2.318`, intact frames were bitwise unchanged,
State Spine passed and the traditional presentation layer remained isolated.
The locked high-error connected-component check nevertheless failed at the
destroyed revisit (`758 > 600`), so the machine-readable status remains
`NO_GO_EVALUATION`.  Manual localization found that component below the target
in grass texture (`x=309..402, y=244..271`), not in the target's prior 90x91
pixel box; full-frame review found no vertical or block-shaped remnant in
either destroyed keyframe.  This manual diagnosis is recorded without
retroactively overriding the preregistered result.

No further halo/scope parameter sweep is authorized.  The visual de-occlusion
mechanism is now good enough for a bounded large-angle diagnostic: the next
experiment must make the target fully leave the rendered OASIS frame before
return, first intact and then destroyed, while preserving the same checkpoint
and all de-occlusion settings.

Artifacts:

- `outputs/visual_coupler_f02_adaptive_scope_seed_2026071502/preregistration.json`;
- `outputs/visual_coupler_f02_adaptive_scope_seed_2026071502/report.json`;
- `outputs/visual_coupler_f02_adaptive_scope_seed_2026071502/adaptive_reference_scope.pt`;
- `outputs/visual_coupler_f02_adaptive_scope_seed_2026071502/demo_adaptive_reference.mp4`;
- `outputs/visual_coupler_f02_adaptive_scope_seed_2026071502/destroyed_comparison_contact_sheet.png`.

## Large-angle off-screen closed loop (2026-07-15)

The earlier six-frame arcs did not make the target leave the generated OASIS
view even though the legacy State Spine camera scale already marked it
off-screen.  A frozen-original-OASIS 24-frame calibration found that the dirt
block completely exits by frame 19.  Fitting the State Spine perspective
projection to the detected block center over the first eleven frames selected
`4.4 degrees` per `cameraY=0.30` step (about one-pixel mean center error),
instead of the legacy `10 degrees`.  This scale was added as an optional runtime
parameter; historical defaults and tests remain unchanged.

With 19-frame away/return arcs, the original `mem_max_gain=0.4` run removed the
target but returned a narrow red/brown object and failed intact A/B.  One
preregistered change raised state-aware WorldMem's revisit ceiling to `1.0`:
the target left the frame and returned as intact, but manual review still found
an identity/texture mismatch.  A state-selected initial OASIS latent was then
used at the fully aligned intact revisit, inside the authoritative target mask
and during DDIM sampling (never as RGB compositing).  Intact ROI MAE fell from
`44.890` to `19.629` and the returned target recovered a `92x88` box near its
initial `86x88` geometry.

The first full 83-frame (`9.22 s` at 9 fps) loop passed State Spine and state
classification but was formally `NO_GO`: destroyed revisit MAE was `22.727`
against a locked limit of `20`, and a naive brown-component detector mistook a
`365x36` ground strip for the target.  Manual review confirmed no resurrection
but found a dark rectangular background patch.  The old result remains NO_GO.

The final single-variable paired run stored the clean `destroyed_now` latent as
the versioned tombstone visual memory and recalled it at the fully aligned
destroyed revisit.  The component detector was also corrected to require the
fixed target's plausible width, height and aspect ratio; this evaluation fix
does not alter pixels.  Every preregistered check passed:

- intact revisit MAE `19.629` (limit `30`), classified intact;
- destroyed-now/revisit MAE `15.732 / 16.730` (revisit limit `20`), both
  classified destroyed;
- both 19-frame away endpoints contained no target-like component;
- no target-like component at destroyed revisit (no resurrection);
- exactly one destruction event, inventory `{2: 1}`, state version correct;
- State Spine mean step time `0.036 ms`; OASIS mean frame time `1.751 s`;
- frozen OASIS/VAE/corrector/scope; `161,251` combined learned parameters;
- traditional HUD composition left OASIS world frames and latents unchanged.

The automatic result is `PASS_LARGE_ANGLE_PILOT`; manual review is
`PASS_WITH_LIMITATION`.  The endpoints are convincing for the fixed-scene
minimum loop, but a faint low-contrast patch remains after destruction and the
object visibly deforms during intermediate turn frames.  This is not yet a
20-seed claim, and current controls are not yet the final original-OASIS and
Coupler-off pair required for publication-style delivery.

Artifacts:

- `outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot/report.json`;
- `outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot/demo_large_angle_closed_loop.mp4`;
- `outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot/large_angle_closed_loop_world.mp4`;
- `outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot/large_angle_closed_loop_contact.png`;
- `outputs/visual_coupler_f02_large_angle_closed_loop_pilot/report.json` (paired NO_GO baseline).

## Continuous object-coordinate latent transport (2026-07-15)

The large-angle endpoint pilot remained visually poor between its two recalled
keyframes.  A single new mechanism was therefore tested without training or
changing any checkpoint: State Spine continuously transports the
version-matched local latent memory according to the target mask centroid and
scale.  Intact views use the initial OASIS latent; after destruction, visible
views use the stored `destroyed_now` tombstone latent.  Projection still occurs
only through the current authoritative mask, stops when the mask is empty and
never composites RGB.  The keyframe-only 83-frame video with the same seed,
sampler, WorldMem gain and weights was the paired baseline.

All preregistered continuous-path gates passed:

- intact projected-path ROI MAE: `45.058 -> 25.301` (`43.85%` reduction);
- destroyed projected-path ROI MAE: `21.644 -> 16.585` (`23.37%` reduction);
- mean mask-outside difference versus keyframe-only: `3.670/255` (limit `5`);
- destroyed-ground gradient energy increased `19.0%`, rather than becoming
  still blurrier;
- endpoint intact/destroyed ROI MAE improved to `18.451 / 15.826`;
- the target remained absent at both off-screen endpoints and after the final
  destroyed revisit;
- State Spine still emitted exactly one destruction, inventory remained
  `{2: 1}`, versioning and traditional-presentation isolation passed;
- background reference-bank use fell from `29` visible destroyed frames to
  only `2` initialization frames; `28` intact and `28` destroyed frames used
  versioned local transport;
- no learned parameters were added; the frozen learned total remains
  `161,251`.

A labelled post-hoc morphology diagnostic supports the preregistered metrics:
target-like detection increased from `93.1%` to `100%`, mean projected-center
error fell from `15.17 px` to `9.47 px`, and mean bounding-box aspect moved from
`1.24` toward the square target at `1.13`.  Edge-clipped frames are included,
so center error is conservative.

Manual review is `PASS_WITH_LIMITATION`.  The block now remains recognizably a
dirt block through most of both turn arcs instead of becoming a long red/brown
object, and the destroyed path is sharper and does not resurrect the block.
However, several frames retain translucent borders or double-image structure,
and a low-contrast tombstone patch remains.  The source is consistent with a
small mismatch between the State Spine affine projection and the actual OASIS
object motion.  This is evidence for effective state-driven object-coordinate
visual memory, **not** evidence that the small Visual Coupler independently
learned continuous object persistence.

Safe stage claim:

> In one fixed scene and one seed, State Spine versioned local latent transport
> improves full-trajectory object-state consistency in frozen OASIS relative to
> endpoint-only keyframe recall, while preserving authoritative destruction and
> inventory state.

Artifacts:

- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/report.json`;
- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/demo_large_angle_closed_loop.mp4`;
- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/large_angle_closed_loop_world.mp4`;
- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/large_angle_closed_loop_contact.png`;
- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/keyframe_vs_transport_contact.png`.

## Paper-evidence correction and component attribution (2026-07-17)

A source-lineage audit confirmed that current ROI MAE and A/B targets are
distinct RGB tensors from the injected OASIS/VAE latents, but both originate
from the same `f02_initial_clean` intact/destroyed image pair.  These values are
therefore renamed **same-source reference-conditioned diagnostics**; they are
not independent visual-generalization evidence.  V5 did not train on `f02`,
but used it for development validation.  The 433-parameter corrector and
225-parameter adaptive scope are explicitly fixed-`f02` components.

Five same-seed, same-trajectory conditions were decoded and scored under one
protocol:

| condition | intact detect | intact ROI MAE | destroyed ROI MAE | outside effect | manual |
|---|---:|---:|---:|---:|---|
| full | 1.000 | 25.954 | 17.324 | 3.077 | PASS with limitations |
| Coupler only | 0.414 | 52.637 | 31.266 | 9.609 | NO-GO |
| transport only | 1.000 | 25.642 | 16.337 | 6.148 | NO-GO |
| no corrector | 1.000 | 25.946 | 22.924 | 2.991 | NO-GO |
| no adaptive scope | 1.000 | 25.950 | 15.755 | 3.763 | NO-GO |

The Coupler alone does not close the visual loop.  Local latent transport
provides most endpoint/ROI fidelity, but transport-only contains conspicuous
destroyed-state block-like artifacts missed by the fixed-scene detector.  The
Coupler therefore has a narrower supported role: transient artifact
suppression and locality, not independent learned persistence.  The corrector
is useful on fixed `f02`; adaptive scope trades a slightly worse narrow ROI
number for fewer structured artifacts and lower outside effect.  Only the full
condition passes manual inspection, with the previously reported limitations.

The historical `5.00 s/frame` official-style number and `1.68 s/frame` cached
number have different timing boundaries: the former excludes final VAE decode
and lacks explicit per-frame MPS synchronization, whereas the latter includes
per-frame decode and synchronization.  They are implementation observations,
not a controlled speedup result.

No independent rendered-world evaluation is claimed.  The existing v3 data
lacks native depth/instance masks and has no independent Minecraft render for
the canonical 83-frame path.  A five-way identity-hidden video and review form
are ready for external qualitative ratings; new independently held RGB and
instance-mask capture remains the minimum valid quantitative follow-up.

Artifacts:

- `outputs/visual_coupler_f02_attribution_ablation_20260717/report.json`;
- `outputs/visual_coupler_f02_attribution_ablation_20260717/attribution_5way_blinded.mp4`;
- `outputs/visual_coupler_f02_attribution_ablation_20260717/blind_review_form.csv`;
- `outputs/paper_support_revision_20260717/README.md`;
- `outputs/paper_support_revision_20260717/reference_lineage.json`;
- `outputs/paper_support_revision_20260717/reproducibility.json`.

## Independent-GT Phase 2 factorial attribution (2026-07-24)

The preregistered memory × Visual Coupler experiment passed on +105° and −117°
camera trajectories. Sparse local latent memory is the dominant mechanism:
with all learned visual modules disabled, destroyed ROI MAE improves by 53.88%
and 54.18%. Complete then improves over Sparse-memory-only by another 11.43%
and 13.66% in ROI and 13.78% and 19.02% at the boundary. Both Complete runs
reach 100% destroyed correct-state rate and zero measured resurrection.

The learned increment is attributed to the complete visual stack, not solely
to the core Coupler, because Complete also enables the 433-parameter corrector
and 225-parameter adaptive scope. Coupler-only remains inconsistent and does
not close the loop. OASIS/VAE and all existing learned modules stayed frozen;
there is one frontal per-scene calibration anchor and no time-aligned test
trajectory bank.

Status: `PASS_GATE2_FACTORIAL_ATTRIBUTION`.

Primary artifacts:

- `outputs/visual_coupler_phase2_factorial_v1/report.json`;
- `outputs/visual_coupler_phase2_factorial_v1/summary.md`;
- `docs/2026-07-24-phase2-factorial-attribution-worklog.md`.

## Phase 3 second-micro-scene boundary result (2026-07-24)

The preregistered f05 formal-holdout stone pilot is complete with no new
training and no time-aligned trajectory reference. State Spine remained exact
in both Sparse-memory-only and Complete: the stone was destroyed once,
inventory ended at `{"3": 1}`, versions were correct, and measured
destroyed-state resurrection was zero.

Status: `NO_GO_PHASE3_SECOND_MICROSCENE_PILOT`.

The current f02-selected learned visual stack did not improve the second
micro-scene. Relative to zero-learned-parameter Sparse-memory-only, Complete
worsened held-out-pair destroyed ROI MAE by 4.65% and boundary MAE by 6.54%;
outside MAE increased by 2.53. Manual review shows the Complete condition
spreading the destroyed repair into a wider horizontal blur. Maximum
nearest-pose mismatch was 6.74°, above the locked 5° gate.

Do not tune on f05. Retain this as evidence that the current learned
cleanup/scope is scene-specific. Read:

- `outputs/visual_coupler_phase3_second_microscene_f05_v1/summary.md`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/report.json`;
- `docs/2026-07-24-phase3-second-microscene-worklog.md`.

## Multi-scene v7 Stage 1 protocol lock (2026-07-25)

Stage 1 completed without collection, training, or proposed Test-image access.
Status: `PASS_STAGE1_PROTOCOL_LOCK`.

The lineage audit establishes that the 160,593-parameter v5 Coupler used 12
legacy Train groups and 12 legacy validation groups. The 433-parameter
corrector and 225-parameter scope are fixed-f02 components; the scope's
original report is `NO_GO_EVALUATION`. f02 is development-only, f05 is a
retained negative-transfer diagnostic, and the remaining legacy formal
holdouts are secondary stress data rather than new primary Test evidence.

The new primary study is locked to 12 newly collected micro-scenes:

- 6 Train, 3 Dev and 3 sealed Test;
- dirt, stone and oak-log targets balanced by split;
- four background layouts and three distances;
- left/right fully-out-of-view trajectories;
- correct-tool, wrong-tool and no-attack branches;
- one separate frontal destroyed calibration anchor per scene.

The single algorithm hypothesis is Geometry-Bounded Scene-Conditioned Visual
Coupler v7. Its residual is hard-bounded to the State Spine projection plus a
one-token ring. The old f02 corrector and adaptive scope are disabled in the
new primary method. Test RGB and even Test calibration anchors may not be
viewed or VAE-encoded before checkpoint lock.

Read:

- `research/PHASE1_GEOMETRY_SCENE_COUPLER_PROTOCOL_2026-07-25.md`;
- `research/phase1_data_lineage_audit_v1.json`;
- `research/phase1_multiscene_split_v1.json`;
- `research/phase1_protocol_validation_v1.json`;
- `docs/2026-07-25-stage1-protocol-and-lineage-worklog.md`.

Stage 2 has now passed on the single Train-role scene `v7_t00`; see the next
section. Batch collection is permitted only under the already locked v7 split,
while v7 training must still wait for the required collection set to pass
structural validation.

## Multi-scene v7 Stage 2 capture pilot (2026-07-28)

Status: `PASS_STAGE2_V7_T00_CAPTURE_PILOT`.

The isolated real-Minecraft pilot captured six evaluation episodes (right/left
× correct-tool/wrong-tool/no-attack) plus one separate frontal destroyed
calibration episode. All seven episodes had zero RGB drops. Within each
direction, the three branches have exactly equal camera and player sequences.
Both turns reached a 104.65° target angle; intact center revisit was 0.37° and
the final offset revisit was 12.74°.

Correct-tool episodes produced exactly one dirt-to-air event at tick 160.
Wrong-tool episodes recorded a diamond-pickaxe attack at ticks 160–162 without
destroying the target; no-attack episodes remained unchanged. The paired
destroyed masks span 16 stable frames per direction, cover 3.98% of the image
and have temporal IoU 1.0.

The first full capture attempt is retained as FAIL because its server-side tool
assignment did not reach the client snapshot. After adding client-side tool
synchronization, the whole pilot was recollected rather than rewriting
metadata.

Read:

- `outputs/minecraft_collection_v7_stage2_v7_t00/report.json`;
- `outputs/minecraft_collection_v7_stage2_v7_t00/v7_t00_real_minecraft_paired_pilot.mp4`;
- `docs/2026-07-28-stage2-v7-t00-capture-pilot-worklog.md`.

## Multi-scene v7 Stage 3A Train collection (2026-07-28)

Status: `PASS_STAGE3A_V7_TRAIN_COLLECTION`.

The five remaining locked Train scenes (`v7_t01`–`v7_t05`) were collected
under the unchanged Stage-2 causal contract. They cover dirt, stone and oak
log; open, side-pillar, low-wall and stripe layouts; 2.8–4.2 m distances; and
centered or ±0.5 m lateral target offsets.

All 35 episodes passed. The collection contains 9,900 ticks and 4,915 RGB
frames with zero drops. Every correct-tool trajectory produces exactly one
destruction event; every wrong-tool and no-attack trajectory produces zero.
The ten stable paired masks cover 1.249%–3.371% of the image and all have
temporal IoU 1.0.

Two failures remain visible: the first `v7_t01` launch exposed missing
target-facing yaw for lateral offsets, and the first `v7_t02` validation
exposed an invalid voxel-center angle proxy. The latter was replaced by direct
recorded center-ray hits; no acceptance threshold or captured data changed.

Primary artifacts:

- `outputs/minecraft_collection_v7_stage3_train/report.json`;
- `outputs/minecraft_collection_v7_stage3_train/stage3a_train_keyframes.png`;
- `outputs/minecraft_collection_v7_stage3_train/stage3a_train_correct_vs_no_attack.mp4`;
- `docs/2026-07-28-stage3a-v7-train-collection-worklog.md`.

This is source-data and collection-contract evidence only. No Dev/Test image
was accessed, and no OASIS/VAE encoding or Visual Coupler training occurred.
All six locked Train scenes are now eligible for Train-only preprocessing.

## Multi-scene v7 Stage 3B cache and smoke (2026-07-28)

Status: `PASS_V7_TRAIN_CACHE` and `PASS_V7_SMOKE`.

The locked v7 method now has a concrete 237,378-parameter implementation with
current-token, aligned-reference, visible-context, State Spine and six-pose
conditioning. Its learned write is hard-bounded to the projected object plus
one patch-token ring. OASIS/VAE remain frozen, and zero gate or zero
mask/support preserves both latent and RGB bitwise.

The Train-only cache contains 6 scenes, 192 paired timepoints, 384 records and
48 nominal four-frame stable sequences. No Dev/Test path was opened or encoded.
The single allowed eight-update smoke completed with finite positive gradients,
strict checkpoint round-trip and unchanged freezing boundaries.

Train-only mean ROI RGB MAE was 15.3502 before and 15.3535 after the smoke
(+0.0213%). Manual A/B review is likewise indistinguishable. This passes the
pipeline gate but is not visual-improvement or transfer evidence. The temporal
term remained exactly zero because the cached four-frame endpoint sequences
are static duplicates; it cannot support a temporal-loss claim.

Read:

- `research/VISUAL_COUPLER_V7_METHOD_CONTRACT_2026-07-28.md`;
- `outputs/visual_coupler_v7_train_cache/report.json`;
- `outputs/visual_coupler_v7_smoke/report.json`;
- `docs/2026-07-28-stage3b-v7-cache-and-smoke-worklog.md`.

The next locked experiment is the 384-update Train-only main run with
checkpoints at updates 96/192/288/384, followed by three-scene Dev selection.
Sealed Test remains inaccessible.

## Multi-scene v7 Stage 3C dynamic temporal cache and main training (2026-07-28)

Status: `PASS_V7_TEMPORAL_CACHE` and `PASS_V7_MAIN_TRAIN`.

A Train-data audit found a clean moving second-return window at ticks
268/270/272/274 in all six Train scenes, so no recollection or collector
change was required. The new temporal cache contains 96 records and 24
state-specific four-frame groups. Adjacent RGB and latent deltas are nonzero,
masks remain at least 79 px from the viewport boundary, and no Dev/Test path
was opened.

The temporal objective was corrected before the formal run: adjacent views use
their own prompts and DDIM10 contexts, the teacher is stop-gradient at t=99,
and the 0.25 temporal weight is applied once per update. Because scripted
camera motion is represented by pose while `derived_action_25d` remains zero,
this is teacher-forced pose-conditioned consistency, not action-conditioned
rollout training.

The fresh 237,378-parameter v7 module completed 384 MPS updates in 56.21 min
with frozen OASIS/VAE. All losses and gradients were finite; driver memory
remained 5.013 GB; zero-gate and zero-mask latent/RGB neutrality remained
bitwise. Four strict unselected candidates were saved at updates
96/192/288/384.

Across the four 96-update blocks, mean weighted loss changed
0.4765 → 0.4723 → 0.4442 → 0.4199 and mean temporal loss changed
0.4558 → 0.4334 → 0.4277 → 0.3719. A four-sample static Train diagnostic
improved mean ROI RGB MAE from 15.3502 to 14.5035 (5.52%), but destroyed-only
improvement was only 2.18%. This is candidate-generation evidence, not Dev
transfer or closed-loop visual-quality evidence.

Read:

- `research/VISUAL_COUPLER_V7_TEMPORAL_AMENDMENT_2026-07-28.md`;
- `outputs/visual_coupler_v7_temporal_cache/report.json`;
- `outputs/visual_coupler_v7_main_train/report.json`;
- `docs/2026-07-28-stage3c-v7-dynamic-temporal-and-main-train-worklog.md`.

The three locked Dev scenes are not yet captured. The next valid action is to
collect and structurally validate `v7_d00`–`v7_d02`, then evaluate all four
fixed candidates with no optimizer updates. Sealed Test remains inaccessible.

## Multi-scene v7 Stage 4 Dev collection and selection (2026-07-28)

Status: `PASS_STAGE4A_V7_DEV_COLLECTION`, `PASS_V7_DEV_CACHE` and
`NO_GO_V7_DEV`.

The three locked Dev scenes (`v7_d00`–`v7_d02`) were collected with the
unchanged causal capture contract. All 21 episodes passed: 5,940 ticks, 2,949
RGB frames and zero RGB drops.

The independent Dev cache contains 240 records and 120 paired views. Its model
input uses State Spine projections of calibration-anchor masks; scoring uses
held-out paired Minecraft RGB silhouettes. The scoring mask is never a model
input, destroyed scoring RGB is not VAE-encoded into the cache and no
time-aligned evaluation reference bank is constructed. Input/scoring mask IoU
is 0.7333–0.9369, mean 0.8759.

All four fixed candidates were evaluated against the same sparse-memory-only
baseline with DDIM10 and no optimizer update. None passed the preregistered
10% destroyed ROI and boundary improvements:

| candidate | destroyed ROI change | boundary change | dynamic change |
|---|---:|---:|---:|
| u096 | -0.13% | -0.83% | +0.14% |
| u192 | -0.59% | -2.47% | +0.99% |
| u288 | -0.98% | +1.50% | +2.86% |
| u384 | -0.77% | +1.93% | +4.02% |

Positive means improvement; negative means regression. u384 improves intact
ROI by about 7.15% and modestly improves destroyed boundary/temporal error, but
it still worsens destroyed ROI. Visual review shows the same translucent
residue as sparse-memory-only, especially in `v7_d01`.

Every candidate preserves zero-gate/zero-mask latent and RGB bitwise
neutrality, remains at 237,378 parameters and satisfies the outside-support
and state A/B safety gates. The failure is therefore specific: the learned
path does not improve unseen destroyed-background content.

No checkpoint is selected and sealed Test remains unopened. Do not continue
the same training or tune on Dev. A future study must preregister one genuinely
different mechanism, such as direct local de-occlusion residual prediction
conditioned on neighbouring frozen scene tokens, and must not reuse the
current Dev results as training targets.

Read:

- `outputs/minecraft_collection_v7_stage4_dev/report.json`;
- `outputs/visual_coupler_v7_dev_cache/report.json`;
- `outputs/visual_coupler_v7_dev_selection/report.json`;
- `outputs/visual_coupler_v7_dev_selection/dev_destroyed_dynamic_overview.png`;
- `docs/2026-07-28-stage4-v7-dev-collection-and-selection-worklog.md`.

## Visual Coupler v8 Stage 5A feasibility (2026-07-29)

Status: `NO_GO_V8_STAGE5A_FEASIBILITY`.

A read-only decomposition of the 120 destroyed Dev rows did not meet the
locked geometry-dominant rule. Projection IoU versus sparse ROI error has
Pearson correlation -0.3544, and dynamic sparse ROI is only 1.0891 times the
stable error. Persistent content failure therefore cannot be explained by
projection quality alone.

A non-deployable Train-only target-latent oracle then evaluated 24 balanced
destroyed views with frozen OASIS/VAE and a zero v7 gate. Replacing the sparse
final latent inside the State Spine support improves macro ROI MAE by 30.15%
and changes outside-support MAE by only +0.0613, but boundary MAE worsens by
4.90%. Only 2/6 scenes improve both ROI and boundary. The full target-latent
VAE round-trip also has worse boundary MAE than the sparse baseline.

The result localizes the next problem to the corrected/uncorrected latent
transition and VAE decoding boundary. Per the preregistered gate, no residual
head was implemented, no optimizer update occurred and sealed Test remains
unopened.

Next: separately lock a Train-only feathered-support oracle that changes only
the support transition. Do not train v8 until an oracle improves both ROI and
boundary under the existing metrics.

Read:

- `research/VISUAL_COUPLER_V8_STAGE5A_DEOCCLUSION_FEASIBILITY_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5a_feasibility/report.json`;
- `outputs/visual_coupler_v8_stage5a_feasibility/train_oracle_contact.png`;
- `docs/2026-07-29-stage5a-v8-deocclusion-feasibility-worklog.md`.

## Visual Coupler v8 Stage 5B feathered-support oracle (2026-07-29)

Status: `NO_GO_V8_STAGE5B_FEATHERED_ORACLE`.

The same 24 Train-only destroyed views were rerun with one locked change: the
hard target-latent support became a deterministic two-cell alpha feather with
weights 1, 2/3 and 1/3. The hard-support rerun reproduced Stage 5A exactly.

Feathering retains 97.79% of Hard's ROI gain and improves ROI by 29.49% versus
Sparse. It reduces Hard's boundary error by 3.86%, but remains 0.85% worse than
Sparse. Outside-support change is only +0.0276. The locked boundary and
per-scene gates therefore fail.

No learned model, optimizer update, Dev access or Test access was involved.
Do not tune more feather radii on this result and do not train the v8 residual
head yet.

Next: separately lock a Train-only decoder-aware local-latent optimization
oracle through the frozen VAE. It must establish that a bounded latent can
improve both ROI and boundary before learned prediction is attempted.

Read:

- `research/VISUAL_COUPLER_V8_STAGE5B_FEATHERED_SUPPORT_ORACLE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5b_feathered_oracle/report.json`;
- `outputs/visual_coupler_v8_stage5b_feathered_oracle/feathered_oracle_contact.png`;
- `docs/2026-07-29-stage5b-v8-feathered-support-oracle-worklog.md`.

## Visual Coupler v8 Stage 5C decoder-aware latent oracle (2026-07-29)

Status: `PASS_V8_STAGE5C_DECODER_ORACLE`.

A bounded local delta was optimized per sample through the frozen VAE decoder
on the same 24 Train-only destroyed views. Macro ROI MAE falls from 14.6458 to
2.8899 (`80.27%` improvement), boundary MAE falls from 9.5814 to 3.2151
(`66.44%` improvement), and outside-support MAE changes by only `+0.0870`.
All six scenes improve both ROI and boundary, and every optimization objective
decreases. OASIS/VAE remain frozen, v7 stays disabled and Test remains sealed.

This is a target-RGB-conditioned per-sample oracle, not a learned or deployable
Visual Coupler. It proves that a decoder-aware local solution exists and
authorized one minimal Train-only overfit smoke.

Read:

- `research/VISUAL_COUPLER_V8_STAGE5C_DECODER_AWARE_LATENT_ORACLE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json`;
- `docs/2026-07-29-stage5c-v8-decoder-aware-oracle-worklog.md`.

## Visual Coupler v8 Stage 5D residual-head smoke (2026-07-29)

Status: `NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE`.

A 5,777-parameter zero-gated head overfit one Train pair. It improves ROI by
59.76% and boundary by 51.76%, retaining 69.48% and 73.99% of the corresponding
Stage-5C oracle gains. However, outside-support MAE worsens by `+1.3378`, above
the locked `+1.0` limit. The smoke therefore fails despite passing every other
optimization, locality, neutrality, freezing and parameter-budget check.

Do not scale this direct RGB-loss training or relax the gate. The next valid
mechanism is a separately locked Train-only oracle-delta distillation
diagnostic, testing whether a shared head can imitate the decoder-optimal
correction without reproducing the observed VAE spillover.

Read:

- `research/VISUAL_COUPLER_V8_STAGE5D_RESIDUAL_HEAD_SMOKE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5d_residual_head_smoke/report.json`;
- `docs/2026-07-29-stage5d-v8-residual-head-smoke-worklog.md`.

## Visual Coupler v8 Stage 5E oracle-delta distillation (2026-07-29)

Status: `PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION` under the locked gate.

The unchanged 5,777-parameter Stage-5D head was trained on the same single
Train pair, replacing direct RGB loss with latent MSE to the reproduced
Stage-5C decoder-optimal delta. It improves ROI by 81.61%, boundary by 63.33%
and changes outside-support MAE by only +0.1791. It retains 94.89%/90.53% of
the oracle ROI/boundary gains and reaches 0.9034 delta cosine similarity.
All safety, neutrality, freezing and parameter checks pass; Test remains
sealed.

Mandatory visual review found that 16,558 pixels, or 34.50% of the declared
support, lie in neither the ROI nor the 40-pixel boundary and were absent from
the primary evaluation. This support gap contains the visible rectangular
tone/texture patch. Its MAE is 9.3280 for Sparse, 12.4600 for the oracle and
10.3258 for Stage 5E.

Therefore the preregistered PASS is valid only as one-pair oracle-delta
learnability evidence. Do not scale the current targets yet. First lock a
full-support decoder-aware oracle which scores and constrains ROI, boundary,
the remaining support gap and outside support exhaustively.

Read:

- `research/VISUAL_COUPLER_V8_STAGE5E_ORACLE_DELTA_DISTILLATION_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/report.json`;
- `docs/2026-07-29-stage5e-v8-oracle-delta-distillation-worklog.md`.

## Visual Coupler v8 Stage 5F/5G visual naturalness (2026-07-29)

Status: both numerical smoke gates pass; both mandatory visual reviews are
`NO_GO`. No formal 24-sample run was started.

Stage 5F added exhaustive ROI/boundary/support-gap/outside coverage. It reaches
85.94% ROI, 65.91% boundary and 49.50% full-support improvement on the fixed
Train pair, but the result remains a large rectangular patch.

Stage 5G then calibrated raw Minecraft target color to current Sparse OASIS on
a 40-pixel context band. Band MAE falls 53.94%; harmonized-target ROI,
boundary and full-support improve 71.78%, 42.01% and 37.26%. The brightness
step is weaker, but a smooth rectangle and faint vertical residue remain.

Texture total variation inside support is 3.5342 for Sparse, 2.0562 for Stage
5F and 2.1910 for Stage 5G. The remaining bottleneck is high-frequency
context texture continuation under the frozen decoder, not metric coverage or
mean color. Do not scale or distill Stage-5F/5G targets. Next, lock one
single-pair patch/frozen-feature texture oracle. Test remains sealed.

Read:

- `docs/2026-07-29-stage5f-5g-visual-naturalness-worklog.md`;
- `outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke/visual_review.json`;
- `outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/visual_review.json`.

## Visual Coupler v8 Stage 5H context texture (2026-07-29)

Status: numerical `NO_GO`, material visual improvement.

A clean same-height Sparse OASIS patch at fixed offset +280 was used as an
offline ROI texture target with a 40-pixel feather. The target is never pasted
into output; the frozen VAE decodes a bounded local latent correction.

ROI and full-support improve 86.86% and 33.00% against the texture target.
Texture variation rises from Stage-5G 1.7139 to 2.1989 and retains 77.48% of
the target. The large smooth rectangle is materially reduced with no copied
block or hard support edge. A faint vertical seam and sky haze remain.

The only failed gate is boundary improvement: 2.228 to 2.099 MAE, or 5.78%,
below the locked 30%. Do not relax it or scale Stage 5H. Next, lock a two-stage
ring-local boundary-compensation oracle which preserves the successful texture
fill. Test remains sealed.

Read:

- `docs/2026-07-29-stage5h-context-texture-oracle-worklog.md`;
- `outputs/visual_coupler_v8_stage5h_context_texture_oracle/report.json`;
- `outputs/visual_coupler_v8_stage5h_context_texture_oracle/visual_review.json`.

## Visual Coupler v8 Stage 5I--5L continuation (2026-07-29)

Status: stop 2D texture retrieval; geometry side channel required.

Stage 5I preserved Stage-5H texture and reduced boundary MAE 9.49%, but missed
the locked 15% gate. Whole-window retrieval then worked on only 2/6 Train
scenes; overlapping local patches and structure-guided retrieval both reached
4/6.

The structure-guided target materially improves isolated scenes: destroyed ROI
MAE falls 38.74% (t00), 46.25% (t01), 53.53% (t04) and 31.51% (t05). It fails
the two scenes with a real wall behind the target: t02 improves only 0.64% and
t03 worsens 55.62%, visibly constructing a false opening.

The cause is now localized. `BridgeStateV1` contains only a voxel histogram,
the v7 Coupler does not consume spatial voxel fields, and the recorded
player-centred 5 x 7 x 7 crop does not reach the target/background wall. Do not
continue 2D offset, patch-size, inpaint-radius or loss-weight tuning. The next
valid experiment is a zero-gated target-centred geometry projection side
channel, using a minimally expanded Train voxel crop. OASIS/VAE/v7 remained
frozen and sealed Test was not accessed.

Read:

- `docs/2026-07-29-stage5i-5l-boundary-texture-and-geometry-worklog.md`;
- `outputs/visual_coupler_v8_stage5i_5l_summary.json`.

## Visual Coupler v8 Stage 5M--5O continuation (2026-07-29)

Status: no accepted new checkpoint; frequency-split target is the strongest
visual direction but remains numeric `NO_GO`.

Stage 5M reproduced 12 Stage-5C oracles and trained matched local heads on six
tick-288 samples, evaluating six tick-318 samples. The 8,081-parameter geometry
head improves ROI 47.50% and boundary 42.29%, but beats the 5,777-parameter
no-geometry head on wall ROI by only 0.85% (gate 5%). Both retain the known
translucent Stage-5C rectangle. Geometry attribution is rejected; multi-sample
oracle-delta learnability is retained.

Stage 5N uses Train destroyed GT to select OASIS texture patches and passes 5/6
scenes, but shifts the striped-wall phase in t03. Stage 5O separates
low-frequency GT structure from high-frequency OASIS texture. All six scenes
then improve ROI, t03 becomes +18.24%, stripe order is visually correct and the
large smooth target rectangle disappears. Only 2/6 meet the locked 30% raw-GT
ROI threshold, so no frozen-VAE oracle or training was started.

Next define an independent structure-plus-style target metric or obtain a small
independent OASIS-style destroyed supervision set before training. Do not lower
the observed threshold post hoc. OASIS/VAE/v7 remained frozen; Dev/Test were
not accessed.

Read:

- `docs/2026-07-29-stage5m-5o-geometry-and-supervision-worklog.md`;
- `outputs/visual_coupler_v8_stage5m_5o_summary.json`.

## Visual Coupler v8 Stage 5P--5X aligned-teacher continuation (2026-07-29)

Status: OASIS-style supervision/oracle `PASS`; learned 5,777-parameter head
remains `NO_GO`; no new checkpoint accepted.

The independent Stage-5P structure/style audit passed 5/6 tick318 Train
scenes, including both wall scenes. Frozen-VAE RGB and edge objectives still
failed the striped wall. Existing paired Train RGB then enabled a better
mechanism: same-noise destroyed-prompt original-OASIS teachers.

Teacher alignment passed 12/12, bounded local transport passed 12/12, and the
expanded set passed 72/72. Across 72 pairs, local transport improves teacher
ROI 98.21% and boundary 90.39% on average with only 0.155 outside change. This
removes the Stage-5O Minecraft/OASIS style conflict and preserves the t03 wall
phase. Teachers/deltas are Train-only supervision, never inference inputs.

The unchanged small head does not reproduce the oracle boundary. With 60
training pairs, Train delta MSE falls 89.28% and tick318 ROI improves 57.47% on
average, but mean boundary improvement is only 0.12%; t03 boundary worsens
23.63%/36.82% for left/right. More same-scene data alone is insufficient.

Next hold data/targets/loss/budget fixed and test one submillion multi-scale or
dilated local head with larger receptive field. Do not accept Stage-5U/5X
weights, collect more identical timepoints, or add more hand-tuned losses.
Dev/Test remained sealed and OASIS/VAE/v7 stayed frozen.

Read:

- `docs/2026-07-29-stage5p-5x-aligned-teacher-worklog.md`;
- `outputs/visual_coupler_v8_stage5p_5x_summary.json`.
