# 2026-07-28 — Stage 4 v7 Dev collection and checkpoint selection

## Outcome

The locked three-scene Dev study completed with:

- `PASS_STAGE4A_V7_DEV_COLLECTION`;
- `PASS_V7_DEV_CACHE`;
- `NO_GO_V7_DEV`.

None of the four fixed Train-only candidates passed the preregistered Dev
gate. No checkpoint was selected, no optimizer update was performed and the
sealed Test split remains unopened.

This is a useful negative result. It shows that the current v7 Coupler does
not improve destroyed-state local background reconstruction beyond the same
sparse reference transport with a disabled Coupler on unseen Dev scenes.

## Dev collection

The accepted Stage-3 collection contract was reused without changing camera
timing, event timing or validation thresholds. The three previously locked
Dev scenes were:

| scene | target | layout | distance | offset |
|---|---|---|---:|---:|
| `v7_d00` | dirt | low wall | 3.5 m | +0.5 m |
| `v7_d01` | stone | side pillars | 3.5 m | -0.5 m |
| `v7_d02` | oak log | stripe | 2.8 m | 0.0 m |

All 21 episodes passed structural validation:

- 5,940 ticks;
- 2,949 RGB frames;
- zero RGB drops;
- right/left correct-tool, wrong-tool and no-attack branches;
- one separate destroyed calibration episode per scene;
- stable paired-mask temporal IoU of 1.0.

The only collector change was to expose the already accepted collector through
an explicit `--role train|dev` plan. This avoided copying another near-identical
collector and did not change the capture contract.

## Independent cache boundary

The Dev cache contains 240 records, or 120 paired camera/state views:

- three scenes;
- two turn directions;
- intact and destroyed states;
- dynamic ticks `268/270/272/274`;
- stable ticks `288/290/.../318`.

The model-input mask is a State Spine projection of the per-scene calibration
anchor. The scoring mask is the dominant paired-RGB difference component from
the held-out Minecraft trajectory. The scoring mask is never used as a model
input, and no destroyed scoring RGB is VAE-encoded into the reference cache.
There is no time-aligned evaluation-trajectory reference bank.

Input projection versus scoring silhouette IoU is 0.7333–0.9369, mean 0.8759.
This mismatch is retained rather than corrected with scoring information. It
is an honest measure of the current simple scale/translation projection and
is most visible during changing views.

## Locked evaluator

The selection contract was written before Dev capture and evaluation:

- candidates: updates 96, 192, 288 and 384, with fixed recorded hashes;
- frozen OASIS and VAE;
- 237,378-parameter Visual Coupler v7;
- DDIM10;
- evaluation seed `2026072505`;
- identical prompts, samples and random seeds for every condition;
- episode, then scene, then three-scene macro averaging;
- no Test access.

The primary comparison is:

> New Complete = sparse version-matched reference transport + candidate v7
> versus Sparse-memory-only = the same reference transport with zero Coupler.

This is teacher-forced local compliance evaluation. Each camera pose uses its
own intact Minecraft prompt. It is not a causal action-conditioned OASIS
rollout and cannot support a continuous-interaction claim.

## Primary results

Sparse-memory-only macro metrics:

| state | ROI MAE | boundary MAE | outside MAE | A/B correct state | resurrection |
|---|---:|---:|---:|---:|---:|
| destroyed | 17.1113 | 10.0793 | 8.9836 | 98.33% | 1.67% |
| intact | 17.9902 | 11.0868 | 9.0608 | 100% | -- |

Candidate effects relative to sparse-memory-only:

| candidate | destroyed ROI | destroyed boundary | outside change | dynamic delta | pass |
|---|---:|---:|---:|---:|---|
| u096 | -0.13% | -0.83% | +0.0057 | +0.14% | no |
| u192 | -0.59% | -2.47% | +0.0053 | +0.99% | no |
| u288 | -0.98% | +1.50% | -0.0633 | +2.86% | no |
| u384 | -0.77% | +1.93% | -0.0677 | +4.02% | no |

Positive percentages in the ROI, boundary and dynamic columns mean lower
error. Every candidate failed the required 10% macro destroyed ROI and
boundary improvements. No candidate improved both ROI and boundary in at
least two scenes.

All four candidates passed:

- zero-gate latent and RGB bitwise neutrality;
- zero-mask latent and RGB bitwise neutrality;
- per-scene destroyed correct-state and resurrection limits;
- outside-support limits;
- the one-million-parameter limit.

The final minimum regression pass also succeeded:

- State Spine packing, fail-fast behavior, projection and destroyed tombstone;
- latent-reference zero-mask neutrality and masked locality;
- spatial-adapter neutrality, localization, gradient path and checkpoint
  round-trip;
- multiview pair/group indexing.

Therefore the failure is not caused by broad image pollution, state inversion,
neutrality regression or parameter-budget violation. The learned visual
increment is simply not useful enough on destroyed Dev content.

## Diagnostic interpretation

The final candidate provides the clearest diagnosis:

- intact ROI MAE improves from 17.9902 to 16.7035, about 7.15%;
- destroyed ROI MAE worsens from 17.1113 to 17.2427, about 0.77%;
- destroyed boundary and dynamic-delta errors improve modestly.

The Coupler learned some intact-object preservation and local
edge/temporal smoothing. It did not learn the missing mechanism needed to
infer the de-occluded background. Visual review agrees with the metrics:
`v7_d01` retains a conspicuous translucent rectangular residue, while
`v7_d02` retains grass/edge artifacts. The four complete conditions are
otherwise nearly indistinguishable from sparse-memory-only.

This rejects the hypothesis that simply extending the present v7 training run
will produce held-out destroyed-background completion. More steps under the
same objective are not justified.

## Decision

**NO_GO for v7 Dev checkpoint selection.**

Per the locked rule:

- do not choose a least-bad checkpoint;
- do not run the optional selected-checkpoint attribution;
- do not open sealed Test;
- do not tune thresholds or loss weights on these Dev results;
- do not continue the same training merely because u384 is the latest model.

The next algorithm study, if authorized, should be separately preregistered
and should change one real mechanism: directly learn a local de-occlusion
residual after sparse transport, conditioned on neighbouring frozen OASIS
scene tokens, rather than relying on the current token-conditioning path to
discover background replacement indirectly. Train and Dev must be reset or
expanded appropriately before such a new study; the present Dev results may
not become training targets.

## Artifacts

- collection:
  `outputs/minecraft_collection_v7_stage4_dev/report.json`;
- cache:
  `outputs/visual_coupler_v7_dev_cache/report.json`;
- selection contract:
  `research/VISUAL_COUPLER_V7_DEV_SELECTION_CONTRACT_2026-07-28.md`;
- final machine report:
  `outputs/visual_coupler_v7_dev_selection/report.json`;
- per-condition rows:
  `outputs/visual_coupler_v7_dev_selection/conditions/`;
- visual overview:
  `outputs/visual_coupler_v7_dev_selection/dev_destroyed_dynamic_overview.png`.

Core files added or minimally changed for this stage:

- `run_minecraft_collection_v7_stage3_train.py`;
- `validate_minecraft_v7_stage2.py`;
- `build_visual_coupler_v7_dev_cache.py`;
- `eval_visual_coupler_v7_dev_selection.py`.
