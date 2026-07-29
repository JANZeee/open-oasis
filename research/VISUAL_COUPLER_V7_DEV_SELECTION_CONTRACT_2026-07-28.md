# Visual Coupler v7 Dev selection contract

**Status:** locked before Dev capture, visualization, VAE encoding or candidate
evaluation
**Protocol:** `state_spine_visual_coupler_multiscene_v7_20260725`
**Date:** 2026-07-28

## 1. Purpose

The Dev stage answers one question:

> Does any one of the four fixed Train-only v7 candidates improve
> State Spine-guided sparse-memory fusion on three unseen micro-scenes?

Dev may select a checkpoint. It may not update model parameters, change loss
weights, add scene-specific correction modules or authorize Test access when
the preregistered gate fails.

## 2. Locked Dev collection

The collector must use the accepted Stage-3A causal contract without changing
camera timing, event timing or validation thresholds.

| scene | target | layout | distance | lateral offset | seed |
|---|---|---|---:|---:|---:|
| `v7_d00` | dirt | low wall | 3.5 m | +0.5 m | 2026072600 |
| `v7_d01` | stone | side pillars | 3.5 m | −0.5 m | 2026072601 |
| `v7_d02` | oak log | stripe | 2.8 m | 0.0 m | 2026072602 |

Each scene contains:

- right and left trajectories;
- correct-tool attack, wrong-tool attack and no-attack branches;
- one separate frontal destroyed calibration episode;
- 320 ticks per evaluation episode and 60 ticks for calibration;
- RGB every two ticks;
- a fresh isolated Loom world reset before every episode.

The session namespace is `v7_stage4_dev`. Dev data must be labelled `dev`.
Sealed `v7_x00`–`v7_x02` paths remain inaccessible.

## 3. Information boundary

Allowed model inputs:

- the current intact image prompt for the evaluated camera pose;
- State Spine state, projected mask/support and pose fields;
- one initial observed intact anchor per Dev scene;
- one separate frontal destroyed calibration anchor per Dev scene.

Forbidden inputs:

- the correct or destroyed scoring RGB as a latent reference;
- a time-aligned reference bank from the evaluation trajectory;
- future evaluation frames;
- Test RGB, Test calibration RGB or Test latents.

Minecraft counterfactual RGB and paired masks are scoring targets only.

## 4. Locked candidate set

No checkpoint may be added or retrained:

- update 96:
  `fb304acaf47c8048898cb5def133bc8758db7409a1f466af0e0384d978e3c105`;
- update 192:
  `086b36a83ce32de53230453365bebfc642566d99163491d9871687109f699728`;
- update 288:
  `44b32885e3f2363ed230f6342af277bbba4e7335ba7a2e97713527948ab7bac4`;
- update 384:
  `2ad3163a7fcd7a7ceedea7e841149cec529c1c835a99e6a1b43705042a2db141`.

OASIS and VAE remain frozen. Dev uses DDIM10 and evaluation seed
`2026072505`, shared by every condition and candidate.

## 5. Scoring records and conditions

For every scene, direction and state, score:

- dynamic return ticks `268/270/272/274`;
- stable endpoint ticks `288/290/.../318`.

Metrics are first averaged within a complete direction/state episode, then
within a scene, then macro-averaged over the three scenes. Frames are not
treated as independent experimental units.

This first checkpoint-selection pass is a teacher-forced local compliance
evaluation: every scored camera pose uses its own intact Minecraft prompt.
It tests held-out scene/state fusion and changing-pose consistency, not
action-conditioned autoregressive OASIS rollout. The scripted recorder's
`derived_action_25d` camera fields remain zero, so a full causal-turn claim is
forbidden at this stage. A selected checkpoint requires a separately labelled
closed-loop OASIS pilot before any paper claim about continuous interaction.

Primary candidate comparison:

- `Sparse-memory-only`: projected version-matched anchor, zero/disabled v7;
- `New Complete uXXX`: the same sparse memory plus one fixed v7 candidate.

After checkpoint selection, report the selected candidate under:

- State Spine only;
- Sparse-memory-only;
- v7 Coupler-only;
- New Complete.

The selected checkpoint's attribution conditions are explanatory and cannot
rescue a failed primary Dev gate.

## 6. Metrics

Primary metrics use held-out Minecraft trajectory RGB and paired
counterfactual masks, never the calibration reference:

- destroyed ROI RGB MAE;
- destroyed one-patch-token boundary MAE;
- outside-support RGB MAE;
- correct-state A/B rate against intact versus destroyed Minecraft targets;
- destroyed resurrection rate;
- intact ROI MAE and intact correct-state rate;
- dynamic-return per-episode temporal error;
- zero-gate and zero-mask RGB/latent neutrality.

The old fixed-scene color detector is secondary only. A contact sheet and
condition-labelled video may support manual review but do not select a
checkpoint.

The scoring ROI is the scanline-filled silhouette of the dominant paired-RGB
difference component; filling removes texture holes inside the single cube
face without using the input projection. Boundary is the 40-pixel-radius ring
outside that silhouette, corresponding to one 16×9 OASIS patch token at
640×360. The input projection mask remains separate and is never substituted
by this scoring silhouette.

## 7. Preregistered gate and selection

A candidate passes only if New Complete versus Sparse-memory-only satisfies
all original protocol gates:

1. macro destroyed ROI MAE improves by at least 10%;
2. macro destroyed boundary MAE improves by at least 10%;
3. at least two of three scenes improve in both ROI and boundary;
4. no scene worsens destroyed ROI MAE by more than 5%;
5. destroyed correct-state rate is at least 90% in every scene;
6. destroyed resurrection rate is at most 10% in every scene;
7. macro outside MAE worsening is at most +2.0;
8. no scene outside MAE worsening exceeds +5.0;
9. zero-gate and zero-mask neutrality pass;
10. learned parameters remain below one million.

If multiple candidates pass, select the one with the largest macro destroyed
ROI improvement. Tie-break by destroyed boundary improvement, then by the
earlier update. Train losses and Train RGB probes have no selection role.

If no candidate passes, record `NO_GO_V7_DEV`, keep Test sealed and do not
choose a merely "least bad" checkpoint.

## 8. Claim boundary

A Dev pass authorizes checkpoint/evaluator lock and a one-shot sealed Test
study. It does not itself prove Test transfer, general 3D memory, reference-free
generation or unconstrained Minecraft interaction.
