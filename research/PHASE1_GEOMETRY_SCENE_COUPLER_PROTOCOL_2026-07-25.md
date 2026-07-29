# Phase 1 protocol: geometry-bounded, scene-conditioned Visual Coupler

**Status:** locked before new collection or training
**Date:** 2026-07-25
**Protocol ID:** `state_spine_visual_coupler_multiscene_v7_20260725`

## 1. Research question

Can executable State Spine object state and one sparse per-scene calibration
anchor drive persistent object destruction in previously unseen Minecraft
micro-scenes through a sub-million-parameter visual interface, without
time-aligned Test-trajectory references?

The primary comparison is:

> New Complete versus Sparse-memory-only.

The experiment does not ask whether State Spine alone changes pixels, and it
does not claim reference-free generation. One frontal destroyed-state anchor
per scene is explicitly allowed.

## 2. Established evidence and motivation

The existing fixed-f02 result is positive, but the Phase-3 f05 stone pilot
failed to transfer the learned cleanup:

- State Spine remained exact;
- both Sparse-memory-only and Complete had zero measured resurrection;
- Complete was 4.65% worse in destroyed ROI MAE and 6.54% worse at the
  boundary than Sparse-memory-only;
- manual review showed an over-wide horizontal repair band.

The old 433-parameter corrector was trained only on f02. The old 225-parameter
adaptive scope was also fitted only on f02 and its original report status is
`NO_GO_EVALUATION`. The earlier row-wise scene-completion v6 was fixed-f02,
horizontal, and `NO_GO`.

Therefore the next experiment must replace the scene-specific learned cleanup,
not tune it on f05.

## 3. Single algorithm hypothesis

### Geometry-Bounded Scene-Conditioned Visual Coupler v7

The proposed Coupler conditions local visual fusion on both the current OASIS
scene tokens and the State Spine-indexed sparse object memory, while a
deterministic geometric support mask strictly bounds where it can write.

Inputs:

1. current OASIS token patch and a narrow surrounding context;
2. State Spine object state, object ID, state version and tombstone;
3. the one-anchor memory patch after deterministic State Spine projection;
4. projected object mask;
5. one-token boundary ring;
6. relative yaw, pitch, projected scale and visibility confidence.

Outputs:

1. a local latent/token residual;
2. a bounded fusion coefficient.

Hard invariants:

- OASIS and VAE remain frozen;
- total new learned parameters remain below 1,000,000, with a target below
  500,000;
- zero gate or zero mask is bitwise neutral for RGB and latent;
- the residual is exactly zero outside
  `dilate(State Spine projected mask, one latent token)`;
- the old f02 reference corrector and old adaptive scope are disabled in the
  new Complete condition;
- no time-aligned trajectory reference is available.

This differs from the failed row-wise v6: v7 is not restricted to horizontal
completion, reads the current scene and transported memory jointly, uses
explicit pose features, and cannot learn an unbounded support region.

## 4. Data design

The experimental unit is a complete micro-scene. Frames from one scene may
never be split across Train, Dev and Test.

The locked allocation is stored in:

- `research/phase1_multiscene_split_v1.json`.

It contains:

- 6 Train scenes: two per material;
- 3 Dev scenes: one per material;
- 3 sealed Test scenes: one per material;
- dirt, stone and oak-log targets;
- four deterministic background layouts;
- near, middle and far target distances;
- right and left fully-out-of-view trajectories;
- correct-tool, wrong-tool and no-attack causal branches.

Each evaluation trajectory is:

```text
intact → turn fully out → return to center
→ center-ray-gated event
→ turn fully out again → offset destroyed revisit
```

Calibration is separate from the evaluation trajectories. Exactly one frontal
clean destroyed RGB per scene may be VAE-encoded as the destroyed memory
anchor.

### Available supervision

The current recorder reliably provides RGB, camera pose/FOV, actions, tracked
voxel, center ray hit and events. It does not currently provide a native depth
buffer or native semantic/instance masks.

Primary training and scoring therefore use:

- State Spine projection geometry;
- counterfactual paired RGB-difference masks;
- intact/destroyed paired RGB.

Native depth/instance output may be added later as a separately reported
enhancement, but it is not required to start or pass this protocol.

## 5. Model and training boundary

The old v5 checkpoint may initialize shared compatible weights, but every v7
learned branch must be trained only on the six new Train scenes.

Planned cached training:

- DDIM10;
- supervision timesteps `t=299` and `t=99`;
- 384 optimizer updates;
- AdamW, learning rate `5e-5`, weight decay `0`;
- paired state accumulation;
- fixed seed `2026072501`;
- checkpoint candidates at updates 96, 192, 288 and 384;
- checkpoint selection only by the three Dev scenes;
- no optimizer update on Dev examples.

One eight-update Train-only smoke run is permitted before the main run. It may
only fix import, shape, non-finite or gradient-boundary defects. It may not be
used to select a loss weight from visual results.

Loss, with every term normalized by its own active pixels:

```text
L = 1.00 L_roi
  + 0.50 L_boundary
  + 0.10 L_outside
  + 0.25 L_state_rank
  + 0.25 L_temporal
```

- `L_roi`: correct intact/destroyed reconstruction inside the target mask;
- `L_boundary`: reconstruction on the one-token boundary ring;
- `L_outside`: preservation outside the hard support;
- `L_state_rank`: output must be closer to the correct counterfactual state
  than the swapped state;
- `L_temporal`: consistency across a fixed four-frame local rollout.

If four-frame rollout caching is not technically available after Stage 2,
`L_temporal` must be reported as blocked before training. It may not be silently
removed. A revised protocol must be written before any main optimization.

## 6. Locked conditions and attribution

Primary conditions:

| condition | sparse memory | new v7 Coupler | purpose |
|---|---:|---:|---|
| State Spine only | no | no | frozen visual baseline |
| Sparse memory only | yes | no | strongest zero-learned visual baseline |
| v7 Coupler only | no | yes | learned visual effect without external memory |
| New Complete | yes | yes | primary method |

Historical controls:

- old Complete: v5 + f02 corrector + f02 scope;
- time-aligned transport: oracle upper bound only.

Required v7 ablations after checkpoint selection:

1. no scene-token input;
2. no pose/scale features;
3. no boundary-ring input.

The primary claim is supported only if New Complete improves over Sparse
memory only. Coupler-only success is not required.

## 7. Dev metrics and progression gate

State Spine hard checks, required in every episode:

- legal center hit plus correct tool destroys exactly once;
- no hit, wrong tool and no attack never destroy;
- inventory changes exactly once in the legal branch only;
- state version and tombstone are correct;
- deterministic replay remains exact.

Visual Dev gate for New Complete versus Sparse-memory-only:

1. macro destroyed ROI MAE relative improvement at least 10%;
2. macro destroyed boundary MAE relative improvement at least 10%;
3. at least two of three Dev scenes improve in both ROI and boundary;
4. no Dev scene worsens destroyed ROI MAE by more than 5%;
5. destroyed correct-state rate at least 90% in every Dev scene;
6. destroyed resurrection rate at most 10% in every Dev scene;
7. macro outside MAE worsening at most `+2.0`;
8. no scene outside MAE worsening above `+5.0`;
9. zero-gate and zero-mask RGB/latent neutrality pass;
10. installed learned parameters remain below 1,000,000.

Metrics are macro-averaged by complete episode and scene, not by treating
adjacent frames as independent samples. Report mean, maximum and per-scene
values. The projected color detector remains secondary only.

If the Dev gate fails, the result is `NO_GO_V7_DEV` and the new Test set stays
sealed.

## 8. Test access and final decision

Before Test unsealing, record:

- selected checkpoint path and SHA-256;
- selected checkpoint update;
- frozen evaluator source hash;
- all metric thresholds;
- Dev report;
- neutrality report.

Before this lock, Test calibration RGB may be collected and structurally
checksummed but may not be viewed or VAE-encoded. After the lock, exactly the
single declared calibration anchor per Test scene may be encoded for inference;
all Test trajectory RGB remains scoring-only.

The first Test pass uses seed `2026072502`. If and only if the complete
preregistered Test gate passes, two confirmation seeds `2026072503` and
`2026072504` are run without changing any code, weights or threshold. The final
claim uses all three seeds.

Test success requires the same visual and State Spine gates as Dev, macro
averaged across all three sealed scenes. A first-pass Test failure is retained
as `NO_GO_V7_TEST`; those scenes may not be reused for tuning.

## 9. Stop and interpretation rules

1. If the Stage-2 collection pilot cannot align counterfactual camera paths and
   event timing, stop before batch collection.
2. If paired masks are unstable or empty, fix collection before training.
3. If Sparse-memory-only is close to the oracle but v7 degrades it, reject v7;
   do not repair the result with an f05- or Test-specific scope.
4. If the oracle is poor, treat frozen OASIS representation/generation as the
   likely bottleneck and reconsider the frozen-model premise.
5. If New Complete is not better than Sparse-memory-only on Dev, do not access
   Test.
6. Test failure cannot trigger retraining on the same Test scenes.
7. Native depth/instance collection is optional and cannot be introduced
   post-hoc only for failed Test cases.

## 10. Claim boundary

If all stages pass, the strongest permitted conclusion is:

> Across a small set of controlled Minecraft micro-scenes and unseen camera
> trajectories, a geometry-bounded, scene-conditioned Visual Coupler improves
> State Spine-guided sparse-memory fusion in a frozen OASIS model while
> preserving authoritative object lifecycle semantics.

This is not complete Minecraft, general 3D memory, reference-free generation,
or unconstrained open-world interaction.
