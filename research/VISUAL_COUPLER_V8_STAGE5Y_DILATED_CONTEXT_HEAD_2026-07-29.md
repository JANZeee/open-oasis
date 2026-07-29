# Visual Coupler v8 Stage 5Y dilated-context head lock

## Question

Stage 5X reduced Train teacher-delta MSE by 89.28%, but passed 0/12
tick318 evaluation pairs. The high-energy deletion core was learned, while the
low-energy boundary and the `v7_t02` / `v7_t03` wall phase were not.

Stage 5Y tests one mechanism:

> Is Stage 5X limited mainly by its approximately 5x5 latent receptive field?

## Single variable

Only the residual head's spatial context path changes. Stage 5X uses one
3x3 input convolution followed by one depthwise 3x3 context convolution.
Stage 5Y keeps width 32 and replaces the context layer with three sequential
depthwise residual convolutions with dilations 1, 2, and 4. Including the input
convolution, the effective receptive field is approximately 17x17 latent cells.

The locked head is:

```text
[16-channel Sparse latent + 1-channel hard support]
  -> 3x3 Conv, 17 -> 32
  -> residual depthwise 3x3 Conv, dilation 1
  -> residual depthwise 3x3 Conv, dilation 2
  -> residual depthwise 3x3 Conv, dilation 4
  -> 1x1 Conv, 32 -> 16
  -> 2.5 * tanh(global gate) * tanh(raw delta) * hard support
```

Expected head size is 6,417 parameters; the implementation must report the
measured count. This is 640 parameters more than Stage 5X. The experiment is
intended to change spatial context, not width or general capacity.

## Fixed conditions

- parent data: accepted Stage 5W aligned-teacher cache;
- Train: the same 60 pairs from six fixed Train scenes;
- evaluation: the same 12 excluded tick318 intra-scene pairs;
- teacher: the same same-noise frozen-OASIS destroyed teacher;
- target: the same bounded local teacher delta;
- objective: the same support-normalized direct delta MSE;
- optimizer: Adam, learning rate 0.02, zero weight decay;
- budget: 384 full-batch updates;
- maximum delta: 2.5;
- primary seed: 2026072904;
- replication seeds, used only after a primary PASS: 2026072905 and
  2026072906;
- OASIS, VAE, and Visual Coupler v7 remain frozen, with the v7 gate at zero;
- no Dev or Test data may be opened or used.

## Per-pair gates

The Stage 5X gates remain unchanged:

1. delta MSE reduction at least 30%;
2. teacher ROI improvement at least 40%;
3. teacher boundary improvement at least 20%;
4. retain at least 40% of the local-oracle ROI gain;
5. retain at least 40% of the local-oracle boundary gain;
6. outside-support worsening at most 1.0;
7. learned RGB is closer to destroyed Minecraft RGB than intact RGB;
8. delta is bounded, exactly zero outside support, and finite.

## Overall gate

The primary run passes only if:

- at least 10/12 evaluation pairs pass every per-pair gate;
- all four locked wall pairs pass:
  `v7_t02_left_tick318`, `v7_t02_right_tick318`,
  `v7_t03_left_tick318`, and `v7_t03_right_tick318`;
- Train delta MSE reduction is at least 70%;
- pre/post zero-gate and zero-support neutrality hold exactly;
- OASIS, VAE, and v7 remain frozen, and v7 gate remains zero;
- combined learned parameters remain below one million;
- Dev/Test remain untouched.

Only a primary PASS permits the two pre-registered replication seeds. A robust
Stage 5Y result requires at least 2/3 seeds to pass the complete overall gate.
Because every overall PASS already requires all four wall pairs to pass, this
rule is also a machine-checkable wall-boundary replication requirement.

## Decision

- **PASS:** accept the primary candidate provisionally and run the two locked
  replication seeds before scene-level cross-validation.
- **Correct wall phase but weak boundary:** run one region-normalized loss
  experiment; do not sweep weights.
- **Wrong wall phase remains:** stop loss tuning and test a target-centred
  material/voxel/coarse-depth side channel.
- **Train fit fails:** treat it as an implementation/optimization failure and
  do not infer a data limitation.

## Claim boundary

Even a robust PASS is limited to the six Train scenes and excluded intra-scene
ticks. It is not evidence of unseen-scene, long-rollout, or general 3D memory.
