# Visual Coupler v8 Stage 7B causal-history distillation lock

## Question

Stage 7A established a Train-only dynamic oracle: 47/48 frames and all wall
frames passed, while all 36 adjacent transitions improved. Stage 7B asks:

> Does one runtime-available previous Sparse latent provide useful causal
> information for predicting the current destroyed-background correction,
> beyond an equal-capacity model with that history input disabled?

This is the first learned short-temporal experiment after the stable-frame
family was stopped.

## Data split

Use only the accepted Stage 7A2 sequence-shared-noise Train cache. The original
Stage 7A per-pair-seed cache is prohibited as a temporal-history input:

- train current tick: `270`, with previous tick `268`;
- evaluation current ticks: `272` and `274`, with previous ticks `270/272`;
- six Train scenes, left/right directions;
- 12 train pairs, 24 cross-tick evaluation pairs;
- 12 fully held evaluation transitions from tick272 to tick274;
- no Dev/Test access or Minecraft recapture;
- every four-frame scene-direction sequence shares one deterministic OASIS
  noise seed, while different sequences retain different seeds.

The split is by current tick rather than random frame. Tick272/274 targets are
not used for optimization or checkpoint choice.

## Input and architecture

For current tick `t`, define the causal history tensor:

```text
H_t = (Sparse_(t-1) - Sparse_t) * union(Support_(t-1), Support_t)
```

All terms are available at runtime. The model receives:

```text
16 current Sparse latent
+ 1 current hard support
+ 8 current State Spine blueprint geometry channels
+ 16 causal history channels
-> width-32, dilation 1/2/4 residual head
-> bounded local 16-channel delta
```

The head has 13,329 parameters; with the existing v7 module the total is
250,707, below one million. OASIS, VAE and v7 remain frozen.

No teacher, destroyed RGB, future latent, future action, time-aligned reference
bank or previous teacher delta enters the model input.

## Capacity-matched control

Train two conditions from an identical copied initialization, using the same
12 examples, optimizer, seed, learning rate and 384 updates:

1. **history-zero control:** identical 13,329-parameter model with `H_t=0`;
2. **causal history:** actual runtime-causal `H_t`.

This isolates the information in the previous Sparse latent. It does not
compare against a smaller network.

## Fixed optimization

- direct support-normalized teacher-delta MSE;
- Adam, learning rate 0.02, no weight decay;
- 384 full-batch updates;
- seed `2026072912`;
- width 32, dilations 1/2/4, max delta 2.5;
- exact hard-support output locality;
- no hyperparameter search.

## Candidate gates

Each evaluation pair retains the prior learned-head gates:

- delta-MSE reduction >= 30%;
- RGB ROI improvement to teacher >= 40%;
- RGB boundary improvement >= 20%;
- retain >= 40% of oracle ROI and boundary gain;
- outside worsening <= 1.0;
- learned RGB closer to destroyed than intact;
- bounded, finite and exactly local delta.

The causal candidate must additionally satisfy:

- at least 20/24 complete evaluation pair passes;
- all eight `v7_t02/v7_t03` wall evaluation pairs pass;
- Train delta-MSE reduction >= 70%;
- all neutrality/freeze/parameter checks pass.

## Causal attribution gates

Relative to the equal-capacity history-zero control, causal history must show:

- all-pair macro boundary improvement advantage >= 5 percentage points;
- wall macro boundary improvement advantage >= 5 percentage points;
- all-pair macro ROI no worse by more than 2 percentage points;
- boundary improvement wins on at least 16/24 evaluation pairs;
- tick272→274 change-matching error improves by >= 10% macro;
- at least 8/12 held transitions improve;
- all four wall scene-direction transitions improve.

All gates are locked before training. A failed attribution gate cannot be
rescued by the control also performing poorly.

## Integrity

- zero gate, zero support and zero geometry are bitwise neutral;
- history-zero and causal models have identical parameter count and initial
  state dict;
- geometry remains zero outside support and is built without RGB appearance or
  teacher features; localization/support retain the previously disclosed
  RGB-derived target box boundary;
- OASIS/VAE/v7 frozen, v7 gate zero;
- no Dev/Test access.

## Decision

- **PASS:** save one causal head checkpoint and next test sequential predicted
  history on the full dynamic window before any Dev access.
- **NO_GO:** do not tune another temporal width/kernel/loss. The previous
  Sparse latent is insufficient under this data budget; stop and decide between
  richer causal state/geometry capture and additional Train sequences.

## Claim boundary

Even a PASS is six fixed Train scenes with a one-step Sparse-history input and
cross-tick evaluation. It is not a closed-loop rollout, unseen-scene evidence,
action-conditioned dynamics or general world memory.
