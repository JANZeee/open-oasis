# 2026-07-28 — Virtual-review synthesis and next decision

## 1. Review sources

This log consolidates two virtual-review inputs supplied by the author:

1. the full desk/review assessment stored at
   `/Users/jiangziyue/.codex/attachments/6274416b-3390-461d-92dd-105bd5d92601/pasted-text.txt`;
2. the Chinese review and author–reviewer questions pasted directly into the
   project discussion on 2026-07-28.

The attachment judged the paper in scope and above desk-rejection minimum
quality, but gave an overall score of 4 (marginally below acceptance) with high
confidence. The direct review reached the same broad conclusion: the system is
clear, auditable and unusually candid, but the old paper evidence is a
fixed-scene reference-conditioned case study rather than a demonstrated
general persistence method.

This document records the substantive review points. It does not treat
suggested 2025–2026 citations as verified bibliographic facts; every title,
venue and publication status must be checked against primary sources before it
is added to the paper.

## 2. What the review gets right

The following criticisms are valid for the paper version that evaluated the
canonical `f02` trajectory:

1. The strongest visual numbers are entangled with the same `f02`
   intact/destroyed source pair used to construct latent references.
2. Exact State Spine transitions demonstrate a deterministic contract, not a
   learned visual-world memory.
3. Sparse/versioned local latent transport supplies most visual persistence;
   the 161K learned stack has a smaller cleanup/locality role.
4. ROI MAE and the fixed color detector can prefer a visibly worse
   transport-only result and can miss block-like resurrection.
5. Three diffusion seeds in one scene measure sampling variation only.
6. Projection-mask transport is fragile near the viewport boundary and is not
   depth- or occlusion-aware.
7. The paper underspecifies the temporal order, warp, interpolation, clipping,
   mask resampling, DDIM injection schedule and one-frame reference lifetime.
8. A fair external or simpler data-consistency/inpainting comparison is
   missing.
9. The contribution should be framed as a state-authoritative hybrid-system
   study, not as a small adapter independently learning general world memory.
10. Minecraft-derived data, example media, reference latents, OASIS weights
    and released code require a precise license/release statement.

The review is also correct that the system-level decomposition is useful:
State Spine is the sole source of lifecycle truth, while frozen OASIS plus the
visual interface is responsible for whether pixels obey that truth. A
conventional engine can already guarantee deterministic state and rendering;
the research question is whether an existing stochastic generative renderer
can be made to obey that state without retraining its 837M-parameter backbone.

## 3. Evidence added after the reviewed paper

The review does not include several experiments completed after the old `f02`
paper draft.

| concern | current project evidence | current status |
|---|---|---|
| Same-source visual scoring | Separately rendered Minecraft counterfactual GT on an unseen camera trajectory reduced intact/destroyed ROI MAE by 41.38%/21.58%; dense pose confirmation passed at 2.545° maximum mismatch | Partially addressed; still the same `f02` scene |
| Component attribution | 2×2 memory × learned-stack factorial: sparse memory contributed 53.88%/54.18%; Complete added 11.43%/13.66% ROI improvement | Addressed for `f02`; contribution is not assigned solely to the core Coupler |
| Negative transfer | On held-out `f05` stone, Complete was 4.65% worse in ROI and 6.54% worse at the boundary | Explicit `NO_GO`; proves the old cleanup is scene-specific |
| Camera-direction variation | Opposite +105° and −117° trajectories were evaluated, with the original pose-sampling failure retained | Better than one path, not a systematic perturbation sweep |
| Held-out scene design | v7 preregisters 6 Train, 3 Dev and 3 sealed Test micro-scenes, balanced across dirt, stone and oak log | Design locked; visual transfer result does not yet exist |
| New source data | All six Train scenes now pass the counterfactual collection contract | `v7_t00–v7_t05` accepted; no OASIS/VAE encoding or v7 training yet |
| Causal controls | Every accepted scene includes correct-tool, wrong-tool and no-attack branches on matched right/left paths | Collection evidence passed; learned visual evaluation pending |
| Time-aligned oracle removal | v7 permits one separate frontal calibration anchor per scene and forbids time-aligned Test references | Protocol locked; must still be enforced in cache and inference code |

Relevant machine statuses:

- `PASS_PHASE0_INDEPENDENT_GT`;
- `PASS_GATE2_FACTORIAL_ATTRIBUTION`;
- `NO_GO_PHASE3_SECOND_MICROSCENE_PILOT`;
- `PASS_STAGE2_V7_T00_CAPTURE_PILOT`;
- `PASS_STAGE3A_V7_TRAIN_COLLECTION`.

Therefore the old review is neither wrong nor the current final verdict. It
correctly identifies why the old paper is below a strong-conference evidence
bar. The v7 study is our direct attempt to answer those weaknesses, but only
its Train data contract has passed so far.

## 4. Issue-by-issue decision

### Already answered well enough for the current stage

- State Spine determinism, legal-hit/tool gating, one-time destruction and
  one-time inventory update.
- Zero-gate and zero-mask neutrality as a required invariant.
- Honest attribution that transport dominates and the learned visual stack is
  not an independent persistent-memory model.
- Retention of boundary and cross-scene negative results.
- A locked scene-level Train/Dev/Test split that prevents frame leakage.

These remain necessary paper evidence, but repeating more fixed-`f02` seeds or
more State Spine replays has little scientific value.

### Partially addressed and central to v7

- **Held-out scenes/materials:** the split exists and all Train scenes are
  collected, but Dev/Test visual results do not exist.
- **Source-independent evaluation:** the old independent-GT experiment is
  useful; v7 must keep calibration anchors separate from scoring trajectories
  and use paired Minecraft RGB/masks as the primary evaluator.
- **Metrics:** paired counterfactual masks are stronger than the old color
  detector, but they are not native instance/depth labels. The color detector
  remains secondary.
- **Camera robustness:** left/right full exits and multiple target offsets are
  present, but reference-geometry perturbation has not been quantified.
- **Scene-conditioned learning:** the v7 hypothesis reads current scene tokens
  and has hard geometric support, but it has not yet been implemented or
  trained.

### Still unresolved and worth doing if v7 learns

1. A source-hidden human pairwise review of Complete versus Sparse-memory-only
   on Dev and, after lock, Test.
2. A small reference-perturbation stress test:
   translation, projected scale and pose mismatch, reported as a curve rather
   than one selected example.
3. A systematic camera-action/boundary sweep that separates:
   mask clipping, warp error and causal-context afterimage.
4. One simple ROI-constrained diffusion inpainting/data-consistency baseline.
   Sparse-memory-only is the closest existing internal baseline, but the paper
   should explicitly relate its equation to standard masked data consistency
   and compare a minimal alternative under the same reference budget.
5. Exact legal/release notes for Minecraft capture, derived latents, example
   media, OASIS code/checkpoints and third-party libraries.
6. Verification and expansion of related work using primary papers only.

These are evidence tasks after a useful v7 checkpoint exists. They should not
block the Train-only smoke run.

### Defer under the current resource budget

- multi-object state versions and overlapping masks;
- hand/tool occlusion-aware generation;
- native depth or learned visibility heads;
- complete Minecraft generalization;
- large-scale object identity memory;
- a broad ControlNet/LoRA training campaign.

They are meaningful future directions but would change the current research
question and data requirements. A failed single-object v7 cannot be rescued by
adding these features.

## 5. Mandatory method clarification before main training

The next implementation note must specify the following operationally, not
only in prose:

1. **Temporal order**

   ```text
   observe camera/state s_t
   → ray-test action a_t against s_t
   → State Spine transition produces s_{t+1} and version v_{t+1}
   → reference lookup uses v_{t+1}
   → OASIS renders I_{t+1} conditioned on s_{t+1}
   → traditional HUD renders from the same s_{t+1}
   ```

2. **Warp definition:** source/target coordinate systems, centroid and scale
   transform, interpolation mode, sub-token offsets, mask resampling,
   rotation policy, clipping and partial-out-of-view behavior.
3. **DDIM intervention:** exact `x0` update, injection timesteps, coefficient
   schedule, intact/destroyed policy and whether the operation occurs once or
   at both supervised DDIM steps.
4. **Reference lifetime:** when a reference is retrieved, for how many output
   frames/denoising steps it is active, and how its result persists only
   through OASIS causal context afterward.
5. **Information availability:** the one frontal per-scene calibration anchor
   is allowed; time-aligned evaluation-trajectory references are forbidden.
6. **Visibility contract:** in-frustum, fully out, partial mask and occluded
   cases, including the rule for disabling injection near unsafe clipping.

Writing this before the main optimization prevents implementation choices from
being selected post-hoc to fit Dev.

## 6. Consolidated next decision

The next experiment remains:

> Build a Train-only OASIS/VAE latent cache from `v7_t00–v7_t05`, then run the
> preregistered eight-update Visual Coupler v7 smoke training.

The review changes the required discipline, not this next action.

### Stage 3B-0 — implementation contract

- write the six method details above;
- freeze the exact v7 architecture and parameter count before visual
  evaluation;
- keep the old f02 corrector and adaptive scope disabled;
- keep OASIS/VAE frozen and total learned parameters below one million,
  preferably below 500K.

### Stage 3B-1 — Train-only cache

- use only `v7_t00–v7_t05`;
- cache frozen OASIS scene tokens, VAE latents, State Spine features,
  projection masks/rings and the separate sparse calibration anchors;
- record source scene/episode/tick for every cache item;
- verify paired camera/tick/state alignment and decode a small Train-only
  sample;
- reject any time-aligned trajectory-reference dependency;
- do not view, encode or cache Dev/Test.

### Stage 3B-2 — eight-update smoke run

The smoke run may answer only:

- modules import and shapes align;
- losses and gradients remain finite;
- gradients reach only v7 parameters;
- zero gate/mask remains bitwise neutral;
- residual support is exactly bounded;
- the optimizer can reduce a fixed Train batch loss;
- memory and runtime fit the M2 Pro.

It must not select a checkpoint, loss weight or parameter scale from visual
quality. Start with one compact v7 configuration; do not run a 160K/350K/700K
capacity sweep yet.

### Stage 4 — only after smoke passes

Run the locked 384-update Train optimization, collect/evaluate the three Dev
scenes, and compare:

1. State Spine only;
2. Sparse-memory-only;
3. v7 Coupler-only;
4. New Complete.

Primary progression remains New Complete versus Sparse-memory-only. If the Dev
gate fails, record `NO_GO_V7_DEV` and keep Test sealed. If it passes, lock the
checkpoint/evaluator and only then unseal Test.

## 7. Final interpretation

The reviewer’s most useful message is not “add a larger model.” It is:

> prove that improvement survives independent scenes and scoring sources, and
> show exactly which part comes from deterministic state, sparse reference
> transport and learned visual coupling.

Our current v7 plan is aligned with that requirement. Increasing Visual
Coupler capacity before the Train-only cache and smoke run would confound
architecture correctness with parameter count. The scientifically strongest
next move is therefore unchanged: cache, smoke, then make a data-driven
capacity decision without accessing sealed Test.
