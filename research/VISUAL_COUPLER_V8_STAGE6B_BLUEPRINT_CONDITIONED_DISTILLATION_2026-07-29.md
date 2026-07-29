# Visual Coupler v8 Stage 6B blueprint-conditioned distillation lock

## Question

Stage 5Y and Stage 5Z rule out two low-cost explanations for failed hidden
background completion: insufficient local receptive field alone, and simple
underweighting of low-energy regions. Stage 6A then produced an automatically
and visually accepted 8-channel State Spine blueprint projection for all 72
fixed Train-scope pairs.

Stage 6B asks:

> Does explicit spatial material/depth information resolve the ambiguity that
> the Sparse OASIS latent cannot infer behind the destroyed target?

## Single variable

Stage 6B returns to the accepted Stage 5X support-normalized direct teacher-
delta MSE. It keeps the Stage 5Y width, dilation path, hard support, bounded
output, data, teacher, seed, optimizer, budget, and evaluation gates.

The only added variable is the frozen Stage 6A 8-channel geometry map:

```text
[16-channel Sparse latent + 1 hard support + 8 blueprint geometry channels]
  -> 3x3 Conv, 25 -> 32
  -> depthwise residual 3x3 Conv, dilation 1
  -> depthwise residual 3x3 Conv, dilation 2
  -> depthwise residual 3x3 Conv, dilation 4
  -> 1x1 Conv, 32 -> 16
  -> 2.5 * tanh(global gate) * tanh(raw delta)
     * hard support * geometry-present frame gate
```

The expected head size is 8,721 parameters; with v7 it is 246,099 parameters.
The geometry map is not a rendered patch, latent reference, teacher feature, or
RGB-derived depth. It contains deterministic State Spine materials, normalized
depth, and surface presence projected from the fixed arena blueprint.

## Fixed conditions

- Stage 5W 60 Train / 12 tick318 intra-scene-evaluation pairs;
- same sparse latents, same-noise OASIS teacher deltas, and hard support;
- original Stage 5X support-normalized direct delta MSE;
- Adam, learning rate 0.02, zero weight decay;
- 384 full-batch updates;
- width 32, dilations 1/2/4, max delta 2.5;
- primary seed 2026072904;
- replication seeds 2026072909 and 2026072910 only after primary PASS;
- OASIS, VAE, and v7 frozen; v7 gate zero;
- no Dev/Test access.

## Gates

Every evaluation pair must retain the Stage 5X gates:

1. delta MSE reduction >= 30%;
2. teacher ROI improvement >= 40%;
3. teacher boundary improvement >= 20%;
4. retained oracle ROI and boundary gain >= 40%;
5. outside worsening <= 1.0;
6. learned RGB closer to destroyed than intact Minecraft RGB;
7. bounded, exactly local, and finite delta.

Overall PASS requires at least 10/12 complete pair passes, all four locked
`v7_t02` / `v7_t03` wall pair passes, Train delta-MSE reduction >= 70%, exact
zero-gate/support/geometry neutrality, frozen boundaries, total learned
parameters below one million, and sealed Dev/Test.

Only primary PASS permits the two locked replication seeds. A robust result
requires at least 2/3 seeds to pass the complete overall gate.

## Decision

- **PASS:** replicate, then run Train scene-level leave-two-scenes-out before
  any Dev access.
- **NO_GO:** stop the current stable-frame head family. The evidence then says
  that six scenes and categorical blueprint projection are insufficient; the
  next justified action is deeper voxel capture / more genuinely different
  Train scenes or a short-temporal model, not another loss/head micro-variant.

## Claim boundary

Even a PASS is fixed-Train-scene, blueprint-conditioned and intra-scene-tick
evidence. It is not general 3D reconstruction or unseen-scene persistence.
