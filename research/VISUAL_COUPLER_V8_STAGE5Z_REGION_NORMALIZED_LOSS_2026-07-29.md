# Visual Coupler v8 Stage 5Z region-normalized loss lock

## Trigger

Stage 5Y expanded the latent receptive field from approximately 5x5 to 17x17
while holding Stage 5X data, teacher targets, optimizer, budget, seed, width,
support, and evaluation gates fixed. It remained a strict NO_GO:

- Train delta MSE reduction: 89.53%;
- evaluation ROI improvement >= 40%: 10/12 pairs;
- evaluation boundary improvement >= 20%: 1/12 pairs;
- evaluation boundary improvement mean: -5.01%;
- all four wall pairs did not pass.

The RGB review shows that the broad object-removal structure is often present,
including the `v7_t03` wall ordering, while low-energy edges and residual halos
remain poor. This activates the pre-registered Stage 5Y branch A.

## Pre-run amendment

No Stage 5Z training was run under the initial area-only formulation. A locked
Train-only audit found that simply averaging three area-normalized MSEs would
reduce the boundary coefficient from about 50.9% of latent support cells to
33.3%, while increasing the core coefficient from about 15.8% to 33.3%. At the
zero-prediction baseline this would reduce the boundary contribution from
approximately 47.2% of total loss to approximately 21.2%. That formulation
contradicts the intended mechanism and is rejected before training.

The amended formulation below equalizes relative error against a fixed
per-sample, per-region Train-only zero-prediction baseline. It remains one
deterministic loss change, with no selected or swept weights.

## Single variable

Keep the Stage 5Y 6,417-parameter, 17x17 dilated-context head unchanged. Replace
only the support-normalized delta-MSE objective with an equal average of three
baseline-energy-normalized Train-region losses:

```text
L = mean_(sample n, region r)(ell_n,r / max(s_n,r, 1e-6))
```

For each Train sample `n` and region `r`:

```text
ell_n,r = sum(w_n,r * (predicted_delta_n - teacher_delta_n)^2)
          / (channels * sum(w_n,r))

s_n,r = stop_gradient(
          sum(w_n,r * teacher_delta_n^2)
          / (channels * sum(w_n,r)))
```

`core`, `boundary`, and `support_gap` are the existing exhaustive Stage 5F RGB
regions. Each 360x640 binary mask is area-downsampled to 18x32 to obtain soft
latent-cell occupancy, intersected with the unchanged hard latent support, and
renormalized so the three weights partition that support. The region weights
and scales are not provided to the head and are unavailable at inference; they
affect Train loss only.

The scales are computed once from the locked 60 Train pairs before optimization
and are never updated. Thus every sample and region begins with normalized loss
1.0, independent of area and target-delta energy. This is not a continuous
loss-weight sweep. The fixed `1e-6` numerical floor is below the measured
minimum scale and is not active on the current data; it must not be tuned.

One gap-region outlier (`v7_t05_right_tick306`) contributes about 77.8% of the
dataset-aggregated gap energy. Per-sample normalization prevents that one pair
from determining the entire gap objective, but may amplify small residual
signals. Finite-gradient checks and the unchanged global-MSE gate remain hard
safeguards. If Stage 5Z fails, no epsilon or region-weight sweep is allowed.

## Fixed conditions

- Stage 5Y head architecture, width 32, dilations 1/2/4, max delta 2.5;
- accepted Stage 5W teacher cache;
- the same 60 Train pairs and 12 excluded tick318 intra-scene evaluation pairs;
- the same sparse inputs, same-noise OASIS teachers, target deltas, and hard
  support;
- Adam, learning rate 0.02, zero weight decay;
- 384 full-batch updates;
- primary seed 2026072904;
- optional replication seeds 2026072907 and 2026072908, only after primary
  PASS;
- OASIS, VAE, and v7 frozen; v7 gate zero;
- no Dev/Test access.

The original global support-normalized delta MSE is still reported and must
improve by at least 70% on Train. It is retained as a comparable gate, but it is
not the Stage 5Z optimization objective.

## Evaluation and overall gate

All Stage 5Y per-pair gates remain unchanged:

1. delta MSE reduction at least 30%;
2. teacher ROI improvement at least 40%;
3. teacher boundary improvement at least 20%;
4. retain at least 40% of oracle ROI and boundary gains;
5. outside-support worsening at most 1.0;
6. closer to destroyed than intact Minecraft RGB;
7. bounded, exactly local, and finite delta.

Overall PASS still requires at least 10/12 complete pair passes, all four locked
`v7_t02` / `v7_t03` wall pair passes, Train global delta-MSE reduction >= 70%,
exact zero-gate/support neutrality, frozen boundaries, fewer than one million
learned parameters, and sealed Dev/Test.

Only primary PASS permits replication. A robust result requires at least 2/3
seeds to pass the complete overall gate.

## Decision

- **PASS:** replicate, then proceed to Train scene-level cross-validation.
- **NO_GO with wrong wall material/phase:** stop loss tuning and move to the
  pre-registered target-centred material/voxel/coarse-depth side channel.
- **NO_GO despite visually correct phase and near-threshold boundaries:** record
  the failure and stop; do not introduce a loss-weight sweep.

## Claim boundary

This remains a Train-scene, intra-scene-tick mechanism experiment. It is not an
unseen-scene or rollout result.
