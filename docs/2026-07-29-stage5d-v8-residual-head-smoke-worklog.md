# 2026-07-29 — Stage 5D v8 residual-head overfit smoke

## Outcome

Status: `NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE`.

The 5,777-parameter residual head learned a strong correction on its one
Train-only overfit pair, but it exceeded the preregistered outside-support RGB
budget. The result is evidence of local learnability, not authorization to
scale training.

## Single mechanism

The head reads the Sparse latent and declared State Spine support. It uses one
3x3 input convolution, one depthwise 3x3 context convolution and one 1x1 output
convolution. Its last operation is:

```text
delta = 2.5 * tanh(gate) * tanh(head(z_sparse, support)) * support
```

It receives no target RGB, target latent, scene ID or Stage-5C oracle delta at
inference. The gate starts at exactly zero.

## Fixed scope and budget

- pair: `v7_t00_right_tick288` from Train;
- seed: `2026072901`;
- 96 Adam updates at learning rate 0.02;
- Stage-5C decoder-aware RGB objective;
- OASIS, VAE and v7 frozen; v7 gate zero;
- no Dev or sealed Test access.

## Results

| condition | ROI MAE | boundary MAE | outside MAE |
|---|---:|---:|---:|
| Sparse | 12.1839 | 8.5368 | 9.1918 |
| Stage-5B feather | 9.1927 | 8.7764 | 9.2262 |
| Stage-5C per-sample oracle | 1.7049 | 2.5645 | 9.2960 |
| learned residual head | 4.9032 | 4.1180 | 10.5296 |

The learned head achieved:

- ROI improvement versus Sparse: `59.76%`;
- boundary improvement versus Sparse: `51.76%`;
- retained oracle ROI gain: `69.48%`;
- retained oracle boundary gain: `73.99%`;
- objective reduction: `53.11%`;
- outside-support worsening: `+1.3378`;
- maximum correction magnitude: `0.1410`;
- correction outside support: exactly zero.

All gates passed except the locked requirement that outside-support worsening
be at most +1.0. Zero-gate and zero-support neutrality held both before and
after training. OASIS/VAE/v7 stayed frozen. The combined v7-plus-head parameter
count is 243,155, below one million.

## Visual diagnosis

The learned result suppresses most of the original block residue, but leaves a
thin vertical trace and softens nearby grass. The correction is small and
strictly local in latent space, yet the frozen VAE decoder spreads some effect
outside the declared RGB region. This is consistent with decoder receptive
field/global coupling rather than a latent support write violation.

## Decision

Do not relax the +1.0 gate after observing the result, do not scale this RGB-loss
training to all samples, and do not tune loss weights merely to turn the smoke
into a pass.

The next defensible mechanism is a separately locked **oracle-delta
distillation** diagnostic: save decoder-optimal Train deltas from Stage 5C and
ask a shared head to imitate those deltas, while preserving the RGB gate. This
tests whether the failed smoke chose the wrong local RGB optimum rather than
lacking capacity. It remains Train-only until independently justified.

## Artifacts

- protocol:
  `research/VISUAL_COUPLER_V8_STAGE5D_RESIDUAL_HEAD_SMOKE_2026-07-29.md`;
- executable: `run_visual_coupler_v8_stage5d_residual_head_smoke.py`;
- report:
  `outputs/visual_coupler_v8_stage5d_residual_head_smoke/report.json`;
- checkpoint:
  `outputs/visual_coupler_v8_stage5d_residual_head_smoke/residual_head_smoke.pt`;
- comparison:
  `outputs/visual_coupler_v8_stage5d_residual_head_smoke/residual_head_contact.png`.
