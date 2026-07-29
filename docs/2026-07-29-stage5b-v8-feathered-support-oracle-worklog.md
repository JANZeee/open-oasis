# 2026-07-29 — Stage 5B v8 feathered-support oracle

## Outcome

Status: `NO_GO_V8_STAGE5B_FEATHERED_ORACLE`.

A fixed two-latent-cell feather retained nearly all target-core improvement
from the Stage-5A hard-support oracle and substantially reduced its boundary
penalty. It did not make the boundary better than Sparse, so it did not pass
the preregistered gate and does not authorize residual-head training.

No optimizer update, learned parameter, Dev access or Test access occurred.
OASIS/VAE remained frozen and the v7 gate remained zero.

## Single changed mechanism

The sample set, DDIM path, seeds, target latent and metrics were identical to
Stage 5A. Only the target-latent alpha changed:

- existing fractional latent mask: weight 1.0;
- first one-cell ring: weight 2/3;
- second one-cell ring: weight 1/3;
- everything outside the declared State Spine support: weight 0.

The profile was locked before execution in:

- `research/VISUAL_COUPLER_V8_STAGE5B_FEATHERED_SUPPORT_ORACLE_2026-07-29.md`.

## Results

Macro RGB MAE on the same 24 Train-only destroyed views:

| condition | ROI | 40-pixel boundary | outside support |
|---|---:|---:|---:|
| Sparse memory only | 14.6458 | 9.5814 | 9.1787 |
| Hard support oracle | 10.2300 | 10.0505 | 9.2400 |
| Two-cell feather oracle | 10.3274 | 9.6624 | 9.2063 |

Feather effects:

- ROI versus Sparse: `+29.49%`;
- boundary versus Sparse: `-0.85%`;
- outside-support change versus Sparse: `+0.0276`;
- retained fraction of Hard's ROI gain: `97.79%`;
- boundary versus Hard: `+3.86%`.

The hard-support rerun reproduced every Stage-5A macro metric exactly. All
latents and metrics were finite.

Failed preregistered checks:

- boundary did not improve at least 3% versus Sparse;
- boundary did not improve at least 5% versus Hard;
- fewer than four scenes improved both ROI and boundary.

Only `v7_t01`, `v7_t02` and `v7_t03` improved boundary versus Sparse, and only
the latter two paired that with the required positive ROI direction under the
strict scene check. `v7_t00`, `v7_t04` and `v7_t05` retain small boundary
penalties.

## Interpretation

The result confirms that the hard-support failure is partly a blend-boundary
problem: feathering cuts the boundary penalty from 4.90% to 0.85% while
retaining almost all ROI gain. The remaining error cannot be resolved by
declaring this fixed radius successful or trying unregistered radii after
seeing the result.

The right-hand images are still non-deployable oracles because they receive
the correct destroyed target latent. They show a promising representational
direction, not a learned Visual Coupler result.

## Decision and next valid experiment

Do not train a residual head yet. Do not tune additional feather radii on the
same report.

The next valid experiment is a separately locked Train-only
**decoder-aware local latent optimization oracle**. Starting from Sparse, it
would optimize only a bounded local latent delta through the frozen VAE against
ROI, boundary and outside RGB losses. This tests whether any local latent under
the declared support can improve both subject and seam, rather than assuming
that the VAE encoder's target latent is RGB-optimal after partial insertion.

Only if that diagnostic passes should a small zero-gated network be trained to
predict the optimized correction.

## Artifacts

- machine report:
  `outputs/visual_coupler_v8_stage5b_feathered_oracle/report.json`;
- visual comparison:
  `outputs/visual_coupler_v8_stage5b_feathered_oracle/feathered_oracle_contact.png`;
- executable:
  `run_visual_coupler_v8_stage5b_feathered_oracle.py`.
