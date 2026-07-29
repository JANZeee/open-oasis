# 2026-07-29 Stage 5M--5O geometry and supervision worklog

## Outcome

This continuation separated three hypotheses that had previously been mixed:

1. a small local head **can** learn decoder-aware corrections across multiple
   samples and transfer to a later Train timepoint;
2. the proposed compact behind-surface geometry descriptor is **not** the main
   reason for that improvement;
3. separating low-frequency ground-truth structure from high-frequency OASIS
   texture produces the strongest multi-scene supervision target so far, but
   it did not pass the preregistered raw-GT metric gate and was not trained.

No Dev or sealed Test data was accessed. OASIS, VAE and the 237,378-parameter
v7 Visual Coupler remained frozen.

## Stage 5M: geometry-descriptor delta distillation

### Setup

Three Train scenes were selected before execution:

- t00: open background, authoritative descriptor `air`;
- t02: low wall, `stone` four blocks behind the target;
- t03: striped wall, `dirt` four blocks behind the target.

Both left/right tick 288 samples were used for optimization. Both left/right
tick 318 samples were held out from optimizer updates for an intra-scene
time/pose check. Twelve Stage-5C decoder oracles were exactly reproduced in
184.3 seconds. An initial implementation typo referred to nonexistent tick
304; it failed before creating output and was corrected to the actual locked
Stage-5C tick 318. No threshold or algorithm changed.

The experiment compared:

- 5,777-parameter no-geometry local head;
- 8,081-parameter geometry descriptor head;
- identical width, optimizer, 384 updates and oracle-delta loss.

Combined v7 plus geometry parameters were 245,459, below one million.

### Result

On held tick 318, the geometry head achieved:

- ROI improvement: **47.50%**;
- boundary improvement: **42.29%**;
- outside worsening: **+0.2418**;
- t00/t02/t03 ROI gains: **66.20% / 47.56% / 33.41%**;
- Train delta-MSE reduction: **72.73%**;
- exact zero gate, zero support and zero geometry neutrality;
- zero delta outside support.

However, wall-scene ROI MAE was 9.7671 for geometry and 9.8507 for the
no-geometry head: only **0.85%** better, below the locked 5% attribution gate.
Visual review also found no reliable geometry-specific structural advantage.
Both heads inherited the Stage-5C translucent support rectangle.

Status: `NO_GO_V8_STAGE5M_GEOMETRY_DESCRIPTOR_SMOKE`.

Interpretation: multi-sample oracle-delta distillation works better than the
earlier one-pair evidence suggested, but current visible latent context already
contains most of the useful wall cue. The eight-channel constant descriptor is
not justified as the source of improvement.

## Stage 5N: GT-guided OASIS texture patches

Paired Train destroyed RGB was used only to choose same-height source patches
from the current Sparse OASIS frame. Five of six scenes passed. The low-wall
t02 scene improved 24.58%, demonstrating that Train GT can disambiguate wall
versus open background.

t03 failed: ROI worsened 8.56%. Visual review showed that the selected patch
carried a contiguous dirt texture into an alternating stone/dirt wall. The
method recovered semantic category but lost spatial material phase.

Status: `NO_GO_V8_STAGE5N_GT_GUIDED_TEXTURE_AUDIT`.

## Stage 5O: frequency-split target

Stage 5O kept affine-harmonized Train GT as the low-frequency structural base
and added only high-frequency residuals from current OASIS patches. This
removed the false t03 opening and restored the striped material order.

All six scenes moved in the correct ROI direction:

| scene | ROI improvement vs Sparse |
|---|---:|
| t00 | 28.27% |
| t01 | 43.01% |
| t02 | 28.99% |
| t03 | 18.24% |
| t04 | 46.58% |
| t05 | 20.06% |

Every scene retained acceptable texture variation, exact outside-edit
neutrality and destroyed-over-intact preference. Visual review found the
target materially more natural than Stage 5C/5G: no large smooth rectangle,
correct t03 stripe phase and context-compatible grass/sky texture.

The preregistered gate nevertheless required at least 30% ROI improvement in
five scenes and both wall scenes. Only t01/t04 passed that per-scene threshold.
Status: `NO_GO_V8_STAGE5O_FREQUENCY_SPLIT_TARGET_AUDIT`, with a separate
`PARTIAL_V8_STAGE5O_VISUAL_DIRECTION_SUCCESS_NUMERIC_NO_GO` visual record.

The raw-GT MAE gate partly penalizes intentional colour harmonization toward
OASIS, but this was learned only after seeing the result. The threshold must
not be lowered post hoc, and no Stage-5O oracle or model training was started.

## Current conclusion

The immediate bottleneck is now the **supervision/evaluation contract**, not
parameter count:

- raw Minecraft GT gives correct semantics but encourages decoder-visible
  style/texture rectangles;
- current-OASIS texture gives natural appearance but cannot determine hidden
  structure alone;
- frequency separation combines both visually, while raw-GT MAE alone does
  not fully measure that intended style tradeoff.

The next scientifically valid step must be defined before further optimization:

1. introduce an independent target-quality score that separately measures
   structure/material phase and OASIS-context texture/style; or
2. acquire a small independently rendered OASIS-style destroyed supervision
   set, kept separate from final evaluation.

Only after that criterion is locked should Stage 5O-like targets be passed
through the frozen VAE and distilled into the small head. Do not continue
geometry-channel scaling, raw-GT loss weighting or post-hoc Stage-5O threshold
changes.

## Artifacts

- `outputs/visual_coupler_v8_stage5m_geometry_descriptor_smoke/report.json`
- `outputs/visual_coupler_v8_stage5m_geometry_descriptor_smoke/geometry_descriptor_eval_contact.png`
- `outputs/visual_coupler_v8_stage5n_gt_guided_texture_audit/gt_guided_texture_target_contact.png`
- `outputs/visual_coupler_v8_stage5o_frequency_split_target_audit/frequency_split_target_contact.png`
- `outputs/visual_coupler_v8_stage5m_5o_summary.json`
