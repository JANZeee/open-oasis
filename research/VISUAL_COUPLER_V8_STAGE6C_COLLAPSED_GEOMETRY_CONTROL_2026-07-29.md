# Visual Coupler v8 Stage 6C capacity-matched collapsed-geometry control

## Question

Stage 6B added an eight-channel spatial blueprint projection and improved the
mean Train-scope tick318 ROI and boundary diagnostics relative to Stage 5Y,
but it did not pass the locked candidate gate. It also increased the residual
head from 6,417 to 8,721 parameters. Therefore the observed gain cannot yet be
attributed specifically to spatial geometry.

Stage 6C asks only:

> Does the spatial arrangement in the blueprint map add information beyond an
> equal-capacity head that receives the same per-channel material/depth
> statistics without spatial phase?

This is an attribution control, not a new candidate and not a rescue attempt.

## Single variable

For each pair and each of the eight Stage 6A channels:

1. compute the channel mean over the unchanged hard support;
2. fill every active support cell with that mean;
3. keep every cell outside the support exactly zero.

The control therefore preserves:

- the same 25-channel input and 8,721-parameter architecture;
- the same per-pair material/depth channel means;
- the same geometry-present frame gate;
- the same hard support, data, teacher, loss, initialization seed, optimizer,
  learning rate, and 384-update budget.

It removes only the 18x32 spatial arrangement of those channels.

## Fixed conditions

- Stage 5W 60 Train / 12 tick318 intra-scene-evaluation pairs;
- Stage 5X support-normalized teacher-delta MSE;
- Stage 5Y 17x17 dilated head, width 32, max delta 2.5;
- Adam, learning rate 0.02, zero weight decay, 384 full-batch updates;
- seed 2026072904;
- OASIS, VAE, and v7 frozen; v7 gate zero;
- no Dev/Test access;
- no checkpoint selection or replication from this control.

## Attribution readout

Compare the already completed Stage 6B spatial run against this collapsed
control using identical per-pair diagnostics. Report:

- all-pair macro ROI and boundary improvement;
- four-wall-pair macro ROI and boundary improvement;
- per-wall-pair changes;
- Train delta-MSE reduction and all neutrality/freeze/locality checks.

Evidence for useful spatial content requires all of the following, without
using Dev/Test:

- spatial minus collapsed all-pair macro boundary >= 5 percentage points;
- spatial minus collapsed wall macro ROI >= 5 percentage points;
- spatial minus collapsed wall macro boundary >= 5 percentage points;
- spatial wins the per-pair boundary comparison on at least 8/12 pairs.

This attribution criterion does not turn the failed Stage 6B candidate into a
PASS; the original complete candidate gate remains authoritative.

## Decision

- **SPATIAL_SIGNAL:** spatial geometry has measurable value, but the stable
  single-frame family still stops because Stage 6B failed its original gate.
  The next mechanism should use deeper/cleaner geometry targets or short-term
  temporal conditioning.
- **NO_SPATIAL_SIGNAL:** the Stage 6B gain is compatible with capacity or
  optimization effects. Stop geometry-channel expansion and move directly to
  short-term temporal conditioning or new data.

## Claim boundary

This control concerns six fixed Train scenes and one intra-scene tick. It does
not establish unseen-scene geometry understanding, general 3D memory, or a
deployable Visual Coupler.
