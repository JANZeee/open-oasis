# H10-C–E — grounded completion training gate and smoke

## Readiness: pass

The H10 Train-only geometry audit passed with mean centre-return resolved
coverage **0.9808** (all six scenes `0.9772–0.9865`), compared with H9-C's
`0.6229` suspended-target coverage.  RGB, lifecycle events, versioned voxel
sidecars and real grass-top placement hits also passed in all six episodes.

This authorizes a new cache/training route.  It does not validate a model.

## Frozen-VAE cache: pass

`build_state_spine_h10_ground_train_cache.py` produced 18 Train records:
six each for intact, destroyed and re-placed states.  It uses only RGB,
State Spine state vectors and analytic target masks; it contains **no external
latent reference bank**.  VAE round-trip MAE was at most `0.0372`.

## H10-E smoke: plumbing pass, efficacy undecided

The first fixed 12-update smoke used a 160,593-parameter
`MaskAwareTokenMixingInvariantSpatialStateAdapter` as a reference-free local
Visual Coupler.  OASIS and VAE were frozen.  Zero gate/mask preserved both
latent and RGB bitwise; gradients were finite/nonzero and frozen weights got
no gradients.

Destroyed Train ROI x0 MSE changed from `1.4616056` to `1.4614709`
(`0.0092%` reduction).  This is too small to claim a visual benefit: H10-E
only establishes a valid training path.

Two initial runs stopped before updates because of test-code type/shape errors
(NumPy RGB comparison; 9×16 support mask used against 18×32 x0).  They did not
write weights.  The retained `...smoke_r2` result is the first valid run.

## Next gate: H10-F

Run one fixed 96-update Train-only optimization with the same architecture,
loss, seed schedule and frozen boundaries.  Then evaluate once on the H10 Dev
pilot (never used for gradient updates) against the adapter-disabled baseline.
If its ROI/RGB result is not materially better, record `NO_GO` and do not tune
learning rates or add reference transport under this route.
