# Visual Coupler v8 Stage 5P structure--style confirmation lock

## Purpose

Stage 5O produced the most visually plausible supervision target so far, but
its pre-registered raw-RGB MAE gate rejected OASIS-styled alternatives even
when geometry and material ordering were correct. Stage 5P does not alter the
Stage-5O construction. It tests that construction on an unused Train timepoint
with two independent diagnostic axes:

1. low-frequency structure and edge layout must move toward paired destroyed
   Train RGB;
2. high-frequency residual energy must remain compatible with the current
   Sparse OASIS context.

This protocol is locked before generating or inspecting tick-318 candidates.

## Locked data and construction

- six Train scenes only, right tick 318;
- exact Stage-5A Sparse DDIM10 rollout and deterministic Stage-5C seed mapping;
- exact Stage-5O target construction, with no parameter or threshold change;
- paired destroyed RGB is a Train-only structural guide and scoring target;
- no Dev or sealed Test access;
- no model optimization and no checkpoint selection.

## Metrics and per-scene gates

The edit region is the State Spine projected ROI plus its locked 40-pixel
boundary. The context-style band is a 40-pixel dilation outside the complete
support. Gaussian low pass is the locked Stage-5O 9 x 9 kernel with sigma 1.5.

A scene passes only if all checks hold:

1. every frequency-split tile has a valid current-OASIS source;
2. low-pass MAE to the harmonized destroyed guide improves at least 20% over
   Sparse OASIS inside the edit region;
3. low-pass Sobel-magnitude MAE improves at least 10%;
4. target high-frequency RMS is 0.50--1.50 times the current-OASIS context
   band RMS;
5. target total variation is 0.65--1.50 times the context-band variation;
6. the target ROI remains closer to raw destroyed RGB than to intact RGB;
7. pixels outside the edit region are exactly unchanged;
8. all values are finite.

Stage 5P passes only if at least five of six scenes pass and both wall scenes
t02 and t03 pass. Thresholds may not change after candidate inspection.

## Decision

- **PASS:** run a three-scene frozen-VAE realizability oracle on t00/t02/t03.
- **NO_GO:** do not train a new Visual Coupler from this target; conclude that
  OASIS-style destroyed supervision remains the limiting resource.

## Claim boundary

A pass means only that the unchanged Stage-5O Train supervision construction
survives an unused intra-scene timepoint under separately defined structure
and style diagnostics. It does not establish learned reproduction,
cross-scene generalization, or Test performance.
