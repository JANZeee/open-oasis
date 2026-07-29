# Visual Coupler v8 Stage 5A de-occlusion feasibility lock

**Status:** locked before Stage-5A metric computation or oracle rollout
**Date:** 2026-07-29
**Parent result:** `NO_GO_V7_DEV`

## 1. Question

Stage 5A answers one question before any new learned module is implemented:

> Can a local latent residual, bounded to the State Spine support, materially
> reconstruct the destroyed background after the existing sparse reference
> transport?

The proposed v8 mechanism is a zero-gated local de-occlusion residual head.
It would read the frozen OASIS local scene representation, the aligned sparse
reference, State Spine state/pose and mask, then predict a bounded correction
to DDIM `x_0`. Stage 5A is only a representational feasibility check for that
mechanism. It is not v8 training or evaluation.

## 2. Information boundary

- OASIS and VAE remain frozen.
- The v7 learned gate is disabled for the oracle study.
- No optimizer update is allowed.
- No `v7_x*` sealed Test path may be opened.
- Existing `v7_d00`--`v7_d02` outputs may be read only for failure
  decomposition. They may not be encoded as references or training targets.
- The oracle uses only cached `v7_t00`--`v7_t05` Train target latents.
- Oracle numbers must be labelled non-deployable upper-bound diagnostics.

## 3. Fixed failure decomposition

For destroyed Dev rows, compare `complete_u384` with
`sparse_memory_only`. Report:

- ROI, 40-pixel boundary and outside-support changes;
- dynamic-return versus stable-return means;
- per-scene means;
- Pearson and rank correlation between State Spine/scoring-mask IoU and
  sparse ROI error;
- correlation between IoU and the u384 ROI improvement.

Call geometry the dominant observed factor only if both conditions hold:

1. correlation between IoU and sparse ROI error is at most `-0.50`;
2. dynamic sparse ROI error is at least 10% above stable sparse ROI error.

Otherwise retain the diagnosis that content completion is not explained by
projection quality alone. This label is diagnostic, not a causal proof.

## 4. Fixed Train-only oracle

Use exactly 24 destroyed samples:

- all six Train scenes;
- right and left directions;
- stable ticks 288 and 318.

Use DDIM10 and deterministic seed `2026072901 + sample_index`. The baseline is
the current sparse-memory-only path: 0.85 local reference transport and a zero
v7 gate.

The non-deployable oracle replaces the baseline final latent with the cached
destroyed target latent inside the declared State Spine support (projected
object plus one token ring):

```text
z_oracle = z_sparse + support * (z_target - z_sparse)
```

The held target latent is never passed to OASIS and never used by a learned
module. Also decode the full target latent as a VAE round-trip lower-bound
diagnostic.

Metrics are RGB MAE in the paired Train ROI, its 40-pixel boundary and outside
the declared support. Average first over the four views per scene, then over
the six scenes.

## 5. Preregistered decision

Stage 5A passes only if oracle versus sparse-memory-only satisfies all:

1. macro destroyed ROI MAE improves by at least 30%;
2. macro destroyed boundary MAE improves by at least 15%;
3. at least five of six scenes improve in both ROI and boundary;
4. macro outside-support MAE worsening is at most +2.0 RGB levels;
5. no scene outside-support worsening exceeds +5.0;
6. every latent and metric is finite;
7. zero-gate sparse baseline remains the only deployed path in this study.

If the gate fails, do not implement or train v8. First revisit projection,
latent support or VAE boundary behavior. If it passes, implement one minimal
local residual head and run a separate Train-only tiny-overfit smoke test.

Passing this oracle does not prove learning, Dev transfer, causal rollout,
general inpainting or object memory.
