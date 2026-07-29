# Visual Coupler v8 Stage 5G context-harmonized oracle lock

**Status:** locked before Stage-5G implementation or optimization
**Date:** 2026-07-29
**Parent:** Stage-5F smoke passed numerical gates but failed mandatory visual
review because a rectangular brightness/texture patch remained

## 1. Hypothesis

The destroyed Minecraft target and current Sparse OASIS frame are aligned but
not identically styled. On the Stage-5F smoke pair, Minecraft GT is roughly
9–10 RGB levels brighter over declared support. Optimizing a local latent to
raw Minecraft RGB therefore produces a visually obvious pasted region even
when the object is correctly removed.

Stage 5G asks:

> Does calibrating the offline destroyed target to the current OASIS context
> remove the rectangular color discontinuity while preserving destroyed-state
> correctness?

This remains a single-pair Train-only oracle and does not alter inference-time
inputs or composite pixels onto the final frame.

## 2. Single mechanism

Construct a 40-pixel calibration band immediately outside declared support.
For each RGB channel, fit ordinary least squares on that band:

```text
sparse_channel ~= slope * minecraft_target_channel + offset
```

Clamp `slope` to `[0.8, 1.2]` and `offset` to `[-32, 32]`, apply the mapping to
the full destroyed target and clip to `[0,255]`. The calibrated target is used
only for the Stage-5F ROI/boundary oracle objective. The support gap and outside
continue to preserve Sparse RGB.

No calibrated pixels are pasted into the result. OASIS/VAE decode the final
latent normally.

## 3. Fixed execution

- Train pair: `v7_t00_right_tick288`;
- seed: `2026072901`;
- DDIM10, Sparse strength 0.85;
- the same bounded delta, Adam learning rate 0.05 and 48 steps as Stage 5C/F;
- the same exhaustive ROI/boundary/gap/outside partition;
- OASIS, VAE and v7 frozen; v7 gate zero;
- no Dev or sealed Test access.

## 4. Pass gate

The smoke passes numerically only if every check holds:

1. context-band target-to-Sparse MAE decreases at least 20% after calibration;
2. ROI MAE to calibrated target improves at least 50% versus Sparse;
3. boundary MAE to calibrated target improves at least 30% versus Sparse;
4. full-support MAE to calibrated target improves at least 30% versus Sparse;
5. ROI MAE to original destroyed Minecraft GT still improves at least 20%
   versus Sparse;
6. the output ROI is closer to original destroyed GT than to intact RGB;
7. support-gap change from Sparse is at most 2.0 MAE;
8. outside change from Sparse is at most 1.0 MAE;
9. support-gap MAE to original GT worsens by at most +1.0 versus Sparse;
10. optimization, locality, boundedness, exhaustive partition and frozen-model
    checks all pass.

Numerical PASS is necessary but not sufficient. The contact image must also
show a materially weaker rectangular patch than Stage 5F. If visual review
fails, do not run a 24-sample experiment and do not tune calibration clamps or
band width after observing the result.
