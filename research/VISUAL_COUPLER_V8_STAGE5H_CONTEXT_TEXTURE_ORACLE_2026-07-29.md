# Visual Coupler v8 Stage 5H context-texture continuation oracle lock

**Status:** locked before Stage-5H implementation or optimization
**Date:** 2026-07-29
**Parent:** Stage 5G passed numerical color/style gates but failed visual review
because the deleted-object region remained a smooth rectangle

## 1. Hypothesis

Stage 5G reduced low-frequency color mismatch but support texture total
variation remained `2.1910`, versus `3.5342` for Sparse OASIS. Pixel L1 to a
Minecraft-derived target favors a smooth average. The next missing mechanism
is a current-frame, perspective-aligned texture reference.

Stage 5H asks:

> Can a clean same-height OASIS context patch provide a decoder-reachable,
> sharper de-occlusion target without reintroducing the block or a hard seam?

## 2. Single mechanism

For the fixed smoke pair, declared support is `x=[160,360), y=[40,280)`.
Use a fixed horizontal source offset of `+280`, mapping it to the audited clean,
disjoint OASIS region `x=[440,640), y=[40,280)`.

Construct an offline texture target:

- ROI: shifted Sparse OASIS context with weight 1;
- 40-pixel boundary: Euclidean feather from shifted context to current Sparse;
- support gap and outside: unchanged Sparse OASIS.

The reference is used only as an optimization target. It is never composited
onto the reported output. The final image is decoded normally from a bounded
local latent delta through the frozen VAE.

## 3. Fixed execution

- Train pair: `v7_t00_right_tick288`;
- seed: `2026072901`;
- horizontal source offset: exactly `+280` pixels;
- boundary feather radius: existing 40 pixels;
- DDIM10, Sparse strength 0.85;
- Adam, learning rate 0.05, 48 steps;
- Stage-5F gap/outside preservation and delta regularization unchanged;
- OASIS, VAE and v7 frozen; v7 gate zero;
- no Dev or sealed Test access.

## 4. Numerical gate

The single-pair smoke passes numerically only if:

1. source support is in-frame, disjoint from destination support and non-empty;
2. ROI MAE to texture target improves at least 50% versus Sparse;
3. boundary MAE to texture target improves at least 30% versus Sparse;
4. full-support MAE to texture target improves at least 30% versus Sparse;
5. output ROI remains closer to original destroyed Minecraft GT than intact
   RGB and improves raw destroyed ROI MAE at least 10% versus Sparse;
6. support-gap change from Sparse is at most 2.0 MAE;
7. outside change from Sparse is at most 1.0 MAE;
8. output texture total variation over ROI plus boundary retains at least 75%
   and at most 125% of the offline texture target variation;
9. optimization, locality, boundedness, exhaustive partition and frozen-model
   checks all pass.

Numerical PASS is not sufficient. The final 640x360 crop must show materially
less rectangular blur than Stage 5G and no copied block or hard support edge.
If visual review fails, do not scale and do not tune the fixed offset or feather
after observing the result.
