# Visual Coupler v8 Stage 5Q frequency-target frozen-VAE oracle lock

## Hypothesis

Stage 5P shows that the unchanged Stage-5O frequency-split target preserves
destroyed geometry while retaining current-OASIS texture on an unused Train
timepoint. Before training another head, Stage 5Q asks a narrower question:

> Can a bounded local latent delta, decoded by the frozen VAE, reproduce the
> useful structure and style direction of that supervision target?

If the answer is no, a learned Visual Coupler cannot solve the problem under
the same latent support and decoder.

## Locked scope

- Train only: v7_t00, v7_t02 and v7_t03, right tick 318;
- exact Stage-5A Sparse DDIM10 rollout and Stage-5C deterministic seed mapping;
- exact Stage-5O target construction and Stage-5P metrics;
- OASIS, VAE and installed v7 Visual Coupler remain frozen; v7 gate is zero;
- optimize only one ephemeral per-sample latent delta for 48 Adam steps;
- learning rate 0.05 and maximum absolute delta 2.5;
- delta support is the locked full 9 x 16 support upsampled to 18 x 32;
- objective: target ROI + target boundary + Sparse gap preservation + 0.25
  Sparse outside preservation + 0.002 delta L2;
- no model checkpoint is selected or saved; no Dev/Test access.

## Per-scene gates

A scene passes only if:

1. objective decreases, the first gradient is positive, the curve is finite,
   the delta is bounded and exactly zero outside latent support;
2. RGB MAE to the Stage-5O target improves at least 25% in ROI and 10% on the
   boundary relative to Sparse;
3. low-pass structure MAE to the harmonized destroyed guide improves at least
   10%, and low-pass edge MAE does not worsen by more than 5%;
4. the decoded ROI is closer to raw destroyed RGB than to intact RGB;
5. decoded high-frequency RMS and total variation are each 0.40--1.60 times
   the current Sparse-OASIS context band;
6. outside-support RGB worsening relative to Sparse is at most 2.0;
7. all reported metrics are finite.

Stage 5Q passes only if all three scenes pass. Thresholds may not change after
visual inspection.

## Decision

- **PASS:** build a small multi-sample oracle-delta set using this fixed target
  and test one learned local head under the existing parameter limit.
- **NO_GO:** stop learned-head work for this target; the frozen latent/VAE path
  is the limiting mechanism.

## Claim boundary

This is a Train-only per-sample optimization feasibility test. A pass does not
show that a Visual Coupler can predict the delta from state and context.
