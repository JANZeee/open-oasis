# Visual Coupler v8 Stage 5J automatic texture retrieval lock

**Status:** locked before source audit
**Date:** 2026-07-29

## Purpose

Stage 5H/I show that a clean current-OASIS texture source is useful, but the
manually fixed `+280` offset leaves a faint phase/seam mismatch and cannot be
assumed valid across scenes. Stage 5J first audits a deterministic retrieval
rule using only Sparse OASIS and State Spine masks.

## Fixed candidates

For the six Train scenes at `right_tick288`:

- use the saved Stage-5C Sparse RGB frame;
- candidate horizontal offsets are integer multiples of 20 pixels from -320
  through +320, excluding zero;
- shifted declared support must be fully in-frame and disjoint from destination
  support;
- vertical offset is always zero.

## Fixed cleanliness rule

For each image row, compute median RGB over the full Sparse frame. For a
candidate source support, mark pixels whose mean absolute RGB deviation from
that row median exceeds 25. Reject a candidate if more than 5% of its source
support pixels are outliers.

Also reject a source whose ROI texture total variation is below 75% or above
150% of the destination outside-context 40-pixel band.

## Fixed selection rule

For every valid candidate, construct the same 40-pixel feathered texture target
as Stage 5H. Select the candidate with minimum boundary MAE between that target
and Sparse. Ties use smaller absolute offset, then smaller signed offset.

Destroyed Minecraft GT, Stage-5H/5I output and visual preference are not used
for retrieval.

## Audit gate

The rule is eligible for one single-pair oracle only if at least five of six
Train scenes have a valid source and the selected source for `v7_t00` is clean,
disjoint and no worse in boundary-source MAE than fixed `+280`.

This audit does not train or run OASIS/VAE and does not access Dev/Test.
