# Visual Coupler v8 Stage 5W expanded aligned-teacher set lock

## Purpose and single variable

Stage 5U used only six training examples and learned the object core but not
the low-amplitude boundary distribution. Stage 5V shows that a fixed narrow
feather removes genuine wall information. Stage 5W therefore changes only
data coverage, using paired RGB already present in the sealed Train cache.

## Locked set

- six Train scenes t00--t05;
- both left and right directions;
- training ticks: 288, 294, 300, 306, 312 (60 pairs);
- locked intra-scene evaluation tick: 318 (12 pairs);
- frozen original OASIS destroyed-prompt teacher and unchanged Stage-5A Sparse
  rollout use identical deterministic noise per pair;
- bounded target delta is clip(teacher - Sparse, -2.5, 2.5) multiplied by the
  existing complete support;
- no Minecraft recapture, no optimization, no Dev/Test access.

Tick 318 remains excluded from subsequent training.

## Per-pair gates

1. teacher versus Sparse outside-support RGB MAE at most 2.0;
2. teacher ROI closer to destroyed Minecraft RGB than intact RGB;
3. no more than 5% of supported latent values require clipping;
4. local transport improves RGB MAE to the full teacher by at least 70% in ROI
   and 50% on the boundary;
5. local transport outside-support change at most 1.0;
6. delta bounded, exactly zero outside support, and all metrics finite.

Stage 5W passes if at least 68 of 72 pairs pass and all four tick-318 t02/t03
wall pairs pass. Thresholds may not change after generation.

## Decision

- **PASS:** retrain the exact Stage-5U 5,777-parameter head with the same 384
  updates and learning rate; only dataset size changes.
- **NO_GO:** stop data expansion with the present pairing mechanism.

## Claim boundary

The generated teachers and deltas are Train-only supervision. They are never
allowed as inference references or evaluation targets outside this fixed
intra-scene audit.
