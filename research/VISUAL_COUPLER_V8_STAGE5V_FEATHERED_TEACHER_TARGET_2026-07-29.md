# Visual Coupler v8 Stage 5V feathered aligned-teacher target lock

## Hypothesis and single variable

Stage 5U learns 79.5--88.3% lower tick-318 delta MSE and visibly removes the
object, but low-amplitude predictions across the rectangular support worsen
the RGB boundary. The aligned teacher deltas contain about ten times more mean
energy in the State Spine object core than in their outer rings.

Stage 5V changes one spatial mechanism:

> Multiply the bounded local aligned-teacher delta by the existing Stage-5C
> State Spine feather: core 1.0, first latent ring 2/3, second ring 1/3, and
> zero beyond the second ring.

No learned parameter, target source, or data split changes.

## Locked scope and gates

- all 12 Stage-5T Train deltas, no regeneration or optimization;
- frozen VAE decode only; OASIS/VAE/v7 Coupler remain frozen;
- relative to Sparse, RGB MAE to the full OASIS teacher must improve at least
  85% in ROI and 65% on the boundary;
- outside-support change at most 1.0;
- candidate closer to destroyed Minecraft RGB than intact RGB;
- delta bounded and exactly zero outside the feather;
- at least 10/12 samples and every t02/t03 wall sample pass;
- no Dev/Test access.

Thresholds may not change after inspection.

## Decision

- **PASS:** retrain the same 5,777-parameter head with this fixed output
  envelope; tick288 remains Train and tick318 remains intra-scene evaluation.
- **NO_GO:** do not retrain; the boundary issue needs a different spatial
  prediction mechanism.

## Claim boundary

This is still an oracle target audit. It does not establish learned inference.
