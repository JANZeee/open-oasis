# Visual Coupler v8 Stage 5U aligned-teacher delta distillation lock

## Hypothesis

Stage 5T shows that a bounded local aligned-teacher delta is an excellent
oracle target. Stage 5U asks whether the existing tiny local residual head can
predict that delta from Sparse OASIS context without receiving a teacher at
inference.

## Locked data split

- Train: six scenes t00--t05, right tick 288;
- intra-scene evaluation: the same six scenes, right tick 318;
- inputs: Sparse latent plus State Spine support mask only;
- targets: bounded local teacher deltas saved by Stage 5T;
- destroyed teachers and target deltas are never head inputs;
- no Dev/Test access and no checkpoint selection on external data.

The tick-318 result measures temporal/sample interpolation within the same
scenes. It is not cross-scene generalization.

## Locked model and optimization

- unchanged Stage-5D local residual head: 16 latent channels plus one support
  mask, width 32, 3 x 3 input convolution, depthwise 3 x 3 context convolution,
  1 x 1 output, scalar zero gate and bounded tanh delta;
- full-batch masked delta MSE, 384 Adam updates, learning rate 0.02;
- OASIS, VAE and v7 Visual Coupler frozen; combined added parameters below
  one million;
- exactly zero delta for zero gate or zero support.

## Gates

For a tick-318 scene to pass:

1. delta MSE improves at least 30% over predicting zero;
2. relative to Sparse, RGB MAE to the full OASIS teacher improves at least 40%
   in ROI and 20% on the boundary;
3. it retains at least 40% of the Stage-5T local-oracle ROI and boundary gain;
4. outside-support RGB worsening is at most 1.0;
5. learned ROI is closer to destroyed Minecraft RGB than intact RGB;
6. delta is bounded, zero outside support, and all values are finite.

Stage 5U passes if at least five of six tick-318 scenes pass, both t02/t03 pass,
aggregate Train delta MSE decreases by at least 70%, neutrality holds before
and after training, all frozen boundaries hold, and the combined learned
parameter count remains below one million.

## Decision

- **PASS:** accept the checkpoint as the first OASIS-style teacher-distilled
  v8 candidate and next test it in a short State Spine rollout.
- **NO_GO:** keep Stage 5T only as an oracle result; do not claim that the head
  learned the aligned teacher mapping.

## Claim boundary

A pass is limited to six fixed Train scenes and an unused timepoint in those
same scenes. It does not establish unseen-scene, unseen-object, or long-rollout
performance.
