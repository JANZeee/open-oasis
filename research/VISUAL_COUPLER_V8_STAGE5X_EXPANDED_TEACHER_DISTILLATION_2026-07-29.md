# Visual Coupler v8 Stage 5X expanded-teacher distillation lock

## Single-variable comparison

Stage 5X repeats Stage 5U with the exact same 5,777-parameter head, optimizer,
384 updates, learning rate, bounded output, loss and evaluation metrics. The
only change is the Stage-5W data expansion:

- Stage 5U: six right-tick288 training pairs;
- Stage 5X: 60 pairs from both directions and five training ticks;
- evaluation: 12 tick318 pairs, excluded from training.

All data remain within the six fixed Train scenes. No Dev/Test access occurs.

## Gates

Each evaluation pair uses the unchanged Stage-5U gates:

1. delta MSE reduction at least 30%;
2. teacher ROI improvement at least 40%;
3. teacher boundary improvement at least 20%;
4. retain at least 40% of local-oracle ROI and boundary gains;
5. outside-support worsening at most 1.0;
6. learned ROI closer to destroyed Minecraft RGB than intact RGB;
7. bounded/local delta and finite metrics.

Stage 5X passes if at least 10 of 12 evaluation pairs and all four t02/t03
wall pairs pass, Train MSE decreases at least 70%, all neutrality/freeze checks
hold, and combined learned parameters remain below one million.

## Decision

- **PASS:** accept the checkpoint as the best v8 aligned-teacher candidate and
  proceed to one short fixed-scene State Spine rollout.
- **NO_GO:** data coverage alone is insufficient; preserve Stage-5T/W as
  supervision/oracle results without claiming learned boundary fidelity.

## Claim boundary

A pass is intra-scene and intra-dataset only. It is not evidence of unseen
scene, unseen object, or long-rollout generalization.
