# Visual Coupler v7 temporal-training amendment

**Status:** locked before dynamic-cache encoding and the 384-update main run
**Protocol:** `state_spine_visual_coupler_multiscene_v7_20260725`
**Date:** 2026-07-28

## 1. Reason for the amendment

The permitted eight-update smoke run showed that the nominal temporal loss was
exactly zero. This was not evidence that temporal consistency had been solved.
The smoke cache used ticks 288–318, after the scripted camera had stopped, so
its four-frame groups were exact static endpoint duplicates.

The smoke implementation also reused the current frame's noisy latent and
OASIS prompt/cache for the adjacent condition. That is a state-swap diagnostic,
not an independent adjacent-view prediction. It must not be copied into the
main run.

The original protocol requires `L_temporal` to be declared blocked or revised
before main optimization if a genuine four-frame signal is unavailable. This
amendment supplies that revision without changing the model, parameter count,
loss weight, Train/Dev/Test split or evaluation thresholds.

## 2. Existing-data boundary

No new Minecraft collection is required. The accepted `v7_t00–v7_t05` Train
sessions already contain a clean second-return window at ticks:

```text
268, 270, 272, 274
```

For every Train scene and left/right direction:

- correct-tool and no-attack RGB have exactly matched camera paths;
- correct-tool is already destroyed and no-attack remains intact;
- the object is fully inside the viewport;
- the minimum object-to-viewport margin is at least 79 pixels;
- camera yaw changes between adjacent frames;
- event particles and dropped-item transients are absent.

Ticks 180–196 are excluded because destruction transients can contaminate the
counterfactual mask. Ticks 260–266 are excluded from this first temporal cache
because the projected object or its one-token support can approach the
viewport boundary. Ticks 288–318 remain endpoint reconstruction data only.

No Dev or Test path may be opened by the temporal-cache builder.

## 3. Mask and conditioning rule

At each dynamic tick, the object/de-occlusion mask is the dominant connected
component of the paired correct-tool versus no-attack RGB difference at
threshold 16. The component must:

- occupy 0.5%–15% of the 640×360 frame;
- contain at least 94% of all changed pixels;
- remain at least one 40-pixel patch-token width from every viewport edge.

The same deterministic downsampling, one-token support ring, anchor
construction, reference alignment and six-dimensional pose encoding from the
locked v7 method contract are retained.

The recorder's `derived_action_25d` is zero because the controlled camera is
set directly before input capture. It is not replaced with a synthetic action.
This experiment therefore tests **pose-conditioned temporal consistency of the
Visual Coupler**, not an action-conditioned OASIS rollout.

## 4. Corrected temporal loss

For an adjacent ordered pair `(A, B)` from the same scene, direction and
intact/destroyed state:

1. reset frozen OASIS separately to A's and B's own intact prompt;
2. generate A and B DDIM10 noisy snapshots with the same deterministic noise
   seed but their own prompt/cache, state, reference, mask and pose;
3. replay A at `t=99` with gradients;
4. replay B at `t=99` under `no_grad` and stop-gradient;
5. penalize the difference between the predicted and target latent deltas in
   the union ROI:

```text
L_temporal =
  MSE_roi((x0_A - stopgrad(x0_B)), (target_A - target_B))
```

The ordered direction and state alternate deterministically across updates so
both states and both ends of an edge can act as the learned side over the full
run.

`0.25 × L_temporal` is added once per optimizer update. It is not divided by
the two endpoint replay timesteps, because it is evaluated only at `t=99`.
The locked loss coefficient remains 0.25.

This is a teacher-forced local consistency objective. It is not a generated
four-frame causal rollout and must be described as such.

## 5. Main-run schedule

The main run remains:

- fresh seeded v7 initialization, not the smoke checkpoint;
- frozen OASIS and VAE;
- 384 optimizer updates;
- AdamW, learning rate `5e-5`, weight decay 0;
- endpoint reconstruction/ranking on two fixed seeded permutations of the 192
  stable Train pairs;
- one deterministic dynamic adjacent pair per update;
- checkpoints at updates 96, 192, 288 and 384;
- no Train metric may select a checkpoint;
- later checkpoint selection uses only the three Dev scenes.

This amendment changes only the previously vacuous temporal-data path and its
incorrect adjacent-view implementation. It does not authorize a model-size
sweep, loss-weight tuning, Dev optimization or Test access.
