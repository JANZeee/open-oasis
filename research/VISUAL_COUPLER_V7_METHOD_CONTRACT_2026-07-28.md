# Visual Coupler v7 method contract

**Status:** locked before Train-cache encoding and optimization
**Protocol:** `state_spine_visual_coupler_multiscene_v7_20260725`
**Date:** 2026-07-28

## 1. Scope

This contract defines the Geometry-Bounded Scene-Conditioned Visual Coupler
v7 used by the Train-only smoke run and any subsequent v7 optimization.

- OASIS and VAE are frozen.
- The old f02 reference corrector, adaptive scope and row-wise completion
  branch are disabled.
- The v7 module has 237,378 parameters.
- Learned parameters must remain below 1,000,000.
- No time-aligned evaluation-trajectory reference bank is allowed.
- Exactly one separate frontal destroyed calibration anchor per scene is
  allowed.
- An intact reference may only be the object's initial observed state, not a
  separately captured evaluation oracle.

## 2. State and render order

For action \(a_t\), the order is:

```text
observe camera and authoritative s_t
→ ray-test a_t against s_t
→ State Spine transition F(s_t, a_t) produces s_(t+1), events_t and v_(t+1)
→ reference lookup uses object identity and v_(t+1)
→ OASIS renders I_(t+1) conditioned on s_(t+1)
→ traditional HUD renders from the same s_(t+1)
```

The threshold-crossing attack therefore renders the post-action destroyed
state. Pixels never modify State Spine.

## 3. Reference availability and lifetime

Each scene has two possible object memories:

- intact: the object's initial observed local state;
- destroyed: one separate frontal calibration RGB encoded by the frozen VAE.

State Spine's object ID and version choose the memory. The selected reference
is queued for one output frame and is active during that frame's ten DDIM
steps. A caller must explicitly queue it again on the next visible frame.
After consumption, any effect can persist only through OASIS's normal causal
latent context; the reference itself is not silently retained.

Train targets and scoring RGB are not reference inputs. Dev/Test trajectory
RGB must remain scoring-only.

## 4. Deterministic alignment

Source and target support are represented by exclusive pixel boxes
`[x0, y0, x1, y1)` derived from State Spine/counterfactual projection masks.

For the 18×32 latent grid:

1. multiply pixel coordinates by `(32/640, 18/360)`;
2. apply floor to the low corner and ceil to the high corner;
3. clamp to the latent grid;
4. crop the source latent within the resulting source box;
5. resize the crop by bilinear interpolation with `align_corners=False`;
6. place it in the target latent box and set all other locations to zero.

Patch-token masks are area-downsampled to 9×16. The hard learned write support
is the binary non-empty patch mask dilated by one 3×3 token step. The exact
object mask remains separately available for visible-context exclusion and
ROI loss.

No rotation warp is applied. Pose mismatch is supplied to the learned module,
not hidden inside the deterministic warp.

If projection is empty, non-finite, fully out of view or touches the viewport
such that the unclipped box cannot be recovered, reference transport and the
learned support are both disabled for that frame. This conservative rule
avoids the historical boundary-clipping failure.

## 5. Pose features

The six float32 pose features are:

1. wrapped relative yaw divided by 180;
2. relative pitch divided by 90;
3. `log2(target_area / source_area) / 2`, clipped to `[-1, 1]`;
4. target-mask center NDC x;
5. target-mask center NDC y-down;
6. visibility confidence in `[0, 1]`.

## 6. Learned v7 operation

The module reads:

- current noisy OASIS patch tokens;
- aligned version-matched reference tokens produced by the same frozen OASIS
  patch embedder;
- normalized visible scene context excluding the exact object mask;
- eight transferable object-state fields from `BridgeStateV1`;
- the six pose features;
- exact and one-token-dilated masks.

It uses a 64-dimensional token bottleneck and 128-dimensional condition
bottleneck. A learned coefficient is sigmoid-bounded. The final residual is:

```text
tanh(global_gate) × sigmoid(local_coefficient)
× hard_support × token_residual
```

The hard-support multiplication is the final operation. Thus:

- zero global gate is bitwise neutral;
- zero support/mask is bitwise neutral;
- output is exactly zero outside the object mask plus one-token ring.

## 7. DDIM reference projection

The zero-learned Sparse-memory-only baseline and New Complete use the same
latent data-consistency operation:

```text
x0_bar = x0 + 0.85 * latent_mask * (aligned_reference - x0)
```

It is applied after OASIS predicts clean `x0` at every one of the ten DDIM
steps. There is no state-specific strength schedule. New Complete additionally
uses the v7 token residual before the frozen OASIS transformer stack.

The smoke-training gradient replays are supervised at DDIM timesteps 299 and
99. This does not mean reference projection is absent from the other rollout
steps.

## 8. Locked loss

Every term is normalized by its active pixels:

```text
L = 1.00 L_roi
  + 0.50 L_boundary
  + 0.10 L_outside
  + 0.25 L_state_rank
  + 0.25 L_temporal
```

- `L_roi`: correct intact/destroyed x0 reconstruction inside the exact mask;
- `L_boundary`: reconstruction on the one-token ring;
- `L_outside`: preservation outside hard support;
- `L_state_rank`: the correct-state prediction must beat the swapped-state
  prediction by a zero-margin softplus ranking loss;
- `L_temporal`: adjacent predictions in a fixed four-frame stable sequence
  should preserve the corresponding target-latent difference.

The eight-update smoke run may only establish import, shape, finiteness,
gradient ownership, neutrality, support bounds and optimizer operation. Its
visual output cannot select a checkpoint, loss weight or model scale.

## 9. Train-cache boundary

The first cache may contain only `v7_t00–v7_t05`. It contains:

- paired intact/destroyed target latents;
- aligned state-version reference latents;
- State Spine vectors;
- zero stable actions;
- exact patch/latent masks and one-token support;
- pose features;
- scene, direction, tick and source-path lineage.

Static adjacent frames are retained as a four-frame temporal sequence but are
not counted as independent scenes. No `v7_d*` or `v7_x*` path may be opened,
viewed, encoded or stored.
