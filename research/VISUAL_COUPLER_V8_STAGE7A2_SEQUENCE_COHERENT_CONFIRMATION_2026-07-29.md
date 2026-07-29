# Visual Coupler v8 Stage 7A2 sequence-coherent dynamic confirmation lock

## Trigger and correction

Stage 7A validly showed that 47/48 individual dynamic frames admit a bounded
local destroyed-background oracle. However, its deterministic seed was unique
per pair. Adjacent-frame change metrics therefore mixed camera motion with
independent OASIS sampling noise and cannot be used as evidence for a causal
history model.

Stage 7A2 corrects only this seed policy before any temporal training:

> All four ticks in one `(scene, direction)` sequence share one deterministic
> noise seed; different scene-direction sequences use different seeds.

No model, threshold, support, teacher construction, data row, loss or metric is
changed. Stage 7A remains the per-frame oracle result; its temporal metric is
treated as diagnostic until Stage 7A2 confirms it.

## Scope

- Train scenes `v7_t00`–`v7_t05`;
- left/right directions;
- ticks `268/270/272/274`;
- 48 paired frames and 36 adjacent transitions;
- 12 sequence-level deterministic seeds;
- no Dev/Test and no Minecraft recapture.

Each frame is still an independently reset, pose-conditioned OASIS generation
from its paired image prompt. Shared noise improves controlled comparability;
it does not turn this into an autoregressive OASIS rollout.

## Construction and gates

Reuse Stage 7A exactly:

- original frozen OASIS destroyed-prompt teacher;
- Sparse State Spine/reference path;
- local delta clamped to `[-2.5,2.5]` and hard-support masked;
- per-frame ROI >=70%, boundary >=50%, outside <=1.0 and all original checks;
- at least 44/48 pairs and all 16 wall pairs pass;
- adjacent change-matching macro gain >=30%;
- at least 30/36 transitions improve;
- all four wall scene-direction sequence means are positive;
- OASIS/VAE/v7 frozen, no learned parameters.

## Decision

- **PASS:** the dynamic teacher cache is suitable for the pre-registered
  Stage 7B one-step causal-history versus history-zero experiment.
- **NO_GO:** do not train Stage 7B. The teacher/Sparse construction is not
  sequence-coherent enough even under shared noise.

## Claim boundary

This is a Train-only, shared-noise, independently reset pose-conditioned
confirmation. It is not a free-running video rollout or general temporal
memory evidence.
