# Visual Coupler v8 Stage 5S aligned OASIS teacher audit lock

## Hypothesis

Stages 5Q--5R show that Minecraft RGB provides correct destroyed geometry but
the low-resolution frozen VAE cannot reproduce narrow material boundaries
reliably from a hybrid RGB target. The existing Train cache already contains
paired intact and destroyed Minecraft frames at identical cameras. Therefore:

> Run frozen original OASIS once from each destroyed Train frame with the same
> noise as an intact-prompt rollout. If the two OASIS outputs remain aligned
> outside the object support, the destroyed-prompt output is a style-matched
> Train teacher rather than a hand-built RGB composite.

No new Minecraft capture is required for this audit.

## Locked scope

- six Train scenes, right direction, ticks 288 and 318 (12 samples);
- intact teacher-control prompt: paired intact Minecraft RGB;
- destroyed teacher prompt: paired destroyed Minecraft RGB;
- frozen original OASIS, DDIM10, identical zero action and identical per-pair
  deterministic noise for both prompt states;
- Sparse comparison uses the unchanged Stage-5A state/reference rollout;
- no Visual Coupler activation, no optimization, no Dev/Test access;
- save Train-only teacher/sparse latents only if the aggregate gate passes.

## Per-sample gates

Outside a 20-pixel dilation of the complete State Spine support:

1. intact-prompt versus destroyed-prompt original-OASIS MAE is at most 8.0;
2. phase-correlation translation magnitude is at most 3 pixels;
3. destroyed-prompt teacher versus Sparse OASIS MAE outside complete support
   is at most 8.0;
4. inside the object ROI, the teacher is closer to destroyed Minecraft RGB
   than to intact Minecraft RGB;
5. every metric is finite.

Phase response is reported as a diagnostic, not used as a gate: earlier f02
testing showed that a localized object change can lower response while the
estimated translation and outside MAE remain stable.

Stage 5S passes if at least 10 of 12 samples pass and all four t02/t03 wall
samples pass. Thresholds may not change after generation.

## Decision

- **PASS:** test one localized teacher-latent transport/oracle before training.
- **NO_GO:** existing paired data cannot provide aligned OASIS-style teachers;
  request a minimal new OASIS-style destroyed data acquisition path.

## Claim boundary

These teachers are generated from Train destroyed RGB and are not available as
inference inputs. They may supervise a learned module but cannot be used as a
test-time reference bank or claimed as reference-free inference evidence.
