# 2026-07-24 — Phase 1 sparse calibration anchor

## Goal

Remove the test-trajectory time-aligned reference oracle while keeping frozen OASIS/VAE, the 161,251-parameter learned boundary, and authoritative State Spine semantics unchanged.

## Single hypothesis

One trajectory-independent destroyed-state latent at the frontal calibration pose can provide enough local background information for State Spine projection to outperform online-only object memory on unseen right/left camera trajectories. This is a per-scene calibrated hypothesis, not reference-free generation.

## Conditions

- `online_identity`: initial intact latent plus the model's own `destroyed_now` latent; no calibration image and no time-aligned bank.
- `sparse_calibration`: identical system except destroyed-state memory comes from one separately calibrated frontal destroyed latent.

Both retain the same Visual Coupler, corrector, adaptive scope, WorldMem, seed, actions, DDIM10 budget, and State Spine. All learned modules are frozen.

## Protocol correction retained

The first right smoke used the Minecraft collection's −12°/−4° final offset before attack. State Spine correctly rejected destruction because the crosshair was off target, and no visual score was produced. Before any completed Phase-1 rollout, the protocol was amended so both trajectories return to yaw/pitch zero before attack. The +105° and −117° away extrema and all thresholds remained fixed.

## Results

The right trajectory passed directly with independent dense Test GT: destroyed ROI/boundary improved 48.98%/31.20%; outside MAE increased only 0.42; intact changed −0.001%; resurrection remained 0%.

The original left evaluation improved all algorithm metrics but was `NO_GO` because 3-tick Test GT produced 6.266° pose mismatch. Dense Test GT was preregistered and collected without changing videos or thresholds. Its first triplet failed the unchanged pre-event render-match gate and was retained; one complete retry at the same 160-tick warm-up passed. Dense scoring produced 43.92% destroyed ROI improvement, 28.29% boundary improvement, +0.25 outside MAE, −0.031% intact change, and resurrection 8.33% → 0%.

Every completed rollout had exactly one State Spine destruction, inventory `{"2": 1}`, final state version 83, and no time-aligned/background reference frames.

## Visual conclusion

Online identity commonly preserves a blue/green rectangular patch or narrow vertical residual after destruction. The sparse calibration anchor removes this object-like structure and gives a more continuous grass region. It does not fully solve de-occlusion: texture remains blurrier and sometimes brighter than independent Minecraft GT.

## Scientific conclusion

Gate 1 is passed **confirmatorily** on two opposite camera trajectories. The evidence supports a fixed-scene, one-anchor calibrated memory mechanism. It does not support cross-scene, cross-material, native 3D, or fully reference-free claims. The next bounded step is a second micro-scene or a reference-free destroyed completion experiment; it is not another small threshold/gate sweep.
