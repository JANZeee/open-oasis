# 2026-07-29 — Stage 5C v8 decoder-aware latent oracle

## Outcome

Status: `PASS_V8_STAGE5C_DECODER_ORACLE`.

A bounded per-sample latent correction optimized through the frozen VAE
decoder improved both the destroyed-object region and its RGB boundary on all
six Train scenes. This establishes a decoder-reachable local solution. It does
not establish a deployable predictor or generalization.

## Single mechanism

Starting from the Sparse final latent, optimize only:

```text
delta = 2.5 * tanh(u)
z_out = z_sparse + State-Spine support * delta
```

The cached target latent was not used by the optimized path. The objective used
Minecraft RGB inside the ROI and boundary, Sparse RGB outside, and a small
delta regularizer. OASIS and VAE stayed frozen; the existing v7 Visual Coupler
gate stayed zero.

## Fixed scope

- 24 Train-only destroyed views;
- six scenes, two directions and two source ticks;
- DDIM10, fixed seeds `2026072901`–`2026072924`;
- 48 Adam steps per sample;
- no Dev or sealed Test access.

## Results

Macro RGB MAE:

| condition | ROI | 40-pixel boundary | outside support |
|---|---:|---:|---:|
| Sparse | 14.6458 | 9.5814 | 9.1787 |
| Stage-5B feather | 10.3274 | 9.6624 | 9.2063 |
| Decoder-aware oracle | 2.8899 | 3.2151 | 9.2657 |

Effects versus Sparse:

- ROI improvement: `80.27%`;
- boundary improvement: `66.44%`;
- outside-support worsening: `+0.0870`;
- retained Stage-5B ROI gain: `272.23%`;
- boundary improvement versus Feather: `66.73%`.

Every one of the six scenes improved both ROI and boundary. The weakest scene,
`v7_t03`, still improved ROI by `58.94%` and boundary by `58.45%`. All 24
objectives decreased, the maximum optimized delta was `2.0370` under the 2.5
bound, and the Stage-5B Feather metrics reproduced exactly.

## Interpretation

The Stage-5A/5B failure was not proof that the frozen VAE cannot represent a
clean local de-occlusion. The stronger diagnosis is that the VAE encoder's
target latent is not the best latent after partial insertion into a generated
frame. Optimizing through the decoder finds a much better local correction.

The visual contact still contains local rectangular tone/texture transitions.
This oracle is target-RGB-conditioned and per-sample, so it cannot be presented
as Visual Coupler performance, object memory or a deployable result.

## Decision

The preregistered gate passed and therefore authorized one minimal Train-only
residual-head overfit smoke. It did not authorize Dev/Test or main training.

## Artifacts

- protocol:
  `research/VISUAL_COUPLER_V8_STAGE5C_DECODER_AWARE_LATENT_ORACLE_2026-07-29.md`;
- executable: `run_visual_coupler_v8_stage5c_decoder_oracle.py`;
- report: `outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json`;
- comparison:
  `outputs/visual_coupler_v8_stage5c_decoder_oracle/decoder_aware_oracle_contact.png`.
