# 2026-07-29 — Stage 5F/5G visual naturalness diagnostics

## Outcome

Neither experiment authorizes a 24-sample run.

- Stage 5F: numerical `PASS`, mandatory visual `NO_GO`;
- Stage 5G: numerical `PASS`, mandatory visual `NO_GO`.

The experiments separate two causes of the large rectangular patch:

1. incomplete metric/objective coverage;
2. Minecraft-GT/OASIS style mismatch.

Both were real, but fixing them still leaves a high-frequency texture deficit.

## Stage 5F — exhaustive support

The old ROI/boundary/outside metrics omitted 23.14%–35.66% of declared
support over the 24 locked Train views, 32.99% on average. Stage 5F partitioned
every pixel into ROI, boundary, support gap or outside:

- ROI/boundary match destroyed Minecraft GT;
- support gap/outside preserve Sparse OASIS RGB.

Single-pair results:

- ROI improvement: 85.94%;
- boundary improvement: 65.91%;
- full-support improvement: 49.50%;
- gap target change: -0.272 MAE (improvement);
- gap change from Sparse: 1.815 MAE;
- outside target worsening: +0.250 MAE.

All numerical, locality and frozen-model gates passed. Visual review still
showed a large rectangular area with different brightness and softer texture.
The formal 24-sample run was therefore not started.

## Stage 5G — context-harmonized target

On the smoke pair, raw Minecraft GT is roughly 9–10 RGB levels brighter than
Sparse OASIS over support. Stage 5G fitted one bounded per-channel affine map
on a 40-pixel band outside support, then used the harmonized destroyed target
for the same exhaustive-support oracle.

Calibration-band target-to-Sparse MAE fell from 9.1028 to 4.1924 (`53.94%`).
Against the harmonized target:

- ROI improvement: 71.78%;
- boundary improvement: 42.01%;
- full-support improvement: 37.26%;
- gap change from Sparse: 1.430 MAE;
- outside change from Sparse: 0.426 MAE.

The output remained much closer to original destroyed GT than intact RGB, so
state correctness did not collapse. The large brightness step became much
weaker. Nevertheless, the final 640x360 crop still contains a visibly smooth
rectangle and faint vertical residue.

## Texture diagnosis

Mean local RGB total variation:

| region | Sparse | Stage 5F | Stage 5G |
|---|---:|---:|---:|
| declared support | 3.5342 | 2.0562 | 2.1910 |
| unmodified support gap | 3.4234 | 2.9786 | 3.0956 |
| 40-pixel outside context band | 3.3605 | 3.3017 | 3.3039 |

The support gap and outside band retain most context texture, while the
ROI/boundary replacement depresses high-frequency energy. Pixel L1/MAE rewards
an averaged, smooth fill. The remaining problem is therefore not mask
coverage, mean color, State Spine semantics, parameter count or VAE latent
reachability. It is **context-consistent texture continuation**.

## Decision

Do not run Stage-5F or Stage-5G on all 24 samples and do not distill either
target set.

The next valid single mechanism should be a Train-only texture-aware oracle,
preferably using local patch/frozen-feature continuity from the surrounding
Sparse OASIS context. It must preserve the successful color calibration and
state A/B result, while raising ROI/boundary texture continuity without simply
injecting noise. Only a visibly cleaner single-pair result should authorize
formal scaling.

## Artifacts

- Stage-5F protocol:
  `research/VISUAL_COUPLER_V8_STAGE5F_EXHAUSTIVE_SUPPORT_ORACLE_2026-07-29.md`;
- Stage-5F report:
  `outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke/report.json`;
- Stage-5F visual decision:
  `outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke/visual_review.json`;
- Stage-5G protocol:
  `research/VISUAL_COUPLER_V8_STAGE5G_CONTEXT_HARMONIZED_ORACLE_2026-07-29.md`;
- Stage-5G report:
  `outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/report.json`;
- Stage-5G comparison:
  `outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/context_harmonized_oracle_contact.png`;
- Stage-5G visual decision:
  `outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/visual_review.json`.
