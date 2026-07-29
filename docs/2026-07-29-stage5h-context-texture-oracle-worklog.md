# 2026-07-29 — Stage 5H context-texture continuation oracle

## Outcome

Status: `NO_GO_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE` under the preregistered
numerical gate, with a material visual improvement over Stage 5G.

The large smooth rectangle is substantially reduced and grass texture is
visibly restored. The only failed numerical gate is boundary improvement:
`5.78%` versus the locked `30%` requirement. The 24-sample run was not started.

## Single mechanism

For the fixed Train pair, destination support is
`x=[160,360), y=[40,280)`. A clean, disjoint same-height Sparse OASIS source at
`x=[440,640), y=[40,280)` was selected with fixed offset `+280`.

An offline texture target was constructed:

- ROI: shifted OASIS texture;
- 40-pixel boundary: Euclidean feather to current Sparse;
- support gap/outside: unchanged Sparse.

The target was not composited into the result. A bounded local latent was
optimized and decoded through the frozen VAE.

## Results

Against the context-texture target:

- ROI improvement: `86.86%`;
- boundary improvement: `5.78%`;
- full-support improvement: `33.00%`;
- gap change from Sparse: `1.494` MAE;
- outside change from Sparse: `0.442` MAE.

Against original destroyed Minecraft GT:

- ROI improvement: `34.99%`;
- boundary improvement: `7.86%`;
- full-support improvement: `12.03%`;
- output ROI remains much closer to destroyed GT (`7.92`) than intact RGB
  (`68.16`).

Texture total variation over ROI plus boundary:

| condition | total variation |
|---|---:|
| Sparse | 3.5853 |
| Stage 5G | 1.7139 |
| offline texture target | 2.8380 |
| Stage 5H | 2.1989 |

Stage 5H retains `77.48%` of target texture variation and passes the locked
75% texture floor. Delta is local/bounded; OASIS/VAE/v7 remain frozen; Test is
sealed.

## Visual review

Compared with Stage 5G:

- the large uniform rectangular patch is materially weaker;
- grass texture is visibly sharper;
- no source block is copied;
- no hard support rectangle is visible;
- a faint vertical seam remains at the former object location;
- a weak haze remains in the sky portion.

The boundary target starts at only `2.228` MAE from Sparse and ends at `2.099`.
It improves rather than regresses, but cannot satisfy the preregistered 30%
relative requirement.

## Decision

Do not relax the Stage-5H gate, change the fixed offset after seeing the result
or launch multi-sample training.

The texture-source mechanism is worth retaining. The next valid experiment is
a separately locked **two-stage boundary-compensation oracle**: freeze the
texture-fill result, then optimize a second ring-local correction for seam
continuity while explicitly preserving the textured ROI and untouched gap.

## Artifacts

- protocol:
  `research/VISUAL_COUPLER_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE_2026-07-29.md`;
- executable: `run_visual_coupler_v8_stage5h_context_texture_oracle.py`;
- machine report:
  `outputs/visual_coupler_v8_stage5h_context_texture_oracle/report.json`;
- comparison:
  `outputs/visual_coupler_v8_stage5h_context_texture_oracle/context_texture_oracle_contact.png`;
- visual decision:
  `outputs/visual_coupler_v8_stage5h_context_texture_oracle/visual_review.json`.
