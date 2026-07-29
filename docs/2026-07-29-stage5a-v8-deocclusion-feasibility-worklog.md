# 2026-07-29 — Stage 5A v8 de-occlusion feasibility

## Outcome

Status: `NO_GO_V8_STAGE5A_FEASIBILITY`.

The experiment narrowed the v7 failure but did not authorize v8 residual-head
training. A Train-only target-latent oracle removes much of the target-body
residue, but it does not improve the 40-pixel boundary. Per the preregistered
rule, the residual smoke test was not implemented or run.

No optimizer update occurred. OASIS and VAE remained frozen, the v7 gate was
zero, and sealed Test was not accessed.

## Locked question

Before implementing another learned module, Stage 5A asked whether a local
latent residual bounded to the State Spine support could materially improve
destroyed-background reconstruction after sparse reference transport.

The protocol and gates were locked in:

- `research/VISUAL_COUPLER_V8_STAGE5A_DEOCCLUSION_FEASIBILITY_2026-07-29.md`.

The target-latent oracle is a non-deployable representational diagnostic. It
is not a learned method and is not a mathematical optimum over all possible
latents. In particular, the VAE encoder's target latent need not minimize the
decoded RGB metric exactly.

## Dev failure decomposition

Existing `NO_GO_V7_DEV` outputs were read without new generation or training.
For 120 destroyed rows:

- projection IoU versus sparse ROI error Pearson correlation: `-0.3544`;
- rank correlation: `-0.0809`;
- dynamic/stable sparse ROI ratio: `1.0891`;
- dynamic sparse ROI MAE: `18.3099`;
- stable sparse ROI MAE: `16.8116`.

The preregistered geometry-dominant label required correlation at most -0.50
and a dynamic/stable ratio of at least 1.10. Neither condition passed.

Diagnosis:

> `content_completion_not_explained_by_projection_alone`

Projection accuracy still matters: projection IoU correlates moderately with
u384's ROI gain (`0.4542`). It is not sufficient to explain the persistent
residue, including stable higher-IoU views.

## Train-only target-latent oracle

The fixed sample contains 24 destroyed views:

- six Train scenes `v7_t00`--`v7_t05`;
- right and left directions;
- ticks 288 and 318;
- DDIM10;
- deterministic seeds beginning at `2026072901`.

The baseline uses sparse-memory transport with strength 0.85 and a zero v7
gate. The oracle replaces the final sparse latent inside the exact State Spine
support with the cached Train destroyed target latent. The full target-latent
VAE round-trip is decoded as a separate diagnostic.

Macro RGB MAE:

| condition | ROI | 40-pixel boundary | outside support |
|---|---:|---:|---:|
| Sparse memory only | 14.6458 | 9.5814 | 9.1787 |
| Support target-latent oracle | 10.2300 | 10.0505 | 9.2400 |
| Full target VAE round-trip | 10.3227 | 10.1174 | 9.8242 |

Oracle versus sparse effects:

- ROI improves `30.15%` — pass;
- boundary changes `-4.90%` — fail;
- outside-support worsening is `+0.0613` — pass;
- only 2/6 scenes improve both ROI and boundary — fail (required 5/6);
- all values are finite — pass.

The result is visually meaningful: the oracle removes most translucent target
cores in five scenes. However, the surrounding seam does not become closer to
the Minecraft target under the locked boundary metric. The full target latent
itself has boundary MAE 10.1174, worse than sparse memory's 9.5814, confirming
that direct local VAE-latent replacement is not a clean solution to the
boundary problem.

## Interpretation and stop decision

The evidence rejects two simple explanations:

1. v7 fails only because the State Spine projection is inaccurate;
2. hard local target-latent replacement is sufficient for natural background
   completion.

The remaining bottleneck is the transition between the corrected local latent
and the surrounding OASIS latent, compounded by the VAE decoder's receptive
field. A learned residual head trained immediately against the current hard
support would risk learning the same seam rather than solving it.

Therefore:

- do not implement the planned residual smoke under the current formulation;
- do not relax the boundary threshold after seeing the result;
- do not access sealed Test;
- do not resume v7 training.

The next valid experiment should be a separately locked, Train-only
**feathered-support oracle**. It should change only the support transition,
using a deterministic soft alpha ramp between the target ROI and unchanged
surroundings. It must retain the same 24 samples and metrics. Only if it
improves both ROI and boundary should a learned residual head be implemented.

## Artifacts

- machine report:
  `outputs/visual_coupler_v8_stage5a_feasibility/report.json`;
- visual comparison:
  `outputs/visual_coupler_v8_stage5a_feasibility/train_oracle_contact.png`;
- executable:
  `run_visual_coupler_v8_stage5a_feasibility.py`.
