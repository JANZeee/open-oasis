# 2026-07-29 — Stage 5E v8 oracle-delta distillation

## Outcome

Status: `PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION` under the preregistered
gate.

Directly distilling the Stage-5C decoder-optimal latent delta into the same
5,777-parameter head corrected the Stage-5D outside-support failure. The result
shows that the Stage-5D head had sufficient local capacity; its direct RGB
objective selected a poorer solution.

This remains a one-pair Train overfit using an offline oracle target. It is not
a deployable, transferred or persistent-object result.

## Single changed variable

Stage 5D and Stage 5E use the same:

- `v7_t00_right_tick288` Train pair and seed `2026072901`;
- Sparse DDIM10 input;
- 5,777-parameter, width-32 residual head;
- 96 Adam updates at learning rate 0.02;
- zero-gate, zero-support and strict latent-locality construction.

Only the training objective changed. Stage 5E minimizes support-masked latent
MSE to a stop-gradient Stage-5C decoder-optimal delta. Target RGB and oracle
delta are not inference inputs.

The 48-step Stage-5C oracle was regenerated before distillation and reproduced
its recorded ROI, boundary and outside metrics exactly.

## Preregistered results

| condition | ROI MAE | boundary MAE | outside MAE |
|---|---:|---:|---:|
| Sparse | 12.1839 | 8.5368 | 9.1918 |
| Stage-5D direct-RGB head | 4.9032 | 4.1180 | 10.5296 |
| Stage-5C oracle | 1.7049 | 2.5645 | 9.2960 |
| Stage-5E distilled head | 2.2402 | 3.1303 | 9.3709 |

Stage 5E effects:

- distillation MSE reduction: `81.59%`;
- delta cosine similarity to oracle: `0.9034`;
- ROI improvement versus Sparse: `81.61%`;
- boundary improvement versus Sparse: `63.33%`;
- outside-support worsening: `+0.1791`;
- retained oracle ROI gain: `94.89%`;
- retained oracle boundary gain: `90.53%`;
- maximum latent delta: `1.1038` under the 2.5 bound;
- latent delta outside support: exactly zero.

Every preregistered check passed. OASIS, VAE and v7 stayed frozen, the v7 gate
stayed zero, zero gate/mask remained bitwise neutral, and the combined v7 plus
head parameter count remained 243,155.

## Mandatory visual audit and metric blind spot

The contact image shows that Stage 5E is substantially closer to the decoder
oracle than Stage 5D. The thin vertical residue is mostly removed. However,
both the oracle and distilled image still contain a rectangular grass-tone
patch and lower-edge texture artefacts.

A post-result read-only audit identified why the preregistered numbers do not
fully capture this:

- declared RGB support: 48,000 pixels;
- ROI: 9,183 pixels;
- 40-pixel boundary: 22,259 pixels;
- support pixels in neither ROI nor boundary: 16,558 (`34.50%` of support).

MAE to Minecraft target on this previously unreported support gap:

| condition | support-gap MAE |
|---|---:|
| Sparse | 9.3280 |
| Stage-5D direct-RGB head | 5.2769 |
| Stage-5C oracle | 12.4600 |
| Stage-5E distilled head | 10.3258 |

This does not retroactively change the locked Stage-5E status. It does prevent
the stronger claim that the distilled result is visually natural or ready for
multi-sample scaling. Stage 5E successfully imitates an oracle which itself has
an incompletely constrained support interior.

## Decision

Do not immediately scale the current oracle targets to all 24 Train samples.
The next valid experiment should first lock a **full-support decoder-aware
oracle** whose objective and report exhaustively partition:

1. object ROI;
2. object boundary;
3. remaining declared-support gap;
4. outside support.

Only if that oracle improves ROI/boundary without worsening the support gap
should its deltas be distilled across multiple Train samples. Dev and sealed
Test remain out of scope.

## Artifacts

- protocol:
  `research/VISUAL_COUPLER_V8_STAGE5E_ORACLE_DELTA_DISTILLATION_2026-07-29.md`;
- executable:
  `run_visual_coupler_v8_stage5e_oracle_delta_distillation.py`;
- report:
  `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/report.json`;
- checkpoint:
  `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/oracle_delta_distilled_head.pt`;
- visual comparison:
  `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/oracle_delta_distillation_contact.png`.
- post-result machine diagnostic:
  `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/support_gap_diagnostic.json`.
