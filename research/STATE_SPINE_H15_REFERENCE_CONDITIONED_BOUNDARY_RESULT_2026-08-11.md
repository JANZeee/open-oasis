# H15 — Reference-Conditioned Boundary-Residual Visual Coupler Result

**Date:** 2026-08-11
**Protocol:** `state_spine_boundary_residual_h15_20260811`
**Final decision:** **NO_GO_H15_REFERENCE_CONDITIONED_BOUNDARY_DEV_GATE**

## Question

Can a small Visual Coupler use a version-matched local visual reference to repair
the seam around a target voxel after a frozen OASIS noisy-map route has supplied
the correct local state, without changing the rest of the latent or introducing
global drift?

This is a deliberately narrow question. It does **not** test general scene
memory, large-angle return, online causal memory, or a general-purpose Minecraft
renderer.

## Fixed mechanism

- OASIS and VAE stayed frozen.
- The trainable module was a schema-V2 `GeometryBoundedSceneConditionedVisualCoupler`:
  **238,914 parameters** (<1M), conditioned on 20 explicitly selected State Spine
  semantic fields from a 72-D vector.
- A version-matched R-frame supplied a pure-yaw-warped noisy local map. There was
  no clean-`x0` replacement, RGB overlay, recursive writeback, or traditional
  target-block rendering.
- Candidate and frozen-baseline DDIM streams began from the same noise. At every
  DDIM step, latent values outside the fixed H15 support were copied bitwise from
  the baseline stream. The H15 support was the union of the map support and a
  one-token target boundary ring.
- The Coupler was active only at DDIM timesteps **299** and **99**, exactly the
  two timesteps used in training. It did not enter history/context.
- The active initialization was neutral: `gate=0.15`, `token_up.weight=0`.

## New data and information boundary

The old H11/H12 data were not used for H15 training or model selection.

- Three newly captured **Train-RQ** ground-interaction scenes: dirt, oak log, and
  stone. Each contributes intact, destroyed, and placed states with source yaw
  `{-12,-6,0,+6}` and different query yaw `{-9,-3,+3,+9}`.
- One new, world-reset **Dev-R / Dev-E** pair. Dev-R may be a prompt/reference
  bank; Dev-E RGB is scoring-only and was opened only after the complete
  generation grid was written.
- All accepted raw sessions passed: no pause, no RGB drops, correct centre-ray
  tool/use receipts, one target-cell `present → air → present` transition,
  State Spine lifecycle `0 → 1 → 2`, and inventory ledger `0 → 1 → 0`.
- The revision-1 capture with misaligned surface-ROI cadence is preserved as a
  superseded attempt and excluded. The accepted revision-2 capture is recorded
  in `outputs/state_spine_h15_boundary_residual_capture/`.

## Training

The fixed main run used 36 Train-RQ source/query pairs, both supervised DDIM
timesteps per pair, plus a predeclared 24 extra presentations: **96 updates** at
learning rate `5e-5`.

Loss weights:

| Component | Weight |
| --- | ---: |
| 5-pixel inner-boundary RGB loss | 1.00 |
| target ROI RGB loss | 0.35 |
| outer-ring preservation to map-only output | 0.25 |
| residual-norm regularizer | 0.02 |

The smoke and fixed-96 runs passed frozen-gradient and full-DDIM10 neutrality
checks. The final checkpoint is
`outputs/state_spine_h15_reference_boundary_train/visual_coupler_h15_main_096.pt`.

## Independent Dev evaluation

Evaluation used 12 pose-indexed endpoints (4 yaw queries × intact/destroyed/
placed) and three fixed DDIM seeds: 36 paired rows per condition. The primary
comparison is **full H15 Coupler vs expanded-support map-only** so that expanding
the editable support cannot be mistakenly credited to the Coupler.

All implementation and safety controls passed:

- Dev-E RGB remained absent from generation and VAE encoding;
- paired baseline RGB and latents exactly matched frozen OASIS;
- every DDIM step was bitwise baseline-identical outside the H15 support;
- zero gate and active-zero output exactly matched expanded-support map-only;
- zero support exactly matched the original-map-lock control;
- the active Coupler made a nonzero change inside its permitted support;
- wrong-version references changed the output at every query.

### Main metrics

All MAEs are normalized RGB values. `Δ far outside` is the candidate-versus-
expanded-map paired change, not target error.

| State | ROI MAE, map-only → H15 | ROI reduction | 0–5 px inner MAE, map-only → H15 | Inner reduction | Δ far outside |
| --- | --- | ---: | --- | ---: | ---: |
| v0 intact | 0.037302 → 0.036429 | 2.34% | 0.054442 → 0.054007 | 0.80% | 0.106 / 255 |
| v1 destroyed | 0.045094 → 0.044377 | 1.59% | 0.046522 → 0.045945 | 1.24% | 0.087 / 255 |
| v2 placed | 0.037186 → 0.036403 | 2.11% | 0.054554 → 0.054169 | **0.71%** | 0.098 / 255 |

The preregistered v2 primary gate was a **≥5%** mean inner-boundary reduction
and improvement on at least 3/4 seed-averaged yaw queries. H15 had the correct
direction on 4/4 placed queries but only **0.71%** mean reduction, so it fails
the main visual-effect gate.

Two attribution observations matter:

1. A stale lifecycle reference strongly worsened state fidelity (v2 ROI MAE
   `0.121090` versus `0.037186` for expanded map-only). Version selection and
   the map route therefore matter.
2. Zeroing the Coupler's *direct* reference-token input was nearly identical to
   full H15. The short run gives no convincing evidence that the trained Coupler
   independently exploits that direct reference to repair the boundary; the
   useful visual signal remains the version-matched map/transport path.

## Visual audit

The contact sheet shows no new global colour drift, wide seam, or duplicated
object caused by H15. However, full H15 and expanded-support map-only are nearly
indistinguishable. The faint destroyed-ground outline and a small placed-state
vertical/grey artifact persist. Thus H15 is *safe and local*, but not visibly
effective as a background/boundary completer.

## Conclusion and next decision

**NO-GO for this Coupler mechanism.** The experiment is still useful because it
cleanly separates two claims:

- State Spine version selection plus reference-conditioned local map routing has
  a real, observable effect; wrong versions are visibly wrong.
- This 238,914-parameter, two-timestep reference-conditioned residual Coupler
  does not add a practically meaningful boundary-repair effect under the fixed
  H15 protocol.

Do **not** perform another gate/loss/kernel/update-count sweep of H15. More
copies of the same data or longer training would not directly answer the observed
mechanistic issue: the direct-reference branch contributes almost no distinct
effect beyond map-only routing.

The appropriate project-level next step is to preserve H15 as a negative
ablation, retain the map-only fixed-scene interaction route as the honest
visual-demo mechanism, and decide separately whether a genuinely different
reference-fusion architecture or a paper-focused multi-scene State Spine
contract evaluation is worth pursuing. Do not claim that the Coupler has solved
de-occlusion, continuous memory, or general Minecraft interaction.

## Artifacts

- Plan: `research/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESIDUAL_PLAN_2026-08-11.md`
- Raw-capture result: `research/STATE_SPINE_H15_RAW_CAPTURE_RESULT_2026-08-11.md`
- Train report: `outputs/state_spine_h15_reference_boundary_train/report.json`
- Final checkpoint: `outputs/state_spine_h15_reference_boundary_train/visual_coupler_h15_main_096.pt`
- Dev generation manifest: `outputs/state_spine_h15_reference_boundary_dev_r1/generation_manifest.json`
- Canonical corrected Dev report: `outputs/state_spine_h15_reference_boundary_dev_r1/report_status_fixed.json`
- Preserved pre-label-fix report: `outputs/state_spine_h15_reference_boundary_dev_r1/report.json`
- Visual contact sheet: `outputs/state_spine_h15_reference_boundary_dev_r1/h15_reference_boundary_dev_contact.png`

The two Dev report files contain the same generated grid and metrics. The
earlier `report.json` classified `test_accessed=false` as a failed boolean
because of a scorer-label bug; `report_status_fixed.json` corrects only that
logic and records the proper NO-GO decision without altering generated frames,
weights, or metric definitions.
