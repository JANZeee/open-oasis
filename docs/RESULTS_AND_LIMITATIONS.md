# Results and limitations

## What the released system establishes

The canonical fixed-f02 State Spine–Visual Coupler pilot uses one scene, one
target block, one tool, one inventory slot, and an 83-frame
observe–leave–return–destroy–return trajectory. Across diffusion seeds
`2026071502`, `2026071503`, and `2026071504`, it records:

- 100% intact-object detection in visible intact frames;
- 0% detected destroyed-state resurrection;
- 100% intact/destroyed A/B state classification;
- exact destruction, inventory, and final-version state contracts in 3/3
  rollouts;
- mean intact/destroyed reference-conditioned ROI reductions of 49.57% and
  28.69%.

The State Spine owns interaction facts independently of the pixels. OASIS and
the VAE remain frozen; the 161,251 learned parameters are a local interface,
not a replacement for the generator. The original reports are retained under
`reproduction/fixed_f02/evidence`.

## Independent scoring and sparse-anchor extension

The original endpoint metrics were same-source, reference-conditioned
diagnostics: injected latent references and scoring RGB are different tensors,
but originate from the same f02 intact/destroyed source pair. This is useful
for controlled fidelity measurement, but is not independent visual evidence.

The July 2026 extension therefore collected independently rendered Minecraft
RGB for a newly evaluated f02 camera trajectory. The scoring RGB did not enter
the reference bank, model inputs, checkpoint selection, or threshold choice.
After a dense re-capture repair to meet the locked pose-match condition, Full
Transport improved relative to its reference baseline:

| Metric | Reference baseline | Full transport | Change |
|---|---:|---:|---:|
| Intact correct-state rate | 33.33% | 87.88% | +54.55 pp |
| Intact ROI MAE | 54.14 | 31.74 | -41.38% |
| Destroyed ROI MAE | 22.88 | 17.94 | -21.58% |
| Destroyed resurrection | 0% | 0% | unchanged |

This is **independent scoring in the same f02 arena**, not independent-scene
generalization. The generated path in this Phase-0 comparison still used a
time-aligned per-scene reference bank.

Phase 1 removed that test-trajectory bank. A single frontal destroyed
calibration anchor was permitted per scene; no future frame or time-aligned
background reference was allowed. Independent GT results were:

| Trajectory | Destroyed ROI improvement | Boundary improvement | Outside cost | Resurrection |
|---|---:|---:|---:|---:|
| Right +105° | 48.98% | 31.20% | +0.42 | 0% → 0% |
| Left -117° | 43.92% | 28.29% | +0.25 | 8.33% → 0% |

Under this one-anchor protocol, an independent 2×2 factor attribution found:

| Condition | Mean destroyed ROI MAE |
|---|---:|
| State only | 37.23 |
| Coupler only | 37.95 |
| Sparse memory only | 17.10 |
| Complete | **14.92** |

Thus sparse local memory/transport carries the primary fixed-scene visual
effect. The complete learned stack adds a smaller, directionally consistent
cleanup improvement over sparse memory alone; it must not be described as a
161K-parameter module independently learning general object memory.

## Multi-scene boundary and mechanism studies

The project deliberately retained negative results rather than selecting the
least-bad checkpoint.

- **Second micro-scene (f05): NO-GO.** The State Spine remained exact, but the
  f02-fitted cleanup made destroyed ROI and boundary error 4.65% and 6.54%
  worse than sparse memory alone. It is scene-specific.
- **Six Train / three Dev visual-coupler v7 study: NO-GO.** Four fixed-budget
  candidates did not meet the locked 10% destroyed ROI-and-boundary Dev gate;
  no checkpoint was selected and the sealed Test split was not opened.
- **Spatial geometry control: partial mechanism evidence.** A State-Spine
  blueprint with spatial material arrangement improved boundary reconstruction
  by 6.93 pp overall and 11.39 pp for wall pairs versus a matched,
  spatially-collapsed control. The full quality gate still failed.
- **Projection-aligned oracle audit: PASS as an audit only.** Warping a prior
  *teacher* correction with State Spine object projection lowered support
  delta-MSE by 52.72% and decoded RGB boundary MAE by 32.47% across 36/36
  transitions. This proves the correspondence mechanism, not deployable
  learned memory.
- **Recursive predicted residual and canonical-anchor studies: NO-GO.** A
  model's own residual was not stable enough for recurrence. A direction-shared
  canonical anchor improved the final boundary by 14.72% but missed its 5% ROI
  gate with only 1.31% improvement.

The current evidence therefore locates the main bottleneck in natural local
de-occlusion and continuous rollout memory, rather than State Spine ray tests
or basic 2D projection.

## Scope and non-claims

This repository does **not** establish cross-scene, cross-object, or general
3D memory; a fully reference-free completion method; a real-time game system;
or a broadly transferable Visual Coupler. The multi-scene and recursive
experiments above were development studies, not a hidden Test result.

The curated extension artifacts are in `reproduction/research_2026_07/`.
They include selected visual evidence and machine-readable reports. Larger
local caches, base weights, and training outputs remain excluded. Full
research code and detailed worklogs are available on the
`release/state-spine-visual-coupler` branch.
