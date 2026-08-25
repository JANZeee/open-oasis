# StateSpine-OASIS — research history branch

> **Latest research update / 最新进展：2026-08-25**<br>
> The project has completed its current evidence-convergence pass. H16 provides
> the positive real-Minecraft interaction-contract evidence; H12/H13 show a
> fixed-scene, version-matched visual-routing signal; H15, P0, and P1 delimit
> the current Visual Coupler/local-latent route rather than claiming a visual
> breakthrough. See the [dated evidence update](conclusion/RESULTS_UPDATE_2026-08-25.md).

## 2026-08-25 at a glance

| Component | What changed | Quantitative result | Decision |
| --- | --- | --- | --- |
| State Spine V2 | Added grounded placement, centre-ray/tool/slot receipts, inventory and object lifecycle replay | Six grounded Train scenes passed; lifecycle `0 → 1 → 2`, inventory `0 → 1 → 0` | **PASS** |
| H16 real-Minecraft contract | Repeated valid and controller-rejected interactions over dirt, oak log, and stone | **48/48** scripted trials matched the predeclared event, voxel, inventory, and lifecycle ledger | **PASS** — controlled event/receipt contract, not open-ended player-input generalization |
| H12 visual routing | Added clean reference/evaluation separation and version-matched local map routing for intact/destroyed/placed states | Destroyed ROI MAE improved **11.24%**; placed ROI MAE improved **31.84%** | **Fixed-scene visual signal; strict locality NO-GO** |
| H13 two-stream DDIM | Locked all latent cells outside the permitted local support to the paired frozen-OASIS branch | Latent locality restored while retaining endpoint ROI gains | **Partial; placed boundary gate missed** |
| H15 Visual Coupler | Trained a **238,914-parameter** reference-conditioned boundary residual module with OASIS/VAE frozen | Placed inner-boundary MAE improved only **0.71%**, versus the preregistered **5%** gate | **NO-GO; retained as negative ablation** |
| P0 VAE compositing audit | Diagnosed whether RGB/VAE compositing could repair the H15 local-latent seam | Train-only pixel/VAE oracle improved cross-boundary error **19.93%**, but was non-local; re-localized query ROI worsened **18.02%** | **Mechanism diagnostic only** |
| P1 voxel visibility router | Tested a frozen, conservative geometry-token router without a Coupler | Destroyed ROI worsened **4.20%** and inner-boundary MAE worsened **4.45%**; ROI improved at **0/4** yaw queries | **NO-GO; do not tune this router family further** |

### Latest interaction demo

The current presentation shows one deterministic loop:
`target present → destroy → inventory +1 → small turn → place → inventory -1 → small turn`.

<p align="center">
  <a href="media/h12_break_place_demo.mp4">
    <img src="docs/figures/august_h12_break_place_contact.png" alt="State Spine break, inventory update, turn, place and return demo" width="900" />
  </a>
</p>

**[▶ Open the 6.7-second MP4 demo](media/h12_break_place_demo.mp4)**

The world layer above is produced by frozen OASIS under version-matched local
reference conditioning. The HUD, crosshair, hand, tool, and exact count are a
presentation-only traditional layer. No traditional proxy block is used. The
video is a fixed-scene endpoint presentation, not a natural continuous rollout.

### What the latest Coupler experiment actually showed

<p align="center">
  <img src="docs/figures/h15_boundary_result_summary.svg" alt="H15 ROI and inner-boundary reductions compared with the preregistered five-percent gate" width="820" />
</p>

H15 stayed local and did not introduce global drift, but its learned correction
was too small to be visually persuasive. This is why the current best demo still
uses version-matched visual routing rather than claiming that the new Coupler
learned general background completion.

### What changed on 2026-08-25

P0 and P1 were intentionally used to test two concrete alternatives before
spending more compute on the Coupler: a codec/compositing diagnostic and a
conservative voxel-visibility router. Neither produced a deployable improvement.
The evidence therefore points to a coarse latent-compositing / decoder-
harmonisation bottleneck, not to an obviously missing loss weight or a simple
geometry-mask threshold.

<p align="center">
  <img src="conclusion/figures/P1_visibility_router_dev_contact.png" alt="P1 conservative visibility-router comparison: it fails to improve the destroyed endpoint" width="820" />
</p>

The resulting decision is deliberate: **do not keep sweeping the H15/P1
Coupler/map hyperparameters on the same development data.** A future visual
branch must introduce both a new data protocol and a new representation
(for example, voxel/depth-indexed multi-reference memory with an explicit
known/uncertain/unknown visibility decomposition).

### Current conclusion

![August 13 evidence summary](docs/figures/august_13_evidence_summary.svg)

The strongest supported claim is now deliberately narrow: **in controlled
single-target Minecraft scenes, State Spine deterministically enforces
ray/tool-gated destroy–place–inventory transitions, while version-matched local
reference routing can improve frozen-OASIS endpoints.** The visual route remains
fixed-scene and reference-conditioned. H12/H13/H15 do **not** establish a
general learned Visual Coupler, continuous rollout consistency, off-screen
memory, or cross-scene generalization.

- [H16 48-trial real-Minecraft contract result](research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md)
- [Unified H12/H13/H15 visual evidence register](research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md)
- [P0 VAE compositing barrier result](research/STATE_SPINE_P0_VAE_COMPOSITING_BARRIER_RESULT_2026-08-25.md)
- [P1 visibility-router result](research/STATE_SPINE_P1_VISIBILITY_ROUTER_RESULT_2026-08-25.md)
- [Current visual-method decision](research/STATE_SPINE_VISUAL_METHOD_DECISION_2026-08-25.md)
- [Compact 2026-08-25 conclusion package](conclusion/README.md)

![H16 representative real-Minecraft contract trials](docs/figures/h16_contract_benchmark_contact.png)

---

This branch preserves the active research implementation and detailed worklogs
through August 2026. It contains the fixed-scene State Spine–Visual Coupler
prototype, Minecraft collection tools, independent-GT evaluation, sparse-anchor
memory studies, multi-scene training attempts, and the later de-occlusion and
continuous-memory mechanism audits.

For the compact, runnable fixed-f02 release, bilingual README, checkpoints,
demo media, and curated evidence, use the repository default branch:

> [`release/fixed-f02-v1`](https://github.com/JANZeee/statespine-oasis/tree/release/fixed-f02-v1)

## What is confirmed here

- State Spine is the deterministic authority for ray hit, tool validity,
  destruction, inventory, object version, and tombstones.
- The reported fixed-f02 complete system keeps OASIS and the VAE frozen and
  combines local latent transport with a 161,251-parameter Visual Coupler
  stack.
- Independent Minecraft GT and a sparse one-anchor protocol provide stronger
  fixed-scene evidence than the original same-source diagnostic alone.
- The current learned cleanup is **not** cross-scene generalization: the f05
  transfer and six-Train/three-Dev v7 selection studies are retained as
  explicit NO-GO results.
- August's real-Minecraft ground protocol verifies the deterministic interaction
  loop `present → destroyed → placed`: centre-ray receipts, tool/slot conditions,
  lifecycle version `0 → 1 → 2`, and the State Spine inventory ledger
  `0 → 1 → 0` are all replayable from capture records.
- The H16 benchmark extends this to **48/48** real-Minecraft trials across
  dirt, oak log, and stone, including centre-ray misses, wrong tools, no attack,
  invalid placement, and empty-inventory placement rejection.
- Version-matched local reference routing remains the current fixed-scene visual
  demo mechanism. The new 238,914-parameter reference-conditioned boundary
  Visual Coupler did **not** pass its independent Dev visual gate; it is
  published as a negative ablation rather than presented as a successful model.

## August 2026 detailed update

The curated August snapshot, including the real-engine break/place contract,
reference-conditioned routing result, two-stream locality control, and the H15
negative Coupler ablation, is indexed in:

- [August 2026 State Spine research snapshot](research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md)
- [August 13 project conclusion and convergence plan](research/STATE_SPINE_PROJECT_STATUS_AND_CONVERGENCE_PLAN_2026-08-13.md)
- [H16 48-trial interaction contract result](research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md)
- [H12/H13/H15 unified visual evidence register](research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md)

The snapshot includes the precise evidence boundary, individual experiment
reports, and the distinction between PASS, partial evidence, and NO-GO results.

The latest compact evidence package additionally includes P0/P1, machine-readable
canonical reports, contact sheets, the presentation demo, and an explicit
non-pooling policy:

- [Latest evidence update and stopping decision](conclusion/RESULTS_UPDATE_2026-08-25.md)
- [Canonical source manifest](conclusion/SOURCE_MANIFEST_2026-08-25.md)
- [Code entry points and reproducibility boundary](conclusion/CODE_ENTRYPOINTS.md)

## Entry points and status

- [August 2026 snapshot and H10–H15 result register](research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md)
- [H15 reference-conditioned boundary Coupler: clean NO-GO result](research/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md)
- [Latest combined findings and next research routes](docs/2026-07-29-综合结果分析与后续实验路线.md)
- [Independent GT and unseen-trajectory evaluation](docs/2026-07-24-independent-test-gt-unseen-trajectory-worklog.md)
- [Sparse-anchor / Coupler factorial attribution](docs/2026-07-24-phase2-factorial-attribution-worklog.md)
- [Spatial geometry, dynamic oracle, and temporal-memory studies](docs/2026-07-29-stage5y-stage6c-spatial-geometry-worklog.md)
- [Projection-aligned history audit](docs/2026-07-29-stage8a-projection-aligned-history-worklog.md)
- [Canonical-memory audit](docs/2026-07-29-stage9a-canonical-anchor-worklog.md)

Many stage scripts require ignored local Minecraft RGB, latent caches, or base
OASIS weights. Their result logs state explicitly whether a result is
deployable, oracle-only, Train-only, or NO-GO. Do not treat an exploratory
script or checkpoint as an accepted cross-scene model without checking its
paired worklog.
