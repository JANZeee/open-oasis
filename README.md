# StateSpine-OASIS — research history branch

> **Latest research update / 最新进展：2026-08-12**<br>
> Added the real Minecraft break–place State Spine contract, a fixed-scene
> reference-conditioned visual demo, two-stream locality experiments, and the
> H15 Visual Coupler negative ablation. See the [full August snapshot](research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md).

## 2026-08-12 at a glance

| Component | What changed | Quantitative result | Decision |
| --- | --- | --- | --- |
| State Spine V2 | Added grounded placement, centre-ray/tool/slot receipts, inventory and object lifecycle replay | Six grounded Train scenes passed; lifecycle `0 → 1 → 2`, inventory `0 → 1 → 0` | **PASS** |
| H12 visual routing | Added clean reference/evaluation separation and version-matched local map routing for intact/destroyed/placed states | Destroyed ROI MAE improved **11.24%**; placed ROI MAE improved **31.84%** | **Fixed-scene visual signal; strict locality NO-GO** |
| H13 two-stream DDIM | Locked all latent cells outside the permitted local support to the paired frozen-OASIS branch | Latent locality restored while retaining endpoint ROI gains | **Partial; placed boundary gate missed** |
| H15 Visual Coupler | Trained a **238,914-parameter** reference-conditioned boundary residual module with OASIS/VAE frozen | Placed inner-boundary MAE improved only **0.71%**, versus the preregistered **5%** gate | **NO-GO; retained as negative ablation** |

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
- Version-matched local reference routing remains the current fixed-scene visual
  demo mechanism. The new 238,914-parameter reference-conditioned boundary
  Visual Coupler did **not** pass its independent Dev visual gate; it is
  published as a negative ablation rather than presented as a successful model.

## August 2026 detailed update

The curated August snapshot, including the real-engine break/place contract,
reference-conditioned routing result, two-stream locality control, and the H15
negative Coupler ablation, is indexed in:

- [August 2026 State Spine research snapshot](research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md)

The snapshot includes the precise evidence boundary, individual experiment
reports, and the distinction between PASS, partial evidence, and NO-GO results.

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
