# StateSpine-OASIS — research history branch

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
  loop `empty → place → destroy`: centre-ray receipts, tool/slot conditions,
  lifecycle version `0 → 1 → 2`, and the State Spine inventory ledger
  `0 → 1 → 0` are all replayable from capture records.
- Version-matched local reference routing remains the current fixed-scene visual
  demo mechanism. The new 238,914-parameter reference-conditioned boundary
  Visual Coupler did **not** pass its independent Dev visual gate; it is
  published as a negative ablation rather than presented as a successful model.

## August 2026 update

The curated August snapshot, including the real-engine break/place contract,
reference-conditioned routing result, two-stream locality control, and the H15
negative Coupler ablation, is indexed in:

- [August 2026 State Spine research snapshot](research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md)

<p align="center">
  <img src="docs/figures/august_h12_break_place_contact.png" alt="H12 fixed-scene break/place HUD contact sheet" width="900" />
</p>

This is a **fixed-scene, reference-conditioned** break/place presentation. Its
traditional HUD is presentation-only; the target block is never drawn by a
traditional proxy. See the [short H12 video](media/h12_break_place_demo.mp4) and
the snapshot for the precise evidence boundary and known visual limitations.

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
