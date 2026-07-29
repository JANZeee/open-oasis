# StateSpine-OASIS — research history branch

This branch preserves the active research implementation and detailed worklogs
through July 2026. It contains the fixed-scene State Spine–Visual Coupler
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

## Entry points and status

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
