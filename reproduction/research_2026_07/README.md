# July 2026 research extension

This directory is a curated evidence pack for work performed after the compact
fixed-f02 release. It is intentionally not presented as a second fully
reproducible benchmark: the large local OASIS caches, Minecraft RGB captures,
and training outputs needed by the exploratory studies are excluded from Git.

The fixed-f02 release remains the repository's reproducible public artifact.
The files here make the subsequent evidence, negative results, and next
research boundary inspectable without copying every transient output directory.

## Included evidence

| Item | Meaning |
|---|---|
| `evidence/complete_hud_demo.*` | Latest presentation-only complete fixed-scene HUD demo and contact sheet |
| `evidence/phase1_sparse_anchor_right_contact.png` | Independent-GT sparse-anchor comparison on the right trajectory |
| `evidence/phase2_factorial_right_contact.png` | Four-way State / Coupler / memory attribution under independent GT |
| `evidence/stage6c_spatial_geometry_control.png` | Spatial State-Spine blueprint versus matched collapsed-geometry control |
| `evidence/stage8a_projection_aligned_oracle.png` | Object-coordinate projection alignment audit using oracle corrections |
| `evidence/stage8b_recursive_predicted_no_go.png` | Failure of recursively transporting a model-predicted residual |
| `evidence/stage9a_canonical_anchor_no_go.png` | Boundary improvement but ROI-gate failure of canonical memory |
| `evidence/v7_multiscene_dev_no_go.png` | Six-Train / three-Dev Visual Coupler v7 selection result |

`reports/` contains the corresponding machine-readable JSON outputs. Read
[`../../docs/RESULTS_AND_LIMITATIONS.md`](../../docs/RESULTS_AND_LIMITATIONS.md)
before interpreting them: several files are Train-only oracle audits or
pre-registered NO-GO results, not deployable system results.

## Current interpretation

The evidence strengthens the fixed-scene claim in two ways: independent
Minecraft GT validates the f02 result on new camera paths, and factorized
ablations show that sparse local transport is the main visual mechanism while
the learned stack provides local cleanup. At the same time, cross-scene Dev
transfer and recursive learned residual memory did not pass. The project is
therefore best described as a state-authoritative, per-scene calibrated hybrid
system—not a generic 3D memory model.

The associated code and detailed worklogs live on the
[`release/state-spine-visual-coupler`](https://github.com/JANZeee/statespine-oasis/tree/release/state-spine-visual-coupler)
branch.
