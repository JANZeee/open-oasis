# 2026-07-29 Stage 5I--5L boundary, texture and geometry worklog

## Outcome first

The continuation produced a real visual improvement for isolated targets and a
clear stopping diagnosis for the remaining multi-scene failure.

- Stage 5I reduced the residual boundary error by **9.49%** while preserving
  the successful Stage-5H texture fill, but missed the locked 15% gate.
- Automatic texture retrieval progressed from **2/6** valid scenes with one
  full window (Stage 5J) to **4/6** with local patches (Stage 5K).
- Structure-guided local retrieval (Stage 5L) reduced destroyed ROI MAE by
  **38.74%, 46.25%, 53.53% and 31.51%** on t00, t01, t04 and t05.
- It did not solve the low-wall/stripe scenes: t02 improved only **0.64%**, and
  t03 worsened **55.62%** by constructing a false opening in the wall.

The correct conclusion is not to increase training steps or relax thresholds.
The remaining failure needs an authoritative spatial description of the first
surviving surface behind the destroyed target.

## Fixed boundaries

All experiments in this log used only the existing six-scene Train pool.

- OASIS: frozen;
- VAE: frozen;
- v7 Visual Coupler: frozen, 237,378 parameters, gate unchanged;
- additional learned parameters in Stage 5I--5L: zero;
- Dev: not used for tuning;
- sealed Test: not accessed;
- no traditional RGB patch was pasted into a reported world output.

Stage 5I optimized a bounded per-sample latent only as an oracle. Stages 5J--5L
were target-construction audits and did not invoke an optimizer over model
weights.

## Stage 5I: ring-local boundary compensation

The first stage exactly reproduced Stage 5H. A second correction was confined
to 64 latent cells in a two-token ring, with maximum delta 1.0.

| metric | Stage 5H reproduction | Stage 5I | effect |
|---|---:|---:|---:|
| boundary target MAE | 2.0992 | 1.9000 | +9.49% |
| ROI target MAE | 1.0158 | 1.0174 | +0.0016 worse |
| gap change from Sparse | 1.4937 | 1.3852 | improved |
| outside change from Sparse | 0.4422 | 0.4482 | bounded |
| texture TV | 2.1989 | 2.2872 | 104.0% retained |

The visual seam weakened, but a faint vertical trace and sky haze remained.
Status: `NO_GO_V8_STAGE5I_RING_BOUNDARY_COMPENSATION` because the only failed
gate was boundary improvement below 15%.

## Stage 5J: whole-window source retrieval

The fixed +280 offset used by Stage 5H was replaced by a deterministic search
over disjoint same-height windows. Cleanliness, texture variation and boundary
compatibility were locked before execution.

Only t00 and t04 had a valid source; t00 selected +200. The other scenes failed
because their candidate windows contained blocks, had mismatched texture
frequency, or crossed a different scene structure. Status:
`NO_GO_V8_STAGE5J_TEXTURE_SOURCE_AUDIT`.

This rules out treating the Stage-5H fixed window as a scalable source rule.

## Stage 5K: overlapping local texture patches

The source unit was reduced to overlapping 40 x 40 patches with 20-pixel
stride. Candidate patches came from the same vertical position, outside a
20-pixel guard band, and were rejected when more than 5% of their pixels were
robust-row colour outliers.

Coverage improved to 4/6 scenes. t02 lacked a valid patch at some heights. t05
retained only 61.62% of the context texture score. More importantly, visual
review showed that t03 passed the numerical texture gate while creating an
incorrect sky opening in the striped wall. Therefore the row-median semantic
assumption is invalid even where the texture metric passes.

Status: `NO_GO_V8_STAGE5K_PATCH_TEXTURE_AUDIT`.

## Stage 5L: structure-guided texture retrieval

To avoid the row-median assumption, a Telea inpaint of the Sparse OASIS ROI was
used only as a structural guide. Final target pixels still came from
same-height OASIS texture patches. Destroyed Minecraft RGB was loaded only
after construction for Train diagnostic scoring.

| scene | Sparse destroyed ROI MAE | target MAE | improvement | result |
|---|---:|---:|---:|---|
| t00 open | 12.1839 | 7.4638 | +38.74% | PASS |
| t01 isolated | 14.2449 | 7.6559 | +46.25% | PASS |
| t02 low wall | 16.8040 | 16.6959 | +0.64% | FAIL |
| t03 stripe wall | 15.6147 | 24.2997 | -55.62% | FAIL |
| t04 open | 16.1982 | 7.5271 | +53.53% | PASS |
| t05 isolated | 11.8498 | 8.1156 | +31.51% | PASS |

All scenes had complete source coverage, finite targets, exact outside-edit
neutrality and acceptable texture-variation ratios. Failure was semantic, not
numerical instability: a 2D guide cannot infer a fully occluded wall surface.

Status: `NO_GO_V8_STAGE5L_STRUCTURE_GUIDED_TEXTURE_AUDIT` (4/6, gate 5/6).

## Data and interface audit

The original recorder rows contain a 5 x 7 x 7 local voxel grid, camera pose,
center-hit depth and paired RGB. However:

1. `BridgeStateV1` compresses that grid into six global histogram values;
2. the v7 Visual Coupler intentionally uses object state and pose, not voxel
   histogram fields;
3. the recorded grid is centred near the player. In t03 it spans world z=8--14,
   while the target is at z=16 and the striped wall is at z=20, so the required
   target-to-background geometry is absent from the cached spatial input;
4. the locked Minecraft scene blueprint confirms that low-wall and stripe
   layouts place real voxels behind the target, whereas open/side-pillar scenes
   leave the central background empty.

This explains the exact success/failure split of Stage 5L.

## Decision and next entry point

Stop tuning 2D source offsets, patch sizes, inpaint radii, loss weights or
training duration. They cannot supply hidden geometry.

The next experiment should add a **separate geometry projection side channel**
without changing the historical 64-D `BridgeStateV1` contract:

1. minimally re-record Train frames with a target-centred voxel crop covering
   the target and at least four blocks behind it, or expose the same data from
   State Spine's authoritative world map;
2. raycast that crop to a 9 x 16 or 18 x 32 map containing first-surviving
   block class, relative depth and visibility after target deletion;
3. feed this map through a zero-initialized, zero-gated small convolutional
   branch in Visual Coupler;
4. train against existing paired destroyed Train RGB/decoder-aware deltas with
   OASIS and VAE frozen;
5. first require t00, t02 and t03 to improve under one fixed budget, then expand
   to all six Train scenes; keep Dev/Test sealed until that mechanism passes.

This is a core algorithm/data change, not more experiment infrastructure. It
directly answers the discovered failure: whether the target reveals empty
environment, a low wall or a striped wall.

## Primary artifacts

- `outputs/visual_coupler_v8_stage5i_ring_boundary_compensation/report.json`
- `outputs/visual_coupler_v8_stage5i_ring_boundary_compensation/ring_boundary_compensation_contact.png`
- `outputs/visual_coupler_v8_stage5j_texture_source_audit/report.json`
- `outputs/visual_coupler_v8_stage5k_patch_texture_audit/patch_texture_target_contact.png`
- `outputs/visual_coupler_v8_stage5l_structure_guided_texture_audit/structure_guided_texture_contact.png`
- `outputs/visual_coupler_v8_stage5i_5l_summary.json`
