# H10-B result — Train-only grounded break/place capture

Status: `PASS_H10B_TRAIN_CAPTURE`
Split: six Train-only scenes; Dev/Test were not accessed.

## Dataset form

Each episode presents a real Minecraft target **on visible grass** from a
standing, downward first-person view.  The target is broken at tick 160,
exposing grass; normal Minecraft placement at tick 170 clicks the grass top
face and restores the same cell.  The pool contains two dirt targets, two oak
logs and two stone targets across the existing compact natural-grove and
natural-ridge contexts.

## Capture result

All six valid correct-tool episodes passed:

| Check | Result |
| --- | --- |
| Engine lifecycle | `destroy@160 → place@170` in 6/6 episodes |
| State Spine final state | `(present=true, inventory=0, version=2)` in 6/6 |
| Pre-break centre hit | target block in 6/6 |
| Pre-place centre hit | grass support top face in 6/6 |
| RGB/tick integrity | 280 ticks, at least 138 RGB frames, complete manifest in 6/6 |
| Versioned geometry | exactly `v000/v001/v002` voxel sidecars in 6/6 |
| Model use during capture | none — OASIS, VAE and Visual Coupler were not called |

Manual contact-sheet review shows all materials are visibly grounded; the
destroyed window exposes grass rather than the air/stone-anchor geometry used
by H9.  This validates the requested data **presentation** and state contract.
It does not validate generated reconstruction quality.

## Artifacts

- Plan: `outputs/state_spine_h10_ground_placement_train/plan.json`
- Machine-readable report: `outputs/state_spine_h10_ground_placement_train/report.json`
- Contact sheet: `outputs/state_spine_h10_ground_placement_train/h10b_engine_contact.png`
- Collector: `run_minecraft_pose_h10_ground_placement_train.py`

## Next scientific decision

Run a read-only H10 data-readiness audit before training.  It must measure the
destroyed target ROI's static voxel coverage and RGB/state alignment, then
compare coverage against H9-C's `0.623` mean.  If the grounded grass surface
does not materially improve coverage, stop and collect aligned ray-depth;
do not begin another Visual Coupler tuning sweep.
