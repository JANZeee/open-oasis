# State Spine–Visual Coupler: August 2026 Research Snapshot

**Published:** 2026-08-12<br>
**Repository branch:** `release/state-spine-visual-coupler`<br>
**Snapshot status:** interaction contract PASS; fixed-scene visual routing
demonstrated; H15 learned boundary repair NO-GO.

This index is the curated August update for the `release/state-spine-visual-coupler`
research-history branch. It separates what is verified, what is visually useful
only under fixed reference conditions, and what was deliberately closed as a
negative result.

## Current scope

The system is a fixed-scene, single-target-block prototype.

- **State Spine** is the deterministic authority for camera/ray conditions,
  target existence, interaction validity, inventory ledger, event sequence, and
  lifecycle version.
- **Visual Coupler** is a sub-million-parameter optional module for frozen
  OASIS/VAE visual conditioning.
- Traditional rendering may draw HUD, crosshair, hand, tool, and exact inventory
  text only at presentation time. It never writes to OASIS context or draws a
  proxy target block.

It is not a general Minecraft simulator, a general 3D memory system, a
cross-scene result, or real-time deployment claim.

## What progressed in August

| Stage | Result | What it establishes |
| --- | --- | --- |
| H9-A | PASS | Real-engine centre-ray break/place contract, wrong-tool and invalid-placement controls, and replayable inventory/version state. |
| H10-B | PASS | Six Train-only grounded grass scenes across dirt, oak log, and stone; `destroy → grass → place` data have aligned voxel versions. |
| H11 | NO-GO | A strictly local, zero-parameter noisy-map sampler was neutral and safe but did not meet its 5% Train visual gate. |
| H12 | Partial / strict NO-GO | Clean, world-reset R/E reference routing gave strong fixed-scene ROI signals (destroyed 11.24%, placed 31.84%) but placed-state locality exceeded the strict bound. |
| H13-A | Partial / strict NO-GO | Two-stream DDIM outside locking restored latent locality and preserved ROI gains, but placed inner-boundary quality missed the fixed ring gate. |
| H15 | NO-GO | A 238,914-parameter reference-conditioned boundary-residual Coupler was safe and local, but its placed inner-boundary improvement was only 0.71%, below the preregistered 5% gate. |

### Quantitative summary

| Evidence | Result | Interpretation |
| --- | ---: | --- |
| State Spine lifecycle | `0 → 1 → 2` | Initial/absent/re-placed object versions are deterministic and replayable. |
| State Spine inventory | `0 → 1 → 0` | Destruction increments exactly once; placement consumes exactly once. |
| H12 destroyed ROI reduction | **11.24%** | Correct-version local references provide a useful fixed-scene visual signal. |
| H12 placed ROI reduction | **31.84%** | Re-placed state is visually recoverable under the fixed reference route. |
| H12 placed outside change | `0.00466` | Exceeds `1/255`; H12 does not satisfy strict locality. |
| H15 placed ROI reduction | **2.11%** | Small positive learned change over expanded-map control. |
| H15 placed inner-boundary reduction | **0.71%** | Below the preregistered **5%** gate; no persuasive boundary repair. |

![H15 quantitative result](../docs/figures/h15_boundary_result_summary.svg)

## Current visual presentation

The most readable current visual artifact is a short fixed-scene H12
break/place presentation:

- [Video](../media/h12_break_place_demo.mp4)
- [Contact sheet](../docs/figures/august_h12_break_place_contact.png)

It shows target present, State Spine-gated destruction with inventory `+1`, a
small pose change with the target absent, placement with inventory `-1`, and a
small pose change with the target present again. The world frames are frozen
OASIS outputs under version-matched local noisy-map conditioning. This is not a
continuous autoregressive rollout and does not use the H15 Coupler.

## Reproducibility entry points

| Purpose | Key files |
| --- | --- |
| State semantics | `world_bridge.py`, `bridge_state_v2.py`, `state_spine_h11_replay.py`, `test_state_spine_v2_placement.py` |
| Minecraft capture | `minecraft_recorder_mod/`, `run_minecraft_pose_h9a_placement_pilot.py`, `run_minecraft_pose_h10_ground_placement_train.py`, `run_minecraft_pose_h11_ground_triplet_capture.py`, `run_minecraft_pose_h12_reference_eval_pilot.py`, `run_minecraft_pose_h15_boundary_residual_capture.py` |
| Versioned map / locality studies | `run_state_spine_h11_noisy_map_sampler.py`, `run_state_spine_h12_multianchor_map_routing.py`, `run_state_spine_h13_twostream_outside_lock.py`, `test_noisy_map_reference.py`, `test_noisy_map_outside_lock.py` |
| H15 negative ablation | `train_state_spine_h15_reference_boundary.py`, `run_state_spine_h15_reference_boundary_dev.py`, `score_state_spine_h15_reference_boundary_dev.py`, `test_h15_reference_visual_coupler_queue.py` |

Raw Minecraft sessions, RGB frames, VAE caches, OASIS weights, checkpoints, and
generated output grids are intentionally excluded from Git. Every result report
names its local machine-readable artifact path and its information boundary.

## Result reports

- [H9-A real-engine placement pilot](STATE_SPINE_H9A_PLACEMENT_PILOT_RESULT_2026-08-09.md)
- [H10-B Train-only grounded capture](STATE_SPINE_H10_GROUND_PLACEMENT_TRAIN_RESULT_2026-08-09.md)
- [H11 causal noisy-map diagnostic](STATE_SPINE_H11_NOISY_MAP_RESULT_2026-08-10.md)
- [H12 multi-anchor R/E routing](STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md)
- [H13-A two-stream outside lock](STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md)
- [H15 reference-conditioned boundary Coupler](STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md)

## Interpretation

The strongest supported conclusion is deliberately narrow:

> In a fixed scene with one grounded target block, State Spine can verify
> break/place semantics, inventory and lifecycle transitions independently of
> the frozen generator; version-matched local references can condition fixed
> OASIS endpoint images toward the selected state.

The available evidence does **not** show that the small Visual Coupler has
independently learned general de-occlusion, persistent off-screen memory,
cross-scene object control, or natural continuous first-person rollout.
