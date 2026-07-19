# State Spine--Visual Coupler: Project Handoff Log

**Last updated:** 2026-07-16  
**Purpose:** single-file context for a new AI collaborator or future project session. Read this file before proposing experiments, changing code, or rewriting the paper.

## 1. One-sentence project definition

This project augments a **frozen OASIS generative game-world model** with a deterministic, parameter-free **State Spine** and a small **Visual Coupler** so that, in a deliberately narrow fixed-scene protocol, a generated Minecraft-style block can remain present after an off-screen revisit, be destroyed by a valid tool/crosshair interaction, increment inventory exactly once, and remain absent after a second revisit.

The project is **not** training a new complete world model and does **not** claim cross-scene, cross-material, multi-object, or general learned 3D memory.

## 2. Naming and terminology

| Current name | Earlier code/history name | Meaning |
|---|---|---|
| **State Spine** | `WorldBridge`, `world_bridge.py` | Deterministic authoritative state system. It owns interaction truth; it is not a neural renderer. |
| **Visual Coupler** | spatial/state adapter, `spatial_state_adapter.py` | Small learned state-conditioning path into frozen OASIS. |
| **Versioned local latent transport** | object memory transport | The inference-time mechanism that moves an intact/destroyed local latent reference according to State Spine projection. |
| **Traditional presentation layer** | `hybrid_renderer.py` | Renders hand, tool, crosshair, HUD, text, and inventory after OASIS world generation. These pixels never feed back into OASIS. |

Use the current names in paper text. Legacy code names are retained for compatibility.

## 3. Exact claim boundary

The allowed paper claim is:

> In a fixed scene with one target block, one tool, one inventory slot, and a finite camera trajectory, State Spine--Visual Coupler enables a frozen OASIS rollout to follow an authoritative object lifecycle: intact off-screen revisit, valid destruction, exact inventory update, and post-destruction non-resurrection.

The complete successful system includes **all** of the following:

1. frozen OASIS DiT and VAE;
2. deterministic State Spine;
3. trained Visual Coupler;
4. State Spine projection and center-ray interaction grounding;
5. version-matched intact/destroyed local latent references;
6. local latent object transport during visible trajectory segments;
7. reference corrector and adaptive scope; and
8. traditional HUD/hand/tool overlay for presentation only.

Do **not** say that the 161K-parameter Visual Coupler alone learned general persistent 3D memory. The persistence result also depends on fixed-scene references and deterministic latent transport.

## 4. Architecture and responsibility split

```text
Player action
    -> State Spine: camera, target proxy, ray hit, tool, damage, event,
       inventory, object version (authoritative truth)
    -> projected mask / state version
    -> Visual Coupler + version-matched local latent transport
    -> frozen OASIS + frozen VAE (generated world and interactive block)
    -> traditional presentation layer (hand/tool/crosshair/HUD only)
```

### State Spine

Maintains a 64-dimensional state contract. Important fields include target identity/material/presence, camera state, target projection, center-ray hit, selected tool, tool effectiveness, damage progress, destruction event count, inventory delta/slot, and monotonically increasing state version.

It deterministically enforces:

- only a centered valid interaction can damage the target;
- tool-dependent damage progression;
- one irreversible destruction event;
- one inventory increment;
- no State Spine resurrection after destruction.

### Visual Coupler and memory

- Main Visual Coupler: 160,593 learned parameters.
- Reference corrector: 433 learned parameters.
- Adaptive scope: 225 learned parameters.
- Combined learned addition: **161,251 parameters**.
- State Spine itself: **0 trainable parameters**.

The Coupler is zero-gated at initialization. Existing neutrality tests show zero gate / zero mask can preserve original OASIS latent and RGB outputs bitwise across an 8-frame window.

The current transport is a latent-space DDIM-$x_0$ reference operation, **not RGB compositing**. It is nevertheless an explicit external reference mechanism and must be described honestly.

## 5. Parameter accounting

| Component | Parameters | Final evaluation status |
|---|---:|---|
| OASIS DiT | 607,943,792 | frozen |
| VAE | 229,246,160 | frozen |
| Frozen generation stack total | 837,189,952 | frozen |
| Added learned modules | 161,251 | frozen during final evaluation |
| Added fraction | **0.0193%** | -- |

The correct interpretation is **parameter-efficient augmentation**, not that 0.0193% of parameters solve world consistency in general.

## 6. Validated evidence to date

### Earlier deterministic foundation

- Tiny voxel interaction dataset: 36 episodes, 1,152 frames, 18/9/9 train/validation/test split by scene.
- State Spine/WorldBridge replay: 1,116 transitions, zero voxel-state mismatch; minor damage-progress numerical deviation came from float16 storage.
- Tiny state probe: 6,074 parameters; it demonstrated the narrow state pipeline but does not establish complex physics generalization.
- State Adapter zero-gate integration: OASIS output, latent, and stream rollout remained bitwise identical before activation.

### Final fixed-scene protocol

- Fixed scene: `f02`.
- One dirt block, one tool, one inventory slot.
- 83 generated actions: intact turn-away/revisit, attack/destruction, destroyed turn-away/revisit.
- Canonical camera trajectory: approximately 83.6 degrees.
- Diffusion seeds: `2026071502`, `2026071503`, `2026071504`.
- All world visual metrics are recomputed from uniformly decoded H.264 world frames; traditional HUD/hand/tool pixels are excluded.

### Three-seed full-system result

| Metric | Result |
|---|---:|
| Intact object detection | 100% for all 3 seeds |
| Center error | 6.72 +/- 0.85 px |
| Intact ROI MAE | 25.96 +/- 0.05 |
| Destroyed ROI MAE | 14.50 +/- 2.03 |
| Post-destruction resurrection | 0% |
| Intact/destroyed A/B correct-state rate | 100% / 100% |
| Exact State Spine destruction + inventory + version correctness | 3/3 rollouts |
| Intact full-path ROI improvement vs same-seed endpoint recall | 49.6% mean |
| Destroyed full-path ROI improvement vs same-seed endpoint recall | 28.7% mean |
| Mean outside-path effect | 4.25 RGB levels |

Status: `PASS_FIXED_SCENE_MULTI_SEED`.

### Canonical-seed four-way ablation

| Condition | Intact detection | Center error | Intact ROI MAE | Destroyed ROI MAE | Inventory +1 |
|---|---:|---:|---:|---:|---|
| Original OASIS, no State Spine | 48.3% | 10.70 px | 46.30 | 24.54 | N/A |
| State Spine only, no visual coupling | 48.3% | 10.70 px | 46.30 | 24.54 | Pass |
| Visual Coupler + endpoint recall | 93.1% | 13.12 px | 45.06 | 21.64 | Pass |
| Full continuous object transport | 100% | 5.95 px | 25.95 | 17.32 | Pass |

Important interpretation:

- Original OASIS and State Spine-only share identical generated world pixels by construction. This is a **semantic-only control**, not a competitive visual baseline.
- Endpoint recall improves aligned endpoints but not the full trajectory.
- The endpoint-recall vs transport comparison is repeated over three seeds.
- The full four-way ablation is currently canonical-seed only. Never write that all four conditions were run over all three seeds.
- Original OASIS has 0% destroyed-state resurrection only because it often loses the intact target first; this is not successful memory.

## 7. Retained negative results and boundaries

### Boundary camera perturbation: NO-GO

Only camera action magnitude changes from 0.30 to 0.27, reducing total turn from roughly 83.6 degrees to 75.2 degrees. Weights, references, seed, and thresholds remain fixed.

- State loop and endpoints still pass.
- Relative to endpoint recall, full-path intact/destroyed ROI error still improves by 51.2% / 26.4%.
- Strict visual exit fails: State Spine reports target out of frustum, but residual intact target texture remains at the image edge.
- Status: `NO_GO_LARGE_ANGLE_PILOT`.

### Viewport-coverage gate: rejected

The experiment scaled transport strength by projected viewport coverage while continuing to inject the clipped local mask after center exit.

- Endpoint state remains correct.
- Edge residual component area worsens from 1,632 px to 6,949 px (4.26x).
- Interpretation: attenuating a clipped injection does not erase object appearance already carried by autoregressive context.
- This variant is not the default and did not trigger a new canonical regression.

These failures are valuable. They establish the current mechanism as **fixed-scene local latent transport**, not general 3D object memory.

## 8. Key files and outputs

### Core code

| File | Role |
|---|---|
| `world_bridge.py` | Legacy-named State Spine implementation. |
| `state_condition_adapter.py` | Global structured-state adapter interface. |
| `spatial_state_adapter.py` | Spatial/Visual Coupler architecture. |
| `oasis_engine.py` | OASIS inference, sliding context, cache, latent reference application. |
| `trajectory_memory.py` | Trajectory/object-memory utilities. |
| `hybrid_renderer.py` | Traditional presentation-only renderer. |
| `eval_visual_coupler_large_angle_closed_loop.py` | Main large-angle closed-loop evaluation; controlled by `OBJECT_MEMORY_TRANSPORT` and `DESTROYED_KEYFRAME_RECALL`. |
| `eval_visual_coupler_multiseed_ablation.py` | Produces multi-seed and ablation aggregation. |
| `make_official_oasis_large_angle_comparison.py` | Matched official-style baseline comparison. |

### Canonical evidence package

Read these first:

- `outputs/state_spine_visual_coupler_v1_20260716/README.md`
- `outputs/state_spine_visual_coupler_v1_20260716/manifest.json`
- `outputs/state_spine_visual_coupler_v1_20260716/reports/multiseed_ablation_summary.md`
- `outputs/state_spine_visual_coupler_v1_20260716/reports/multiseed_ablation_report.json`
- `outputs/state_spine_visual_coupler_v1_20260716/reports/boundary_cam0p27_transport_report.json`
- `outputs/state_spine_visual_coupler_v1_20260716/reports/experimental_coverage_gate_no_go.json`

Videos are in `outputs/state_spine_visual_coupler_v1_20260716/videos/`.

### Useful figure sources

- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/keyframe_vs_transport_contact.png`: strongest direct endpoint-recall vs transport qualitative comparison.
- `outputs/state_spine_visual_coupler_v1_20260716/images/ablation_4way_contact.png`: four-way ablation source; crop/re-layout before paper use.
- `outputs/visual_coupler_f02_large_angle_object_transport_pilot/{initial_world,intact_revisit_world,attack_3_world,destroyed_now_world,destroyed_revisit_world}.png`: source frames for a six-stage interaction figure.
- `outputs/state_spine_visual_coupler_v1_20260716/images/boundary_cam0p27_contact.png`: boundary-failure source; crop before paper use.
- `outputs/official_oasis_large_angle_matched_baseline/comparison_full_system_contact.png`: full-system demo/appendix source; not the central causal figure because it changes more than one system component.

## 9. Paper status as of 2026-07-16

Draft PDF reviewed: `/Users/jiangziyue/Downloads/wm.pdf`.

### What is already good

- Clear narrow claim in abstract, scope, discussion, and limitations.
- Related work acknowledges Dreamland and MultiGen; no false claim of first simulator--generator bridge.
- Three-seed table, four-way ablation table, parameter accounting, runtime qualification, and retained failure are included.
- Bibliography is now resolving correctly.

### Blocking items before any submission

1. Replace all red `[FILL]` placeholders in Coupler training and State Contract appendix.
2. Add real system architecture figure, main closed-loop figure, ablation figure, and boundary failure figure.
3. Define every metric exactly: ROI reference, detector thresholds, A/B decision rule, visible-frame counts, out-of-frustum criterion, and H.264 decoding procedure.
4. Make the method description explicitly distinguish learned Coupler from fixed-scene references/transport.
5. Fill the appendices or remove empty appendix headings/template tables.
6. Add hardware, dtype, warm-up, timing sample count, and whether VAE decoding is included for runtime claims.
7. Switch from generic `article` layout to the target conference template only after the content is complete.

### Recommended paper figure plan

1. **System overview:** State Spine -> projection/version -> Coupler/reference transport -> frozen OASIS -> presentation overlay.
2. **Closed-loop story:** intact -> out of view -> intact revisit -> attack -> destroyed -> destroyed revisit, annotated with authoritative state/inventory.
3. **Causal visual ablation:** endpoint recall vs continuous transport, plus four-way table.
4. **Boundary honesty figure:** canonical clean exit vs 75.2-degree edge residual vs rejected coverage gate.
5. **Appendix:** three-seed contact sheets and official-style comparison.

## 10. Next-step plan

### Priority 0: finish the paper evidence package

No new large-scale training is needed before this step.

1. Build the four paper figures listed above from the existing images/videos.
2. Audit the training logs and fill all missing implementation details.
3. Audit metric code and write exact definitions.
4. Add a component-accounting table: component, frozen/trainable, learned/reference-based, and responsibility.
5. Re-render the paper and remove all placeholders, empty pages, and debug-style figures.

### Priority 1: paper-safe interpretation audit

Search the manuscript for and remove/qualify any phrase resembling:

- “solves world consistency”;
- “general memory”;
- “Visual Coupler alone learned persistence”;
- “cross-scene generalization”;
- “faster than official OASIS”; or
- “first bridge between simulator and generator.”

Preferred framing:

> We present a parameter-efficient, state-authoritative augmentation of a frozen generative game world model for a fixed-scene persistent interaction loop.

### Priority 2: optional, bounded future experiments

Do not restart broad data collection merely to claim multi-scene generalization. The next optional experiment should be a preregistered **different-material stress test** with no post-hoc tuning. A failure is acceptable if reported as a generalization boundary. Do not use it to replace the canonical result.

### Priority 3: reproducibility cleanup

- Create one canonical evaluation command/config for the three seeds and one for the canonical ablation.
- Record exact checkpoints, package versions, hardware, and expected output hashes/metrics.
- Preserve the existing result package; do not overwrite it.
- The repository has a large dirty worktree. Treat all uncommitted files as user-owned. Do not reset, clean, or overwrite unrelated changes.

## 11. How a future AI should begin

1. Read this handoff file.
2. Read `outputs/state_spine_visual_coupler_v1_20260716/README.md` and `manifest.json`.
3. Inspect the latest paper draft and compare every numerical claim against the manifest.
4. Ask whether the current task is paper writing, figure production, code debugging, or a new experiment before changing code.
5. Preserve the narrow fixed-scene claim unless the user explicitly authorizes and validates a broader experiment.

