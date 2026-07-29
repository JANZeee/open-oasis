# State Spine--Visual Coupler: Project Handoff Log

**Last updated:** 2026-07-28
**Purpose:** single-file context for a new AI collaborator or future project session. Read this file before proposing experiments, changing code, or rewriting the paper.

**Current research-maturation plan:** `research/RESEARCH_MATURATION_PLAN_2026-07-22.md`. This plan records the independent-evaluation repair, removal of time-aligned test-reference oracle, lifecycle-versioned spatial-memory hypothesis, experiment matrix, GO/NO-GO gates, and publication positioning agreed after reviewing `wm (5).pdf` and July 2026 world-model work.

**MPS cloud-compute note:** `research/MPS_CLOUD_RENTAL_2026-07-23.md`. It records current Apple Silicon rental options, time-sensitive pricing, MPS limitations, and the decision to benchmark a 64GB M4 Pro only when multi-trajectory training/evaluation justifies it.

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

### Existing-weight six-condition attribution (2026-07-23)

No new weights were trained. The canonical fixed-`f02`, seed-`2026071502`, 83-frame protocol now includes Full, Coupler only, Transport only, No corrector, No adaptive scope, and No lifecycle invalidation.

| Condition | Enabled learned parameters | Intact detection | Intact ROI MAE | Destroyed ROI MAE | Destroyed A/B | Resurrection |
|---|---:|---:|---:|---:|---:|---:|
| Full | 161,251 | 100% | 25.95 | 17.32 | 100% | 0% |
| Coupler only | 160,593 | 41.38% | 52.64 | 31.27 | 100% | 0%* |
| Transport only | 658 | 100% | 25.64 | 16.34 | 100% | 0%* |
| No corrector | 160,818 | 100% | 25.95 | 22.92 | 100% | 0% |
| No adaptive scope | 161,026 | 100% | 25.95 | 15.75 | 100% | 0% |
| No lifecycle invalidation | 161,251 | 100% | 25.95 | 64.60 | 3.45% | 96.55% |

\* Coupler-only loses the intact object before destruction, so zero measured resurrection is not successful memory. Transport-only retains the corrector and adaptive scope (658 learned parameters); manual frame review finds transient block-like destroyed-state artifacts that the fixed color detector misses.

All six conditions preserve exact State Spine results: one destruction, one inventory increment, and final state version 79. The key causal result is that deliberately transporting stale intact memory after authoritative destruction produces resurrection in 28 of 29 destroyed visible frames. This supports lifecycle/version invalidation for the explicit transport path. It does **not** mean all state-aware mechanisms were disabled: State Spine conditioning and the existing state-aware WorldMem remain active.

Do not overstate this result. Full and no-lifecycle are separate MPS rollouts rather than bitwise-paired execution; pre-intervention visual variation is small (intact-state direct ROI change mean 0.51) relative to the post-destruction effect (destroyed-state mean 56.80). Metrics are still same-source, reference-conditioned diagnostics on one scene/seed/trajectory. Full uses a time-aligned reference bank and remains an oracle-like upper bound.

Status: `KEY_ABLATION_COMPLETE_INDEPENDENT_VISUAL_EVAL_PENDING`.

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

### Key attribution package (2026-07-23)

- `outputs/visual_coupler_f02_key_ablation_20260723/summary.md`
- `outputs/visual_coupler_f02_key_ablation_20260723/report.json`
- `outputs/visual_coupler_f02_key_ablation_20260723/preregistration.json`
- `outputs/visual_coupler_f02_key_ablation_20260723/attribution_6way_blinded.mp4`
- `docs/2026-07-23-key-ablation-worklog.md`

The six-way video is blinded-format material only. The review form is unfilled, so no independent blind human study has been completed.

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

## 12. Independent Test GT and unseen-trajectory result (2026-07-24)

Phase 0 independent scoring has been executed with fixed existing weights.

- New scoring-only Minecraft counterfactual GT: `outputs/minecraft_independent_test_gt_v1/`.
- New OASIS trajectory: 20 turn frames × action 0.29 (about 85.1°), replacing the prior canonical 19 × 0.30 path for this test only.
- Original preregistered result: `NO_GO_PHASE0_INDEPENDENT_GT`, solely because the 3-tick GT cadence produced 5.505° maximum pose mismatch versus the locked 5° gate. Keep this failure visible.
- Post-hoc dense confirmation: `outputs/visual_coupler_independent_test_gt_dense_confirm_v1/`; same generated videos, weights, metrics, and thresholds, with GT RGB cadence changed to 1 tick.
- Dense result: `PASS_PHASE0_INDEPENDENT_GT`; maximum pose mismatch 2.545°.
- Full vs reference baseline: intact ROI MAE -41.38%, destroyed ROI MAE -21.58%, intact correct-state +54.55 pp, destroyed resurrection 0% in both, and outside MAE improved rather than worsened.
- The same full source rollout remains `NO_GO_LARGE_ANGLE_PILOT` under the older same-source internal metric because `outside_path_effect = 5.990 > 5.0`. Keep both results: the old metric is direct deviation from an internal baseline output; the independent metric is absolute error to separately rendered GT.
- All State Spine outcomes remained exact and existing neutrality/sub-million tests passed.

Read `docs/2026-07-24-independent-test-gt-unseen-trajectory-worklog.md` and both output `summary.md` files before quoting the result.

Do not overclaim: the Test GT is independent of generation/reference input, but it is the same f02 scene and dirt target; the mask is a counterfactual RGB-difference mask rather than a native instance mask; both generated conditions still use time-aligned f02 references. Phase 1 is therefore to remove the test-trajectory oracle, not to collect broad new scenes.

## 13. Phase 1 sparse calibration anchor (2026-07-24)

Phase 1 removed the time-aligned test-trajectory bank and compared two non-oracle conditions with fixed weights:

- `online_identity`: initial intact memory plus the model's own `destroyed_now` latent;
- `sparse_calibration`: the same system, replacing the destroyed-state source with one frontal per-scene calibration anchor.

Aggregate status: `PASS_GATE1_CONFIRMATORY`. On +105° / −117° trajectories, independent destroyed ROI MAE improved 48.98% / 43.92% and boundary MAE improved 31.20% / 28.29%; intact changed by less than 0.04%; outside MAE increased only 0.42 / 0.25. State Spine was exact in all four runs and time-aligned/background reference frames were zero.

Retain all negative evidence: the first off-center protocol smoke produced no destruction; the original left evaluation is NO-GO on pose sampling; its dense-GT confirmation passed only after a retained failed capture triplet and one allowed retry. Source rollouts also remain NO-GO under older same-source checks, which answer different questions.

Primary files:

- `outputs/visual_coupler_phase1_sparse_anchor_v1/summary.md`
- `outputs/visual_coupler_phase1_sparse_anchor_v1/report.json`
- `docs/2026-07-24-phase1-sparse-calibration-anchor-worklog.md`

Current defensible claim: one trajectory-independent destroyed-state calibration anchor improves fixed-scene state-conditioned de-occlusion over online-only memory on two opposite trajectories. It is still per-scene calibrated, visually imperfect, and not general 3D memory.

## 14. Phase 2 independent-GT factorial attribution (2026-07-24)

The preregistered 2×2 memory/Coupler attribution is complete on the same two
opposite Phase-1 trajectories. No new weights were trained and no time-aligned
test-trajectory references were used.

| condition | learned params | right destroyed ROI MAE | left destroyed ROI MAE |
|---|---:|---:|---:|
| State only | 0 | 29.20 | 45.26 |
| Coupler only | 160,593 | 35.03 | 40.86 |
| Sparse memory only | 0 | 13.47 | 20.74 |
| Complete | 161,251 | **11.93** | **17.91** |

Sparse memory supplies the dominant 53.88% / 54.18% ROI improvement. Complete
then improves over zero-parameter Sparse-memory-only by another 11.43% /
13.66% in ROI and 13.78% / 19.02% at the ROI boundary, with +2.51 / +1.06
mask-outside MAE. Complete obtains 100% destroyed correct-state and zero
measured resurrection on both trajectories; all eight State Spine runs remain
exact.

Interpret this as a smaller **conditional learned visual-stack contribution**,
not proof that the core Coupler independently learns persistence. Complete also
enables the 433-parameter corrector and 225-parameter adaptive scope, while
Coupler-only is inconsistent and does not close the loop. Manual review finds
that Sparse-memory-only restores the scene but leaves a thin left-trajectory
vertical remnant that Complete visibly cleans.

Status: `PASS_GATE2_FACTORIAL_ATTRIBUTION`. Read:

- `outputs/visual_coupler_phase2_factorial_v1/summary.md`;
- `outputs/visual_coupler_phase2_factorial_v1/report.json`;
- `docs/2026-07-24-phase2-factorial-attribution-worklog.md`.

The result remains one `f02` scene, one dirt object, one seed, and two camera
trajectories. The next high-value experiment is a preregistered second
micro-scene using the same per-scene sparse-anchor protocol, not more
fixed-`f02` Coupler tuning.

## 15. Phase 3 second-micro-scene result (2026-07-24)

The preregistered second-micro-scene pilot used formal-holdout `f05`, a stone
target, the same seed, a +105° fully-out-of-view turn, and one frontal
destroyed-state calibration anchor. No weights were trained or selected on
f05, and no time-aligned trajectory reference was used.

State Spine transferred correctly: both Sparse-memory-only and Complete
destroyed the stone exactly once, ended with inventory `{"3": 1}`, preserved
version correctness, and measured zero resurrection. Visual cleanup did not
transfer. Complete (161,251 frozen learned visual parameters) was 4.65% worse
than zero-learned-parameter Sparse-memory-only in destroyed ROI MAE and 6.54%
worse at the boundary. Manual review shows a wider horizontal de-occlusion
blur in Complete. The maximum nearest-pose match was also 6.74°, above the
predeclared 5° gate.

Status: `NO_GO_PHASE3_SECOND_MICROSCENE_PILOT`.

This rejects the hypothesis that the current f02-fitted learned visual stack
provides a transferable one-anchor cleanup gain. Do not tune f05-specific
weights, gates, or thresholds. Keep the fixed-f02 positive claim and report f05
as a cross-scene boundary. Any future transfer claim requires a new
multi-micro-scene train/calibration/test design with a sealed test scene.

Read:

- `docs/2026-07-24-phase3-second-microscene-preregistration.md`;
- `docs/2026-07-24-phase3-second-microscene-worklog.md`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/report.json`;
- `outputs/visual_coupler_phase3_second_microscene_f05_v1/summary.md`.

## 16. Multi-scene v7 Stage 1 lock (2026-07-25)

Stage 1 is complete and machine-validated. No new data was collected, no
training occurred, and no proposed Test RGB or latent exists.

The next study is no longer allowed to tune the f02 corrector/scope. Its single
hypothesis is a Geometry-Bounded Scene-Conditioned Visual Coupler v7 that
jointly reads current OASIS scene tokens, State Spine lifecycle/pose features
and one sparse per-scene anchor. Its residual is exactly zero outside the
projected object mask plus one latent-token ring. OASIS/VAE remain frozen and
the learned budget remains below one million parameters.

The new dataset assignment was locked before collection: 6 Train, 3 Dev and 3
sealed Test micro-scenes, balanced across dirt, stone and oak log. Test data
may receive structural file/schedule checks after collection, but no RGB
visualization or VAE encoding, including the calibration anchor, is allowed
before checkpoint and evaluator lock.

The one-scene Stage-2 capture validation on `v7_t00` passed on 2026-07-28.
Batch collection may now proceed only under the locked split and collection
contract. Model training remains premature until the required captured scenes
pass structural validation.

Canonical files:

- `research/PHASE1_GEOMETRY_SCENE_COUPLER_PROTOCOL_2026-07-25.md`;
- `research/phase1_data_lineage_audit_v1.json`;
- `research/phase1_multiscene_split_v1.json`;
- `research/phase1_protocol_validation_v1.json`;
- `docs/2026-07-25-stage1-protocol-and-lineage-worklog.md`.

## 17. Multi-scene v7 Stage 2 capture pilot (2026-07-28)

Status: `PASS_STAGE2_V7_T00_CAPTURE_PILOT`.

The collector now executes the intended two-turn causal sequence on one
Train-role scene:

```text
intact → fully out → centered intact revisit → gated event
→ fully out → offset state-conditioned revisit
```

`v7_t00` contains right/left trajectories and correct-tool, wrong-tool and
no-attack branches, plus one separate frontal destroyed calibration episode.
All seven episodes recorded without RGB drops. Camera/player paths are exactly
matched within each counterfactual triplet. Correct-tool attacks destroy once
at tick 160; wrong-tool and no-attack controls never destroy.

Both paired target masks are nonempty and bounded. Across 16 stable frames,
right/left mask fractions are 3.9826%/3.9896% and temporal IoU is 1.0. Manual
review confirms two complete exits, intact return before the event, and
destroyed versus intact separation on the final offset revisit.

Retain the first failed attempt: server-only tool assignment left the client
snapshot at `minecraft:air`. The accepted attempt was fully recollected after
client tool synchronization; no captured metadata was patched.

Primary files:

- `outputs/minecraft_collection_v7_stage2_v7_t00/report.json`;
- `outputs/minecraft_collection_v7_stage2_v7_t00/plan.json`;
- `outputs/minecraft_collection_v7_stage2_v7_t00/v7_t00_real_minecraft_paired_pilot.mp4`;
- `docs/2026-07-28-stage2-v7-t00-capture-pilot-worklog.md`.

This is a capture-contract result, not evidence that v7 improves OASIS. The
next valid action is controlled expansion to the remaining locked scenes,
followed by structural validation before any main training.

## 18. Multi-scene v7 Stage 3A Train collection (2026-07-28)

Status: `PASS_STAGE3A_V7_TRAIN_COLLECTION`.

The remaining five locked Train scenes now pass the same real-Minecraft
counterfactual capture contract as `v7_t00`. Stage 3A contains 35 episodes,
9,900 ticks and 4,915 RGB frames with zero drops. Correct tools (shovel for
dirt, pickaxe for stone, axe for oak log) destroy exactly once; wrong-tool and
no-attack branches never destroy. All stable correct-vs-no-attack masks are
bounded and have temporal IoU 1.0.

Retain both negative records. The initial `v7_t01` attempt failed before
session creation because lateral target geometry was not included in teleport
yaw. The first `v7_t02` report failed a voxel-center angle proxy even though
the recorded center ray hit the visible target face throughout the intact
revisit. The validator now requires that direct authoritative hit instead;
thresholds and data were unchanged.

Read:

- `outputs/minecraft_collection_v7_stage3_train/report.json`;
- `outputs/minecraft_collection_v7_stage3_train/visual_summary.json`;
- `docs/2026-07-28-stage3a-v7-train-collection-worklog.md`.

All six locked Train scenes are now eligible for Train-only preprocessing and
latent-cache construction. Do not describe this as a Visual Coupler transfer
result: no OASIS/VAE encoding or v7 training has occurred. Dev remains unused
until a runnable training configuration exists; sealed Test remains
inaccessible until checkpoint and evaluator lock.

## 19. Virtual-review synthesis and next decision (2026-07-28)

The latest virtual reviews correctly identify the old paper's main weaknesses:
same-source fixed-`f02` visual evidence, transport-dominated persistence,
insufficiently independent metrics, missing external baselines and
underspecified warp/injection timing. They do not include the later
independent-GT result, factorial attribution, retained `f05` negative transfer
or the locked 6/3/3 v7 scene split.

The next action remains Train-only latent-cache construction followed by the
allowed eight-update v7 smoke run. Before main training, write the exact
temporal order, warp/interpolation/clipping rule, DDIM coefficient schedule,
reference lifetime, information-availability rule and visibility contract.
Do not start a parameter-capacity sweep, multi-object work or Test access.

Read:

- `docs/2026-07-28-virtual-review-synthesis-and-next-decision.md`.

## 20. Multi-scene v7 Stage 3B cache and smoke (2026-07-28)

Status: `PASS_V7_TRAIN_CACHE` and `PASS_V7_SMOKE`.

The exact v7 implementation/training contract was locked before preprocessing.
The `GeometryBoundedSceneConditionedVisualCoupler` contains 237,378 parameters
and reads current OASIS tokens, one aligned version-selected reference, visible
scene context, State Spine fields and six pose features. Its final
hard-support multiplication prevents learned writes outside the object
projection plus one token ring.

The cache uses only `v7_t00`–`v7_t05`: 192 paired timepoints, 384 records and
48 nominal four-frame sequences. It contains no Dev/Test path and no
time-aligned evaluation-trajectory reference bank.

The one permitted eight-update smoke completed with all finite positive
gradients, frozen OASIS/VAE, strict checkpoint round-trip and bitwise zero-gate
and zero-mask neutrality. Mean Train-only ROI RGB MAE changed from 15.3502 to
15.3535 (+0.0213%), with no visible before/after difference. Therefore the
result proves only that the pipeline is runnable; it does not demonstrate
learned cross-scene improvement.

The temporal loss was exactly zero because its cached adjacent endpoint frames
are static duplicates. Do not describe it as an active training contribution.
Before the 384-update main run, either supply genuinely changing Train-only
visible-pose sequences under the same geometry contract or explicitly retain
the term as inactive. Do not tune model capacity and do not access sealed Test.

Read:

- `research/VISUAL_COUPLER_V7_METHOD_CONTRACT_2026-07-28.md`;
- `outputs/visual_coupler_v7_train_cache/report.json`;
- `outputs/visual_coupler_v7_smoke/report.json`;
- `docs/2026-07-28-stage3b-v7-cache-and-smoke-worklog.md`.

## 21. Multi-scene v7 Stage 3C dynamic temporal cache and main run (2026-07-28)

Status: `PASS_V7_TEMPORAL_CACHE` and `PASS_V7_MAIN_TRAIN`.

Existing Train recordings were sufficient; no new Minecraft capture was
needed. Ticks 268/270/272/274 supply real changing-view pairs across all six
Train scenes and both directions. The accepted temporal cache has 96 records,
24 state-specific four-frame groups, nonzero adjacent RGB/latent deltas and
bounded masks. It does not index Dev/Test.

The main run uses a corrected teacher-forced pose-conditioned temporal
objective. Each adjacent view has its own prompt and DDIM10 context, the
teacher is detached at t=99, and the temporal weight is applied once. Do not
call this action-conditioned or causal rollout learning:
`derived_action_25d` remains zero for the scripted camera movement.

A freshly initialized 237,378-parameter v7 completed all 384 updates with
frozen OASIS/VAE and stable MPS memory. Four strict candidates at updates
96/192/288/384 are retained without selection. Mean weighted and temporal
losses declined across the four 96-update blocks. The final Train-only static
probe improves average ROI RGB MAE by 5.52%, but destroyed-only improvement is
only 2.18%; this diagnostic cannot establish temporal stability or Dev
transfer.

All core integrity gates pass: finite losses/gradients, no clipping, strict
checkpoint hashes and reload, bitwise zero-gate/zero-mask neutrality, and
Train-only indexing.

Read:

- `research/VISUAL_COUPLER_V7_TEMPORAL_AMENDMENT_2026-07-28.md`;
- `outputs/visual_coupler_v7_temporal_cache/report.json`;
- `outputs/visual_coupler_v7_main_train/report.json`;
- `docs/2026-07-28-stage3c-v7-dynamic-temporal-and-main-train-worklog.md`.

Next: collect and structurally validate the three locked Dev scenes
`v7_d00`–`v7_d02`, then evaluate the four fixed candidates using one locked
evaluator and no optimizer updates. Do not open sealed Test before Dev selects
a checkpoint and the evaluation contract is locked.

## 22. Multi-scene v7 Stage 4 Dev selection (2026-07-28)

The three locked Dev scenes were collected successfully: 21 episodes, 5,940
ticks, 2,949 RGB frames and zero drops. The Dev cache contains 240 records and
120 paired views.

The information boundary was repaired before evaluation. State Spine
projection masks are model inputs; held-out paired-RGB silhouettes are scoring
regions only. Destroyed scoring frames are not encoded as references, and the
evaluator does not construct a time-aligned reference bank.

All four fixed candidates were compared with sparse-memory-only under the
preregistered DDIM10 evaluator. None passed:

- u096: destroyed ROI -0.13%, boundary -0.83%;
- u192: destroyed ROI -0.59%, boundary -2.47%;
- u288: destroyed ROI -0.98%, boundary +1.50%;
- u384: destroyed ROI -0.77%, boundary +1.93%.

Positive is improvement. u384 improves dynamic-delta error by 4.02% and intact
ROI by about 7.15%, but the destroyed ROI remains worse than the disabled-v7
baseline. Visual review shows persistent translucent de-occlusion residue.

Status: `NO_GO_V7_DEV`.

All candidates remain bitwise neutral under zero gate or zero mask, satisfy the
237,378-parameter limit and do not pollute the outside-support region. This
isolates the problem to missing destroyed-background reconstruction ability,
not state direction, localization or safety.

No checkpoint was selected, no attribution run was triggered and sealed Test
remains unopened. Do not add training steps or tune on these Dev scenes. The
next valid algorithm study must be separately locked and change one meaningful
mechanism, preferably direct local de-occlusion residual prediction after
sparse transport using neighbouring frozen OASIS scene tokens. The current Dev
results may not become training targets.

Primary records:

- `research/VISUAL_COUPLER_V7_DEV_SELECTION_CONTRACT_2026-07-28.md`;
- `outputs/minecraft_collection_v7_stage4_dev/report.json`;
- `outputs/visual_coupler_v7_dev_cache/report.json`;
- `outputs/visual_coupler_v7_dev_selection/report.json`;
- `docs/2026-07-28-stage4-v7-dev-collection-and-selection-worklog.md`.

## 23. v8 Stage 5A de-occlusion feasibility (2026-07-29)

Status: `NO_GO_V8_STAGE5A_FEASIBILITY`.

The existing Dev failure is not geometry-dominant under the locked diagnostic:
projection-IoU/sparse-ROI Pearson correlation is -0.3544 and the
dynamic/stable sparse-ROI ratio is 1.0891. Projection affects u384 gains but
does not explain the stable-view residue.

The 24-view Train-only target-latent oracle improves destroyed ROI by 30.15%
with only +0.0613 outside-support MAE. It nevertheless worsens the 40-pixel
boundary by 4.90%, and only 2/6 scenes improve both ROI and boundary. Even the
full target-latent VAE round-trip has worse boundary MAE than sparse memory.

This identifies the local-latent transition/VAE receptive field as the next
bottleneck. The planned learned residual smoke was skipped exactly as
preregistered. No optimizer update or Test access occurred.

Next valid experiment: one separately locked Train-only feathered-support
oracle using the same 24 samples and metrics. It must improve both ROI and
boundary before implementing a learned v8 residual head.

Primary records:

- `research/VISUAL_COUPLER_V8_STAGE5A_DEOCCLUSION_FEASIBILITY_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5a_feasibility/report.json`;
- `docs/2026-07-29-stage5a-v8-deocclusion-feasibility-worklog.md`.

## 24. v8 Stage 5B feathered-support oracle (2026-07-29)

Status: `NO_GO_V8_STAGE5B_FEATHERED_ORACLE`.

The fixed two-cell feather retains 97.79% of the Stage-5A hard oracle's ROI
gain and improves ROI by 29.49% versus Sparse. It reduces Hard's boundary
penalty substantially, but boundary MAE remains 0.85% worse than Sparse and
the locked scene gate fails. Outside-support change remains negligible at
+0.0276 RGB levels.

Hard-support metrics reproduce Stage 5A exactly. OASIS/VAE were frozen, the v7
gate was zero, and no optimization, Dev or Test access occurred.

Do not tune another feather radius or train the residual head. The next valid
diagnostic is a separately locked Train-only decoder-aware local-latent
optimization through the frozen VAE, testing whether any bounded latent can
jointly improve ROI and boundary.

Primary records:

- `research/VISUAL_COUPLER_V8_STAGE5B_FEATHERED_SUPPORT_ORACLE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5b_feathered_oracle/report.json`;
- `docs/2026-07-29-stage5b-v8-feathered-support-oracle-worklog.md`.

## 25. v8 Stage 5C decoder-aware latent oracle (2026-07-29)

Status: `PASS_V8_STAGE5C_DECODER_ORACLE`.

The per-sample frozen-decoder oracle passes every locked gate on 24 Train-only
destroyed views: ROI improves 80.27%, boundary improves 66.44%, outside changes
only +0.0870, and all six scenes improve both target regions. This overturns
the narrow hypothesis that the frozen VAE cannot represent a clean local
de-occlusion; the VAE encoder target latent was the inadequate assumption.

The result is non-deployable and target-RGB-conditioned. No learned-module,
transfer or persistence claim follows from it. Test remained sealed.

Primary records:

- `research/VISUAL_COUPLER_V8_STAGE5C_DECODER_AWARE_LATENT_ORACLE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json`;
- `docs/2026-07-29-stage5c-v8-decoder-aware-oracle-worklog.md`.

## 26. v8 Stage 5D residual-head smoke (2026-07-29)

Status: `NO_GO_V8_STAGE5D_RESIDUAL_HEAD_SMOKE`.

The 5,777-parameter head overfits one Train pair and recovers 59.76% ROI and
51.76% boundary improvement versus Sparse. Its outside-support worsening is
+1.3378, exceeding the preregistered +1.0 gate; all other checks pass. The
combined learned-module count is 243,155 and zero gate/mask remain bitwise
neutral.

Do not scale or retune this exact RGB-loss head. A future Stage 5E must be
separately locked and should test oracle-delta distillation, not another loss
weight or support-radius tweak. Dev and sealed Test remain out of scope.

Primary records:

- `research/VISUAL_COUPLER_V8_STAGE5D_RESIDUAL_HEAD_SMOKE_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5d_residual_head_smoke/report.json`;
- `docs/2026-07-29-stage5d-v8-residual-head-smoke-worklog.md`.

## 27. v8 Stage 5E oracle-delta distillation (2026-07-29)

Status: `PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION` under the preregistered
one-pair gate.

The same 5,777-parameter head that failed Stage 5D succeeds when trained to
imitate the reproduced Stage-5C latent delta: ROI +81.61%, boundary +63.33%,
outside +0.1791, and delta cosine similarity 0.9034. This supports an
optimization-target diagnosis rather than a raw-capacity diagnosis.

Visual audit prevents immediate scaling. The current ROI/boundary/outside
partition omits 16,558 pixels inside declared support (34.50% of support).
That gap contains the visible rectangular patch, and Stage 5E gap MAE 10.3258
is worse than Sparse 9.3280. The oracle itself is worse at 12.4600.

Next: lock a full-support decoder-aware oracle before any multi-sample
distillation. Dev and sealed Test remain inaccessible.

Primary records:

- `research/VISUAL_COUPLER_V8_STAGE5E_ORACLE_DELTA_DISTILLATION_2026-07-29.md`;
- `outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/report.json`;
- `docs/2026-07-29-stage5e-v8-oracle-delta-distillation-worklog.md`.

## 28. v8 Stage 5F/5G visual naturalness diagnostics (2026-07-29)

Stage 5F exhaustively constrained the previously omitted support interior and
passed every numerical smoke gate, but visual review still found a large
rectangular brightness/texture patch. Its 24-sample formal run was cancelled.

Stage 5G fitted a bounded RGB affine map from Minecraft GT to the current OASIS
context. It reduces context-band mismatch by 53.94% and passes all numerical
gates without losing destroyed-state A/B correctness. Visual review shows a
substantially weaker color step but persistent smooth rectangular texture and
a faint vertical trace. It is therefore also visual `NO_GO`.

Support texture total variation remains 2.1910 versus Sparse 3.5342. Do not
scale or distill these oracles. The next valid mechanism must explicitly model
context texture continuity with patches or frozen features. Dev/Test remain
untouched.

Primary record:

- `docs/2026-07-29-stage5f-5g-visual-naturalness-worklog.md`.

## 29. v8 Stage 5H context texture oracle (2026-07-29)

Status: `NO_GO_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE`, with the strongest visual
naturalness improvement in the Stage-5 series.

The fixed-offset current-OASIS texture target restores 77.48% of target texture
variation, removes the large smooth rectangle and copies no neighbouring
block. ROI improves 86.86% and full support 33.00%. Boundary improves only
5.78% (2.228 to 2.099 MAE), failing the locked 30% gate; a faint vertical seam
and sky haze remain.

Do not scale or retune Stage 5H. Retain its texture-fill mechanism and next test
one ring-local boundary-compensation oracle. Dev/Test remain untouched.

Primary record:

- `docs/2026-07-29-stage5h-context-texture-oracle-worklog.md`.

## 30. v8 Stage 5I--5L: 2D texture limit and geometry requirement (2026-07-29)

Stage 5I's ring correction reduces the remaining boundary error 9.49% without
damaging ROI texture, but fails its locked 15% gate. Source retrieval across
six Train scenes then shows a consistent progression: one whole window works
on 2/6 scenes; local or structure-guided patches work on 4/6.

Stage 5L is the strongest automatic RGB diagnostic: t00/t01/t04/t05 destroyed
ROI MAE improves 31.51%--53.53%. It fails t02/t03 because both contain a real
wall behind the destroyed target; t03 produces a visibly false opening and
worsens ROI MAE 55.62%.

This is not a capacity or training-duration diagnosis. The 64-D state stores
only voxel histograms, v7 excludes them from its active visual fields, and the
recorded player-centred voxel crop does not cover target-to-wall depth. Stop
all 2D texture retuning. Next add a separate zero-gated target-centred geometry
projection map from authoritative State Spine voxels. Keep the old 64-D state
contract intact, recollect only the minimum Train geometry coverage, and first
test t00/t02/t03 under one fixed budget. Dev/Test remain sealed.

Primary record:

- `docs/2026-07-29-stage5i-5l-boundary-texture-and-geometry-worklog.md`.

## 31. v8 Stage 5M--5O: geometry attribution and supervision target (2026-07-29)

Stage 5M shows strong multi-sample delta learnability on held Train tick 318:
the geometry head improves ROI 47.50% and boundary 42.29%. The matched
no-geometry head is essentially equal; geometry adds only 0.85% wall ROI gain,
below the locked 5%. Reject the compact geometry attribution and do not use the
checkpoint as a final visual result because both paths inherit the Stage-5C
rectangle.

GT-guided whole-patch retrieval reaches 5/6 scenes but shifts t03 stripe phase.
Frequency separation fixes that failure: low-frequency harmonized GT preserves
structure while OASIS high-frequency residuals restore texture. All scenes
improve and t03 reaches +18.24%; visual review finds correct stripe order and
no large smooth target rectangle. The locked 30% raw-GT ROI gate passes only
2/6, so the result remains numeric `NO_GO` and was not trained.

Before continuing, lock an independent structure-plus-style metric or obtain
independent OASIS-style destroyed supervision. Never lower the Stage-5O gate
after observation. Dev/Test remain sealed.

Primary record:

- `docs/2026-07-29-stage5m-5o-geometry-and-supervision-worklog.md`.

## 32. v8 Stage 5P--5X: aligned OASIS teacher breakthrough (2026-07-29)

The Stage-5O target passes an independent structure/style audit on 5/6 unused
Train tick318 scenes, but direct frozen-VAE RGB optimization still fails the
t03 stripe boundary. A fixed Sobel loss only trades t03 edge improvement for
t00 boundary regression.

The successful change is supervision, not a new checkpoint. Same-noise frozen
OASIS rollouts from paired destroyed Train RGB produce aligned OASIS-style
teachers. Alignment and bounded local transport pass 12/12; expansion over six
scenes, two directions and six ticks passes 72/72. Mean local-oracle teacher
ROI/boundary gains are 98.21%/90.39%, outside change is 0.155, and t03 stripe
phase is visually preserved. These teachers are Train-only and prohibited at
inference.

The unchanged 5,777-parameter head remains insufficient. Sixty training pairs
yield 89.28% Train MSE reduction and 57.47% tick318 ROI gain, but only 0.12%
mean boundary gain; t03 fails strongly. No Stage-5U/5X checkpoint is accepted.

The next one-variable experiment should keep Stage-5W data, target, loss,
budget and tick318 evaluation fixed, while increasing only the local head's
spatial receptive field with a still-submillion multi-scale/dilated design.
Do not add more identical data or losses first. OASIS/VAE/v7 stayed frozen;
Dev/Test remained sealed.

Primary record:

- `docs/2026-07-29-stage5p-5x-aligned-teacher-worklog.md`.
