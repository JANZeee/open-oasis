# State Spine H11 — execution record and next plan

Date: 2026-08-10
Status: **r4 Phase B NO_GO — corrected reference-free short-rollout Coupler did not produce a meaningful Dev visual gain**

## Data-integrity update: r4 single-target capture

The first H11 capture revision is retained only as historical evidence.  Its
placement controller could process both a held vanilla-use key and an explicit
`useItemOn` call, yielding a second adjacent block after the intended target
placement.  Those r2 caches and their visual result are not used for any
current break/place conclusion.

Revision 3 removed the double-use path.  A single stone capture then exposed a
separate paused-client failure: creative-mode client prediction removed the
target locally, while the paused integrated server later reconciled it back.
Revision 4 therefore disables pause-on-lost-focus for the isolated recorder
profile, fail-closes before scripted actions when the client is paused, and
rejects any session containing a paused tick.

Accepted r4 source data now consist of six Train scenes and one isolated Dev
scene.  All seven pass the same checks: 320 ticks, 159 640x360 RGB frames, no
RGB drops, zero paused ticks, `block_destroyed@160`, `block_placed@230`, exact
tool/slot/ray receipts, State Spine inventory `0 -> 1 -> 0`, lifecycle
`0 -> 1 -> 2`, six stable anchors, and an exact one-cell sidecar delta at
`[8,-59,16]` for both destroy and place.  Train `p4_t00/t01` were captured
under r3 but independently satisfy every r4 output invariant, so they are
retained without unnecessary recollection.  H11 Test remains untouched.

Fresh split-isolated r4 caches were built at:

- `outputs/state_spine_h11_sequence_train_cache_r4` (30 sequences / 90 records);
- `outputs/state_spine_h11_sequence_dev_cache_r4` (5 sequences / 15 records).

They contain no reference transport and no Test input.  The old cache paths
remain preserved rather than overwritten.

## Scope and current decision

The project now separates two questions:

1. Near-term interaction MVP: real Minecraft ground target, deterministic
   intact → destroyed → placed state transition, exact inventory/lifecycle
   updates, and only small overlapping view changes.
2. Off-screen memory: a later, time-boxed research line. It is not a
   prerequisite for the break/place MVP.

This is the evidence-based choice:

- H10-B passed six real Minecraft ground break/place Train captures with
  destroy at tick 160, place at tick 170, grass visible after destruction, and
  exact final State Spine state: present=true, inventory=0, lifecycle=2.
- H10-F is a NO_GO only for a narrow reference-free hypothesis: a
  160,593-parameter Coupler trained from static cached records with single-step
  x0 supervision did not improve independent Dev RGB ROI error.
- H10 destroyed state is clean and static for only about ticks 164 and 166.
  It cannot support an honest 3--4 frame destroyed-state small-turn rollout.
- Earlier large-angle evidence showed frozen OASIS does not faithfully follow
  a 105-degree Java camera turn. More local Coupler tuning is not a credible
  direct repair for that base-model limitation.

## Completed in this session

### Additive placement authority contract: PASS

New isolated Python interfaces were created without changing the legacy
destruction-only WorldBridge or BridgeStateV1 semantics:

- world_bridge.py: StateSpineV2 and StateSpineV2Result;
- bridge_state_v2.py: explicit 72-D BridgeStateV2;
- test_state_spine_v2_placement.py: deterministic positive/negative checks;
- outputs/state_spine_v2_placement_contract/report.json: machine-readable
  result.

Completed result:

    PASS_STATE_SPINE_V2_PLACEMENT_CONTRACT
    break events: block_damaged, block_destroyed
    place events: tool_selected, block_placed
    final inventory: {}
    lifecycle: 0 -> 1 -> 2

The test proves that:

- break requires center-ray target hit and correct tool;
- break increments target inventory exactly once;
- place requires absent target, TARGET.below support, UP support face, allowed
  grass support material, selected target item, and State Spine inventory;
- successful place restores the same instance and decrements inventory once;
- wrong tool, ray miss, no inventory, wrong item, wrong support, side face,
  repeated use, and simultaneous attack/use are fail-closed;
- pre-mutation receipts are recorded;
- 20 canonical replays match exactly;
- BridgeStateV1 rejects the new placement event instead of silently
  reinterpreting it.

The minimum legacy regression set also passed:

    test_bridge_state_v1.py                        PASS
    test_tool_mapping.py                           PASS
    test_spatial_state_adapter.py                  PASS
    test_token_mixing_spatial_state_adapter.py     PASS
    test_latent_reference_visual_coupler.py        PASS

Existing zero-gate / zero-mask neutrality remains green, and the tested
production Coupler remains below one million parameters (160,594 parameters).

### H11 collection protocol

Prepared files:

- run_minecraft_pose_h11_ground_triplet_capture.py;
- H11 branch in ScenarioRunner.java;
- pre-interaction receipts plus sparse stable scene-voxel anchors in
  RecorderSession.java;
- opt-in Gradle anchor-tick property;
- anchor-tick forwarding in run_minecraft_pose_p9_real_abab.py.

H11 keeps H10 ground geometry but delays place to tick 230, so all three
lifecycle versions have stable, overlapping small-turn windows:

| State | Stable anchors | Camera path |
| --- | --- | --- |
| v0 intact | 24, 72 | 0 -> 12 deg -> 0 |
| v1 destroyed | 168, 208 | 0 -> 12 deg -> 0 |
| v2 placed | 240, 276 | 0 -> 12 deg -> 0 |

The normal Minecraft actions are fixed at destroy=160 and place=230. The
collector records a pre-action ray receipt because post-action ticks already
observe grass after destruction or the restored target after placement. It
also writes sparse sidecars named like scene_voxels_v001_t168.json at declared
stable frames.

## Phase A execution record

One pre-fix Train attempt is preserved but excluded from data and evaluation:
`session_20260810T011451.994Z` reached the engine at t230 but correctly failed
closed because H11 had not been included in H10's grass-ground and grounded
foot-Y branch. It has only 230 ticks / 114 RGB frames and no placement event.
The plan records it under `superseded_attempts`.

The minimal repair introduced `isGroundPlacement() = H10 || H11` only in the
arena-ground and player-foot-Y branches. `compileClientJava` passed after that
repair. The revision-2 collector then produced:

| Split | Episodes | Result |
| --- | ---: | --- |
| Train | 6 | `PASS_H11_TRAIN_CAPTURE` |
| Dev (unseen `p4_d01/right`) | 1 | `PASS_H11_DEV_CAPTURE` |
| Test | 0 | untouched / sealed |

All seven accepted sessions have 320 ticks, 159 RGB frames, no RGB drops, the
exact engine events `block_destroyed@160` and `block_placed@230`, six
versioned sidecar anchors, a 10--14 degree outward turn and a <=0.5 degree
return in each lifecycle state. The Train pool covers dirt / oak log / stone
in two natural layouts. The Train and Dev contact sheets visibly show target
-> grass-after-break -> restored target; this validates the real-Minecraft data
contract, not an OASIS output.

The Java recorder's v3 evidence schema is deliberately not interchangeable
with the 72-D State Spine V2 conditioning schema. The explicit conversion in
`state_spine_h11_replay.py` passed for all 6 Train sessions and the isolated
Dev session through `validate_state_spine_h11_replay.py`. It uses the recorded
slot state (tool slot 1, target block slot 2), expands a terminal raw destroy
event to `block_damaged + block_destroyed`, normalizes held attack ticks, and
applies the authoritative inventory +/- 1 ledger. Every accepted tick became a
finite 72-D float32 vector. This is a semantic contract test only; the final
empty inventory is a State Spine ledger result, not a claim about the
creative-mode client stack count.

The capture/semantic boundary is complete. H11 Test remains unread. The next
decision must be based on the Phase B visual result below, rather than more
uncontrolled Coupler tuning.

## Historical Phase B execution record: r2 reference-free Coupler NO_GO

The prior result below used the now-superseded r2 H11 placement cache.  It is
still useful as a diagnostic history, but it is **not** a valid placed-state
result and must not be cited as evidence about the repaired single-target
protocol.

The then-accepted H11 captures produced split-isolated sequence caches:

| Cache | Sequences / records | Contents |
| --- | ---: | --- |
| Train | 30 / 90 | 6 scenes x (intact turn, destroy, destroyed turn, place, placed turn), each 3 causal RGB steps |
| Dev | 5 / 15 | the same five sequences from isolated `p4_d01` |

The cache retains the true V2 state vector, controller camera action (rather
than the all-zero legacy `derived_action_25d`), analytic target/support masks,
and VAE target latents. It has no reference bank or OASIS-generated inputs.

The fixed visual experiment used a fresh 72-D v5 mask-aware Visual Coupler
(162,153 trainable parameters; less than 1M), with an explicit V2 visual
selector for material, presence, event, lifecycle visual state and placement
preconditions. OASIS and VAE were frozen. Each of 30 Train updates first
generated its preceding 0--2 frames with full DDIM10 and then replayed one
DDIM state with gradients; terminal destroy/place each received six updates.
Total train time was 101.75 s on MPS. No reference transport was enabled.

A one-update, one-Dev-sequence smoke passed after a report-only aggregation
bug was corrected in a new output directory. It verified full-DDIM10
neutrality. The formal 30-update run then evaluated all 15 Dev frames under
original OASIS, State Spine with gate zero, active Coupler, and active Coupler
with zero mask. Both required neutrality controls were exact over all 15
frames (RGB and latent bitwise equal).

The active-Coupler visual effect is not meaningful enough to claim:

| Dev terminal frame | Original ROI MAE | Active ROI MAE | Relative change | Outside ROI change |
| --- | ---: | ---: | ---: | ---: |
| destroy@160 | 0.0495906 | 0.0495638 | -0.054% | -0.00000037 |
| place@230 | 0.0706911 | 0.0705118 | -0.254% | +0.00000188 |

The contact sheet is visually near-indistinguishable between frozen OASIS and
the active Coupler. The prespecified rule required both terminal transitions
to improve and neither to worsen outside-mask RGB error; place violates the
outside criterion, and both ROI changes are far below a credible visual
effect size. Therefore this is `NO_GO_H11_SHORT_CAUSAL_COUPLER`, not evidence
that a reference-free local Coupler solved break/place rendering. Do not sweep
the same loss, gate, convolution width or update count as a response.

Machine-readable report and visual contact:

- `outputs/state_spine_h11_short_rollout_v1/report.json`;
- `outputs/state_spine_h11_short_rollout_v1/dev_full_ddim10_contact.png`.

## Phase B-r4 execution record: corrected Coupler-only diagnostic NO_GO

Using only the clean r4 cache, one final reference-free diagnostic was run.
It retained the same frozen OASIS/VAE boundary and 162,153-parameter v5
Visual Coupler, but repaired the interpretation defects in the historical
run:

1. The active untrained Coupler has a zero-initialized final output projection
   and gate `0.15`, so it is exactly neutral rather than a random residual
   perturbation.
2. Each of the 30 selected Train sequences is supervised once at both DDIM
   steps (`t=299`, `t=99`), giving 60 fixed updates rather than confounding
   task type with noise level.
3. RGB evaluation uses the analytic projected cube polygon rather than its
   enclosing bounding box.
4. Dev compares original OASIS, State Spine gate-zero, active untrained
   Coupler, trained Coupler, and trained Coupler with zero mask.  Test was not
   read.

The full 60-update run took 178.51 s on MPS.  OASIS and VAE received no
gradients; non-gate Coupler parameters changed; and all three required
neutrality controls were RGB/latent bitwise equal over all 15 Dev frames.

| Dev terminal | Train vs. original ROI reduction | Mask-outside change | Decision |
| --- | ---: | ---: | --- |
| destroy@160 | 0.099% | +0.00000099 | fail |
| place@230 | 0.150% | +0.00000586 | fail |

The preregistered pass rule was at least 5% ROI improvement at both terminals
against both original OASIS and the untrained active control, with no
outside-polygon degradation.  The active result is visually
near-indistinguishable from both controls.  This is therefore a firm,
narrow `NO_GO_H11_SHORT_CAUSAL_COUPLER`: a 162K reference-free local Coupler
does not visibly render the immediate destroy/place transition under this
fixed data and compute budget.  It does not imply that State Spine semantics,
the clean H11 data, or a reference-conditioned memory mechanism are invalid.

Machine-readable result and contact sheet:

- `outputs/state_spine_h11_short_rollout_v2_r4/report.json`;
- `outputs/state_spine_h11_short_rollout_v2_r4/dev_full_ddim10_contact.png`.

## Phase C execution record: causal noisy-map sampler NO_GO

The separate, zero-parameter visual-memory mechanism was implemented as a
new pre-forward DDIM condition, not as another clean-x0 reference
replacement. A read-only destroyed t168 RGB anchor was pure-yaw warped to
each causal t178/t180/t182 query, encoded by the frozen VAE, and inserted at
each DDIM step as noise-matched local data consistency. The mask was the
analytic tombstone aperture intersected with pure-yaw validity and an H11
v001 sidecar ray gate for mapped static surfaces. Coupler, WorldMem,
recursive writeback, adaptive scope, and the historical clean-x0 reference
were all off.

The fixed six-scene Train gate passed its sampler contracts: zero-map RGB and
latent outputs were bitwise identical in all 18 query frames, all masks stayed
below the local coverage cap, and mean mask-outside paired RGB change was
`0.00148137`, below `1/255`. It did not pass its visual effect threshold:
the mean ROI MAE improved from `0.0508402` to `0.0498620`, only a **1.924%**
reduction against the pre-registered 5% requirement. Fourteen of eighteen
queries improved, but the effect is weak and heterogeneous across scenes.

The correct outcome is `NO_GO_H11_NOISY_MAP_TRAIN_GATE`. H11 Dev and Test
were not opened for this mechanism, and there will be no strength/mask/noise
sweep. This excludes one very specific causal same-session noisy-map sampler;
it does not refute State Spine authority, the clean capture, or all future
reference-conditioned memory designs. Details and artifacts are recorded in
`research/STATE_SPINE_H11_NOISY_MAP_RESULT_2026-08-10.md`.

## Continuation plan

### Phase A — build and H11 Train/Dev capture (complete)

1. `compileClientJava` passed after the ground-geometry repair.
2. One repaired Train pilot passed.
3. The remaining five Train episodes and the isolated Dev episode passed all
   capture validation and the explicit V3->V2 conversion contract.
4. H11 Test remains untouched.

### Phase B — interaction-aware visual pilot (complete: r4 NO_GO)

Build a compact H11 cache retaining true v0/v1/v2 state, lifecycle version,
event, selected item, support validity, inventory, action, and 2--4 frame
causal sequences. Use Train-only supervision and Dev-only model selection.

Run one fixed-budget full-DDIM10 rollout pilot with:

1. frozen OASIS / Coupler disabled;
2. State Spine semantics with visual Coupler disabled;
3. fresh under-1M Visual Coupler, with no reference transport;
4. active Coupler with zero mask as the isolation control.

Report decoded RGB ROI error for destroyed and placed transitions, outside-mask
change, per-frame p95 error, and exact State Spine ledger correctness. Do not
use one-step x0 proxy metrics as the main result.

The corrected reference-free Coupler condition did not meet this criterion.
Do not continue local loss/gate/kernel/update-count tuning under this
hypothesis.

### Phase C — causal local noisy-map sampler (complete: Train NO_GO)

The single permitted zero-parameter sampler was implemented and evaluated on
the fixed six-scene Train gate. It did not reach the pre-registered visual
effect size, so Dev/Test remain closed and the mechanism is not to be tuned.
Any future memory attempt must be a new data/protocol decision: separately
captured clean reference/evaluation trajectories with multiple causal anchors,
rather than a continuation of this sampler's strength, mask, or noise settings.

## Claims permitted today

Permitted:

- synthetic deterministic State Spine break/place authority;
- previous H10 real-engine ground break/place capture;
- clean r4 real-Minecraft H11 Train/Dev capture with grounded intact ->
  destroyed -> placed transitions, small-overlap turn evidence, and explicit
  raw-engine -> State Spine conditioning conversion;
- a rigorous negative result for the r4 reference-free, 162K Coupler-only
  full-DDIM10 diagnostic.

Not permitted:

- H11 reference-free visual training improvement;
- new OASIS visual break/place result;
- off-screen revisit persistence after placement;
- general multi-object, cross-scene, or learned 3D memory.
