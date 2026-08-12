# H12: independent reference/evaluation local-memory pilot

**Status:** raw-data pilot passed; fixed multi-anchor map routing result is a
strict locality **NO-GO** (details in
`STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md`).
**Reason:** H11-r4 establishes real-Minecraft State Spine break/place data,
but its first destroyed visual source (`t168`, eight ticks after break) still
contains particle residue. The fixed H11 noisy-map sampler therefore reached
only 1.924% Train ROI improvement and was closed without Dev/Test access.

## Objective

Test one new, bounded hypothesis before collecting a larger dataset:

> A clean, immutable, State-Spine version-selected multi-view reference bank
> from a separate Minecraft session can provide a better local background
> condition for frozen OASIS than the particle-contaminated same-session H11
> t168 anchor.

This is not learned 3D memory. It is a reference-conditioned, fixed-scene
local-memory pilot for small-overlap views.

## Fixed system boundary

- OASIS and VAE remain frozen.
- State Spine remains the only authority for camera, ray hit, target identity,
  lifecycle version, tool, event, and inventory ledger.
- Traditional HUD/hand/tool remain presentation only and do not feed OASIS.
- No traditional proxy block may be composited over the generated world.
- The first H12 sampler is the already implemented noise-matched local map;
  no Visual Coupler is trained in the pilot.
- Generated OASIS frames never enter the reference bank.
- H12 Test is not created or read in the pilot.

## Data design: two independent sessions per scene

For each scene contract, record two fresh world-reset sessions with the same
target placement and genuine `break -> place` interaction:

| Role | May be used for | Must not be used for |
| --- | --- | --- |
| `R` reference session | immutable RGB/latent anchor bank, State Spine/voxel metadata | evaluation RGB/metric target |
| `E` evaluation session | post-generation RGB/depth/mask scoring only | VAE encoding, reference selection, training, checkpoint choice |

The State Spine selects only `(scene_contract, object_id, lifecycle_version,
query_yaw_bin)` from `R`. It never inspects E RGB to choose a reference.

## First pilot scope

Start with **one** fixed grounded scene and its R/E session pair. Only after
its data-quality audit passes, capture two additional Train scene pairs and
one isolated Dev pair. This avoids turning an unvalidated collection
assumption into a large dataset.

### State timing

The target stays at the same ground location. Every actual break and place
uses the existing H11 State Spine contract:

- target is center-ray hit before break;
- material-matched tool is in the declared tool slot;
- `block_destroyed` happens exactly once; State Spine inventory `0 -> 1` and
  lifecycle `0 -> 1`;
- place uses only the top face of grass support with matching block/item slot;
- `block_placed` happens exactly once; inventory `1 -> 0` and lifecycle
  `1 -> 2`;
- voxel changes are exactly target `material -> air -> same material`.

Destroy occurs near tick 120 and place near tick 296. Each event is followed
by at least **48 ticks** of stationary settling before reference or evaluation
anchors are admitted.

### Camera poses

Reference session R anchors, per stable lifecycle version:

```text
{-12, -6, 0, +6, +12} degrees yaw from the center aim pose
```

Evaluation session E poses:

```text
{-9, -3, +3, +9} degrees yaw from the same center pose
```

Each pose has a 12--14 tick stationary hold, RGB at two-tick cadence, and a
sidecar at the hold midpoint. The camera smoothly moves between holds, so
evaluation retains real action-conditioned local motion. Evaluation poses do
not exactly coincide with reference poses; the nearest reference residual is
at most six degrees.

The first schedule is small-overlap only. Large off-screen revisit is not part
of H12.

## Required raw data and quality gates

Each R/E session must record RGB, exact pose/action, pre-interaction receipts,
slot/item, State Spine-compatible event evidence, and v0/v1/v2 voxel sidecars
at accepted holds. Surface-ray labels at hold midpoints are required where the
recorder supports them; full-frame depth is optional for the first pilot.

Before bank construction or any OASIS run, require:

1. 0 paused ticks and 0 RGB drops;
2. exact one-cell transition delta and version/inventory contract;
3. yaw within 0.25 degrees and position/pitch agreement at declared holds;
4. particle stability: two adjacent hold RGB frames have low analytic aperture
   change; particle frames are rejected;
5. R/E matched-pose alignment RGB MAE no worse than `8/255` and target mask
   IoU at least `0.90`;
6. proof that E RGB/depth/mask paths are absent from the bank, VAE cache, and
   checkpoint-selection inputs.

Any failed gate invalidates the pair and triggers one capture repair; it must
not be silently mixed into Train/Dev data.

## Locked first visual experiment

After a passing H12 data pair, run one predeclared reference-conditioned DDIM10
experiment with paired noise:

1. frozen OASIS, no bank;
2. transport/noisy map only;
3. Visual Coupler only, if a fresh under-1M module is later enabled;
4. transport plus Coupler.

The map uses nearest causal R anchor with matching lifecycle version,
pure-yaw warp, frozen VAE encoding, analytic local mask, and sidecar-surface
validity. E target RGB remains unseen until both outputs are generated. The
bank is read-only; no recursive latent/RGB writeback is allowed.

### Pass/stop rule

For the eventual isolated H12 Dev scene, both destroyed and placed conditions
must improve ROI MAE by at least 5% over **both** no-bank and transport-only,
while mean mask-outside paired change is at most `1/255` and State Spine
interaction/inventory/version correctness is exact. Failure stops visual
mechanism tuning under frozen OASIS. The fallback is then stated as a State
Spine interaction contract with a nonvisual frozen-OASIS control, not a
visually obedient world model.

## Immediate implementation sequence

1. Implement only H12 scripted timing/role metadata and validator; compile the
   Java recorder.
2. Run one R capture and one E capture for one scene.
3. Validate raw-data gates, clean post-event aperture stability, and R/E
   separation before encoding a VAE latent.
4. Only then construct the read-only bank and run the locked Train routing
   test. Otherwise repair collection, not the visual algorithm.

## 2026-08-10 execution record

The first fixed `p4_t00/right` R/E pair passed the raw-data gate.  Each session
has 480 ticks, zero paused ticks, no RGB drops, 239/238 RGB records, exact
single-cell `material -> air -> material` transitions, correct real-Minecraft
tool/ray receipts, and State Spine `inventory 0 -> 1 -> 0` / lifecycle
`0 -> 1 -> 2`.  The three post-event same-pose aperture-stability values are
all zero in this deterministic renderer; R/E centre frames have full-frame and
ROI MAE `0` with projected-mask IoU `1.0`.

The subsequent fixed 8-query map-only routing diagnostic improved local ROI
fidelity for both states, but failed the predeclared placed-state locality
criterion.  It is therefore retained as a useful mechanism result, not a
visual-method pass, and no strength/mask/anchor sweep follows it.
