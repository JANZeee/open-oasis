# H9-A result — real-engine break/place State Spine pilot

Status: `PASS_H9A_CAPTURE`
Scope: Dev-only semantics and capture gate. No OASIS inference or Visual Coupler training was run.

## Result

All four predeclared 280-tick episodes passed. The valid sequence produced one real Minecraft `block_destroyed` event at tick 160 and one `block_placed` event at tick 170. A deterministic State Spine replay from these events produced:

`present: true, inventory: 0, version: 2`

Its logical inventory trace was `0 → 1` at destruction and `1 → 0` at legal placement. The supporting pre-placement centre ray hit the physical stone anchor at `(8, -60, 16)` on its `up` face. This anchor is H9-A-only because the historical P4 target was intentionally suspended and had no valid adjacent placement face.

| Control | Engine events | Final State Spine `(present, inventory, version)` | Result |
|---|---:|---:|---|
| correct tool + place | destroy, place | `(true, 0, 2)` | pass |
| correct tool + no place | destroy | `(false, 1, 1)` | pass |
| correct tool + no inventory | destroy only | `(false, 1, 1)` | pass |
| wrong tool | none | `(true, 0, 0)` | pass |

Each session has a complete manifest, 280 ticks, at least 138 RGB samples, exact declared attack/use labels, final engine/Spine agreement, and 20 identical deterministic replays.

## Important boundary

Minecraft creative-mode stacks supplied the physical actuator for the valid placement; they were **not** used as State Spine inventory truth. State Spine derives the inventory only from the authoritative lifecycle event stream. This is a data/logic pilot, not evidence that frozen OASIS or the Visual Coupler can yet render placement correctly.

## Initial failure retained

Revision 1 correctly stopped before placement because `TARGET.below()` was air. The failed session remains listed under `superseded_attempts` in the H9-A plan. Revision 2 added one explicit, real support voxel only for this new Dev-only protocol; no historical scene, capture, checkpoint, or visual result was changed.

## Artifacts

- Machine-readable report: `outputs/state_spine_h9a_placement_pilot/report.json`
- Experiment plan and retained first failure: `outputs/state_spine_h9a_placement_pilot/plan.json`
- Real-engine contact sheet: `outputs/state_spine_h9a_placement_pilot/h9a_engine_contact.png`

## Next gate

H9-B may collect a small placement dataset only after this result. It must preserve the support-anchor declaration, include valid and counterfactual episodes, remain disjoint from sealed evaluation data, and not change OASIS or Visual Coupler weights during collection.
