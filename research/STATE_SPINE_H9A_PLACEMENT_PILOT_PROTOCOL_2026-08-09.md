# H9-A — State Spine placement and capture pilot

Status: `IN_PROGRESS`
Scope: Dev-only real-Minecraft semantic/capture validation. No OASIS inference, Visual Coupler training, checkpoint selection, or sealed-test access.

## Question

Can the existing authoritative target identity survive a legal real-engine lifecycle:

`intact → correctly broken → absent → legally re-placed at the same voxel → present → revisit`?

This is only a prerequisite for a later placement-data collection route. It makes no visual-generation claim.

## Fixed setting

- Existing passing P4 Dev scene: `p4_d00`, natural-grove geometry, target `minecraft:stone` at `(8, -59, 16)`.
- The target coordinate stays fixed. A placement is accepted only when the centre ray reaches the top face of `TARGET.below()` and normal Minecraft `useItemOn` restores `TARGET`.
- The game runs in the isolated recorder world. Creative-mode stacks are a physical actuator only; State Spine inventory begins at zero and is replayed only from target lifecycle events.
- The recorder remains the engine-observation layer. State Spine is the logic truth used in acceptance.

## Four controls

| Scenario | Expected engine events | Final Spine `(present, inventory, version)` |
|---|---|---|
| `correct_tool_break_place` | destroy tick 160; place tick 170 | `(true, 0, 2)` |
| `correct_tool_break_no_place` | destroy only | `(false, 1, 1)` |
| `correct_tool_break_no_inventory` | destroy only; recorded use must not place | `(false, 1, 1)` |
| `wrong_tool_attack_no_place` | none | `(true, 0, 0)` |

Every capture runs the existing 280-tick `A0 → B1 → A1 → interaction → B2 → A2` trajectory. The last return is a physical-state revisit check, not an OASIS memory evaluation.

## Acceptance gate

For every pilot episode:

1. Recorder manifest is complete; 280 ticks and at least 138 RGB samples exist.
2. Recorded attack/use ticks exactly match the declared scenario.
3. The pre-placement tick confirms the true centre ray hit on `TARGET.below()` with `UP` face.
4. Engine lifecycle events and final target presence equal the declared State Spine replay.
5. Twenty deterministic replays produce identical state traces.

If the valid scenario cannot produce a real `block_placed` event or a control mutates the target, stop data expansion and repair the State Spine/recorder boundary first.
