"""Deterministic positive/negative contract checks for State Spine v2.

This is deliberately synthetic: it checks the authority boundary before H11
training code consumes any real Minecraft capture.  It never calls OASIS/VAE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bridge_state import BridgeStateV1
from bridge_state_v2 import BridgeStateV2, FIELD_INDEX_V2, schema_manifest_v2
from voxel_schema import KEY_IDX
from world_bridge import StateSpineV2


ROOT = Path(__file__).resolve().parent
TARGET = (1, 4, 4)
SUPPORT = (0, 4, 4)
TARGET_BLOCK = 2  # dirt; canonical correct tool is shovel.
TARGET_INSTANCE = 100


def action(*keys: str) -> np.ndarray:
    value = np.zeros(25, dtype=np.float32)
    for key in keys:
        value[KEY_IDX[key]] = 1.0
    return value


def make_bridge(*, support_block=1, hotbar_items=None) -> StateSpineV2:
    voxels = np.zeros((4, 9, 9), dtype=np.uint8)
    instances = np.zeros_like(voxels, dtype=np.uint16)
    voxels[TARGET] = TARGET_BLOCK
    voxels[SUPPORT] = support_block
    instances[TARGET] = TARGET_INSTANCE
    instances[SUPPORT] = 1
    # This exact downward ray first enters TARGET.  Once TARGET is destroyed,
    # it enters SUPPORT through its UP face, matching the real H10 placement
    # precondition rather than accepting a screen-space proxy.
    camera = np.array([0.5, 3.0, 0.5, 0.0, -26.565, 70.0], np.float32)
    return StateSpineV2(
        voxels, instances, camera, selected_tool=1, target_index=TARGET,
        selected_hotbar_slot=4, target_instance_id=TARGET_INSTANCE,
        placement_hotbar_slot=1, hotbar_item_by_slot=hotbar_items,
        allowed_support_block_ids=(1,), break_gain=1.0)


def expect_error(fn) -> bool:
    try:
        fn()
    except (TypeError, ValueError):
        return True
    return False


def canonical_trace() -> dict:
    bridge = make_bridge()
    initial = bridge.step(action())
    initial_vector = BridgeStateV2.from_transition(bridge.snapshot(), initial).pack()
    assert initial_vector[FIELD_INDEX_V2["object_visual_intact"]] == 1
    assert initial_vector[FIELD_INDEX_V2["placement_item_matches_target"]] == 0

    destroyed = bridge.step(action("attack"))
    destroyed_snapshot = bridge.snapshot()
    assert [event.kind for event in destroyed.events] == ["block_damaged", "block_destroyed"]
    assert destroyed_snapshot["engine_physical_present"] is False
    assert destroyed_snapshot["object_lifecycle_version"] == 1
    assert destroyed_snapshot["inventory"] == {TARGET_BLOCK: 1}
    assert destroyed.interaction_receipt["accepted"] is True
    assert destroyed.interaction_receipt["pre_center_hit"]["index_yzx"] == TARGET
    assert destroyed.interaction_receipt["pre_center_hit"]["instance_id"] == TARGET_INSTANCE
    assert destroyed_snapshot["placement_support_valid"] is True
    destroyed_vector = BridgeStateV2.from_transition(destroyed_snapshot, destroyed).pack()
    assert destroyed_vector[FIELD_INDEX_V2["event_block_destroyed"]] == 1
    assert destroyed_vector[FIELD_INDEX_V2["object_visual_destroyed"]] == 1

    placed = bridge.step(action("hotbar.1", "use"))
    placed_snapshot = bridge.snapshot()
    assert [event.kind for event in placed.events] == ["tool_selected", "block_placed"]
    assert placed.events[-1].amount == -1.0
    assert placed_snapshot["engine_physical_present"] is True
    assert placed_snapshot["inventory"] == {}
    assert placed_snapshot["object_lifecycle_version"] == 2
    assert placed.interaction_receipt["accepted"] is True
    assert placed.interaction_receipt["pre_center_hit"]["index_yzx"] == SUPPORT
    assert placed.interaction_receipt["pre_center_hit"]["face"] == "UP"
    placed_vector = BridgeStateV2.from_transition(placed_snapshot, placed).pack()
    assert placed_vector[FIELD_INDEX_V2["event_block_placed"]] == 1
    assert placed_vector[FIELD_INDEX_V2["object_visual_placed"]] == 1
    assert placed_vector[FIELD_INDEX_V2["placement_item_matches_target"]] == 1

    settled = bridge.step(action())
    settled_vector = BridgeStateV2.from_transition(bridge.snapshot(), settled).pack()
    assert settled_vector[FIELD_INDEX_V2["event_block_placed"]] == 0
    assert settled_vector[FIELD_INDEX_V2["object_visual_placed"]] == 1
    assert bridge.snapshot()["target_projection"]["visible"] is True
    return {
        "events": [
            [event.kind for event in destroyed.events],
            [event.kind for event in placed.events],
        ],
        "inventory": dict(bridge.inventory),
        "object_lifecycle_version": bridge.object_lifecycle_version,
        "engine_transition_revision": bridge.engine_transition_revision,
        "snapshot_revision": bridge.state_version,
    }


def main() -> None:
    trace = canonical_trace()
    deterministic = [canonical_trace() for _ in range(20)]
    assert len({json.dumps(row, sort_keys=True) for row in deterministic}) == 1

    wrong_tool = make_bridge()
    rejected = wrong_tool.step(action("hotbar.6", "attack"))  # canonical pickaxe on dirt.
    assert wrong_tool.target_present and wrong_tool.break_progress == 0
    assert wrong_tool.inventory == {} and wrong_tool.object_lifecycle_version == 0
    assert rejected.rejection_reason == "attack_requires_target_center_hit_and_correct_tool"

    miss = make_bridge()
    miss.camera[3] = 45.0
    rejected = miss.step(action("attack"))
    assert miss.target_present and miss.inventory == {}
    assert rejected.rejection_reason == "attack_requires_target_center_hit_and_correct_tool"

    no_inventory = make_bridge()
    no_inventory.step(action("attack"))
    no_inventory.inventory.clear()
    rejected = no_inventory.step(action("hotbar.1", "use"))
    assert not no_inventory.target_present and no_inventory.object_lifecycle_version == 1
    assert rejected.rejection_reason == "place_requires_support_top_face_selected_slot_and_inventory"

    wrong_item = make_bridge(hotbar_items={1: TARGET_BLOCK, 2: 3})
    wrong_item.step(action("attack"))
    rejected = wrong_item.step(action("hotbar.2", "use"))
    assert not wrong_item.target_present and wrong_item.inventory == {TARGET_BLOCK: 1}
    assert rejected.rejection_reason == "place_requires_support_top_face_selected_slot_and_inventory"

    wrong_support = make_bridge(support_block=TARGET_BLOCK)
    wrong_support.step(action("attack"))
    rejected = wrong_support.step(action("hotbar.1", "use"))
    assert not wrong_support.target_present and wrong_support.inventory == {TARGET_BLOCK: 1}
    assert rejected.rejection_reason == "place_requires_support_top_face_selected_slot_and_inventory"

    side_face = make_bridge()
    side_face.step(action("attack"))
    side_face.camera[:] = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 70.0], np.float32)
    rejected = side_face.step(action("hotbar.1", "use"))
    assert side_face.snapshot()["center_hit"]["index_yzx"] == SUPPORT
    assert side_face.snapshot()["center_hit"]["face"] == "NORTH"
    assert not side_face.target_present and side_face.inventory == {TARGET_BLOCK: 1}
    assert rejected.rejection_reason == "place_requires_support_top_face_selected_slot_and_inventory"

    double_use = make_bridge()
    double_use.step(action("attack"))
    first = double_use.step(action("hotbar.1", "use"))
    second = double_use.step(action("use"))
    assert "block_placed" in [event.kind for event in first.events]
    assert "block_placed" not in [event.kind for event in second.events]
    assert double_use.object_lifecycle_version == 2 and double_use.inventory == {}

    simultaneous = make_bridge()
    before = simultaneous.snapshot()
    rejected = simultaneous.step(action("attack", "use"))
    after = simultaneous.snapshot()
    assert rejected.events == []
    assert rejected.rejection_reason == "simultaneous_attack_and_use_disallowed"
    assert before["voxels"].tobytes() == after["voxels"].tobytes()
    assert before["inventory"] == after["inventory"]
    assert before["object_lifecycle_version"] == after["object_lifecycle_version"]

    # V1 remains immutable by design and must reject a v2-only placement event.
    v2_bridge = make_bridge()
    v2_bridge.step(action("attack"))
    v2_result = v2_bridge.step(action("hotbar.1", "use"))
    legacy_rejects_v2 = expect_error(
        lambda: BridgeStateV1.from_transition(v2_bridge.snapshot(), v2_result))
    assert legacy_rejects_v2

    report = {
        "status": "PASS_STATE_SPINE_V2_PLACEMENT_CONTRACT",
        "scope": "synthetic deterministic contract; no OASIS/VAE or Minecraft capture",
        "schema": schema_manifest_v2(),
        "canonical_trace": trace,
        "checks": {
            "break_requires_correct_center_tool": True,
            "break_inventory_delta_plus_one": True,
            "place_requires_grass_support_up_face_target_item_inventory": True,
            "place_inventory_delta_minus_one": True,
            "lifecycle_versions_are_0_1_2": True,
            "pre_interaction_receipts_recorded": True,
            "wrong_tool_miss_no_inventory_wrong_item_wrong_support_side_face_rejected": True,
            "repeat_use_and_simultaneous_commands_fail_closed": True,
            "bridge_state_v1_rejects_v2_placement_event": True,
            "twenty_replays_identical": True,
        },
    }
    output = ROOT / "outputs/state_spine_v2_placement_contract"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "trace": trace}, indent=2))


if __name__ == "__main__":
    main()
