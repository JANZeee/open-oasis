"""Prove dataset-v1 compatibility and canonical runtime/HUD/OASIS traceability."""
import json
from pathlib import Path

import numpy as np

from open_oasis.presentation.renderer import HybridRenderer
from open_oasis.state_spine.voxel_schema import (
    HOTBAR_ITEMS,
    KEY_IDX,
    hotbar_for_tool,
    tool_for_hotbar,
)
from open_oasis.state_spine.spine import WorldBridge


ROOT = Path(__file__).resolve().parents[1]


def main():
    canonical = {"shovel": 4, "pickaxe": 6, "axe": 9}
    dataset_v1 = {"shovel": 1, "pickaxe": 2, "axe": 3}
    tool_ids = {"shovel": 1, "pickaxe": 2, "axe": 3}
    for name, tool in tool_ids.items():
        assert hotbar_for_tool(tool, "canonical") == canonical[name]
        assert hotbar_for_tool(tool, "dataset_v1") == dataset_v1[name]
        assert tool_for_hotbar(canonical[name], "canonical") == tool
        assert tool_for_hotbar(dataset_v1[name], "dataset_v1") == tool
    assert tuple(HybridRenderer.ITEMS) == tuple(HOTBAR_ITEMS)

    with np.load(ROOT / "tests/fixtures/scene00_break.npz") as d:
        initial = {k: d[k].copy() for k in d.files}
    # Existing data remains dataset_v1: hotbar.1 means shovel.
    old = WorldBridge.from_episode(initial)
    old.step(initial["actions"][1])
    assert old.hotbar_profile == "dataset_v1" and old.selected_tool == 1

    canonical_bridge = WorldBridge(
        initial["initial_voxels"], (initial["initial_voxels"] > 0).astype(np.uint16),
        initial["camera"][0], selected_tool=1,
        target_index=initial["target_index_yzx"], hotbar_profile="canonical",
        selected_hotbar_slot=4)
    trace = []
    for slot, expected_tool in ((4, 1), (6, 2), (9, 3)):
        action = np.zeros(25, np.float32)
        action[KEY_IDX[f"hotbar.{slot}"]] = 1
        result = canonical_bridge.step(action)
        assert canonical_bridge.selected_hotbar_slot == slot
        assert canonical_bridge.selected_tool == expected_tool
        trace.append({
            "player_slot": slot, "hud_item": HOTBAR_ITEMS[slot - 1],
            "bridge_tool_id": expected_tool,
            "oasis_action_index": KEY_IDX[f"hotbar.{slot}"],
            "events": [event.kind for event in result.events],
        })
    report = {
        "status": "PASS", "canonical": canonical, "dataset_v1": dataset_v1,
        "dataset_rewritten": False, "trace": trace,
    }
    out = ROOT / "outputs/bridge_state_v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tool_mapping.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def test_tool_mapping_contract():
    main()


if __name__ == "__main__":
    main()
