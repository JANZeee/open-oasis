"""Contract, timing and fail-fast tests for BridgeStateV1."""
import copy
import json
from pathlib import Path

import numpy as np

from bridge_state import (BRIDGE_STATE_DIM, BRIDGE_STATE_SCHEMA_VERSION,
                          BRIDGE_STATE_V1_FIELDS, BridgeStateV1, FIELD_INDEX,
                          schema_manifest)
from voxel_schema import KEY_IDX
from world_bridge import BridgeEvent, BridgeResult, WorldBridge


ROOT = Path(__file__).resolve().parent


def expect_error(fn):
    try:
        fn()
    except (TypeError, ValueError):
        return True
    return False


def main():
    with np.load(ROOT / "datasets/tiny_voxel_interactions_v1/episodes/scene00_break.npz") as d:
        bridge = WorldBridge.from_episode(d)
    empty = BridgeResult(state_version=0)
    initial = BridgeStateV1.from_transition(bridge.snapshot(), empty).pack()
    assert initial.shape == (64,) and initial.dtype == np.float32
    assert initial[0] == BRIDGE_STATE_SCHEMA_VERSION
    assert np.all(initial[59:] == 0)

    attack = np.zeros(25, np.float32); attack[KEY_IDX["attack"]] = 1
    result = bridge.step(attack)
    damaged = BridgeStateV1.from_transition(bridge.snapshot(), result).pack()
    assert damaged[FIELD_INDEX["event_block_damaged"]] == 1
    assert damaged[FIELD_INDEX["break_progress"]] > 0

    tool = np.zeros(25, np.float32); tool[KEY_IDX["hotbar.2"]] = 1
    result = bridge.step(tool)
    changed = BridgeStateV1.from_transition(bridge.snapshot(), result).pack()
    assert changed[FIELD_INDEX["event_tool_selected"]] == 1
    assert changed[FIELD_INDEX["selected_tool_pickaxe"]] == 1

    # Projection visibility is geometric and state-derived.
    bridge = WorldBridge.from_episode(np.load(
        ROOT / "datasets/tiny_voxel_interactions_v1/episodes/scene00_no_attack.npz"))
    for _ in range(8):
        yaw = np.zeros(25, np.float32); yaw[KEY_IDX["cameraY"]] = .30
        result = bridge.step(yaw)
    away = bridge.snapshot()
    assert not away["target_projection"]["visible"]
    for _ in range(8):
        yaw = np.zeros(25, np.float32); yaw[KEY_IDX["cameraY"]] = -.30
        result = bridge.step(yaw)
    returned = bridge.snapshot()
    assert returned["target_projection"]["visible"]

    # Destruction hides the object but preserves its projected tombstone.
    bridge.voxels[bridge.target_index] = 0
    bridge.instances[bridge.target_index] = 0
    tombstone = bridge.snapshot()["target_projection"]
    assert tombstone["in_frustum"] and not tombstone["visible"]

    bad_nan = copy.deepcopy(returned); bad_nan["camera"][0] = np.nan
    bad_shape = copy.deepcopy(returned); bad_shape["camera"] = np.zeros(5)
    bad_version = BridgeResult(events=[], state_version=result.state_version + 1)
    unknown = BridgeResult(events=[BridgeEvent("unknown")], state_version=result.state_version)
    failures = {
        "nan_rejected": expect_error(lambda: BridgeStateV1.from_transition(bad_nan, result)),
        "shape_rejected": expect_error(lambda: BridgeStateV1.from_transition(bad_shape, result)),
        "missing_result_rejected": expect_error(lambda: BridgeStateV1.from_transition(returned, None)),
        "version_mismatch_rejected": expect_error(
            lambda: BridgeStateV1.from_transition(returned, bad_version)),
        "unknown_event_rejected": expect_error(
            lambda: BridgeStateV1.from_transition(returned, unknown)),
    }
    assert all(failures.values())
    names = [x.name for x in BRIDGE_STATE_V1_FIELDS]
    assert len(names) == len(set(names)) == BRIDGE_STATE_DIM
    report = {
        "status": "PASS", "schema": schema_manifest(), "fail_fast": failures,
        "reserved_all_zero": True, "pack_dtype": str(initial.dtype),
        "projection": {"away_visible": False, "return_visible": True,
                       "destroyed_tombstone_in_frustum": True},
    }
    out = ROOT / "outputs/bridge_state_v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "schema"}, indent=2))


def test_bridge_state_contract():
    main()


if __name__ == "__main__":
    main()
