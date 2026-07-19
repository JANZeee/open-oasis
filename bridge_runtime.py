"""M1 runtime: one authoritative proxy block near the crosshair."""
from dataclasses import dataclass

import numpy as np

from bridge_state import BridgeStateV1
from voxel_schema import ACTION_KEYS, KEY_IDX
from world_bridge import BridgeResult, WorldBridge


SUPPORTED_PROXY_ACTIONS = {
    "cameraX", "cameraY", "attack",
    *(f"hotbar.{slot}" for slot in range(1, 10)),
}


@dataclass
class BridgeTransition:
    action: np.ndarray
    snapshot: dict
    result: BridgeResult
    state: BridgeStateV1
    vector: np.ndarray


def make_proxy_bridge(target_block=2, selected_hotbar_slot=4,
                      camera_degrees_per_unit=(10.0 / 0.30)):
    """Create the fixed single-target M1 world; no translation/collision implied."""
    voxels = np.zeros((7, 18, 18), np.uint8)
    instances = np.zeros_like(voxels, np.uint16)
    voxels[0] = 2
    voxels[1] = 1
    instances[:2] = 1
    target = (2, 5, 9)
    voxels[target] = int(target_block)
    instances[target] = 100
    camera = np.array([0.0, 2.55, 0.4, 0.0, -4.0, 75.0], np.float32)
    from voxel_schema import tool_for_hotbar
    return WorldBridge(voxels, instances, camera,
                       selected_tool=tool_for_hotbar(selected_hotbar_slot, "canonical"),
                       target_index=target, hotbar_profile="canonical",
                       selected_hotbar_slot=selected_hotbar_slot,
                       camera_degrees_per_unit=camera_degrees_per_unit)


class ProxyBridgeRuntime:
    """Owns the only mutable M1 interaction state."""

    schema_version = 1

    def __init__(self, target_block=2, selected_hotbar_slot=4,
                 camera_degrees_per_unit=(10.0 / 0.30)):
        self.target_block = int(target_block)
        self.initial_slot = int(selected_hotbar_slot)
        self.camera_degrees_per_unit = float(camera_degrees_per_unit)
        self.bridge = None
        self.last_transition = None
        self.reset()

    @staticmethod
    def sanitize_action(action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (len(ACTION_KEYS),) or not np.isfinite(action).all():
            raise ValueError(f"expected finite action [{len(ACTION_KEYS)}]")
        clean = action.copy()
        for name, index in KEY_IDX.items():
            if name not in SUPPORTED_PROXY_ACTIONS:
                clean[index] = 0
        return clean

    def reset(self):
        self.bridge = make_proxy_bridge(
            self.target_block, self.initial_slot,
            camera_degrees_per_unit=self.camera_degrees_per_unit)
        result = BridgeResult(events=[], step_ms=0.0, state_version=0)
        snapshot = self.bridge.snapshot()
        state = BridgeStateV1.from_transition(snapshot, result)
        self.last_transition = BridgeTransition(
            np.zeros(len(ACTION_KEYS), np.float32), snapshot, result, state, state.pack())
        return self.last_transition

    def step(self, action):
        clean = self.sanitize_action(action)
        result = self.bridge.step(clean)
        snapshot = self.bridge.snapshot()
        state = BridgeStateV1.from_transition(snapshot, result)
        transition = BridgeTransition(clean, snapshot, result, state, state.pack())
        self.last_transition = transition
        return transition
