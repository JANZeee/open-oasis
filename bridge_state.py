"""Versioned 64-D contract between WorldBridge and the Oasis state adapter."""
from dataclasses import dataclass
from typing import Any

import numpy as np


BRIDGE_STATE_SCHEMA_VERSION = 1
BRIDGE_STATE_DIM = 64


@dataclass(frozen=True)
class FieldSpec:
    index: int
    name: str
    meaning: str


def _specs():
    names = []
    def add(name, meaning):
        names.append(FieldSpec(len(names), name, meaning))
    add("schema_version", "raw schema version; exactly 1")
    for name, scale in zip(("camera_x", "camera_eye_y", "camera_z", "camera_yaw",
                            "camera_pitch", "camera_fov"), (10, 10, 20, 180, 90, 90)):
        add(name, f"camera value divided by {scale}")
    for tool in ("none", "shovel", "pickaxe", "axe"):
        add(f"selected_tool_{tool}", "selected tool one-hot")
    for slot in range(1, 10):
        add(f"selected_hotbar_{slot}", "selected canonical/dataset-profile hotbar one-hot")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"target_block_{block}", "persistent target block one-hot")
    add("target_instance", "target instance id / 65535")
    for axis, scale in zip("xyz", (18, 7, 18)):
        add(f"target_world_{axis}", f"target center coordinate divided by {scale}")
    add("target_present", "1 if authoritative voxel still exists")
    add("break_progress", "clamped [0,1]")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"center_hit_block_{block}", "center ray hit block one-hot")
    add("center_hit_instance", "center ray instance id / 65535")
    add("center_hit_depth", "center ray depth / 16, clipped [0,1]")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"voxel_hist_{block}", "normalized local voxel histogram")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"inventory_{block}", "authoritative count / 16, clipped [0,1]")
    add("state_version", "authoritative state version / 1024, clipped [0,1]")
    for event in ("tool_selected", "block_damaged", "block_destroyed"):
        add(f"event_{event}", "one-hot presence in transition events_t")
    add("target_projected_x", "target NDC x clipped to [-1,1]")
    add("target_projected_y", "target NDC y-down clipped to [-1,1]")
    add("target_visible", "1 if present and inside conservative camera frustum")
    for i in range(5):
        add(f"reserved_{i}", "reserved for future schema; must be exactly zero")
    assert len(names) == BRIDGE_STATE_DIM
    return tuple(names)


BRIDGE_STATE_V1_FIELDS = _specs()
FIELD_INDEX = {field.name: field.index for field in BRIDGE_STATE_V1_FIELDS}
EVENT_NAMES = ("tool_selected", "block_damaged", "block_destroyed")


def schema_manifest():
    return {
        "schema_version": BRIDGE_STATE_SCHEMA_VERSION,
        "state_dim": BRIDGE_STATE_DIM,
        "dtype": "float32",
        "timing": "action_t -> bridge.step -> snapshot_(t+1)+events_t -> state_(t+1)",
        "fields": [field.__dict__ for field in BRIDGE_STATE_V1_FIELDS],
    }


def _finite_array(value: Any, shape, name):
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
    return arr


def _integer(value, low, high, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    number = int(value)
    if float(value) != number or not low <= number <= high:
        raise ValueError(f"{name} must be integer in [{low},{high}], got {value}")
    return number


@dataclass(frozen=True)
class BridgeStateV1:
    """Validated transition state. Call pack() for the fixed 64-D float32 vector."""
    snapshot: dict
    event_kinds: tuple[str, ...]

    @classmethod
    def from_transition(cls, snapshot, bridge_result):
        if not isinstance(snapshot, dict):
            raise TypeError("snapshot must be a dict")
        if bridge_result is None or not hasattr(bridge_result, "events"):
            raise TypeError("bridge_result with events is required; transient events cannot be dropped")
        event_kinds = tuple(event.kind for event in bridge_result.events)
        unknown = sorted(set(event_kinds) - set(EVENT_NAMES))
        if unknown:
            raise ValueError(f"unknown BridgeEvent kinds: {unknown}")
        if int(snapshot.get("state_version", -1)) != int(bridge_result.state_version):
            raise ValueError("snapshot and BridgeResult state_version disagree")
        state = cls(dict(snapshot), event_kinds)
        state.pack()  # fail fast at construction
        return state

    def pack(self):
        s = self.snapshot
        vector = np.zeros(BRIDGE_STATE_DIM, np.float32)
        vector[FIELD_INDEX["schema_version"]] = BRIDGE_STATE_SCHEMA_VERSION

        camera = _finite_array(s.get("camera"), (6,), "camera")
        if camera[5] <= 0 or camera[5] >= 180:
            raise ValueError("camera FOV must be in (0,180)")
        vector[1:7] = camera / np.array([10, 10, 20, 180, 90, 90], np.float32)

        tool = _integer(s.get("selected_tool"), 0, 3, "selected_tool")
        vector[7 + tool] = 1
        slot = _integer(s.get("selected_hotbar_slot"), 1, 9, "selected_hotbar_slot")
        vector[10 + slot] = 1
        target_block = _integer(s.get("target_block"), 0, 5, "target_block")
        vector[20 + target_block] = 1
        target_instance = _integer(s.get("target_instance_id"), 0, 65535, "target_instance_id")
        vector[26] = target_instance / 65535.0
        target_position = _finite_array(s.get("target_position"), (3,), "target_position")
        vector[27:30] = target_position / np.array([18, 7, 18], np.float32)
        vector[30] = float(bool(s.get("target_present")))
        progress = float(s.get("break_progress"))
        if not np.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("break_progress must be finite in [0,1]")
        vector[31] = progress

        hit = s.get("center_hit")
        if not isinstance(hit, dict):
            raise ValueError("center_hit must be a dict")
        hit_block = _integer(hit.get("block_id"), 0, 5, "center_hit.block_id")
        vector[32 + hit_block] = 1
        hit_instance = _integer(hit.get("instance_id"), 0, 65535, "center_hit.instance_id")
        vector[38] = hit_instance / 65535.0
        hit_depth = float(hit.get("depth"))
        if not np.isfinite(hit_depth) or hit_depth < 0:
            raise ValueError("center_hit.depth must be finite and nonnegative")
        vector[39] = np.clip(hit_depth / 16.0, 0, 1)

        voxels = np.asarray(s.get("voxels"))
        if voxels.ndim != 3 or voxels.size == 0 or not np.issubdtype(voxels.dtype, np.integer):
            raise ValueError("voxels must be a non-empty integer [Y,Z,X] array")
        if voxels.min() < 0 or voxels.max() > 5:
            raise ValueError("voxels contain unknown block ids")
        hist = np.bincount(voxels.reshape(-1), minlength=6)[:6].astype(np.float32)
        vector[40:46] = hist / hist.sum()

        inventory = s.get("inventory")
        if not isinstance(inventory, dict):
            raise ValueError("inventory must be a dict")
        for block, count in inventory.items():
            block_id = _integer(block, 0, 5, "inventory block id")
            count = float(count)
            if not np.isfinite(count) or count < 0:
                raise ValueError("inventory counts must be finite and nonnegative")
            vector[46 + block_id] = np.clip(count / 16.0, 0, 1)
        version = _integer(s.get("state_version"), 0, 2**31 - 1, "state_version")
        vector[52] = np.clip(version / 1024.0, 0, 1)
        for event in self.event_kinds:
            vector[53 + EVENT_NAMES.index(event)] = 1

        projection = s.get("target_projection")
        if not isinstance(projection, dict):
            raise ValueError("target_projection must be a dict")
        xy = _finite_array([projection.get("x"), projection.get("y")], (2,),
                           "target_projection x/y")
        vector[56:58] = np.clip(xy, -1, 1)
        vector[58] = float(bool(projection.get("visible")))
        if not np.isfinite(vector).all() or vector.dtype != np.float32:
            raise AssertionError("BridgeStateV1 pack invariant failed")
        if np.any(vector[59:] != 0):
            raise AssertionError("reserved fields must stay zero")
        return vector


def bridge_state_vector(snapshot, bridge_result):
    """Compatibility entry point with mandatory transition events."""
    return BridgeStateV1.from_transition(snapshot, bridge_result).pack()
