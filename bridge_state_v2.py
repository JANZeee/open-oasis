"""Additive 72-D State Spine contract for grounded break/place experiments.

``BridgeStateV1`` remains the historical 64-D destruction-only contract.  This
module is intentionally separate: no V1 checkpoint, cached record, or report
is silently reinterpreted as a placement example.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from bridge_state import FieldSpec


STATE_SPINE_V2_SCHEMA_VERSION = 2
STATE_SPINE_V2_DIM = 72
EVENT_NAMES_V2 = (
    "tool_selected",
    "block_damaged",
    "block_destroyed",
    "block_placed",
)


def _specs() -> tuple[FieldSpec, ...]:
    fields: list[FieldSpec] = []

    def add(name: str, meaning: str) -> None:
        fields.append(FieldSpec(len(fields), name, meaning))

    add("schema_version", "raw schema version; exactly 2")
    for name, scale in zip(
            ("camera_x", "camera_eye_y", "camera_z", "camera_yaw",
             "camera_pitch", "camera_fov"),
            (10, 10, 20, 180, 90, 90)):
        add(name, f"camera value divided by {scale}")
    for tool in ("none", "shovel", "pickaxe", "axe"):
        add(f"selected_tool_{tool}", "selected tool one-hot")
    for slot in range(1, 10):
        add(f"selected_hotbar_{slot}", "selected hotbar one-hot")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"target_block_{block}", "persistent target block one-hot")
    add("target_instance", "persistent target instance id / 65535")
    for axis, scale in zip("xyz", (18, 7, 18)):
        add(f"target_world_{axis}", f"target center coordinate divided by {scale}")
    add("target_present", "authoritative target voxel currently exists")
    add("break_progress", "clamped [0,1]")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"center_hit_block_{block}", "centre ray hit block one-hot")
    add("center_hit_instance", "centre ray hit instance / 65535")
    add("center_hit_depth", "centre ray depth / 16, clipped [0,1]")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"voxel_hist_{block}", "normalised local voxel histogram")
    for block in ("air", "grass", "dirt", "stone", "wood", "sand"):
        add(f"inventory_{block}", "authoritative count / 16, clipped [0,1]")
    add("snapshot_revision", "generic State Spine snapshot revision / 1024")
    for event in EVENT_NAMES_V2:
        add(f"event_{event}", "one-hot event presence in transition events_t")
    add("target_projected_x", "target NDC x clipped to [-1,1]")
    add("target_projected_y", "target NDC y-down clipped to [-1,1]")
    add("target_visible", "target present and in the conservative frustum")
    add("engine_physical_present", "engine voxel agrees with target_present")
    add("engine_transition_revision", "physical target transition count / 1024")
    add("object_lifecycle_version", "version used for memory selection / 1024")
    for state in ("intact", "destroyed", "placed"):
        add(f"object_visual_{state}", "stable object visual-state one-hot")
    add("phase_attack_transition", "attack is active for this transition")
    add("phase_placement_transition", "use/place is active for this transition")
    add("placement_support_valid", "ray currently enters required support top face")
    add("placement_slot_selected", "currently selected hotbar slot is the block slot")
    add("placement_inventory_available", "inventory contains one target material")
    add("placement_item_matches_target", "selected hotbar item is the target material")
    assert len(fields) == STATE_SPINE_V2_DIM
    return tuple(fields)


STATE_SPINE_V2_FIELDS = _specs()
FIELD_INDEX_V2 = {field.name: field.index for field in STATE_SPINE_V2_FIELDS}


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {array.shape}")
    return array


def _integer(value: Any, low: int, high: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    number = int(value)
    if float(value) != number or not low <= number <= high:
        raise ValueError(f"{name} must be integer in [{low},{high}], got {value}")
    return number


@dataclass(frozen=True)
class BridgeStateV2:
    """Validated v2 transition state.  ``pack`` returns a 72-D float32 vector."""

    snapshot: dict
    event_kinds: tuple[str, ...]

    @classmethod
    def from_transition(cls, snapshot: dict, result: Any) -> "BridgeStateV2":
        if not isinstance(snapshot, dict):
            raise TypeError("snapshot must be a dict")
        if int(snapshot.get("state_semantics_version", -1)) != STATE_SPINE_V2_SCHEMA_VERSION:
            raise ValueError("BridgeStateV2 requires state_semantics_version == 2")
        required = (
            "events", "state_version", "engine_transition_revision",
            "object_lifecycle_version", "interaction_transition_phase",
        )
        if result is None or any(not hasattr(result, name) for name in required):
            raise TypeError("v2 result with events and lifecycle revisions is required")
        event_kinds = tuple(event.kind for event in result.events)
        unknown = sorted(set(event_kinds) - set(EVENT_NAMES_V2))
        if unknown:
            raise ValueError(f"unknown State Spine v2 events: {unknown}")
        for key in ("state_version", "engine_transition_revision",
                    "object_lifecycle_version", "interaction_transition_phase"):
            if snapshot.get(key) != getattr(result, key):
                raise ValueError(f"snapshot and result disagree on {key}")
        state = cls(dict(snapshot), event_kinds)
        state.pack()  # fail fast when a caller crosses a schema boundary.
        return state

    def pack(self) -> np.ndarray:
        state = self.snapshot
        vector = np.zeros(STATE_SPINE_V2_DIM, dtype=np.float32)
        vector[FIELD_INDEX_V2["schema_version"]] = STATE_SPINE_V2_SCHEMA_VERSION

        camera = _array(state.get("camera"), (6,), "camera")
        if not 0 < camera[5] < 180:
            raise ValueError("camera FOV must be in (0,180)")
        vector[1:7] = camera / np.array([10, 10, 20, 180, 90, 90], np.float32)

        tool = _integer(state.get("selected_tool"), 0, 3, "selected_tool")
        vector[7 + tool] = 1
        slot = _integer(state.get("selected_hotbar_slot"), 1, 9, "selected_hotbar_slot")
        vector[10 + slot] = 1
        target_block = _integer(state.get("target_block"), 1, 5, "target_block")
        vector[20 + target_block] = 1
        target_instance = _integer(state.get("target_instance_id"), 1, 65535,
                                   "target_instance_id")
        vector[26] = target_instance / 65535.0
        target_position = _array(state.get("target_position"), (3,), "target_position")
        vector[27:30] = target_position / np.array([18, 7, 18], np.float32)

        target_present = bool(state.get("target_present"))
        engine_present = bool(state.get("engine_physical_present"))
        if target_present != engine_present:
            raise ValueError("target_present and engine_physical_present disagree")
        vector[30] = float(target_present)
        progress = float(state.get("break_progress"))
        if not np.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("break_progress must be finite in [0,1]")
        vector[31] = progress

        hit = state.get("center_hit")
        if not isinstance(hit, dict):
            raise ValueError("center_hit must be a dict")
        hit_block = _integer(hit.get("block_id"), 0, 5, "center_hit.block_id")
        vector[32 + hit_block] = 1
        hit_instance = _integer(hit.get("instance_id"), 0, 65535,
                                "center_hit.instance_id")
        vector[38] = hit_instance / 65535.0
        hit_depth = float(hit.get("depth"))
        if not np.isfinite(hit_depth) or hit_depth < 0:
            raise ValueError("center_hit.depth must be finite and nonnegative")
        vector[39] = np.clip(hit_depth / 16.0, 0, 1)

        voxels = np.asarray(state.get("voxels"))
        if (voxels.ndim != 3 or voxels.size == 0
                or not np.issubdtype(voxels.dtype, np.integer)
                or voxels.min() < 0 or voxels.max() > 5):
            raise ValueError("voxels must be a non-empty integer [Y,Z,X] in [0,5]")
        histogram = np.bincount(voxels.reshape(-1), minlength=6)[:6].astype(np.float32)
        vector[40:46] = histogram / histogram.sum()

        inventory = state.get("inventory")
        if not isinstance(inventory, dict):
            raise ValueError("inventory must be a dict")
        for block, count in inventory.items():
            block_id = _integer(block, 0, 5, "inventory block id")
            count = float(count)
            if not np.isfinite(count) or count < 0:
                raise ValueError("inventory counts must be finite and nonnegative")
            vector[46 + block_id] = np.clip(count / 16.0, 0, 1)

        revision = _integer(state.get("snapshot_revision"), 0, 2**31 - 1,
                            "snapshot_revision")
        if revision != _integer(state.get("state_version"), 0, 2**31 - 1,
                                "state_version"):
            raise ValueError("snapshot_revision and state_version disagree")
        vector[52] = np.clip(revision / 1024.0, 0, 1)
        for event in self.event_kinds:
            vector[53 + EVENT_NAMES_V2.index(event)] = 1

        projection = state.get("target_projection")
        if not isinstance(projection, dict):
            raise ValueError("target_projection must be a dict")
        projected = _array([projection.get("x"), projection.get("y")], (2,),
                           "target_projection x/y")
        vector[57:59] = np.clip(projected, -1, 1)
        vector[59] = float(bool(projection.get("visible")))
        vector[60] = float(engine_present)
        engine_revision = _integer(state.get("engine_transition_revision"), 0, 2**31 - 1,
                                   "engine_transition_revision")
        lifecycle_version = _integer(state.get("object_lifecycle_version"), 0, 2**31 - 1,
                                     "object_lifecycle_version")
        vector[61] = np.clip(engine_revision / 1024.0, 0, 1)
        vector[62] = np.clip(lifecycle_version / 1024.0, 0, 1)

        visual_state = state.get("object_visual_state")
        expected_visual = (
            "stable_destroyed" if not target_present else
            ("stable_intact" if lifecycle_version == 0 else "stable_placed"))
        if visual_state != expected_visual:
            raise ValueError("object_visual_state disagrees with presence/lifecycle")
        vector[{"stable_intact": 63, "stable_destroyed": 64,
                "stable_placed": 65}[visual_state]] = 1

        phase = state.get("interaction_transition_phase")
        if phase not in {"stable_intact", "stable_destroyed", "stable_placed",
                         "attack_transition", "placement_transition"}:
            raise ValueError("unknown interaction_transition_phase")
        if phase == "attack_transition":
            if "block_damaged" not in self.event_kinds:
                raise ValueError("attack_transition requires block_damaged event")
            vector[66] = 1
        if phase == "placement_transition":
            if "block_placed" not in self.event_kinds:
                raise ValueError("placement_transition requires block_placed event")
            vector[67] = 1

        vector[68] = float(bool(state.get("placement_support_valid")))
        placement_slot = _integer(state.get("placement_hotbar_slot"), 1, 9,
                                  "placement_hotbar_slot")
        vector[69] = float(slot == placement_slot)
        vector[70] = float(bool(state.get("placement_inventory_available")))
        selected_item = _integer(state.get("selected_item_block_id"), 0, 5,
                                 "selected_item_block_id")
        vector[71] = float(selected_item == target_block)
        if not np.isfinite(vector).all() or vector.dtype != np.float32:
            raise AssertionError("BridgeStateV2 pack invariant failed")
        return vector


def schema_manifest_v2() -> dict:
    return {
        "schema_version": STATE_SPINE_V2_SCHEMA_VERSION,
        "state_dim": STATE_SPINE_V2_DIM,
        "dtype": "float32",
        "timing": "action_t -> StateSpineV2.step -> snapshot_(t+1)+events_t",
        "fields": [field.__dict__ for field in STATE_SPINE_V2_FIELDS],
    }
