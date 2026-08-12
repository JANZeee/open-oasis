"""Explicit H11 recorder-v3 to State Spine V2 projection.

The Java recorder is an engine evidence format.  BridgeStateV2 is a compact
training/state-conditioning format.  They intentionally have different schema
versions and must not be mixed by changing a version check.  This module is
the only supported conversion boundary for H11 cached examples.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bridge_state_v2 import BridgeStateV2
from voxel_schema import CORRECT_TOOL
from world_bridge import BridgeEvent, StateSpineV2Result


RAW_RECORDER_SCHEMA_VERSION = 3
TARGET_INSTANCE_ID = 1

BLOCK_IDS = {
    "minecraft:air": 0,
    "minecraft:cave_air": 0,
    "minecraft:void_air": 0,
    "minecraft:grass_block": 1,
    "minecraft:oak_leaves": 1,
    "minecraft:short_grass": 1,
    "minecraft:tall_grass": 1,
    "minecraft:dirt": 2,
    "minecraft:stone": 3,
    "minecraft:oak_log": 4,
    "minecraft:sand": 5,
}
TOOL_IDS = {
    "minecraft:diamond_shovel": 1,
    "minecraft:diamond_pickaxe": 2,
    "minecraft:diamond_axe": 3,
}


def block_id(minecraft_id: str) -> int:
    try:
        return BLOCK_IDS[str(minecraft_id)]
    except KeyError as error:
        raise ValueError(f"unsupported H11 block material: {minecraft_id}") from error


def tool_id(minecraft_item_id: str) -> int:
    return TOOL_IDS.get(str(minecraft_item_id), 0)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class H11ProjectedRecord:
    """One post-action State Spine V2 state and its explicit source tick."""

    raw_tick_index: int
    state: BridgeStateV2
    result: StateSpineV2Result
    snapshot: dict

    @property
    def vector(self) -> np.ndarray:
        return self.state.pack()


class H11RecorderV3Projector:
    """Deterministic projector for one fixed-target H11 engine session."""

    def __init__(self, manifest: dict):
        if not isinstance(manifest, dict):
            raise TypeError("manifest must be a dict")
        target = manifest.get("controlled_target_block_pos")
        if not isinstance(target, list) or len(target) != 3:
            raise ValueError("H11 manifest must contain controlled_target_block_pos")
        self.target_world_xyz = np.asarray(target, dtype=np.float32)
        self.target_center_xyz = self.target_world_xyz + np.array(
            [0.5, 0.5, 0.5], dtype=np.float32)
        self.target_minecraft_id = str(manifest["controlled_target_block_id"])
        self.target_block_id = block_id(self.target_minecraft_id)
        if self.target_block_id not in CORRECT_TOOL:
            raise ValueError("H11 target must have a declared correct tool")
        self.fov_deg = float(manifest.get("fov_option_deg", 70.0))
        if not np.isfinite(self.fov_deg) or not 0 < self.fov_deg < 180:
            raise ValueError("invalid H11 fov_option_deg")
        self.lifecycle_version = 0
        self.inventory: dict[int, int] = {}
        self.previous_slot: int | None = None
        self.previous_present: bool | None = None
        self.previous_index: int | None = None

    def _local_voxels(self, raw: dict) -> np.ndarray:
        shape = tuple(int(value) for value in raw.get("shape_yzx", ()))
        palette = raw.get("palette")
        indices = raw.get("indices")
        if len(shape) != 3 or np.prod(shape) <= 0:
            raise ValueError("raw local_voxels has invalid shape_yzx")
        if not isinstance(palette, list) or not isinstance(indices, list):
            raise ValueError("raw local_voxels must contain palette and indices")
        if len(indices) != int(np.prod(shape)):
            raise ValueError("raw local_voxels index count disagrees with shape")
        try:
            mapped_palette = [block_id(value) for value in palette]
            mapped = np.asarray([mapped_palette[int(value)] for value in indices],
                                dtype=np.uint8)
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError("raw local_voxels contains an invalid palette index") from error
        return mapped.reshape(shape)

    def _camera_and_projection(self, raw_player: dict, present: bool) -> tuple[np.ndarray, dict]:
        eye = np.asarray(raw_player.get("eye_position"), dtype=np.float32)
        if eye.shape != (3,) or not np.isfinite(eye).all():
            raise ValueError("raw player eye_position must be finite xyz")
        yaw = float(raw_player.get("yaw_deg"))
        pitch = float(raw_player.get("pitch_deg"))
        if not np.isfinite([yaw, pitch]).all():
            raise ValueError("raw player yaw/pitch must be finite")
        camera_xyz = eye - self.target_center_xyz
        camera = np.array(
            [camera_xyz[0], camera_xyz[1], camera_xyz[2], yaw, pitch, self.fov_deg],
            dtype=np.float32,
        )
        yaw_rad, pitch_rad = np.deg2rad([yaw, pitch])
        forward = np.array([
            -np.sin(yaw_rad) * np.cos(pitch_rad),
            -np.sin(pitch_rad),
            np.cos(yaw_rad) * np.cos(pitch_rad),
        ], dtype=np.float32)
        right = np.array([np.cos(yaw_rad), 0.0, np.sin(yaw_rad)], dtype=np.float32)
        up = np.cross(forward, right)
        rel = -camera_xyz
        depth = float(np.dot(rel, forward))
        if depth <= 1.0e-6:
            return camera, {"x": 0.0, "y": 0.0, "depth": depth, "visible": False}
        tan_v = float(np.tan(np.deg2rad(self.fov_deg) / 2.0))
        tan_h = tan_v * (640.0 / 360.0)
        x = float(np.dot(rel, right) / (depth * tan_h))
        y = float(-np.dot(rel, up) / (depth * tan_v))
        return camera, {
            "x": x, "y": y, "depth": depth,
            "visible": bool(present and abs(x) <= 1.0 and abs(y) <= 1.0),
        }

    def _center_hit(self, raw: dict, present: bool) -> dict:
        raw_hit = raw.get("center_hit")
        if not isinstance(raw_hit, dict):
            raise ValueError("raw center_hit must be a dict")
        minecraft_id = raw_hit.get("block_id", "minecraft:air")
        hit_id = block_id(minecraft_id)
        position = raw_hit.get("block_pos")
        instance_id = int(
            present and isinstance(position, list)
            and tuple(position) == tuple(int(value) for value in self.target_world_xyz)
        ) * TARGET_INSTANCE_ID
        depth = float(raw_hit.get("eye_distance", 16.0))
        if not np.isfinite(depth) or depth < 0:
            raise ValueError("raw center_hit eye_distance must be nonnegative")
        return {
            "block_id": hit_id,
            "instance_id": instance_id,
            "depth": depth,
        }

    def _transition_events(
            self, raw: dict, selected_slot: int, selected_tool: int) -> tuple[list[BridgeEvent], str, float]:
        tracked = raw["tracked_voxel"]
        engine_events = tracked.get("events")
        if not isinstance(engine_events, list) or len(engine_events) > 1:
            raise ValueError("H11 expects at most one target lifecycle event per tick")
        events: list[BridgeEvent] = []
        if self.previous_slot is not None and selected_slot != self.previous_slot:
            events.append(BridgeEvent(
                "tool_selected", amount=float(selected_slot),
                hotbar_slot=selected_slot, tool_id=selected_tool))
        phase = "stable_intact" if self.lifecycle_version == 0 else (
            "stable_destroyed" if self.lifecycle_version == 1 else "stable_placed")
        break_progress = 0.0
        if not engine_events:
            return events, phase, break_progress
        event = engine_events[0]
        kind = event.get("type")
        version = int(event.get("version", -1))
        if kind == "block_destroyed":
            if (event.get("from_block_id") != self.target_minecraft_id
                    or event.get("to_block_id") != "minecraft:air"
                    or version != self.lifecycle_version + 1):
                raise ValueError("raw block_destroyed violates the H11 lifecycle contract")
            self.lifecycle_version += 1
            self.inventory[self.target_block_id] = (
                self.inventory.get(self.target_block_id, 0) + 1)
            events.extend((
                BridgeEvent(
                    "block_damaged", TARGET_INSTANCE_ID, self.target_block_id, 1.0,
                    selected_slot, selected_tool),
                BridgeEvent(
                    "block_destroyed", TARGET_INSTANCE_ID, self.target_block_id, 1.0,
                    selected_slot, selected_tool),
            ))
            return events, "attack_transition", 1.0
        if kind == "block_placed":
            if (event.get("from_block_id") != "minecraft:air"
                    or event.get("to_block_id") != self.target_minecraft_id
                    or version != self.lifecycle_version + 1
                    or self.inventory.get(self.target_block_id, 0) < 1):
                raise ValueError("raw block_placed violates the H11 lifecycle contract")
            self.lifecycle_version += 1
            self.inventory[self.target_block_id] -= 1
            if self.inventory[self.target_block_id] == 0:
                del self.inventory[self.target_block_id]
            events.append(BridgeEvent(
                "block_placed", TARGET_INSTANCE_ID, self.target_block_id, -1.0,
                selected_slot, selected_tool))
            return events, "placement_transition", 0.0
        raise ValueError(f"unsupported H11 engine event: {kind}")

    def project(self, raw: dict) -> H11ProjectedRecord:
        if not isinstance(raw, dict):
            raise TypeError("raw recorder row must be a dict")
        index = int(raw.get("index"))
        if self.previous_index is not None and index != self.previous_index + 1:
            raise ValueError("H11 raw tick indices must be contiguous")
        tracked = raw.get("tracked_voxel")
        input_state = raw.get("input_state")
        if not isinstance(tracked, dict) or not isinstance(input_state, dict):
            raise ValueError("raw H11 row requires tracked_voxel and input_state")
        if int(tracked.get("state_semantics_version", -1)) != RAW_RECORDER_SCHEMA_VERSION:
            raise ValueError("H11 projector requires raw recorder schema v3")
        present = bool(tracked.get("present"))
        engine_present = bool(tracked.get("engine_physical_present"))
        if present != engine_present:
            raise ValueError("raw H11 target presence disagrees with engine evidence")
        selected_slot = int(input_state.get("selected_hotbar_slot"))
        if selected_slot not in range(1, 10):
            raise ValueError("raw H11 selected_hotbar_slot must be in 1..9")
        selected_item = str(input_state.get("selected_item_id", "minecraft:air"))
        selected_item_block = BLOCK_IDS.get(selected_item, 0)
        selected_tool = tool_id(selected_item)
        events, phase, break_progress = self._transition_events(
            raw, selected_slot, selected_tool)
        raw_lifecycle = int(tracked.get("object_lifecycle_version", -1))
        raw_engine_revision = int(tracked.get("engine_transition_revision", -1))
        if raw_lifecycle != self.lifecycle_version or raw_engine_revision != self.lifecycle_version:
            raise ValueError("raw H11 lifecycle revision disagrees with projected event trace")
        expected_present = self.lifecycle_version != 1
        if present != expected_present:
            raise ValueError("raw H11 target presence disagrees with lifecycle state")
        camera, projection = self._camera_and_projection(raw["player"], present)
        raw_hit = raw.get("center_hit", {})
        support_position = [
            int(self.target_world_xyz[0]),
            int(self.target_world_xyz[1] - 1),
            int(self.target_world_xyz[2]),
        ]
        support_valid = bool(
            not present
            and raw_hit.get("block_pos") == support_position
            and raw_hit.get("face") == "up"
            and raw_hit.get("block_id") == "minecraft:grass_block"
        )
        snapshot = {
            "state_semantics_version": 2,
            "camera": camera,
            "selected_tool": selected_tool,
            "selected_hotbar_slot": selected_slot,
            "target_block": self.target_block_id,
            "target_instance_id": TARGET_INSTANCE_ID,
            # H11 uses a target-centred local state frame.  The exact global
            # coordinate remains in the raw receipt/sidecar, not this compact
            # conditioning vector.
            "target_position": np.zeros(3, dtype=np.float32),
            "target_present": present,
            "break_progress": break_progress,
            "center_hit": self._center_hit(raw, present),
            "voxels": self._local_voxels(raw["local_voxels"]),
            "inventory": dict(self.inventory),
            "snapshot_revision": index,
            "state_version": index,
            "target_projection": projection,
            "engine_physical_present": engine_present,
            "engine_transition_revision": self.lifecycle_version,
            "object_lifecycle_version": self.lifecycle_version,
            "interaction_transition_phase": phase,
            "object_visual_state": (
                "stable_destroyed" if not present else
                ("stable_intact" if self.lifecycle_version == 0 else "stable_placed")
            ),
            "placement_hotbar_slot": 2,
            "selected_item_block_id": selected_item_block,
            "placement_support_valid": support_valid,
            "placement_inventory_available": bool(
                self.inventory.get(self.target_block_id, 0) > 0),
            "raw_recorder_schema_version": RAW_RECORDER_SCHEMA_VERSION,
            "raw_tick_index": index,
        }
        result = StateSpineV2Result(
            events=events,
            state_version=index,
            engine_transition_revision=self.lifecycle_version,
            object_lifecycle_version=self.lifecycle_version,
            interaction_transition_phase=phase,
            interaction_receipt=raw.get("interaction_receipt"),
        )
        state = BridgeStateV2.from_transition(snapshot, result)
        self.previous_slot = selected_slot
        self.previous_present = present
        self.previous_index = index
        return H11ProjectedRecord(index, state, result, snapshot)


def project_session(session: str | Path) -> list[H11ProjectedRecord]:
    """Load and strictly project one completed H11 recorder session."""
    root = Path(session)
    manifest = json.loads((root / "manifest.json").read_text())
    projector = H11RecorderV3Projector(manifest)
    return [projector.project(row) for row in _jsonl(root / "ticks.jsonl")]
