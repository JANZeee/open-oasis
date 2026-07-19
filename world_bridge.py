"""Deterministic State Spine for the fixed local voxel interaction.

State Spine is authoritative: generation may visualize its state but must never
decide collision, block existence, break progress, or inventory changes.

``WorldBridge`` is retained as the historical Python API name so existing
experiments and checkpoints continue to run.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from voxel_schema import (ACTION_KEYS, CORRECT_TOOL, KEY_IDX, hotbar_for_tool,
                          tool_for_hotbar)


@dataclass
class BridgeEvent:
    kind: str
    instance_id: int = 0
    block_id: int = 0
    amount: float = 0.0
    hotbar_slot: int = 0
    tool_id: int = 0


@dataclass
class BridgeResult:
    events: list[BridgeEvent] = field(default_factory=list)
    step_ms: float = 0.0
    state_version: int = 0


class WorldBridge:
    """Historical API name for the minimal deterministic State Spine."""

    def __init__(self, voxels, instances, camera, selected_tool, target_index,
                 break_progress=0.0, hotbar_profile="dataset_v1",
                 selected_hotbar_slot=None,
                 camera_degrees_per_unit=(10.0 / 0.30)):
        self.voxels = np.asarray(voxels, dtype=np.uint8).copy()
        self.instances = np.asarray(instances, dtype=np.uint16).copy()
        self.camera = np.asarray(camera, dtype=np.float32).copy()
        self.selected_tool = int(selected_tool)
        self.hotbar_profile = str(hotbar_profile)
        self.selected_hotbar_slot = (hotbar_for_tool(self.selected_tool, self.hotbar_profile)
                                     if selected_hotbar_slot is None
                                     else int(selected_hotbar_slot))
        self.target_index = tuple(int(x) for x in target_index)
        self.target_block_id = int(self.voxels[self.target_index])
        self.break_progress = float(break_progress)
        self.inventory = {}
        self.state_version = 0
        self.steps = 0
        self.target_instance_id = int(self.instances[self.target_index])
        self.camera_degrees_per_unit = float(camera_degrees_per_unit)
        if not np.isfinite(self.camera_degrees_per_unit):
            raise ValueError("camera_degrees_per_unit must be finite")

    @classmethod
    def from_episode(cls, episode):
        initial_voxels = episode["initial_voxels"]
        # Instance layout is recoverable from frame 0; no target has changed yet.
        semantic0 = episode["semantic"][0]
        instance0 = episode["instance"][0]
        # Full instance voxels are not stored separately. Reconstruct the only
        # identity needed by v0: target=100, all other occupied voxels=1.
        instances = (initial_voxels > 0).astype(np.uint16)
        target = tuple(episode["target_index_yzx"].tolist())
        instances[target] = 100
        del semantic0, instance0
        return cls(initial_voxels, instances, episode["camera"][0],
                   int(episode["selected_tool"][0]), target,
                   float(episode["break_progress"][0]), hotbar_profile="dataset_v1")

    @property
    def target_present(self):
        return bool(self.voxels[self.target_index] != 0)

    @staticmethod
    def _canonical_axis(value):
        """Undo float16 serialization noise for the dataset's discrete ±0.30 axes."""
        value = float(value)
        if abs(abs(value) - 0.30) < 1e-3:
            return float(np.copysign(0.30, value))
        return value

    def raycast_center(self, max_depth=8.0, step=0.04):
        cx, cy, cz, yaw_deg, pitch_deg, _ = self.camera
        yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
        direction = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                              np.cos(yaw) * np.cos(pitch)], np.float32)
        origin = np.array([cx, cy, cz], np.float32)
        y_size, z_size, x_size = self.voxels.shape
        x_offset = x_size // 2
        previous_index = None
        for distance in np.arange(0.05, max_depth, step, dtype=np.float32):
            p = origin + direction * distance
            index = (int(np.floor(p[1])), int(np.floor(p[2])),
                     int(np.floor(p[0] + x_offset)))
            if index == previous_index:
                continue
            previous_index = index
            y, z, x = index
            if 0 <= y < y_size and 0 <= z < z_size and 0 <= x < x_size:
                block = int(self.voxels[index])
                if block:
                    return {
                        "index_yzx": index, "block_id": block,
                        "instance_id": int(self.instances[index]),
                        "depth": float(distance),
                    }
        return {"index_yzx": None, "block_id": 0, "instance_id": 0,
                "depth": float(max_depth)}

    def target_world_position(self):
        y, z, x = self.target_index
        x_offset = self.voxels.shape[2] // 2
        return np.array([x - x_offset + 0.5, y + 0.5, z + 0.5], np.float32)

    def project_target(self):
        """Return target NDC x/y (y down), camera depth and conservative visibility."""
        point = self.target_world_position()
        cx, cy, cz, yaw_deg, pitch_deg, fov_deg = self.camera
        yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
        forward = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                            np.cos(yaw) * np.cos(pitch)], np.float32)
        right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)], np.float32)
        up = np.cross(forward, right).astype(np.float32)
        rel = point - np.array([cx, cy, cz], np.float32)
        depth = float(np.dot(rel, forward))
        if depth <= 1e-6:
            return {"x": 0.0, "y": 0.0, "depth": depth,
                    "in_frustum": False, "visible": False}
        tan_y = float(np.tan(np.deg2rad(fov_deg) / 2))
        tan_x = tan_y * (640 / 360)
        x_ndc = float(np.dot(rel, right) / (depth * tan_x))
        y_ndc = float(-np.dot(rel, up) / (depth * tan_y))
        in_frustum = abs(x_ndc) <= 1 and abs(y_ndc) <= 1
        visible = self.target_present and in_frustum
        # ``in_frustum`` deliberately survives destruction: the State Spine
        # keeps the object's identity/world position as a tombstone so the
        # Visual Coupler can still localize the region that must remain empty.
        return {"x": x_ndc, "y": y_ndc, "depth": depth,
                "in_frustum": in_frustum, "visible": visible}

    def step(self, action):
        """Apply action_t and return the authoritative state_(t+1) events."""
        t0 = perf_counter()
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (len(ACTION_KEYS),) or not np.isfinite(action).all():
            raise ValueError(f"expected finite action [{len(ACTION_KEYS)}], got {action.shape}")
        events = []
        changed = False

        for slot in range(1, 10):
            if action[KEY_IDX[f"hotbar.{slot}"]] > 0.5:
                tool_id = tool_for_hotbar(slot, self.hotbar_profile)
                if (self.selected_hotbar_slot != slot or self.selected_tool != tool_id):
                    self.selected_hotbar_slot = slot
                    self.selected_tool = tool_id
                    events.append(BridgeEvent("tool_selected", amount=float(slot),
                                              hotbar_slot=slot, tool_id=tool_id))
                    changed = True
                break

        if action[KEY_IDX["attack"]] > 0.5:
            hit = self.raycast_center()
            if hit["instance_id"] == self.target_instance_id and self.target_present:
                gain = 0.40 if self.selected_tool == CORRECT_TOOL[hit["block_id"]] else 0.08
                self.break_progress = min(1.0, self.break_progress + gain)
                events.append(BridgeEvent("block_damaged", hit["instance_id"],
                                          hit["block_id"], gain))
                changed = True
                if self.break_progress >= 1.0:
                    block_id = hit["block_id"]
                    self.voxels[hit["index_yzx"]] = 0
                    self.instances[hit["index_yzx"]] = 0
                    self.inventory[block_id] = self.inventory.get(block_id, 0) + 1
                    events.append(BridgeEvent("block_destroyed", hit["instance_id"],
                                              block_id, 1.0))

        yaw_action = self._canonical_axis(action[KEY_IDX["cameraY"]])
        pitch_action = self._canonical_axis(action[KEY_IDX["cameraX"]])
        if yaw_action or pitch_action:
            self.camera[3] += yaw_action * self.camera_degrees_per_unit
            self.camera[4] = np.clip(
                self.camera[4] + pitch_action * self.camera_degrees_per_unit,
                -89, 89)
            changed = True
        if changed:
            self.state_version += 1
        self.steps += 1
        return BridgeResult(events=events, step_ms=(perf_counter() - t0) * 1000,
                            state_version=self.state_version)

    def snapshot(self):
        return {
            "voxels": self.voxels.copy(), "camera": self.camera.copy(),
            "selected_tool": self.selected_tool,
            "selected_hotbar_slot": self.selected_hotbar_slot,
            "hotbar_profile": self.hotbar_profile,
            "target_block": self.target_block_id,
            "target_instance_id": self.target_instance_id,
            "target_position": self.target_world_position(),
            "target_present": self.target_present,
            "break_progress": self.break_progress,
            "inventory": dict(self.inventory), "state_version": self.state_version,
            "center_hit": self.raycast_center(),
            "target_projection": self.project_target(),
        }
