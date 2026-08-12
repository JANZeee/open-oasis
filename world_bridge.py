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


@dataclass
class StateSpineV2Result(BridgeResult):
    """Transition result for the additive break/place State Spine contract.

    ``state_version`` remains the generic snapshot revision inherited from the
    historical ``WorldBridge`` API.  Object-memory selection must instead use
    ``object_lifecycle_version``: camera or hotbar changes must not make a
    different object-memory version appear to exist.
    """

    engine_transition_revision: int = 0
    object_lifecycle_version: int = 0
    interaction_transition_phase: str = "stable_intact"
    rejection_reason: str | None = None
    interaction_receipt: dict | None = None


class StateSpineV2(WorldBridge):
    """Deterministic, additive State Spine with a real break/place lifecycle.

    This class deliberately leaves :class:`WorldBridge` and ``BridgeStateV1``
    unchanged so historical destruction-only experiments remain reproducible.
    It models the minimal H10/H11 contract:

    ``intact -> destroyed -> placed``.

    A placement requires all authoritative preconditions: the target must be
    absent, the centre ray must enter the *top face* of ``TARGET.below()``, and
    the inventory must contain exactly the target material.  No generated
    pixel, HUD overlay, or model prediction participates in this decision.
    """

    _PHASES = {
        "stable_intact",
        "stable_destroyed",
        "stable_placed",
        "attack_transition",
        "placement_transition",
    }

    def __init__(
            self, voxels, instances, camera, selected_tool, target_index,
            break_progress=0.0, hotbar_profile="canonical",
            selected_hotbar_slot=None, camera_degrees_per_unit=(10.0 / 0.30),
            *, target_block_id=None, target_instance_id=None,
            placement_hotbar_slot=1, break_gain=1.0,
            engine_transition_revision=0, object_lifecycle_version=0,
            allowed_support_block_ids=(1,), hotbar_item_by_slot=None):
        super().__init__(
            voxels, instances, camera, selected_tool, target_index,
            break_progress=break_progress, hotbar_profile=hotbar_profile,
            selected_hotbar_slot=selected_hotbar_slot,
            camera_degrees_per_unit=camera_degrees_per_unit)
        if target_block_id is not None:
            self.target_block_id = int(target_block_id)
        if self.target_block_id not in CORRECT_TOOL:
            raise ValueError("StateSpineV2 target must be a placeable non-air block")
        if target_instance_id is not None:
            self.target_instance_id = int(target_instance_id)
        if self.target_instance_id <= 0:
            raise ValueError("StateSpineV2 target_instance_id must be positive")
        self.placement_hotbar_slot = int(placement_hotbar_slot)
        if self.placement_hotbar_slot not in range(1, 10):
            raise ValueError("placement_hotbar_slot must be in 1..9")
        support_ids = tuple(int(block_id) for block_id in allowed_support_block_ids)
        if (not support_ids or len(set(support_ids)) != len(support_ids)
                or any(block_id not in range(1, 6) for block_id in support_ids)):
            raise ValueError("allowed_support_block_ids must be unique non-air block ids")
        self.allowed_support_block_ids = support_ids
        if hotbar_item_by_slot is None:
            hotbar_item_by_slot = {self.placement_hotbar_slot: self.target_block_id}
        self.hotbar_item_by_slot = {
            int(slot): int(block_id) for slot, block_id in hotbar_item_by_slot.items()
        }
        if (any(slot not in range(1, 10) for slot in self.hotbar_item_by_slot)
                or any(block_id not in range(1, 6)
                       for block_id in self.hotbar_item_by_slot.values())):
            raise ValueError("hotbar_item_by_slot must map slots 1..9 to non-air block ids")
        if self.hotbar_item_by_slot.get(self.placement_hotbar_slot) != self.target_block_id:
            raise ValueError("placement hotbar slot must hold the target material")
        self.break_gain = float(break_gain)
        if not np.isfinite(self.break_gain) or not 0 < self.break_gain <= 1:
            raise ValueError("break_gain must be finite in (0,1]")
        self.engine_transition_revision = int(engine_transition_revision)
        self.object_lifecycle_version = int(object_lifecycle_version)
        if min(self.engine_transition_revision, self.object_lifecycle_version) < 0:
            raise ValueError("lifecycle revisions must be nonnegative")
        if not (0 <= self.support_index[0] < self.voxels.shape[0]
                and 0 <= self.support_index[1] < self.voxels.shape[1]
                and 0 <= self.support_index[2] < self.voxels.shape[2]):
            raise ValueError("target support cell is out of bounds")
        self.interaction_transition_phase = self._stable_phase()
        self.last_rejection = None
        self.last_interaction_receipt = None
        if self.target_present and int(self.voxels[self.target_index]) != self.target_block_id:
            raise ValueError("present target voxel disagrees with target_block_id")
        if self.target_present and int(self.instances[self.target_index]) == 0:
            self.instances[self.target_index] = self.target_instance_id

    def _stable_phase(self):
        if not self.target_present:
            return "stable_destroyed"
        return "stable_intact" if self.object_lifecycle_version == 0 else "stable_placed"

    @property
    def support_index(self):
        y, z, x = self.target_index
        return (y - 1, z, x)

    def raycast_center(self, max_depth=8.0, step=None):
        """Exact voxel DDA centre ray with the entered block face.

        ``WorldBridge`` retains its historical stepped raycaster.  The v2
        placement contract needs the entered face, so it uses an isolated DDA
        implementation instead of changing legacy hit behaviour.
        """
        del step
        cx, cy, cz, yaw_deg, pitch_deg, _ = self.camera
        yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
        direction = np.array([
            np.sin(yaw) * np.cos(pitch),
            np.sin(pitch),
            np.cos(yaw) * np.cos(pitch),
        ], dtype=np.float64)
        if not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0:
            raise ValueError("camera direction is invalid")
        direction /= np.linalg.norm(direction)

        # DDA coordinates are [x-index, y-index, z-index].  The historical
        # volume stores [Y, Z, X] and centers X around zero in world space.
        x_offset = self.voxels.shape[2] // 2
        origin = np.array([cx + x_offset, cy, cz], dtype=np.float64)
        cell = np.floor(origin).astype(np.int64)
        axis_step = np.sign(direction).astype(np.int64)
        t_delta = np.full(3, np.inf, dtype=np.float64)
        t_max = np.full(3, np.inf, dtype=np.float64)
        for axis in range(3):
            if direction[axis] > 0:
                next_boundary = np.floor(origin[axis]) + 1.0
                t_max[axis] = (next_boundary - origin[axis]) / direction[axis]
                t_delta[axis] = 1.0 / direction[axis]
            elif direction[axis] < 0:
                next_boundary = np.floor(origin[axis])
                t_max[axis] = (origin[axis] - next_boundary) / -direction[axis]
                t_delta[axis] = 1.0 / -direction[axis]

        face_for_axis = (
            ("WEST", "EAST"),
            ("DOWN", "UP"),
            ("NORTH", "SOUTH"),
        )
        entry_face = None
        travelled = 0.0
        while travelled <= float(max_depth):
            x, y, z = (int(cell[0]), int(cell[1]), int(cell[2]))
            if (0 <= y < self.voxels.shape[0]
                    and 0 <= z < self.voxels.shape[1]
                    and 0 <= x < self.voxels.shape[2]):
                block = int(self.voxels[y, z, x])
                if block:
                    return {
                        "index_yzx": (y, z, x), "block_id": block,
                        "instance_id": int(self.instances[y, z, x]),
                        "depth": float(travelled), "face": entry_face,
                    }
            axis = int(np.argmin(t_max))
            travelled = float(t_max[axis])
            if travelled > float(max_depth):
                break
            if axis_step[axis] == 0:
                break
            cell[axis] += axis_step[axis]
            entry_face = face_for_axis[axis][0 if axis_step[axis] > 0 else 1]
            t_max[axis] += t_delta[axis]
        return {
            "index_yzx": None, "block_id": 0, "instance_id": 0,
            "depth": float(max_depth), "face": None,
        }

    def _apply_hotbar(self, action, events):
        for slot in range(1, 10):
            if action[KEY_IDX[f"hotbar.{slot}"]] > 0.5:
                tool_id = tool_for_hotbar(slot, self.hotbar_profile)
                if self.selected_hotbar_slot != slot or self.selected_tool != tool_id:
                    self.selected_hotbar_slot = slot
                    self.selected_tool = tool_id
                    events.append(BridgeEvent(
                        "tool_selected", amount=float(slot),
                        hotbar_slot=slot, tool_id=tool_id))
                    return True
                break
        return False

    def _placement_is_valid(self, hit):
        return bool(
            not self.target_present
            and hit["index_yzx"] == self.support_index
            and hit.get("face") == "UP"
            and hit.get("block_id") in self.allowed_support_block_ids
            and self.hotbar_item_by_slot.get(self.selected_hotbar_slot) == self.target_block_id
            and self.inventory.get(self.target_block_id, 0) > 0
        )

    def _receipt(self, kind, hit, accepted, reason=None):
        """Record a command's *pre-mutation* authority evidence."""
        return {
            "kind": str(kind),
            "pre_center_hit": dict(hit),
            "target_present_before": bool(self.target_present),
            "selected_hotbar_slot": int(self.selected_hotbar_slot),
            "selected_item_block_id": int(
                self.hotbar_item_by_slot.get(self.selected_hotbar_slot, 0)),
            "target_inventory_before": int(self.inventory.get(self.target_block_id, 0)),
            "accepted": bool(accepted),
            "reason": reason,
        }

    def step(self, action):
        """Apply one action under the strict v2 break/place contract."""
        t0 = perf_counter()
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (len(ACTION_KEYS),) or not np.isfinite(action).all():
            raise ValueError(f"expected finite action [{len(ACTION_KEYS)}], got {action.shape}")
        events = []
        changed = self._apply_hotbar(action, events)
        self.last_rejection = None
        self.last_interaction_receipt = None
        phase = self._stable_phase()
        attack_requested = action[KEY_IDX["attack"]] > 0.5
        use_requested = action[KEY_IDX["use"]] > 0.5
        if attack_requested and use_requested:
            self.last_rejection = "simultaneous_attack_and_use_disallowed"
            self.last_interaction_receipt = self._receipt(
                "attack_and_use", self.raycast_center(), False, self.last_rejection)
        elif attack_requested:
            hit = self.raycast_center()
            if (self.target_present
                    and hit["instance_id"] == self.target_instance_id
                    and self.selected_tool == CORRECT_TOOL[self.target_block_id]):
                self.last_interaction_receipt = self._receipt("attack", hit, True)
                self.break_progress = min(1.0, self.break_progress + self.break_gain)
                events.append(BridgeEvent(
                    "block_damaged", self.target_instance_id,
                    self.target_block_id, self.break_gain,
                    self.selected_hotbar_slot, self.selected_tool))
                changed = True
                phase = "attack_transition"
                if self.break_progress >= 1.0:
                    self.voxels[self.target_index] = 0
                    self.instances[self.target_index] = 0
                    self.inventory[self.target_block_id] = (
                        self.inventory.get(self.target_block_id, 0) + 1)
                    self.engine_transition_revision += 1
                    self.object_lifecycle_version += 1
                    events.append(BridgeEvent(
                        "block_destroyed", self.target_instance_id,
                        self.target_block_id, 1.0,
                        self.selected_hotbar_slot, self.selected_tool))
            else:
                self.last_rejection = "attack_requires_target_center_hit_and_correct_tool"
                self.last_interaction_receipt = self._receipt(
                    "attack", hit, False, self.last_rejection)

        elif use_requested:
            hit = self.raycast_center()
            if self._placement_is_valid(hit):
                self.last_interaction_receipt = self._receipt("use", hit, True)
                self.voxels[self.target_index] = self.target_block_id
                self.instances[self.target_index] = self.target_instance_id
                self.break_progress = 0.0
                self.inventory[self.target_block_id] -= 1
                if self.inventory[self.target_block_id] == 0:
                    del self.inventory[self.target_block_id]
                self.engine_transition_revision += 1
                self.object_lifecycle_version += 1
                events.append(BridgeEvent(
                    "block_placed", self.target_instance_id,
                    self.target_block_id, -1.0,
                    self.selected_hotbar_slot, self.selected_tool))
                changed = True
                phase = "placement_transition"
            else:
                self.last_rejection = "place_requires_support_top_face_selected_slot_and_inventory"
                self.last_interaction_receipt = self._receipt(
                    "use", hit, False, self.last_rejection)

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
        self.interaction_transition_phase = phase
        if phase not in self._PHASES:
            raise AssertionError("invalid StateSpineV2 interaction phase")
        return StateSpineV2Result(
            events=events, step_ms=(perf_counter() - t0) * 1000,
            state_version=self.state_version,
            engine_transition_revision=self.engine_transition_revision,
            object_lifecycle_version=self.object_lifecycle_version,
            interaction_transition_phase=self.interaction_transition_phase,
            rejection_reason=self.last_rejection,
            interaction_receipt=self.last_interaction_receipt)

    def snapshot(self):
        snapshot = super().snapshot()
        hit = snapshot["center_hit"]
        snapshot.update({
            "state_semantics_version": 2,
            "snapshot_revision": int(self.state_version),
            "engine_physical_present": bool(self.target_present),
            "engine_transition_revision": int(self.engine_transition_revision),
            "object_lifecycle_version": int(self.object_lifecycle_version),
            "interaction_transition_phase": self.interaction_transition_phase,
            "object_visual_state": self._stable_phase(),
            "placement_hotbar_slot": int(self.placement_hotbar_slot),
            "selected_item_block_id": int(
                self.hotbar_item_by_slot.get(self.selected_hotbar_slot, 0)),
            "placement_support_valid": bool(
                not self.target_present
                and hit["index_yzx"] == self.support_index
                and hit.get("face") == "UP"
                and hit.get("block_id") in self.allowed_support_block_ids),
            "placement_inventory_available": bool(
                self.inventory.get(self.target_block_id, 0) > 0),
            "last_interaction_receipt": self.last_interaction_receipt,
        })
        return snapshot
