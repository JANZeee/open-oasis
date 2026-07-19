"""Prepare the exact V4.1 two-view counterfactual Adapter cache.

The producer independently re-derives both selected views and every binary
mask from the immutable N00--N15 receipts.  RGB files are referenced in place;
they are never copied or rewritten.  The sealed Z groups are never opened.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import build_minecraft_spatial_adapter_v41_dataset as build
from bridge_state import BRIDGE_STATE_DIM, BridgeStateV1


ROOT = build.ROOT
DATASET_ROOT = build.DATASET_ROOT
SOURCE_INDEX = build.SOURCE_INDEX
SOURCE_REPORT = build.SOURCE_REPORT
OUTPUT_MANIFEST = build.PREPARED_MANIFEST
OUTPUT_TENSORS = build.TENSORS
OUTPUT_REPORT = build.PREPARATION_REPORT
OUTPUT_MASKS = DATASET_ROOT / "masks"

GROUP_IDS = build.GROUP_IDS
VIEW_IDS = build.VIEW_IDS
PAIRED_SCENARIOS = ("break_revisit", "no_attack_revisit")
ACTION_BOOLEAN_FIELDS = (
    "inventory", "forward", "back", "left", "right", "jump", "sneak",
    "sprint", "swap_hands", "attack", "use", "pick_item", "drop",
)
BLOCK_ID = {
    "minecraft:air": 0,
    "minecraft:grass_block": 1,
    "minecraft:dirt": 2,
    "minecraft:stone": 3,
    "minecraft:oak_log": 4,
    "minecraft:oak_wood": 4,
    "minecraft:sand": 5,
}
TRAINING_TARGET_BLOCKS = {
    "minecraft:grass_block", "minecraft:dirt", "minecraft:stone",
    "minecraft:oak_log",
}

# This is an independent producer implementation of the preregistered mask
# algorithm.  The frozen verifier carries a separate implementation and
# requires bitwise equality to the receipt-bound RGB recomputation.
IMAGE_SIZE_WH = (640, 360)
DIFFERENCE_THRESHOLD_INCLUSIVE = 8
CONNECTED_COMPONENTS_CONNECTIVITY = 8
MINIMUM_LARGEST_COMPONENT_FRACTION = 0.80
CLOSE_KERNEL_HW = (5, 5)
DILATION_KERNEL_HW = (3, 3)
DILATION_ITERATIONS = 1
MINIMUM_MASK_PIXELS = 500
MAXIMUM_MASK_FRACTION = 0.13
MAXIMUM_OUTSIDE_PAIR_RGB_MAE = 0.50

PREPARED_ROW_FIELDS = {
    "sample_index", "pair_id", "view_id", "group_id", "state",
    "source_episode_id", "source_scenario",
    "source_episode_receipt_sha256", "source_session_tree_sha256",
    "source_rgb_index", "source_tick_index", "source_frame_index",
    "source_session_file", "source_frame_content_sha256",
    "camera_signature", "action_is_zero", "target_block_id",
    "rgb_path", "rgb_sha256", "mask_path", "mask_sha256",
    "patch_mask_sum", "latent_mask_sum",
}


def finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"non-numeric value: {label}")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite value: {label}")
    return result


def camera_signature(frame: dict, label: str) -> list[float]:
    camera = frame.get("camera")
    position = camera.get("position") if isinstance(camera, dict) else None
    if not isinstance(position, list) or len(position) != 3:
        raise RuntimeError(f"camera position is missing: {label}")
    values = [
        *position, camera.get("yaw_deg"), camera.get("pitch_deg"),
        camera.get("vertical_fov_deg"),
    ]
    return [finite(value, f"{label}[{index}]")
            for index, value in enumerate(values)]


def raw_contract(rgb: list[dict], frames: list[dict], ticks: list[dict],
                 label: str) -> None:
    if (not rgb or not frames or not ticks
            or [row.get("index") for row in rgb] != list(range(len(rgb)))
            or [row.get("index") for row in frames] != list(range(len(frames)))
            or [row.get("index") for row in ticks] != list(range(len(ticks)))):
        raise RuntimeError(f"raw index contract changed: {label}")
    previous_tick = -1
    paths = set()
    for position, row in enumerate(rgb):
        tick = row.get("latest_tick_index")
        frame = row.get("source_frame_index")
        path = row.get("path")
        if (isinstance(tick, bool) or not isinstance(tick, int)
                or isinstance(frame, bool) or not isinstance(frame, int)
                or not 0 <= tick < len(ticks) or not 0 <= frame < len(frames)
                or tick <= previous_tick or not isinstance(path, str)
                or not path.startswith("rgb/") or not path.endswith(".png")
                or path in paths
                or frames[frame].get("latest_tick_index") != tick):
            raise RuntimeError(f"raw RGB mapping changed: {label}[{position}]")
        camera_signature(frames[frame], f"{label}.frame[{frame}]")
        previous_tick = tick
        paths.add(path)


def zero_action_interval(rgb: list[dict], ticks: list[dict], position: int,
                         label: str) -> bool:
    end = rgb[position]["latest_tick_index"]
    start = rgb[position - 1]["latest_tick_index"] + 1 if position else 0
    if not 0 <= start <= end < len(ticks):
        raise RuntimeError(f"invalid RGB action interval: {label}")
    for tick_index in range(start, end + 1):
        tick = ticks[tick_index]
        state = tick.get("input_state")
        action = tick.get("derived_action_25d")
        if not isinstance(state, dict):
            raise RuntimeError(f"input state is missing: {label}@{tick_index}")
        if not isinstance(action, list) or len(action) != 25:
            raise RuntimeError(f"action shape changed: {label}@{tick_index}")
        values = [finite(value, f"{label}.action[{index}]@{tick_index}")
                  for index, value in enumerate(action)]
        hotbar = state.get("hotbar_keys")
        if (any(state.get(field) is not False for field in ACTION_BOOLEAN_FIELDS)
                or not isinstance(hotbar, list) or len(hotbar) != 9
                or any(value is not False for value in hotbar)
                or any(value != 0.0 for value in values)
                or finite(state.get("derived_yaw_delta_deg"), "yaw") != 0.0
                or finite(state.get("derived_pitch_delta_deg"), "pitch") != 0.0):
            return False
    return True


def selected_views(group_id: str, group_report: dict,
                   raw: dict[str, dict]) -> dict[str, dict[str, dict]]:
    for scenario in PAIRED_SCENARIOS:
        payload = raw[scenario]
        raw_contract(payload["rgb"], payload["frames"], payload["ticks"],
                     f"{group_id}.{scenario}")
    broken = raw["break_revisit"]
    intact = raw["no_attack_revisit"]
    broken_rgb = broken["rgb"]
    intact_rgb = intact["rgb"]
    if ([row["latest_tick_index"] for row in broken_rgb]
            != [row["latest_tick_index"] for row in intact_rgb]):
        raise RuntimeError(f"paired RGB schedules differ: {group_id}")
    for position in range(len(broken_rgb)):
        left = camera_signature(
            broken["frames"][broken_rgb[position]["source_frame_index"]],
            f"{group_id}.break.camera[{position}]")
        right = camera_signature(
            intact["frames"][intact_rgb[position]["source_frame_index"]],
            f"{group_id}.intact.camera[{position}]")
        if left != right:
            raise RuntimeError(f"paired camera schedules differ: {group_id}@{position}")

    group = group_report.get("group", {})
    target_block = group.get("target_block_id")
    stable_ticks = group_report.get("metrics", {}).get("stable_revisit_ticks")
    phase = group_report.get("phase_policy", {})
    if (target_block not in TRAINING_TARGET_BLOCKS
            or not isinstance(stable_ticks, list) or not stable_ticks
            or stable_ticks != sorted(set(stable_ticks))
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in stable_ticks)):
        raise RuntimeError(f"group selection inputs changed: {group_id}")

    def tracked_block(payload: dict, row: dict, label: str) -> str:
        tracked = payload["ticks"][row["latest_tick_index"]].get("tracked_voxel")
        block = tracked.get("block_id") if isinstance(tracked, dict) else None
        if not isinstance(block, str):
            raise RuntimeError(f"tracked voxel is missing: {label}")
        return block

    destroyed_positions = [
        position for position, row in enumerate(broken_rgb)
        if tracked_block(broken, row, f"{group_id}.break[{position}]")
        == "minecraft:air"]
    if not destroyed_positions:
        raise RuntimeError(f"no destroyed RGB observation: {group_id}")
    first_destroyed = destroyed_positions[0]
    initial_camera = camera_signature(
        broken["frames"][broken_rgb[0]["source_frame_index"]],
        f"{group_id}.initial_camera")
    first_motion = next((
        position for position in range(first_destroyed + 1, len(broken_rgb))
        if camera_signature(
            broken["frames"][broken_rgb[position]["source_frame_index"]],
            f"{group_id}.motion[{position}]") != initial_camera
    ), None)
    if first_motion is None or first_motion <= 0:
        raise RuntimeError(f"scripted camera motion is missing: {group_id}")
    initial_clean = first_motion - 1
    initial_tick = broken_rgb[initial_clean]["latest_tick_index"]
    if (initial_clean - first_destroyed < 8
            or initial_tick < phase.get("destroy_tick", math.inf)
            or initial_tick >= phase.get("first_fully_out_tick", -math.inf)):
        raise RuntimeError(f"initial-clean view changed: {group_id}")
    stable_tick = max(stable_ticks)
    stable_positions = [position for position, row in enumerate(broken_rgb)
                        if row["latest_tick_index"] == stable_tick]
    if len(stable_positions) != 1:
        raise RuntimeError(f"stable-revisit view is ambiguous: {group_id}")
    positions = {
        "initial_clean": initial_clean,
        "stable_revisit": stable_positions[0],
    }
    if (len(set(positions.values())) != 2
            or camera_signature(
                broken["frames"][broken_rgb[initial_clean]["source_frame_index"]],
                f"{group_id}.initial_clean")
            == camera_signature(
                broken["frames"][broken_rgb[positions["stable_revisit"]][
                    "source_frame_index"]],
                f"{group_id}.stable_revisit")):
        raise RuntimeError(f"paired view diversity changed: {group_id}")

    result: dict[str, dict[str, dict]] = {}
    for view_id, position in positions.items():
        result[view_id] = {}
        for scenario, expected in (
                ("break_revisit", "minecraft:air"),
                ("no_attack_revisit", target_block)):
            payload = raw[scenario]
            row = payload["rgb"][position]
            if (tracked_block(payload, row, f"{group_id}.{view_id}.{scenario}")
                    != expected
                    or not zero_action_interval(
                        payload["rgb"], payload["ticks"], position,
                        f"{group_id}.{view_id}.{scenario}")):
                raise RuntimeError(
                    f"selected state/action changed: {group_id}.{view_id}.{scenario}")
            frame_index = row["source_frame_index"]
            result[view_id][scenario] = {
                "position": position,
                "rgb": row,
                "tick": payload["ticks"][row["latest_tick_index"]],
                "frame": payload["frames"][frame_index],
                "camera_signature": camera_signature(
                    payload["frames"][frame_index],
                    f"{group_id}.{view_id}.{scenario}.camera"),
            }
    return result


def difference_mask(intact: np.ndarray, destroyed: np.ndarray,
                    label: str) -> tuple[np.ndarray, dict]:
    difference = np.max(np.abs(
        intact.astype(np.int16) - destroyed.astype(np.int16)), axis=2)
    raw = (difference >= DIFFERENCE_THRESHOLD_INCLUSIVE).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw, connectivity=CONNECTED_COMPONENTS_CONNECTIVITY)
    if count < 2:
        raise RuntimeError(f"no foreground difference component: {label}")
    areas = stats[1:, cv2.CC_STAT_AREA]
    component_label = 1 + int(np.argmax(areas))
    component = (labels == component_label).astype(np.uint8)
    component_area = int(component.sum())
    raw_area = int(raw.sum())
    dominance = component_area / max(raw_area, 1)
    if dominance < MINIMUM_LARGEST_COMPONENT_FRACTION:
        raise RuntimeError(f"fragmented RGB difference: {label}: {dominance}")
    mask = cv2.morphologyEx(
        component, cv2.MORPH_CLOSE, np.ones(CLOSE_KERNEL_HW, np.uint8))
    mask = cv2.dilate(
        mask, np.ones(DILATION_KERNEL_HW, np.uint8),
        iterations=DILATION_ITERATIONS)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise RuntimeError(f"mask contour count changed: {label}: {len(contours)}")
    cv2.drawContours(mask, contours, -1, color=1, thickness=cv2.FILLED)
    area = int(mask.sum())
    maximum = int(mask.shape[0] * mask.shape[1] * MAXIMUM_MASK_FRACTION)
    if not MINIMUM_MASK_PIXELS <= area <= maximum:
        raise RuntimeError(f"mask area is implausible: {label}: {area}")
    outside = mask == 0
    outside_mae = float(np.abs(
        intact.astype(np.float32) - destroyed.astype(np.float32))[outside].mean())
    if (not math.isfinite(outside_mae)
            or outside_mae > MAXIMUM_OUTSIDE_PAIR_RGB_MAE):
        raise RuntimeError(f"outside-pair RGB MAE changed: {label}: {outside_mae}")
    ys, xs = np.nonzero(mask)
    return (mask * 255).astype(np.uint8), {
        "raw_difference_pixels": raw_area,
        "largest_component_pixels": component_area,
        "largest_component_fraction": dominance,
        "mask_pixels": area,
        "mask_fraction": area / float(mask.shape[0] * mask.shape[1]),
        "mask_bbox_xyxy": [
            int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "outside_pair_rgb_mae": outside_mae,
    }


def map_block(value: object, label: str) -> int:
    if not isinstance(value, str) or value not in BLOCK_ID:
        raise RuntimeError(f"unsupported BridgeState block: {label}: {value}")
    return BLOCK_ID[value]


def selected_tool(input_state: dict, label: str) -> int:
    item = input_state.get("selected_item_id")
    if item in (None, "minecraft:air"):
        return 0
    if isinstance(item, str):
        for suffix, value in (("_shovel", 1), ("_pickaxe", 2), ("_axe", 3)):
            if item.endswith(suffix):
                return value
    raise RuntimeError(f"unsupported selected tool: {label}: {item}")


def make_bridge_state(group_id: str, target_block_id: str, state: str,
                      tick: dict, frame: dict, bbox: list[int]) -> np.ndarray:
    tracked = tick.get("tracked_voxel")
    local = tick.get("local_voxels")
    input_state = tick.get("input_state")
    if (not isinstance(tracked, dict) or not isinstance(local, dict)
            or not isinstance(input_state, dict)):
        raise RuntimeError(f"raw state inputs are missing: {group_id}.{state}")
    present = state == "intact"
    expected_current = target_block_id if present else "minecraft:air"
    if (tracked.get("present") is not present
            or tracked.get("block_id") != expected_current):
        raise RuntimeError(f"tracked voxel/state disagreement: {group_id}.{state}")

    origin = np.asarray(local.get("origin_world_xyz"), dtype=np.float32)
    camera = frame.get("camera", {})
    camera_world = np.asarray(camera.get("position"), dtype=np.float32)
    target_pos = np.asarray(tracked.get("block_pos"), dtype=np.float32)
    if (origin.shape != (3,) or camera_world.shape != (3,)
            or target_pos.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(camera_world).all()
            or not np.isfinite(target_pos).all()):
        raise RuntimeError(f"coordinate contract changed: {group_id}.{state}")

    palette = local.get("palette")
    indices = np.asarray(local.get("indices"))
    shape = local.get("shape_yzx")
    if (not isinstance(palette, list) or not palette
            or not isinstance(shape, list) or len(shape) != 3
            or indices.ndim != 1
            or indices.size != int(np.prod(shape))
            or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0 or indices.max() >= len(palette)):
        raise RuntimeError(f"local voxel contract changed: {group_id}.{state}")
    mapped = np.asarray([
        map_block(value, f"{group_id}.{state}.palette") for value in palette],
        dtype=np.int64)
    voxels = mapped[indices.astype(np.int64)].reshape(tuple(shape))

    hit = tick.get("center_hit")
    if not isinstance(hit, dict):
        raise RuntimeError(f"center hit is missing: {group_id}.{state}")
    hit_type = hit.get("type")
    hit_block = (map_block(hit.get("block_id"), f"{group_id}.{state}.hit")
                 if hit_type == "block" else 0)
    hit_target = (
        hit_type == "block" and hit.get("block_pos") == tracked.get("block_pos")
        and present)
    x0, y0, x1, y1 = bbox
    projected_x = 2.0 * ((x0 + x1 + 1) / 2.0) / IMAGE_SIZE_WH[0] - 1.0
    projected_y = 2.0 * ((y0 + y1 + 1) / 2.0) / IMAGE_SIZE_WH[1] - 1.0
    snapshot = {
        "camera": [
            *[float(value) for value in camera_world - origin],
            finite(camera.get("yaw_deg"), "camera.yaw"),
            finite(camera.get("pitch_deg"), "camera.pitch"),
            finite(camera.get("vertical_fov_deg"), "camera.fov"),
        ],
        "selected_tool": selected_tool(input_state, f"{group_id}.{state}"),
        "selected_hotbar_slot": input_state.get("selected_hotbar_slot"),
        "target_block": map_block(target_block_id, f"{group_id}.target"),
        "target_instance_id": int(group_id[1:]) + 1,
        "target_position": (target_pos + 0.5 - origin).tolist(),
        "target_present": present,
        "break_progress": 0.0 if present else 1.0,
        "center_hit": {
            "block_id": hit_block,
            "instance_id": int(group_id[1:]) + 1 if hit_target else 0,
            "depth": finite(hit.get("eye_distance", 0.0), "center_hit.depth"),
        },
        "voxels": voxels,
        "inventory": {},
        "state_version": tracked.get("version"),
        "target_projection": {
            "x": projected_x, "y": projected_y, "visible": present,
        },
    }
    vector = BridgeStateV1(snapshot=snapshot, event_kinds=()).pack()
    block_feature = 20 + map_block(target_block_id, f"{group_id}.target")
    if (vector.shape != (BRIDGE_STATE_DIM,) or vector.dtype != np.float32
            or float(vector[0]) != 1.0
            or float(vector[30]) != float(present)
            or float(vector[31]) != float(not present)
            or float(vector[58]) != float(present)
            or float(vector[block_feature]) != 1.0
            or np.count_nonzero(vector[20:26]) != 1
            or np.count_nonzero(vector[59:]) != 0):
        raise RuntimeError(f"BridgeState semantic invariant failed: {group_id}.{state}")
    return vector


def load_receipted_raw(source_row: dict) -> tuple[dict, dict[str, str]]:
    receipt_path = build.verified_artifact(
        source_row.get("episode_receipt"),
        f"episode receipt {source_row.get('episode_id')}")
    receipt = build.load_json(receipt_path)
    episode_id = source_row["episode_id"]
    if (receipt.get("episode_id") != episode_id
            or receipt.get("session") != source_row.get("session")
            or receipt.get("session_manifest", {}).get("tree_sha256")
            != source_row.get("session_tree_sha256")):
        raise RuntimeError(f"source receipt lineage changed: {episode_id}")
    file_map = {row["path"]: row["sha256"]
                for row in receipt["session_manifest"]["files"]}
    raw = {}
    for filename in ("rgb.jsonl", "frames.jsonl", "ticks.jsonl"):
        path = build.verified_artifact({
            "path": f"{receipt['session']}/{filename}",
            "sha256": file_map.get(filename),
        }, f"raw {episode_id}.{filename}")
        raw[filename.removesuffix(".jsonl")] = build.read_jsonl(path)
    return raw, file_map


def load_rgb(session: str, row: dict, file_map: dict[str, str],
             label: str) -> tuple[np.ndarray, Path, str]:
    relative = row["path"]
    digest = file_map.get(relative)
    path = build.verified_artifact({
        "path": f"{session}/{relative}", "sha256": digest,
    }, f"selected RGB {label}")
    with Image.open(path) as image:
        if image.size != IMAGE_SIZE_WH:
            raise RuntimeError(f"selected RGB dimensions changed: {label}: {image.size}")
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return array, path, digest


def main() -> None:
    collection_record, lock = build.collection_record_and_payload()
    if (DATASET_ROOT.is_symlink() or not DATASET_ROOT.is_dir()
            or {path.name for path in DATASET_ROOT.iterdir()}
            != {SOURCE_INDEX.name, SOURCE_REPORT.name}):
        raise RuntimeError("preparation requires exactly the committed source stage")
    source_report = build.load_json(SOURCE_REPORT)
    source_rows = build.read_jsonl(SOURCE_INDEX)
    if (source_report.get("schema") != "oasis_v41_source_build_report"
            or source_report.get("status") != "PASS"
            or source_report.get("training_collection_lock") != collection_record
            or source_report.get("source_index") != build.artifact_record(SOURCE_INDEX)
            or source_report.get("canonical_rows_sha256")
            != build.canonical_sha256(source_rows)
            or len(source_rows) != 48
            or {row.get("episode_id") for row in source_rows} != {
                f"{group_id}_{scenario}" for group_id in GROUP_IDS
                for scenario in build.SCENARIOS}):
        raise RuntimeError("source index is not the locked 48-episode training set")
    for path in (OUTPUT_MANIFEST, OUTPUT_TENSORS, OUTPUT_REPORT, OUTPUT_MASKS):
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"preparation output is not pristine: {path}")
    stage = DATASET_ROOT / ".preparation.pending"
    if stage.exists() or stage.is_symlink():
        raise RuntimeError(f"partial preparation transaction exists: {stage}")
    stage_masks = stage / "masks"
    stage_masks.mkdir(parents=True)

    source_by_episode = {row["episode_id"]: row for row in source_rows}
    group_locks = {row["group_id"]: row
                   for row in lock["training_receipts"]["groups"]}
    records: list[dict] = []
    states: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    patch_masks: list[torch.Tensor] = []
    latent_masks: list[torch.Tensor] = []
    audits = []
    try:
        for group_id in GROUP_IDS:
            group_receipt_path = build.verified_artifact({
                "path": group_locks[group_id]["path"],
                "sha256": group_locks[group_id]["sha256"],
            }, f"group receipt {group_id}")
            group_receipt = build.load_json(group_receipt_path)
            group_report_path = build.verified_artifact({
                "path": group_receipt.get("group_report"),
                "sha256": group_receipt.get("group_report_sha256"),
            }, f"group report {group_id}")
            group_report = build.load_json(group_report_path)
            target_block = group_report.get("group", {}).get("target_block_id")
            if (group_receipt.get("group_id") != group_id
                    or group_report.get("status") != "PASS"
                    or group_report.get("group_id") != group_id
                    or target_block not in TRAINING_TARGET_BLOCKS):
                raise RuntimeError(f"training group changed: {group_id}")

            raw: dict[str, dict] = {}
            file_maps: dict[str, dict[str, str]] = {}
            for scenario in PAIRED_SCENARIOS:
                episode_id = f"{group_id}_{scenario}"
                raw[scenario], file_maps[scenario] = load_receipted_raw(
                    source_by_episode[episode_id])
            views = selected_views(group_id, group_report, raw)

            for view_id in VIEW_IDS:
                pair_id = f"{group_id}_{view_id}"
                selected = views[view_id]
                images: dict[str, np.ndarray] = {}
                paths: dict[str, Path] = {}
                digests: dict[str, str] = {}
                for state, scenario in (
                        ("intact", "no_attack_revisit"),
                        ("destroyed", "break_revisit")):
                    source = source_by_episode[f"{group_id}_{scenario}"]
                    array, path, digest = load_rgb(
                        source["session"], selected[scenario]["rgb"],
                        file_maps[scenario], f"{pair_id}.{state}")
                    images[state], paths[state], digests[state] = array, path, digest
                mask_array, audit = difference_mask(
                    images["intact"], images["destroyed"], pair_id)
                staged_mask = stage_masks / f"{pair_id}.png"
                Image.fromarray(mask_array, mode="L").save(staged_mask)
                with Image.open(staged_mask) as image:
                    reloaded = np.array(image, dtype=np.uint8, copy=True)
                if (image.mode != "L" or image.size != IMAGE_SIZE_WH
                        or not np.array_equal(reloaded, mask_array)
                        or set(int(value) for value in np.unique(reloaded)) - {0, 255}):
                    raise RuntimeError(f"mask PNG round-trip changed: {pair_id}")
                mask_sha = build.file_sha256(staged_mask)
                final_mask = OUTPUT_MASKS / staged_mask.name
                mask = torch.from_numpy(
                    mask_array.astype(np.float32) / 255.0)[None, None]
                patch_mask = F.interpolate(
                    mask, size=(9, 16), mode="area")[0, 0].contiguous()
                latent_mask = F.interpolate(
                    mask, size=(18, 32), mode="area")[0, 0].contiguous()
                if (patch_mask.dtype != torch.float32
                        or latent_mask.dtype != torch.float32
                        or float(patch_mask.max()) <= 0.0
                        or float(latent_mask.sum()) <= 0.0):
                    raise RuntimeError(f"downsampled mask is empty: {pair_id}")

                for state, scenario in (
                        ("intact", "no_attack_revisit"),
                        ("destroyed", "break_revisit")):
                    source = source_by_episode[f"{group_id}_{scenario}"]
                    item = selected[scenario]
                    rgb = item["rgb"]
                    vector = make_bridge_state(
                        group_id, target_block, state, item["tick"], item["frame"],
                        audit["mask_bbox_xyxy"])
                    record = {
                        "sample_index": len(records),
                        "pair_id": pair_id,
                        "view_id": view_id,
                        "group_id": group_id,
                        "state": state,
                        "source_episode_id": source["episode_id"],
                        "source_scenario": scenario,
                        "source_episode_receipt_sha256":
                            source["episode_receipt"]["sha256"],
                        "source_session_tree_sha256": source["session_tree_sha256"],
                        "source_rgb_index": rgb["index"],
                        "source_tick_index": rgb["latest_tick_index"],
                        "source_frame_index": rgb["source_frame_index"],
                        "source_session_file": rgb["path"],
                        "source_frame_content_sha256": digests[state],
                        "camera_signature": item["camera_signature"],
                        "action_is_zero": True,
                        "target_block_id": target_block,
                        "rgb_path": paths[state].relative_to(ROOT).as_posix(),
                        "rgb_sha256": digests[state],
                        "mask_path": final_mask.relative_to(ROOT).as_posix(),
                        "mask_sha256": mask_sha,
                        "patch_mask_sum": float(patch_mask.sum()),
                        "latent_mask_sum": float(latent_mask.sum()),
                    }
                    if set(record) != PREPARED_ROW_FIELDS:
                        raise AssertionError("prepared-row schema invariant failed")
                    records.append(record)
                    states.append(torch.from_numpy(vector.copy()))
                    actions.append(torch.zeros(25, dtype=torch.float32))
                    patch_masks.append(patch_mask.clone())
                    latent_masks.append(latent_mask.clone())
                audits.append({
                    "group_id": group_id,
                    "pair_id": pair_id,
                    "view_id": view_id,
                    "mask_sha256": mask_sha,
                    **audit,
                })

        if (len(records) != 64 or len(audits) != 32
                or [row["sample_index"] for row in records] != list(range(64))
                or {row["group_id"] for row in records} != set(GROUP_IDS)):
            raise RuntimeError("prepared sample count/identity changed")
        tensors = {
            "format_version": 1,
            "bridge_state_schema_version": 1,
            "states": torch.stack(states).to(dtype=torch.float32).contiguous(),
            "actions": torch.stack(actions).to(dtype=torch.float32).contiguous(),
            "patch_masks": torch.stack(patch_masks).to(dtype=torch.float32).contiguous(),
            "latent_masks": torch.stack(latent_masks).to(dtype=torch.float32).contiguous(),
        }
        expected_shapes = {
            "states": (64, 64), "actions": (64, 25),
            "patch_masks": (64, 9, 16), "latent_masks": (64, 18, 32),
        }
        if (any(tuple(tensors[key].shape) != shape
                for key, shape in expected_shapes.items())
                or any(tensors[key].dtype != torch.float32 for key in expected_shapes)
                or int(torch.count_nonzero(tensors["actions"]).item()) != 0
                or any(not bool(torch.isfinite(tensors[key]).all())
                       for key in expected_shapes)):
            raise RuntimeError("control tensor contract changed")

        manifest_payload = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n" for row in records).encode("utf-8")
        staged_manifest = stage / OUTPUT_MANIFEST.name
        staged_manifest.write_bytes(manifest_payload)
        staged_tensors = stage / OUTPUT_TENSORS.name
        torch.save(tensors, staged_tensors)
        report = {
            "schema": "oasis_v41_preparation_report",
            "schema_version": 1,
            "status": "PASS",
            "source_index": build.artifact_record(SOURCE_INDEX),
            "prepared_manifest": {
                "path": OUTPUT_MANIFEST.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(manifest_payload).hexdigest(),
            },
            "cached_tensors": {
                "path": OUTPUT_TENSORS.relative_to(ROOT).as_posix(),
                "sha256": build.file_sha256(staged_tensors),
            },
            "prepared_rows_sha256": build.canonical_sha256(records),
            "records": 64,
            "pairs": 32,
            "groups": list(GROUP_IDS),
            "view_ids": list(VIEW_IDS),
            "selection_policy": build.SELECTION_POLICY,
            "mask_policy": {
                "image_size_wh": list(IMAGE_SIZE_WH),
                "difference_threshold_inclusive": DIFFERENCE_THRESHOLD_INCLUSIVE,
                "connected_components_connectivity":
                    CONNECTED_COMPONENTS_CONNECTIVITY,
                "minimum_largest_component_fraction":
                    MINIMUM_LARGEST_COMPONENT_FRACTION,
                "morphological_close_kernel_hw": list(CLOSE_KERNEL_HW),
                "dilation_kernel_hw": list(DILATION_KERNEL_HW),
                "dilation_iterations": DILATION_ITERATIONS,
                "minimum_mask_pixels": MINIMUM_MASK_PIXELS,
                "maximum_mask_fraction": MAXIMUM_MASK_FRACTION,
                "maximum_outside_pair_rgb_mae":
                    MAXIMUM_OUTSIDE_PAIR_RGB_MAE,
            },
            "pair_audits": audits,
            "blind_group_payloads_indexed": [],
        }
        staged_report = stage / OUTPUT_REPORT.name
        staged_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        os.replace(stage_masks, OUTPUT_MASKS)
        os.replace(staged_manifest, OUTPUT_MANIFEST)
        os.replace(staged_tensors, OUTPUT_TENSORS)
        os.replace(staged_report, OUTPUT_REPORT)
        stage.rmdir()
    except Exception:
        # Leave any already-committed final artifact fail-closed as crash
        # evidence.  A pristine staged tree is removed only before commit.
        if stage.exists() and not any(
                path.exists() for path in (
                    OUTPUT_MASKS, OUTPUT_MANIFEST, OUTPUT_TENSORS, OUTPUT_REPORT)):
            import shutil
            shutil.rmtree(stage)
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
