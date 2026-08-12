#!/usr/bin/env python3
"""Build a Train/Dev-separated causal H11 cache for a short DDIM rollout.

This is deliberately not a reference bank.  It freezes the VAE to encode only
the observed RGB frames belonging to the requested split, translates the raw
Minecraft recorder-v3 evidence through the explicit State Spine V2 projector,
and preserves three-frame causal windows around small turns, destruction, and
placement.  H11 Test is never an accepted input to this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from bridge_state_v2 import STATE_SPINE_V2_DIM
from build_minecraft_pilot_dataset import ACTION_KEYS, CAMERA_INDICES
from build_visual_coupler_v7_train_cache import (
    LATENT_H,
    LATENT_W,
    PATCH_H,
    PATCH_W,
    downsample_masks,
    encode_images,
    sha256,
)
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from state_spine_h11_replay import project_session


ROOT = Path(__file__).resolve().parent
PLAN_BY_SPLIT = {
    "train": ROOT / "outputs/state_spine_h11_ground_triplet_train/plan.json",
    "dev": ROOT / "outputs/state_spine_h11_ground_triplet_dev/plan.json",
}
OUTPUT_BY_SPLIT = {
    # Revision-2 H11 caches contain the superseded double-placement capture.
    # Keep them as historical evidence, but never overwrite or reuse them for
    # the repaired single-target r4 protocol.
    "train": ROOT / "outputs/state_spine_h11_sequence_train_cache_r4",
    "dev": ROOT / "outputs/state_spine_h11_sequence_dev_cache_r4",
}
EXPECTED_PLAN_STATUS = {
    "train": "PASS_H11_TRAIN_CAPTURE",
    "dev": "PASS_H11_DEV_CAPTURE",
}
RGB_SIZE = (640, 360)

# Each source RGB is a true observation.  The following three RGB observations
# are causal targets generated in sequence by the eventual OASIS rollout.
# We use the outward half of each 12-degree turn; this is intentionally a
# short-overlap protocol, not off-screen memory.
SEQUENCES = (
    ("v0_intact_turn_out", 40, (42, 44, 46), "intact_turn"),
    ("destroy_transition", 156, (158, 160, 162), "destroy"),
    ("v1_destroyed_turn_out", 176, (178, 180, 182), "destroyed_turn"),
    ("place_transition", 226, (228, 230, 232), "place"),
    ("v2_placed_turn_out", 244, (246, 248, 250), "placed_turn"),
)
ANCHORS_BY_VERSION = {
    0: (24, 72),
    1: (168, 208),
    2: (240, 276),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def tensor_digest(value: torch.Tensor) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rgb_path(session: Path, by_tick: dict[int, dict], tick: int) -> Path:
    if tick not in by_tick:
        raise RuntimeError(f"missing exact H11 RGB tick {tick}: {session}")
    path = session / by_tick[tick]["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        if image.size != RGB_SIZE:
            raise RuntimeError(f"unexpected H11 RGB size {image.size}: {path}")
    return path


def aggregate_controller_action(
        raw_ticks: list[dict], previous_tick: int, target_tick: int) -> torch.Tensor:
    if not 0 <= previous_tick < target_tick < len(raw_ticks):
        raise ValueError("invalid causal H11 action interval")
    action = np.zeros(len(ACTION_KEYS), dtype=np.float32)
    rows = raw_ticks[previous_tick + 1:target_tick + 1]
    if len(rows) != target_tick - previous_tick:
        raise RuntimeError("H11 action interval was truncated")
    for row in rows:
        value = np.asarray(row.get("controller_action_25d"), dtype=np.float32)
        if value.shape != (len(ACTION_KEYS),) or not np.isfinite(value).all():
            raise RuntimeError("invalid H11 controller_action_25d")
        for index in range(len(ACTION_KEYS)):
            if index in CAMERA_INDICES:
                action[index] += value[index]
            else:
                action[index] = max(action[index], value[index])
    yaw = sum(float(row["camera_command"]["yaw_delta_deg"]) for row in rows) / 40.0
    pitch = sum(float(row["camera_command"]["pitch_delta_deg"]) for row in rows) / 40.0
    if not (np.isclose(action[15], pitch, atol=1.0e-6)
            and np.isclose(action[16], yaw, atol=1.0e-6)):
        raise RuntimeError("H11 controller camera action disagrees with camera command")
    return torch.from_numpy(action)


def state_name(record) -> str:
    version = int(record.snapshot["object_lifecycle_version"])
    present = bool(record.snapshot["target_present"])
    expected = {
        0: (True, "stable_intact", "intact"),
        1: (False, "stable_destroyed", "destroyed"),
        2: (True, "stable_placed", "placed"),
    }
    if (version not in expected
            or (present, record.snapshot["object_visual_state"])
            != expected[version][:2]):
        raise RuntimeError("H11 lifecycle / visual-state contract changed")
    return expected[version][2]


def anchor_paths(session: Path) -> dict[tuple[int, int], Path]:
    result = {}
    for path in session.glob("scene_voxels_v???_t???.json"):
        bits = path.stem.split("_")
        result[(int(bits[2][1:]), int(bits[3][1:]))] = path
    return result


def select_causal_anchor(paths: dict[tuple[int, int], Path], version: int,
                         target_tick: int) -> Path | None:
    candidates = [
        (tick, path) for (candidate_version, tick), path in paths.items()
        if candidate_version == version and tick <= target_tick
    ]
    return max(candidates)[1] if candidates else None


def verify_session(row: dict, session: Path, raw_ticks: list[dict], projected: list) -> None:
    if len(raw_ticks) != 320 or len(projected) != 320:
        raise RuntimeError(f"H11 session is not the accepted 320-tick protocol: {row['episode_id']}")
    if any(bool(tick.get("paused", False)) for tick in raw_ticks):
        raise RuntimeError(f"H11 session contains paused ticks: {row['episode_id']}")
    report_path = session / "state_spine_v3_to_v2_report.json"
    if not report_path.is_file():
        raise RuntimeError(f"missing V3->V2 conversion receipt: {session}")
    report = json.loads(report_path.read_text())
    if report.get("status") != "PASS_H11_RECORDER_V3_TO_STATE_SPINE_V2":
        raise RuntimeError(f"H11 conversion receipt did not pass: {session}")
    paths = anchor_paths(session)
    for version, ticks in ANCHORS_BY_VERSION.items():
        for tick in ticks:
            path = paths.get((version, tick))
            if path is None:
                raise RuntimeError(f"missing H11 anchor v{version}@{tick}: {session}")
            payload = json.loads(path.read_text())
            if (payload.get("capture_kind") != "declared_stable_anchor"
                    or payload.get("captured_tick_index") != tick
                    or payload.get("tracked_object_version") != version):
                raise RuntimeError(f"invalid H11 anchor v{version}@{tick}: {path}")
    for tick in (40, 42, 44, 46, 156, 158, 160, 162, 176, 178, 180, 182,
                 226, 228, 230, 232, 244, 246, 248, 250):
        if projected[tick].raw_tick_index != tick:
            raise RuntimeError("H11 projected tick ordering changed")
        mask, geometry = cube_mask(raw_ticks[tick])
        if not geometry["visible"] or geometry["bbox"] is None or float(mask.sum()) <= 0:
            raise RuntimeError(f"H11 target projection invalid at t{tick}: {row['episode_id']}")


def accepted_plan(split: str) -> dict:
    plan = json.loads(PLAN_BY_SPLIT[split].read_text())
    if (plan.get("status") != EXPECTED_PLAN_STATUS[split]
            or plan.get("data_split") != split
            or int(plan.get("collector_implementation_revision", 0)) < 4
            or plan.get("oasis_or_vae_called") is not False
            or plan.get("visual_coupler_training_performed") is not False):
        raise RuntimeError(f"H11 {split} plan is not an accepted raw-data source")
    rows = plan.get("episodes", [])
    expected_count = 6 if split == "train" else 1
    if len(rows) != expected_count or any(row.get("split") != split or row.get("status") != "PASS"
                                           for row in rows):
        raise RuntimeError(f"H11 {split} plan rows changed")
    if split == "train":
        if {row["scene_id"] for row in rows} != {f"p4_t{index:02d}" for index in range(6)}:
            raise RuntimeError("H11 Train scene boundary changed")
    elif rows[0].get("scene_id") != "p4_d01":
        raise RuntimeError("H11 Dev source must be the isolated p4_d01 scene")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    args = parser.parse_args()
    split = args.split
    output = OUTPUT_BY_SPLIT[split]
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("H11 sequence cache output must be new or empty")
    plan = accepted_plan(split)
    output.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    states, actions = [], []
    patch_masks, latent_masks, support_masks, boundary_masks = [], [], [], []
    target_paths: list[Path] = []
    sequence_prompt_paths: list[Path] = []
    all_encode_paths: list[Path] = []
    sequence_index = 0
    for episode in plan["episodes"]:
        session = ROOT / episode["session"]
        raw_ticks = read_jsonl(session / "ticks.jsonl")
        projected = project_session(session)
        verify_session(episode, session, raw_ticks, projected)
        rgb_by_tick = {int(item["latest_tick_index"]): item
                       for item in read_jsonl(session / "rgb.jsonl")}
        anchors = anchor_paths(session)
        for sequence_name, prompt_tick, target_ticks, sequence_kind in SEQUENCES:
            prompt = rgb_path(session, rgb_by_tick, prompt_tick)
            sequence_prompt_paths.append(prompt)
            all_encode_paths.append(prompt)
            previous_tick = prompt_tick
            for sequence_offset, target_tick in enumerate(target_ticks):
                target = rgb_path(session, rgb_by_tick, target_tick)
                record = projected[target_tick]
                raw = raw_ticks[target_tick]
                mask, geometry = cube_mask(raw)
                if not geometry["visible"] or geometry["bbox"] is None:
                    raise RuntimeError(f"invalid H11 sequence mask at t{target_tick}")
                patch, latent, support, boundary = downsample_masks(
                    torch.from_numpy(mask.astype(np.float32) / 255.0))
                action = aggregate_controller_action(raw_ticks, previous_tick, target_tick)
                lifecycle = int(record.snapshot["object_lifecycle_version"])
                anchor = select_causal_anchor(anchors, lifecycle, target_tick)
                records.append({
                    "record_index": len(records),
                    "sequence_index": sequence_index,
                    "sequence_id": f"{episode['episode_id']}::{sequence_name}",
                    "sequence_kind": sequence_kind,
                    "sequence_offset": sequence_offset,
                    "scene_id": episode["scene_id"],
                    "episode_id": episode["episode_id"],
                    "split": split,
                    "target_block_id": episode["target_block_id"],
                    "prompt_rgb_path": str(prompt.relative_to(ROOT)),
                    "prompt_rgb_sha256": sha256(prompt),
                    "previous_rgb_tick": previous_tick,
                    "target_rgb_tick": target_tick,
                    "target_rgb_path": str(target.relative_to(ROOT)),
                    "target_rgb_sha256": sha256(target),
                    "action_tick_range_inclusive": [previous_tick + 1, target_tick],
                    "raw_recorder_schema_version": 3,
                    "state_spine_schema_version": 2,
                    "state_sha256": tensor_digest(torch.from_numpy(record.vector)),
                    "object_lifecycle_version": lifecycle,
                    "object_visual_state": state_name(record),
                    "interaction_phase": record.result.interaction_transition_phase,
                    "event_kinds": [event.kind for event in record.result.events],
                    "selected_hotbar_slot": int(record.snapshot["selected_hotbar_slot"]),
                    "selected_tool": int(record.snapshot["selected_tool"]),
                    "selected_item_block_id": int(record.snapshot["selected_item_block_id"]),
                    "inventory": dict(record.snapshot["inventory"]),
                    "placement_support_valid": bool(record.snapshot["placement_support_valid"]),
                    "mask_bbox_xyxy_exclusive": [int(value) for value in geometry["bbox"]],
                    "causal_anchor_path": (
                        str(anchor.relative_to(ROOT)) if anchor is not None else None),
                    "causal_anchor_sha256": sha256(anchor) if anchor is not None else None,
                    "reference_policy": "none; no RGB/latent reference is fed to this first Coupler pilot",
                })
                states.append(torch.from_numpy(record.vector.copy()))
                actions.append(action)
                patch_masks.append(patch)
                latent_masks.append(latent)
                support_masks.append(support)
                boundary_masks.append(boundary)
                target_paths.append(target)
                all_encode_paths.append(target)
                previous_tick = target_tick
            sequence_index += 1

    encoded, encoding = encode_images(all_encode_paths)
    tensors = {
        "format_version": 1,
        "protocol_id": f"state_spine_h11_short_causal_{split}_v1",
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
        "support_masks": torch.stack(support_masks),
        "boundary_masks": torch.stack(boundary_masks),
        "target_latents": torch.stack([encoded[sha256(path)] for path in target_paths]),
        "sequence_prompt_latents": torch.stack(
            [encoded[sha256(path)] for path in sequence_prompt_paths]),
        "sequence_index": torch.tensor([row["sequence_index"] for row in records], dtype=torch.int64),
        "sequence_offset": torch.tensor([row["sequence_offset"] for row in records], dtype=torch.int64),
    }
    expected_records = len(plan["episodes"]) * len(SEQUENCES) * 3
    expected_sequences = len(plan["episodes"]) * len(SEQUENCES)
    expected_shapes = {
        "states": (expected_records, STATE_SPINE_V2_DIM),
        "actions": (expected_records, len(ACTION_KEYS)),
        "patch_masks": (expected_records, PATCH_H, PATCH_W),
        "latent_masks": (expected_records, LATENT_H, LATENT_W),
        "support_masks": (expected_records, PATCH_H, PATCH_W),
        "boundary_masks": (expected_records, PATCH_H, PATCH_W),
        "target_latents": (expected_records, 16, LATENT_H, LATENT_W),
        "sequence_prompt_latents": (expected_sequences, 16, LATENT_H, LATENT_W),
        "sequence_index": (expected_records,),
        "sequence_offset": (expected_records,),
    }
    for key, shape in expected_shapes.items():
        value = tensors[key]
        if tuple(value.shape) != shape or not torch.isfinite(value.float()).all():
            raise RuntimeError(f"invalid H11 cache tensor {key}: {tuple(value.shape)}")
    if torch.any(tensors["patch_masks"] > tensors["support_masks"] + 1.0e-6):
        raise RuntimeError("H11 support mask does not contain target mask")
    if sorted(set(tensors["sequence_offset"].tolist())) != [0, 1, 2]:
        raise RuntimeError("H11 sequence offsets changed")
    if not any(row["sequence_kind"] == "destroy" and "block_destroyed" in row["event_kinds"]
               for row in records):
        raise RuntimeError("H11 cache lost the terminal destroy transition")
    if not any(row["sequence_kind"] == "place" and "block_placed" in row["event_kinds"]
               for row in records):
        raise RuntimeError("H11 cache lost the terminal placement transition")
    if not any(abs(float(action[16])) > 1.0e-5 for action in actions):
        raise RuntimeError("H11 cache lost controller yaw actions")
    if not any(abs(float(action[15])) > 1.0e-5 for action in actions):
        raise RuntimeError("H11 cache lost controller pitch actions")

    torch.save(tensors, output / "sequence_cache.pt")
    (output / "records.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records))
    state_counts = Counter(row["object_visual_state"] for row in records)
    kind_counts = Counter(row["sequence_kind"] for row in records)
    report = {
        "status": f"PASS_H11_{split.upper()}_SHORT_CAUSAL_CACHE",
        "protocol_id": tensors["protocol_id"],
        "scope": (
            "H11 split-isolated VAE cache for a three-frame causal DDIM10 pilot; "
            "no OASIS inference, Visual Coupler training, reference transport, or Test input"
        ),
        "split": split,
        "source_plan": str(PLAN_BY_SPLIT[split].relative_to(ROOT)),
        "source_plan_status": plan["status"],
        "records": len(records),
        "sequences": expected_sequences,
        "sequence_length": 3,
        "sequence_kinds": dict(kind_counts),
        "object_visual_states": dict(state_counts),
        "tensor_shapes": {key: list(value) for key, value in expected_shapes.items()},
        "encoding": encoding,
        "reference_policy": "none",
        "test_accessed": False,
        "artifacts": {"cache": "sequence_cache.pt", "manifest": "records.jsonl"},
    }
    write_json(output / "report.json", report)
    print(json.dumps({key: report[key] for key in (
        "status", "split", "records", "sequences", "sequence_kinds",
        "object_visual_states", "test_accessed",
    )}, indent=2))


if __name__ == "__main__":
    main()
