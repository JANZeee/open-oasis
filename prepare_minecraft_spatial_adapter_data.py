"""Prepare one authoritative stable sample per Minecraft v2 episode.

This intentionally does not count repeated stable frames as independent data.
`break_revisit` and `no_attack_revisit` are supervision; `attack_miss` is kept
as a negative-control set only.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from bridge_state import BRIDGE_STATE_DIM, BridgeStateV1


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/minecraft_controlled_v2"
OUTPUT = ROOT / "outputs/spatial_state_adapter"
BLOCK_ID = {
    "minecraft:air": 0,
    "minecraft:grass_block": 1,
    "minecraft:dirt": 2,
    "minecraft:stone": 3,
    "minecraft:oak_log": 4,
    "minecraft:oak_wood": 4,
    "minecraft:sand": 5,
}
SCENARIO_ROLE = {
    "break_revisit": "supervision",
    "no_attack_revisit": "supervision",
    "attack_miss": "negative_control",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def map_block(block: str) -> int:
    if block not in BLOCK_ID:
        raise ValueError(f"unsupported Minecraft block in BridgeStateV1: {block}")
    return BLOCK_ID[block]


def canonical_sample(episode_dir: Path) -> dict:
    eligible = [
        row for row in read_jsonl(episode_dir / "transitions.jsonl")
        if row["state_supervision_eligible"]
        and row["counterfactual_protocol_phase"] == "stable_revisit"
        and not row["break_visual_transient"]
    ]
    if not eligible:
        raise ValueError(f"no stable-revisit eligible rows: {episode_dir.name}")
    row = max(eligible, key=lambda item: item["source_tick_index"])
    if any(float(value) != 0.0 for value in row["derived_action_25d"]):
        raise ValueError(f"canonical stable action is not zero: {episode_dir.name}")
    if row["target_visibility_class"] != "confidently_in_view":
        raise ValueError(f"canonical target is not confidently in view: {episode_dir.name}")
    return row


def make_state(row: dict, group_number: int, mask_bbox: list[int]) -> np.ndarray:
    origin = np.asarray(row["local_voxels"]["origin_world_xyz"], np.float32)
    camera_world = np.asarray(row["camera"]["position"], np.float32)
    target_world = np.asarray(row["target_block_pos"], np.float32) + 0.5
    camera_local = camera_world - origin
    target_local = target_world - origin

    palette = row["local_voxels"]["palette"]
    mapped_palette = np.asarray([map_block(value) for value in palette], np.int64)
    palette_indices = np.asarray(row["local_voxels"]["indices"], np.int64)
    if palette_indices.min() < 0 or palette_indices.max() >= len(mapped_palette):
        raise ValueError(f"invalid local voxel palette index: {row['episode_id']}")
    shape = tuple(row["local_voxels"]["shape_yzx"])
    voxels = mapped_palette[palette_indices].reshape(shape)

    target_expected = map_block(row["target_block_id_expected"])
    present = bool(row["tracked_voxel"]["present"])
    state_class = row["target_state_class"]
    if present != (state_class == "intact"):
        raise ValueError(f"tracked voxel/class disagreement: {row['episode_id']}")

    hit = row["center_hit"]
    hit_block = map_block(hit["block_id"]) if hit["type"] == "block" else 0
    hit_target = (
        hit["type"] == "block"
        and hit.get("block_pos") == row["target_block_pos"]
        and present
    )
    hit_depth = float(hit.get("eye_distance", 0.0))

    x0, y0, x1, y1 = mask_bbox
    center_x = (x0 + x1 + 1) / 2.0
    center_y = (y0 + y1 + 1) / 2.0
    projected_x = 2.0 * center_x / 640.0 - 1.0
    projected_y = 2.0 * center_y / 360.0 - 1.0
    snapshot = {
        # Minecraft absolute Y can be negative. The dataset's authoritative
        # 7x5x7 voxel origin defines the canonical local WorldBridge frame.
        "camera": [
            float(camera_local[0]),
            float(camera_local[1]),
            float(camera_local[2]),
            float(row["camera"]["yaw_deg"]),
            float(row["camera"]["pitch_deg"]),
            float(row["camera"]["vertical_fov_deg"]),
        ],
        "selected_tool": 0,
        "selected_hotbar_slot": 1,
        "target_block": target_expected,
        "target_instance_id": group_number + 1,
        "target_position": target_local.tolist(),
        "target_present": present,
        "break_progress": 0.0 if present else 1.0,
        "center_hit": {
            "block_id": hit_block,
            "instance_id": group_number + 1 if hit_target else 0,
            "depth": hit_depth,
        },
        "voxels": voxels,
        "inventory": {},
        "state_version": int(row["tracked_voxel"]["version"]),
        "target_projection": {
            "x": projected_x,
            "y": projected_y,
            "visible": present,
        },
    }
    return BridgeStateV1(snapshot=snapshot, event_kinds=()).pack()


def main() -> None:
    dataset = read_json(DATASET / "dataset.json")
    validation = read_json(DATASET / "validation.json")
    if dataset["schema_version"] != 2 or validation["status"] != "PASS":
        raise RuntimeError("Minecraft controlled v2 dataset is not validated")

    records = []
    states, actions, patch_masks, latent_masks = [], [], [], []
    by_group = defaultdict(dict)
    for episode_dir in sorted((DATASET / "episodes").iterdir()):
        if not episode_dir.is_dir():
            continue
        episode = read_json(episode_dir / "manifest.json")
        row = canonical_sample(episode_dir)
        group_id = episode["group_id"]
        group_number = int(group_id[1:])
        group = read_json(DATASET / "groups" / group_id / "manifest.json")
        mask_path = DATASET / "groups" / group_id / group["mask_path"]
        if sha256(mask_path) != group["mask_sha256"]:
            raise ValueError(f"mask hash mismatch: {group_id}")
        rgb_path = episode_dir / row["rgb_path"]
        if sha256(rgb_path) != row["rgb_sha256"]:
            raise ValueError(f"RGB hash mismatch: {episode['episode_id']}")

        with Image.open(rgb_path) as image:
            if image.size != (640, 360) or image.mode not in {"RGB", "RGBA"}:
                raise ValueError(f"unexpected RGB format: {rgb_path}")
            if image.mode == "RGBA" and image.getchannel("A").getextrema() != (255, 255):
                raise ValueError(f"non-opaque alpha channel: {rgb_path}")
        with Image.open(mask_path) as image:
            mask_array = np.array(image.convert("L"), dtype=np.float32, copy=True) / 255.0
        mask = torch.from_numpy(mask_array)[None, None]
        patch_mask = F.interpolate(mask, size=(9, 16), mode="area")[0, 0]
        latent_mask = F.interpolate(mask, size=(18, 32), mode="area")[0, 0]
        if float(patch_mask.max()) <= 0 or float(latent_mask.sum()) <= 0:
            raise ValueError(f"empty downsampled mask: {group_id}")

        state = make_state(row, group_number, group["mask_bbox_xyxy"])
        record = {
            "sample_index": len(records),
            "episode_id": episode["episode_id"],
            "group_id": group_id,
            "scenario": episode["scenario"],
            "role": SCENARIO_ROLE[episode["scenario"]],
            "split": episode["split"],
            "source_tick_index": row["source_tick_index"],
            "target_state_class": row["target_state_class"],
            "target_block_id": row["target_block_id_expected"],
            "rgb_path": str(rgb_path.relative_to(ROOT)),
            "rgb_sha256": row["rgb_sha256"],
            "mask_path": str(mask_path.relative_to(ROOT)),
            "mask_sha256": group["mask_sha256"],
            "patch_mask_sum": float(patch_mask.sum()),
            "latent_mask_sum": float(latent_mask.sum()),
        }
        records.append(record)
        states.append(torch.from_numpy(state))
        actions.append(torch.tensor(row["derived_action_25d"], dtype=torch.float32))
        patch_masks.append(patch_mask)
        latent_masks.append(latent_mask)
        by_group[group_id][episode["scenario"]] = (record, state)

    if len(records) != 48 or len(by_group) != 16:
        raise ValueError(f"expected 48 samples/16 groups, got {len(records)}/{len(by_group)}")
    for group_id, scenarios in by_group.items():
        if set(scenarios) != set(SCENARIO_ROLE):
            raise ValueError(f"incomplete scenario triplet: {group_id}")
        destroyed = scenarios["break_revisit"]
        intact = scenarios["no_attack_revisit"]
        miss = scenarios["attack_miss"]
        if destroyed[0]["target_state_class"] != "destroyed":
            raise ValueError(f"break did not produce destroyed canonical state: {group_id}")
        if intact[0]["target_state_class"] != "intact" or miss[0]["target_state_class"] != "intact":
            raise ValueError(f"control did not preserve intact state: {group_id}")
        if np.array_equal(destroyed[1], intact[1]):
            raise ValueError(f"counterfactual BridgeState is identical: {group_id}")
        if not np.array_equal(intact[1], miss[1]):
            raise ValueError(f"attack-miss did not preserve the intact BridgeState: {group_id}")

    tensors = {
        "format_version": 1,
        "bridge_state_schema_version": 1,
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
    }
    if tensors["states"].shape != (48, BRIDGE_STATE_DIM):
        raise AssertionError("prepared BridgeState tensor shape invariant failed")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, OUTPUT / "canonical_tensors.pt")
    (OUTPUT / "canonical_manifest.jsonl").write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records),
        encoding="utf-8",
    )
    counts = Counter((record["split"], record["role"]) for record in records)
    report = {
        "status": "PASS",
        "dataset_status": dataset["status"],
        "canonical_policy": "maximum source_tick_index among clean stable_revisit eligible rows",
        "coordinate_policy": "Minecraft absolute coordinates translated by each sample local_voxels.origin_world_xyz",
        "event_policy": "stable snapshot carries no transient events; persistence is represented by target state and state_version",
        "selected_tool_policy": "none; collection used the player hand and dataset does not expose an authoritative selected-tool class",
        "rgb_channel_policy": "source PNGs are opaque RGBA; VAE preparation discards the constant alpha channel",
        "samples": len(records),
        "independent_counterfactual_groups": len(by_group),
        "supervision_samples": sum(record["role"] == "supervision" for record in records),
        "negative_control_samples": sum(record["role"] == "negative_control" for record in records),
        "counts_by_split_role": {f"{key[0]}:{key[1]}": value for key, value in sorted(counts.items())},
        "state_shape": list(tensors["states"].shape),
        "action_shape": list(tensors["actions"].shape),
        "patch_mask_shape": list(tensors["patch_masks"].shape),
        "latent_mask_shape": list(tensors["latent_masks"].shape),
        "non_independence_warning": "48 canonical images form 16 scripted triplets; optimization noise/timestep resampling is not additional semantic data",
        "training_policy": "train on break_revisit + no_attack_revisit only; hold attack_miss as negative control",
    }
    (OUTPUT / "canonical_preparation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
