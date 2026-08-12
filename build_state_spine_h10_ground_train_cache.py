#!/usr/bin/env python3
"""Build the frozen-VAE Train cache for H10 grounded completion only.

The cache is deliberately small: six real Minecraft Train scenes × three
authoritative states (intact, destroyed, re-placed).  No reference bank,
OASIS rollout, Dev/Test data, or learned weights are used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bridge_state import BRIDGE_STATE_DIM
from build_visual_coupler_v7_train_cache import (
    LATENT_H, LATENT_W, PATCH_H, PATCH_W, encode_images, downsample_masks,
    sha256, state_vector,
)
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask


ROOT = Path(__file__).resolve().parent
READINESS = ROOT / "outputs/state_spine_h10c_ground_readiness_audit/report.json"
SOURCE = ROOT / "outputs/state_spine_h10_ground_placement_train"
OUTPUT = ROOT / "outputs/state_spine_h10_ground_train_cache"
SAMPLES = (("intact", 138), ("destroyed", 164), ("placed", 172))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rgb_path(session: Path, rgb_by_tick: dict[int, dict], tick: int) -> Path:
    if tick not in rgb_by_tick:
        raise RuntimeError(f"missing exact RGB at tick {tick}: {session}")
    path = session / rgb_by_tick[tick]["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("H10 cache output must be new or empty")
    readiness = json.loads(READINESS.read_text())
    if readiness.get("status") != "PASS_H10C_GROUND_TRAIN_CACHE_AUTHORIZED":
        raise RuntimeError("H10 cache requires the passing H10-C readiness gate")
    plan = json.loads((SOURCE / "plan.json").read_text())
    if plan.get("status") != "PASS_H10B_TRAIN_CAPTURE":
        raise RuntimeError("H10 cache requires the passing H10-B Train capture")
    OUTPUT.mkdir(parents=True)

    records, states, actions = [], [], []
    patch_masks, latent_masks, support_masks, boundary_masks = [], [], [], []
    target_paths, all_encode_paths = [], []
    for scene_number, episode in enumerate(plan["episodes"]):
        if episode["split"] != "train" or not episode["scene_id"].startswith("p4_t"):
            raise RuntimeError("H10 cache received non-Train episode")
        session = ROOT / episode["session"]
        ticks = read_jsonl(session / "ticks.jsonl")
        if len(ticks) != 280:
            raise RuntimeError(f"bad tick count: {episode['episode_id']}")
        rgb = read_jsonl(session / "rgb.jsonl")
        rgb_by_tick = {int(row["latest_tick_index"]): row for row in rgb}
        prompt = rgb_path(session, rgb_by_tick, 138)
        augmented_episode = dict(episode)
        augmented_episode["target_block_pos"] = ticks[0]["tracked_voxel"]["block_pos"]
        for state_name, tick_index in SAMPLES:
            row = ticks[tick_index]
            target = rgb_path(session, rgb_by_tick, tick_index)
            mask_uint8, geometry = cube_mask(row)
            if not geometry["visible"] or geometry["bbox"] is None:
                raise RuntimeError(f"target projection invisible: {episode['episode_id']}:{state_name}")
            mask = torch.from_numpy(mask_uint8.astype(np.float32) / 255.0)
            patch, latent, support, boundary = downsample_masks(mask)
            vector_state = state_vector(
                row, augmented_episode, scene_number, geometry["bbox"],
                "destroyed" if state_name == "destroyed" else "intact")
            action = torch.tensor(row["derived_action_25d"], dtype=torch.float32)
            if torch.count_nonzero(action):
                raise RuntimeError(f"H10 stable sample has nonzero action: {episode['episode_id']}:{tick_index}")
            records.append({
                "sample_index": len(records),
                "scene_id": episode["scene_id"], "episode_id": episode["episode_id"],
                "split": "train", "state": state_name, "source_tick": tick_index,
                "state_version": int(row["tracked_voxel"]["version"]),
                "target_block_id": episode["target_block_id"],
                "target_rgb_path": str(target.relative_to(ROOT)),
                "target_rgb_sha256": sha256(target),
                "prompt_rgb_path": str(prompt.relative_to(ROOT)),
                "prompt_rgb_sha256": sha256(prompt),
                "mask_bbox_xyxy_exclusive": geometry["bbox"],
                "mask_visible": True,
                "reference_policy": "none; local visible-token completion only",
            })
            states.append(vector_state)
            actions.append(action)
            patch_masks.append(patch)
            latent_masks.append(latent)
            support_masks.append(support)
            boundary_masks.append(boundary)
            target_paths.append(target)
            all_encode_paths.extend((target, prompt))

    encoded, encoding = encode_images(all_encode_paths)
    targets = torch.stack([encoded[sha256(path)] for path in target_paths])
    tensors = {
        "format_version": 1,
        "protocol_id": "state_spine_h10_ground_completion_v1",
        "states": torch.stack(states), "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
        "support_masks": torch.stack(support_masks),
        "boundary_masks": torch.stack(boundary_masks),
        "target_latents": targets,
    }
    expected = {
        "states": (18, BRIDGE_STATE_DIM), "actions": (18, 25),
        "patch_masks": (18, PATCH_H, PATCH_W),
        "latent_masks": (18, LATENT_H, LATENT_W),
        "support_masks": (18, PATCH_H, PATCH_W),
        "boundary_masks": (18, PATCH_H, PATCH_W),
        "target_latents": (18, 16, LATENT_H, LATENT_W),
    }
    for key, shape in expected.items():
        if tuple(tensors[key].shape) != shape or not torch.isfinite(tensors[key]).all():
            raise RuntimeError(f"invalid H10 cache tensor {key}: {tuple(tensors[key].shape)}")
    if torch.any(tensors["patch_masks"] > tensors["support_masks"] + 1.0e-6):
        raise RuntimeError("H10 support mask does not contain projection mask")
    if {row["state"] for row in records} != {"intact", "destroyed", "placed"}:
        raise RuntimeError("H10 cache state coverage changed")

    torch.save(tensors, OUTPUT / "train_cache.pt")
    (OUTPUT / "train_manifest.jsonl").write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records))
    report = {
        "status": "PASS_H10D_GROUND_TRAIN_CACHE",
        "protocol_id": tensors["protocol_id"],
        "scope": "six H10 Train scenes only; frozen-VAE encoding; no OASIS rollout or learned weights",
        "records": len(records), "states": {name: sum(row["state"] == name for row in records)
                                               for name, _ in SAMPLES},
        "tensor_shapes": {key: list(shape) for key, shape in expected.items()},
        "encoding": encoding,
        "reference_policy": "none; cache contains no external latent reference bank",
        "artifacts": {"cache": "train_cache.pt", "manifest": "train_manifest.jsonl"},
    }
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "records": len(records),
                      "encoding": encoding}, indent=2))


if __name__ == "__main__":
    main()
