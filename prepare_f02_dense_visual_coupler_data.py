"""Prepare ten aligned f02 views for the fixed-scene Visual Coupler.

This reuses already captured break/no-attack episodes.  It does not access the
sealed formal holdout and does not introduce a new collection workflow.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from bridge_state import BRIDGE_STATE_DIM
from prepare_minecraft_spatial_adapter_data import make_state, sha256
from prepare_minecraft_spatial_adapter_multiview import (
    assert_same_camera,
    difference_mask,
    load_verified_rgb,
)


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/minecraft_controlled_v3/episodes"
OUTPUT = ROOT / "outputs/visual_coupler_f02_dense_views"
VIEW_INDICES = (27, 28, 29, 30, 31, 57, 58, 59, 60, 61)


def read_rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line
    ]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    masks = OUTPUT / "masks"
    masks.mkdir(exist_ok=True)
    destroyed_dir = DATASET / "f02_break_revisit"
    intact_dir = DATASET / "f02_no_attack_revisit"
    destroyed_rows = read_rows(destroyed_dir / "transitions.jsonl")
    intact_rows = read_rows(intact_dir / "transitions.jsonl")
    records = []
    states = []
    actions = []
    patch_masks = []
    latent_masks = []
    audits = []

    for view_offset, index in enumerate(VIEW_INDICES):
        destroyed = destroyed_rows[index]
        intact = intact_rows[index]
        pair_id = f"f02_dense_{index:03d}"
        group_id = f"d{view_offset // 2:02d}"
        assert_same_camera(destroyed, intact, pair_id)
        if (destroyed["target_state_class"] != "destroyed"
                or intact["target_state_class"] != "intact"
                or destroyed["target_visibility_class"] != "confidently_in_view"
                or intact["target_visibility_class"] != "confidently_in_view"):
            raise ValueError(f"invalid dense pair state/visibility: {pair_id}")
        if any(float(value) != 0 for value in destroyed["derived_action_25d"]):
            raise ValueError(f"nonzero destroyed action: {pair_id}")
        if any(float(value) != 0 for value in intact["derived_action_25d"]):
            raise ValueError(f"nonzero intact action: {pair_id}")
        images = {
            "destroyed": load_verified_rgb(destroyed_dir, destroyed),
            "intact": load_verified_rgb(intact_dir, intact),
        }
        mask_array, audit = difference_mask(
            images["intact"], images["destroyed"], pair_id)
        mask_path = masks / f"{pair_id}.png"
        Image.fromarray(mask_array, mode="L").save(mask_path)
        mask_digest = sha256(mask_path)
        mask = torch.from_numpy(
            mask_array.astype(np.float32) / 255.0)[None, None]
        patch_mask = F.interpolate(mask, (9, 16), mode="area")[0, 0]
        latent_mask = F.interpolate(mask, (18, 32), mode="area")[0, 0]
        bbox = audit["mask_bbox_xyxy"]
        for state_class, row, episode_dir in (
                ("destroyed", destroyed, destroyed_dir),
                ("intact", intact, intact_dir)):
            rgb_path = episode_dir / row["rgb_path"]
            state = make_state(row, 0, bbox)
            records.append({
                "sample_index": len(records),
                "pair_id": pair_id,
                "view_id": f"dense_{index:03d}",
                "group_id": group_id,
                "scenario": (
                    "break_revisit" if state_class == "destroyed"
                    else "no_attack_revisit"),
                "split": "fixed_scene_development",
                "source_transition_index": index,
                "source_tick_index": row["source_tick_index"],
                "target_state_class": state_class,
                "target_block_id": row["target_block_id_expected"],
                "rgb_path": str(rgb_path.relative_to(ROOT)),
                "rgb_sha256": row["rgb_sha256"],
                "mask_path": str(mask_path.relative_to(ROOT)),
                "mask_sha256": mask_digest,
                "camera_signature": [
                    *row["camera"]["position"], row["camera"]["yaw_deg"],
                    row["camera"]["pitch_deg"],
                    row["camera"]["vertical_fov_deg"],
                ],
                "patch_mask_sum": float(patch_mask.sum()),
                "latent_mask_sum": float(latent_mask.sum()),
            })
            states.append(torch.from_numpy(state))
            actions.append(torch.tensor(
                row["derived_action_25d"], dtype=torch.float32))
            patch_masks.append(patch_mask)
            latent_masks.append(latent_mask)
        audits.append({"pair_id": pair_id, "group_id": group_id, **audit})

    if len(records) != 20 or len({row["group_id"] for row in records}) != 5:
        raise AssertionError("dense f02 cache must contain 10 pairs / 5 groups")
    tensors = {
        "format_version": 1,
        "bridge_state_schema_version": 1,
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
    }
    if tensors["states"].shape != (20, BRIDGE_STATE_DIM):
        raise AssertionError("dense BridgeState tensor shape changed")
    torch.save(tensors, OUTPUT / "multiview_tensors.pt")
    (OUTPUT / "multiview_manifest.jsonl").write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n"
                for record in records),
        encoding="utf-8")
    report = {
        "status": "PASS",
        "scope": "existing fixed f02 synchronized break/no-attack RGB only",
        "pairs": 10,
        "groups": 5,
        "source_indices": list(VIEW_INDICES),
        "unique_rgb_pairs": len({
            (records[i]["rgb_sha256"], records[i + 1]["rgb_sha256"])
            for i in range(0, len(records), 2)}),
        "maximum_mask_fraction": max(
            item["mask_pixels"] / (640 * 360) for item in audits),
        "maximum_outside_pair_rgb_mae": max(
            item["outside_pair_rgb_mae"] for item in audits),
        "audits": audits,
        "formal_holdout_accessed": False,
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
