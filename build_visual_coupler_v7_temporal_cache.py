"""Build the Train-only dynamic-return cache for v7 temporal supervision."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from build_visual_coupler_v7_train_cache import (
    HEIGHT,
    LATENT_H,
    LATENT_W,
    OASIS_CHECKPOINT,
    PATCH_H,
    PATCH_W,
    POSE_DIM,
    PROTOCOL_ID,
    ROOT,
    SCALING,
    STAGE2,
    STAGE3,
    TOOL_ID,
    TRAIN_SCENES,
    VAE_CHECKPOINT,
    WIDTH,
    align_reference_latent,
    all_episodes,
    camera_signature,
    downsample_masks,
    encode_images,
    pose_features,
    rgb_path,
    session_payload,
    sha256,
    source_plans,
    state_vector,
    wrap_degrees,
)


OUTPUT = ROOT / "outputs/visual_coupler_v7_temporal_cache"
DYNAMIC_TICKS = (268, 270, 272, 274)
MIN_COMPONENT_SHARE = 0.94
MIN_VIEWPORT_MARGIN = 40
DIFFERENCE_THRESHOLD = 16


def dominant_difference_mask(
        left_path: Path, right_path: Path
) -> tuple[torch.Tensor, list[int], dict]:
    with Image.open(left_path) as left, Image.open(right_path) as right:
        left_rgb = np.asarray(left.convert("RGB"), dtype=np.int16)
        right_rgb = np.asarray(right.convert("RGB"), dtype=np.int16)
    changed = (
        np.max(np.abs(left_rgb - right_rgb), axis=2)
        > DIFFERENCE_THRESHOLD).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        changed, connectivity=8)
    if count <= 1:
        raise RuntimeError(
            f"empty dynamic counterfactual mask: {left_path}")
    areas = stats[1:, cv2.CC_STAT_AREA]
    component = int(np.argmax(areas)) + 1
    dominant = labels == component
    dominant_area = int(dominant.sum())
    total_area = int(changed.sum())
    share = dominant_area / max(total_area, 1)
    ys, xs = np.nonzero(dominant)
    bbox = [
        int(xs.min()), int(ys.min()),
        int(xs.max()) + 1, int(ys.max()) + 1,
    ]
    fraction = dominant_area / (WIDTH * HEIGHT)
    margin = min(
        bbox[0], bbox[1], WIDTH - bbox[2], HEIGHT - bbox[3])
    if not 0.005 <= fraction <= 0.15:
        raise RuntimeError(
            f"dynamic mask fraction out of range: {fraction}")
    if share < MIN_COMPONENT_SHARE:
        raise RuntimeError(
            f"dynamic dominant component share too small: {share}")
    if margin < MIN_VIEWPORT_MARGIN:
        raise RuntimeError(
            f"dynamic mask violates support margin: {margin}")
    return torch.from_numpy(dominant.astype(np.float32)), bbox, {
        "dominant_fraction": fraction,
        "dominant_share_of_changed": share,
        "viewport_margin_px": margin,
        "changed_pixels": total_area,
        "dominant_pixels": dominant_area,
    }


def camera_equal(left: dict, right: dict) -> bool:
    left_values = np.asarray(camera_signature(left), dtype=np.float64)
    right_values = np.asarray(camera_signature(right), dtype=np.float64)
    return bool(np.array_equal(left_values, right_values))


def rgb_mae(left_path: Path, right_path: Path) -> float:
    with Image.open(left_path) as left, Image.open(right_path) as right:
        left_rgb = np.asarray(left.convert("RGB"), dtype=np.float32)
        right_rgb = np.asarray(right.convert("RGB"), dtype=np.float32)
    return float(np.abs(left_rgb - right_rgb).mean())


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 temporal cache output must be new or empty; do not overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mask_root = OUTPUT / "dynamic_masks"
    mask_root.mkdir()
    anchor_mask_root = OUTPUT / "anchor_masks"
    anchor_mask_root.mkdir()

    plans = source_plans()
    episodes = all_episodes(plans)
    records: list[dict] = []
    states: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    patch_masks: list[torch.Tensor] = []
    latent_masks: list[torch.Tensor] = []
    support_masks: list[torch.Tensor] = []
    boundary_masks: list[torch.Tensor] = []
    poses: list[torch.Tensor] = []
    target_paths: list[Path] = []
    reference_paths: list[Path] = []
    prompt_paths: list[Path] = []
    mask_audit: list[dict] = []
    adjacent_rgb_mae: list[float] = []

    for scene_number, scene_id in enumerate(TRAIN_SCENES):
        calibration = session_payload(
            episodes[f"{scene_id}_destroyed_calibration"])
        calibration_tick = min(
            calibration["rgb_by_tick"], key=lambda value: abs(value - 40))
        destroyed_anchor_path = rgb_path(calibration, calibration_tick)
        destroyed_anchor_row = calibration["ticks"][calibration_tick]
        intact_payload = session_payload(
            episodes[f"{scene_id}_right_no_attack"])
        intact_anchor_tick = min(
            intact_payload["rgb_by_tick"],
            key=lambda value: abs(value - 150))
        intact_anchor_path = rgb_path(intact_payload, intact_anchor_tick)
        intact_anchor_row = intact_payload["ticks"][intact_anchor_tick]
        anchor_mask, source_bbox, anchor_stats = dominant_difference_mask(
            intact_anchor_path, destroyed_anchor_path)
        anchor_path = anchor_mask_root / f"{scene_id}.png"
        Image.fromarray(
            (anchor_mask.numpy() * 255).astype(np.uint8), mode="L"
        ).save(anchor_path)
        anchors = {
            "destroyed": {
                "path": destroyed_anchor_path,
                "row": destroyed_anchor_row,
            },
            "intact": {
                "path": intact_anchor_path,
                "row": intact_anchor_row,
            },
        }

        for direction in ("right", "left"):
            destroyed = session_payload(
                episodes[
                    f"{scene_id}_{direction}_correct_tool_attack"])
            intact = session_payload(
                episodes[f"{scene_id}_{direction}_no_attack"])
            sequence_id = f"{scene_id}_{direction}_dynamic_return"
            previous_paths: dict[str, Path] | None = None
            previous_rows: dict[str, dict] | None = None
            for sequence_offset, tick in enumerate(DYNAMIC_TICKS):
                paths = {
                    "destroyed": rgb_path(destroyed, tick),
                    "intact": rgb_path(intact, tick),
                }
                payloads = {
                    "destroyed": destroyed,
                    "intact": intact,
                }
                destroyed_row = destroyed["ticks"][tick]
                intact_row = intact["ticks"][tick]
                if not camera_equal(destroyed_row, intact_row):
                    raise RuntimeError(
                        f"dynamic camera mismatch: {scene_id}:{direction}:{tick}")
                if (
                        destroyed_row["tracked_voxel"]["present"]
                        or not intact_row["tracked_voxel"]["present"]):
                    raise RuntimeError(
                        f"dynamic state mismatch: {scene_id}:{direction}:{tick}")
                if any(
                        abs(float(value)) > 0.0
                        for value in destroyed_row["derived_action_25d"]
                        + intact_row["derived_action_25d"]):
                    raise RuntimeError(
                        "scripted camera action unexpectedly entered action_25d")

                mask, target_bbox, audit = dominant_difference_mask(
                    paths["destroyed"], paths["intact"])
                direction_mask_root = mask_root / scene_id / direction
                direction_mask_root.mkdir(parents=True, exist_ok=True)
                mask_path = direction_mask_root / f"tick_{tick:03d}.png"
                Image.fromarray(
                    (mask.numpy() * 255).astype(np.uint8), mode="L"
                ).save(mask_path)
                patch, latent, support, boundary = downsample_masks(mask)

                if previous_paths is not None:
                    for state_class in ("destroyed", "intact"):
                        adjacent_rgb_mae.append(rgb_mae(
                            previous_paths[state_class],
                            paths[state_class]))
                for state_class in ("destroyed", "intact"):
                    payload = payloads[state_class]
                    row = payload["ticks"][tick]
                    reference = anchors[state_class]
                    state = state_vector(
                        row, payload["episode"], scene_number,
                        target_bbox, state_class)
                    pose = pose_features(
                        row, reference["row"], target_bbox, source_bbox)
                    if previous_rows is None:
                        delta_yaw = 0.0
                        delta_pitch = 0.0
                    else:
                        previous_row = previous_rows[state_class]
                        delta_yaw = wrap_degrees(
                            float(row["player"]["yaw_deg"])
                            - float(previous_row["player"]["yaw_deg"]))
                        delta_pitch = (
                            float(row["player"]["pitch_deg"])
                            - float(previous_row["player"]["pitch_deg"]))
                    record = {
                        "sample_index": len(records),
                        "pair_id": (
                            f"{scene_id}_{direction}_tick{tick:03d}"),
                        "sequence_id": sequence_id,
                        "sequence_offset": sequence_offset,
                        "sequence_kind": "dynamic_return_pose_conditioned",
                        "scene_id": scene_id,
                        "split": "train",
                        "direction": direction,
                        "source_tick": tick,
                        "state": state_class,
                        "target_block_id": payload["episode"][
                            "target_block_id"],
                        "target_rgb_path": str(
                            paths[state_class].relative_to(ROOT)),
                        "target_rgb_sha256": sha256(paths[state_class]),
                        "prompt_rgb_path": str(
                            paths["intact"].relative_to(ROOT)),
                        "prompt_rgb_sha256": sha256(paths["intact"]),
                        "reference_kind": (
                            "separate_destroyed_calibration"
                            if state_class == "destroyed"
                            else "initial_observed_intact"),
                        "reference_rgb_path": str(
                            reference["path"].relative_to(ROOT)),
                        "reference_rgb_sha256": sha256(reference["path"]),
                        "mask_path": str(mask_path.relative_to(ROOT)),
                        "mask_sha256": sha256(mask_path),
                        "source_bbox_xyxy_exclusive": source_bbox,
                        "target_bbox_xyxy_exclusive": target_bbox,
                        "target_camera": list(camera_signature(row)),
                        "reference_camera": list(
                            camera_signature(reference["row"])),
                        "delta_yaw_deg": delta_yaw,
                        "delta_pitch_deg": delta_pitch,
                        "action_semantics": (
                            "zero; scripted camera represented by pose only"),
                    }
                    records.append(record)
                    states.append(state)
                    actions.append(torch.zeros(25, dtype=torch.float32))
                    patch_masks.append(patch)
                    latent_masks.append(latent)
                    support_masks.append(support)
                    boundary_masks.append(boundary)
                    poses.append(pose)
                    target_paths.append(paths[state_class])
                    reference_paths.append(reference["path"])
                    prompt_paths.append(paths["intact"])
                mask_audit.append({
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "bbox_xyxy_exclusive": target_bbox,
                    **audit,
                })
                previous_paths = paths
                previous_rows = {
                    state_class: payloads[state_class]["ticks"][tick]
                    for state_class in ("destroyed", "intact")
                }

    if len(records) != 96:
        raise RuntimeError(
            f"expected 96 dynamic Train records, got {len(records)}")
    if any(
            row["split"] != "train"
            or row["scene_id"].startswith(("v7_d", "v7_x"))
            for row in records):
        raise RuntimeError("Dev/Test leakage into v7 temporal cache")

    encoded, encoding_report = encode_images(
        target_paths + reference_paths + prompt_paths)
    targets = torch.stack([
        encoded[row["target_rgb_sha256"]] for row in records])
    prompts = torch.stack([
        encoded[row["prompt_rgb_sha256"]] for row in records])
    references = torch.stack([
        align_reference_latent(
            encoded[row["reference_rgb_sha256"]],
            row["source_bbox_xyxy_exclusive"],
            row["target_bbox_xyxy_exclusive"])
        for row in records
    ])
    tensors = {
        "format_version": 1,
        "protocol_id": PROTOCOL_ID,
        "bridge_state_schema_version": 1,
        "vae_scaling_factor": SCALING,
        "states": torch.stack(states),
        "actions": torch.stack(actions),
        "patch_masks": torch.stack(patch_masks),
        "latent_masks": torch.stack(latent_masks),
        "support_masks": torch.stack(support_masks),
        "boundary_masks": torch.stack(boundary_masks),
        "pose_features": torch.stack(poses),
        "prompt_latents": prompts,
        "target_latents": targets,
        "reference_latents": references,
    }
    expected_shapes = {
        "states": (96, 64),
        "actions": (96, 25),
        "patch_masks": (96, PATCH_H, PATCH_W),
        "latent_masks": (96, LATENT_H, LATENT_W),
        "support_masks": (96, PATCH_H, PATCH_W),
        "boundary_masks": (96, PATCH_H, PATCH_W),
        "pose_features": (96, POSE_DIM),
        "prompt_latents": (96, 16, LATENT_H, LATENT_W),
        "target_latents": (96, 16, LATENT_H, LATENT_W),
        "reference_latents": (96, 16, LATENT_H, LATENT_W),
    }
    for key, shape in expected_shapes.items():
        if tensors[key].shape != shape or not torch.isfinite(
                tensors[key]).all():
            raise RuntimeError(
                f"invalid temporal tensor {key}: "
                f"{tuple(tensors[key].shape)}")
    if torch.count_nonzero(tensors["actions"]).item() != 0:
        raise RuntimeError("temporal cache action boundary changed")

    sequence_groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(records):
        sequence_groups.setdefault(
            (row["sequence_id"], row["state"]), []).append(index)
    latent_deltas = []
    for indices in sequence_groups.values():
        indices.sort(key=lambda index: records[index]["sequence_offset"])
        if len(indices) != 4:
            raise RuntimeError("temporal sequence is not four frames")
        for left, right in zip(indices, indices[1:]):
            latent_deltas.append(float(
                (targets[right] - targets[left]).abs().mean()))
    if min(latent_deltas) <= 0.0:
        raise RuntimeError("dynamic temporal latent signal is zero")

    torch.save(tensors, OUTPUT / "temporal_cache.pt")
    (OUTPUT / "temporal_manifest.jsonl").write_text(
        "".join(
            json.dumps(row, separators=(",", ":")) + "\n"
            for row in records),
        encoding="utf-8")
    report = {
        "status": "PASS_V7_TEMPORAL_CACHE",
        "protocol_id": PROTOCOL_ID,
        "scope": "v7_t00-v7_t05 Train only; no Dev/Test path opened",
        "dynamic_ticks": list(DYNAMIC_TICKS),
        "scenes": len(TRAIN_SCENES),
        "directions": 2,
        "pairs": len(records) // 2,
        "records": len(records),
        "four_frame_sequences_by_state": len(sequence_groups),
        "counts_by_scene_state": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(Counter(
                (row["scene_id"], row["state"])
                for row in records).items())
        },
        "tensor_shapes": {
            key: list(tensors[key].shape) for key in expected_shapes},
        "mask_audit": {
            "threshold": DIFFERENCE_THRESHOLD,
            "minimum_component_share": min(
                row["dominant_share_of_changed"] for row in mask_audit),
            "mask_fraction_range": [
                min(row["dominant_fraction"] for row in mask_audit),
                max(row["dominant_fraction"] for row in mask_audit),
            ],
            "minimum_viewport_margin_px": min(
                row["viewport_margin_px"] for row in mask_audit),
        },
        "temporal_signal": {
            "adjacent_rgb_mae_range": [
                min(adjacent_rgb_mae), max(adjacent_rgb_mae)],
            "adjacent_rgb_mae_mean": (
                sum(adjacent_rgb_mae) / len(adjacent_rgb_mae)),
            "adjacent_latent_abs_delta_range": [
                min(latent_deltas), max(latent_deltas)],
            "adjacent_latent_abs_delta_mean": (
                sum(latent_deltas) / len(latent_deltas)),
            "action_tensor_nonzero": False,
            "claim": "pose-conditioned, not action-conditioned",
        },
        "encoding": encoding_report,
        "checkpoint_sha256": {
            "vae": sha256(VAE_CHECKPOINT),
            "oasis": sha256(OASIS_CHECKPOINT),
        },
        "artifacts": {
            "cache": "temporal_cache.pt",
            "manifest": "temporal_manifest.jsonl",
            "dynamic_masks": "dynamic_masks/",
            "anchor_masks": "anchor_masks/",
        },
        "claim_boundary": (
            "Train-only pose-conditioned temporal cache; no learned, Dev, "
            "Test or action-conditioned result"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
