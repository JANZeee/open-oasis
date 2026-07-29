"""Build the held-out v7 Dev cache with independent input/scoring masks."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from build_visual_coupler_v7_temporal_cache import (
    dominant_difference_mask,
)
from build_visual_coupler_v7_train_cache import (
    BRIDGE_STATE_DIM,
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
    VAE_CHECKPOINT,
    WIDTH,
    align_reference_latent,
    camera_signature,
    downsample_masks,
    encode_images,
    pose_features,
    rgb_path,
    session_payload,
    sha256,
    state_vector,
)


SOURCE = ROOT / "outputs/minecraft_collection_v7_stage4_dev"
OUTPUT = ROOT / "outputs/visual_coupler_v7_dev_cache"
DEV_SCENES = ("v7_d00", "v7_d01", "v7_d02")
DYNAMIC_TICKS = (268, 270, 272, 274)
STABLE_TICKS = tuple(range(288, 320, 2))
SCORING_TICKS = DYNAMIC_TICKS + STABLE_TICKS


def source_episodes() -> dict[str, dict]:
    plan = json.loads((SOURCE / "plan.json").read_text(encoding="utf-8"))
    if (
            plan.get("protocol_id") != PROTOCOL_ID
            or plan.get("status") != "PASS_STAGE4A_V7_DEV_COLLECTION"
            or [row["scene_id"] for row in plan["scenes"]]
            != list(DEV_SCENES)):
        raise RuntimeError("unaccepted v7 Dev source plan")
    episodes = {}
    for episode in plan["episodes"]:
        if (
                episode["split"] != "dev"
                or episode["scene_id"] not in DEV_SCENES
                or episode["status"] != "PASS"):
            raise RuntimeError("unaccepted episode in v7 Dev source plan")
        episodes[episode["episode_id"]] = episode
    if len(episodes) != 7 * len(DEV_SCENES):
        raise RuntimeError("v7 Dev source must contain exactly 21 episodes")
    return episodes


def project_target(row: dict, target: list[int]) -> dict[str, float | bool]:
    """Project the north-face target center using recorded Minecraft camera."""
    eye = np.asarray(row["player"]["eye_position"], dtype=np.float64)
    yaw, pitch = np.deg2rad([
        float(row["player"]["yaw_deg"]),
        float(row["player"]["pitch_deg"]),
    ])
    forward = np.asarray([
        -math.sin(yaw) * math.cos(pitch),
        -math.sin(pitch),
        math.cos(yaw) * math.cos(pitch),
    ])
    right = np.asarray([
        -math.cos(yaw), 0.0, -math.sin(yaw),
    ])
    up = np.cross(right, forward)
    # The recorder explicitly validates a north-face center hit.
    point = np.asarray([
        target[0] + 0.5,
        target[1] + 0.5,
        target[2],
    ], dtype=np.float64)
    relative = point - eye
    depth = float(relative @ forward)
    if depth <= 1.0e-6:
        return {
            "x": 0.0, "y": 0.0, "depth": depth, "in_frustum": False,
        }
    tangent_y = math.tan(math.radians(70.0) / 2.0)
    tangent_x = tangent_y * WIDTH / HEIGHT
    x_ndc = float((relative @ right) / (depth * tangent_x))
    y_ndc = float(-(relative @ up) / (depth * tangent_y))
    return {
        "x": x_ndc,
        "y": y_ndc,
        "depth": depth,
        "in_frustum": abs(x_ndc) <= 1.0 and abs(y_ndc) <= 1.0,
    }


def mask_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask > 0.0)
    if not len(xs):
        raise RuntimeError("empty projected mask")
    return [
        int(xs.min()), int(ys.min()),
        int(xs.max()) + 1, int(ys.max()) + 1,
    ]


def project_anchor_mask(
        anchor_mask: np.ndarray,
        source_projection: dict,
        target_projection: dict,
) -> tuple[torch.Tensor, list[int], dict]:
    if not target_projection["in_frustum"]:
        raise RuntimeError("locked Dev scoring tick moved target out of frame")
    ys, xs = np.nonzero(anchor_mask > 0.0)
    source_x = float(xs.mean())
    source_y = float(ys.mean())
    scale = float(np.clip(
        source_projection["depth"] / target_projection["depth"],
        0.5, 2.0))
    target_x = (
        source_x
        + (target_projection["x"] - source_projection["x"]) * WIDTH / 2.0)
    target_y = (
        source_y
        + (target_projection["y"] - source_projection["y"]) * HEIGHT / 2.0)
    transform = np.asarray([
        [scale, 0.0, target_x - scale * source_x],
        [0.0, scale, target_y - scale * source_y],
    ], dtype=np.float32)
    moved = cv2.warpAffine(
        anchor_mask.astype(np.float32), transform, (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0)
    moved = np.clip(moved, 0.0, 1.0)
    bbox = mask_bbox(moved > 0.05)
    fraction = float((moved > 0.05).mean())
    margin = min(
        bbox[0], bbox[1], WIDTH - bbox[2], HEIGHT - bbox[3])
    if not 0.005 <= fraction <= 0.15 or margin < 20:
        raise RuntimeError(
            f"unsafe State Spine Dev projection: fraction={fraction}, "
            f"margin={margin}")
    return torch.from_numpy(moved), bbox, {
        "fraction": fraction,
        "viewport_margin_px": margin,
        "scale": scale,
        "center_xy": [target_x, target_y],
    }


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_binary = left > 0.05
    right_binary = right > 0.5
    union = left_binary | right_binary
    return float(
        (left_binary & right_binary).sum() / max(union.sum(), 1))


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 Dev cache output must be new or empty; do not overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scoring_root = OUTPUT / "scoring_masks"
    projected_root = OUTPUT / "state_spine_projected_masks"
    anchor_root = OUTPUT / "anchor_masks"
    scoring_root.mkdir()
    projected_root.mkdir()
    anchor_root.mkdir()

    episodes = source_episodes()
    records: list[dict] = []
    states: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    patch_masks: list[torch.Tensor] = []
    latent_masks: list[torch.Tensor] = []
    support_masks: list[torch.Tensor] = []
    boundary_masks: list[torch.Tensor] = []
    poses: list[torch.Tensor] = []
    reference_paths: list[Path] = []
    projection_audit: list[dict] = []

    for scene_number, scene_id in enumerate(DEV_SCENES):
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
        anchor_mask_tensor, source_bbox, anchor_stats = (
            dominant_difference_mask(
                intact_anchor_path, destroyed_anchor_path))
        anchor_mask = anchor_mask_tensor.numpy()
        anchor_mask_path = anchor_root / f"{scene_id}.png"
        Image.fromarray(
            (anchor_mask * 255).astype(np.uint8), mode="L"
        ).save(anchor_mask_path)
        source_projection = project_target(
            intact_anchor_row,
            episodes[f"{scene_id}_right_no_attack"]["target_block_pos"])
        if not source_projection["in_frustum"]:
            raise RuntimeError(f"invalid Dev anchor projection: {scene_id}")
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
            for tick in SCORING_TICKS:
                paths = {
                    "destroyed": rgb_path(destroyed, tick),
                    "intact": rgb_path(intact, tick),
                }
                payloads = {"destroyed": destroyed, "intact": intact}
                destroyed_row = destroyed["ticks"][tick]
                intact_row = intact["ticks"][tick]
                if camera_signature(destroyed_row) != camera_signature(
                        intact_row):
                    raise RuntimeError(
                        f"Dev camera mismatch: {scene_id}:{direction}:{tick}")
                if (
                        destroyed_row["tracked_voxel"]["present"]
                        or not intact_row["tracked_voxel"]["present"]):
                    raise RuntimeError(
                        f"Dev state mismatch: {scene_id}:{direction}:{tick}")

                scoring_mask, scoring_bbox, scoring_stats = (
                    dominant_difference_mask(
                        paths["destroyed"], paths["intact"]))
                scoring_dir = scoring_root / scene_id / direction
                scoring_dir.mkdir(parents=True, exist_ok=True)
                scoring_path = scoring_dir / f"tick_{tick:03d}.png"
                Image.fromarray(
                    (scoring_mask.numpy() * 255).astype(np.uint8),
                    mode="L").save(scoring_path)

                target_projection = project_target(
                    intact_row, intact["episode"]["target_block_pos"])
                projected_mask, target_bbox, projected_stats = (
                    project_anchor_mask(
                        anchor_mask, source_projection, target_projection))
                projected_dir = projected_root / scene_id / direction
                projected_dir.mkdir(parents=True, exist_ok=True)
                projected_path = projected_dir / f"tick_{tick:03d}.png"
                Image.fromarray(
                    (projected_mask.numpy() * 255).astype(np.uint8),
                    mode="L").save(projected_path)
                patch, latent, support, boundary = downsample_masks(
                    projected_mask)
                overlap = mask_iou(
                    projected_mask.numpy(), scoring_mask.numpy())
                projection_audit.append({
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "state_spine_to_scoring_iou": overlap,
                    "state_spine_bbox_xyxy_exclusive": target_bbox,
                    "scoring_bbox_xyxy_exclusive": scoring_bbox,
                    "state_spine_projection": projected_stats,
                    "scoring_mask": scoring_stats,
                })

                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                for state_class in ("destroyed", "intact"):
                    payload = payloads[state_class]
                    row = payload["ticks"][tick]
                    reference = anchors[state_class]
                    state = state_vector(
                        row, payload["episode"], scene_number,
                        target_bbox, state_class)
                    pose = pose_features(
                        row, reference["row"], target_bbox, source_bbox)
                    record = {
                        "sample_index": len(records),
                        "pair_id": pair_id,
                        "scene_id": scene_id,
                        "split": "dev",
                        "direction": direction,
                        "source_tick": tick,
                        "sequence_kind": (
                            "dynamic_return"
                            if tick in DYNAMIC_TICKS else "stable_endpoint"),
                        "state": state_class,
                        "target_block_id": payload["episode"][
                            "target_block_id"],
                        "target_rgb_path": str(
                            paths[state_class].relative_to(ROOT)),
                        "target_rgb_sha256": sha256(paths[state_class]),
                        "swapped_target_rgb_path": str(
                            paths[
                                "intact" if state_class == "destroyed"
                                else "destroyed"
                            ].relative_to(ROOT)),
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
                        "input_mask_source": (
                            "State Spine projection of calibration-anchor mask"),
                        "input_mask_path": str(
                            projected_path.relative_to(ROOT)),
                        "input_mask_sha256": sha256(projected_path),
                        "scoring_mask_source": (
                            "held-out paired Minecraft RGB difference; "
                            "never model input"),
                        "scoring_mask_path": str(
                            scoring_path.relative_to(ROOT)),
                        "scoring_mask_sha256": sha256(scoring_path),
                        "source_bbox_xyxy_exclusive": source_bbox,
                        "input_bbox_xyxy_exclusive": target_bbox,
                        "scoring_bbox_xyxy_exclusive": scoring_bbox,
                        "target_camera": list(camera_signature(row)),
                        "reference_camera": list(
                            camera_signature(reference["row"])),
                    }
                    records.append(record)
                    states.append(state)
                    actions.append(torch.zeros(25, dtype=torch.float32))
                    patch_masks.append(patch)
                    latent_masks.append(latent)
                    support_masks.append(support)
                    boundary_masks.append(boundary)
                    poses.append(pose)
                    reference_paths.append(reference["path"])

    expected_records = len(DEV_SCENES) * 2 * len(SCORING_TICKS) * 2
    if len(records) != expected_records:
        raise RuntimeError(
            f"expected {expected_records} Dev records, got {len(records)}")
    if (
            any(row["split"] != "dev" for row in records)
            or {row["scene_id"] for row in records} != set(DEV_SCENES)
            or any(row["scene_id"].startswith("v7_x") for row in records)):
        raise RuntimeError("Dev cache split boundary failed")

    encoded, encoding_report = encode_images(reference_paths)
    references = torch.stack([
        align_reference_latent(
            encoded[row["reference_rgb_sha256"]],
            row["source_bbox_xyxy_exclusive"],
            row["input_bbox_xyxy_exclusive"])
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
        "reference_latents": references,
    }
    expected_shapes = {
        "states": (expected_records, BRIDGE_STATE_DIM),
        "actions": (expected_records, 25),
        "patch_masks": (expected_records, PATCH_H, PATCH_W),
        "latent_masks": (expected_records, LATENT_H, LATENT_W),
        "support_masks": (expected_records, PATCH_H, PATCH_W),
        "boundary_masks": (expected_records, PATCH_H, PATCH_W),
        "pose_features": (expected_records, POSE_DIM),
        "reference_latents": (expected_records, 16, LATENT_H, LATENT_W),
    }
    for key, shape in expected_shapes.items():
        if (
                tuple(tensors[key].shape) != shape
                or not torch.isfinite(tensors[key]).all()):
            raise RuntimeError(
                f"invalid Dev tensor {key}: {tuple(tensors[key].shape)}")
    if torch.count_nonzero(tensors["actions"]):
        raise RuntimeError("Dev action tensor is not the locked zero input")
    if torch.any(
            tensors["patch_masks"] > tensors["support_masks"] + 1.0e-6):
        raise RuntimeError("Dev support does not contain projected mask")

    torch.save(tensors, OUTPUT / "dev_cache.pt")
    (OUTPUT / "dev_manifest.jsonl").write_text(
        "".join(
            json.dumps(row, separators=(",", ":")) + "\n"
            for row in records),
        encoding="utf-8")
    report = {
        "status": "PASS_V7_DEV_CACHE",
        "protocol_id": PROTOCOL_ID,
        "scope": (
            "v7_d00-v7_d02 Dev only; no optimizer update; no Test path"),
        "scenes": len(DEV_SCENES),
        "pairs": len(records) // 2,
        "records": len(records),
        "ticks": list(SCORING_TICKS),
        "counts_by_scene_state": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(Counter(
                (row["scene_id"], row["state"])
                for row in records).items())
        },
        "tensor_shapes": {
            key: list(tensors[key].shape) for key in expected_shapes},
        "input_scoring_separation": {
            "input_mask": (
                "State Spine camera projection of per-scene calibration "
                "anchor mask"),
            "scoring_mask": (
                "held-out trajectory paired-RGB dominant difference"),
            "scoring_mask_used_as_model_input": False,
            "destroyed_scoring_rgb_vae_encoded_for_cache": False,
            "time_aligned_reference_bank": False,
        },
        "projection_audit": {
            "iou_range": [
                min(row["state_spine_to_scoring_iou"]
                    for row in projection_audit),
                max(row["state_spine_to_scoring_iou"]
                    for row in projection_audit),
            ],
            "iou_mean": float(np.mean([
                row["state_spine_to_scoring_iou"]
                for row in projection_audit])),
            "rows": projection_audit,
        },
        "encoding": encoding_report,
        "checkpoint_sha256": {
            "vae": sha256(VAE_CHECKPOINT),
            "oasis": sha256(OASIS_CHECKPOINT),
        },
        "artifacts": {
            "cache": "dev_cache.pt",
            "manifest": "dev_manifest.jsonl",
            "input_masks": "state_spine_projected_masks/",
            "scoring_masks": "scoring_masks/",
            "anchor_masks": "anchor_masks/",
        },
        "claim_boundary": (
            "held-out teacher-forced Dev cache only; not checkpoint selection, "
            "Test transfer or causal OASIS rollout"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "records": report["records"],
        "projection_iou_range": report["projection_audit"]["iou_range"],
        "projection_iou_mean": report["projection_audit"]["iou_mean"],
        "encoded_reference_images": encoding_report["unique_images"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
