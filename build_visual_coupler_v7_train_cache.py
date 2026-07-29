"""Build the locked six-scene Train-only cache for Visual Coupler v7."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch.nn import functional as F

from bridge_state import BRIDGE_STATE_DIM, BridgeStateV1
from prepare_minecraft_spatial_adapter_data import map_block
from vae import VAE_models
from validate_minecraft_v7_stage2 import changed_mask


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v7_train_cache"
STAGE2 = ROOT / "outputs/minecraft_collection_v7_stage2_v7_t00"
STAGE3 = ROOT / "outputs/minecraft_collection_v7_stage3_train"
VAE_CHECKPOINT = ROOT / "vit-l-20.pt"
OASIS_CHECKPOINT = ROOT / "oasis500m.pt"
PROTOCOL_ID = "state_spine_visual_coupler_multiscene_v7_20260725"
TRAIN_SCENES = tuple(f"v7_t0{index}" for index in range(6))
STABLE_TICKS = tuple(range(288, 320, 2))
SCALING = 0.07843137255
WIDTH, HEIGHT = 640, 360
LATENT_H, LATENT_W = 18, 32
PATCH_H, PATCH_W = 9, 16
POSE_DIM = 6
TOOL_ID = {
    "minecraft:air": 0,
    "minecraft:diamond_shovel": 1,
    "minecraft:diamond_pickaxe": 2,
    "minecraft:diamond_axe": 3,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def load_plan(path: Path, expected_status: str) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if (plan.get("protocol_id") != PROTOCOL_ID
            or plan.get("status") != expected_status):
        raise RuntimeError(f"unaccepted v7 source plan: {path}")
    return plan


def source_plans() -> tuple[dict, dict]:
    return (
        load_plan(
            STAGE2 / "plan.json", "PASS_STAGE2_V7_T00_CAPTURE_PILOT"),
        load_plan(
            STAGE3 / "plan.json", "PASS_STAGE3A_V7_TRAIN_COLLECTION"),
    )


def all_episodes(plans: tuple[dict, dict]) -> dict[str, dict]:
    episodes = {}
    for plan in plans:
        for episode in plan["episodes"]:
            if episode["scene_id"] not in TRAIN_SCENES:
                raise RuntimeError("non-Train scene appeared in source plan")
            if episode["split"] != "train" or episode["status"] != "PASS":
                raise RuntimeError("unaccepted episode appeared in source plan")
            episodes[episode["episode_id"]] = episode
    expected = 7 * len(TRAIN_SCENES)
    if len(episodes) != expected:
        raise RuntimeError(
            f"expected {expected} accepted Train episodes, got {len(episodes)}")
    return episodes


def episode_session(episode: dict) -> Path:
    path = ROOT / episode["session"]
    if not path.is_dir():
        raise FileNotFoundError(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("complete") is not True
            or manifest.get("controlled_protocol") != PROTOCOL_ID
            or manifest.get("controlled_scene_id") != episode["scene_id"]):
        raise RuntimeError(f"invalid recorder session: {path}")
    return path


def session_payload(episode: dict) -> dict:
    session = episode_session(episode)
    ticks = read_jsonl(session / "ticks.jsonl")
    rgb = read_jsonl(session / "rgb.jsonl")
    if len(ticks) != episode["max_ticks"]:
        raise RuntimeError(f"tick count changed: {episode['episode_id']}")
    return {
        "episode": episode,
        "session": session,
        "ticks": ticks,
        "rgb_by_tick": {row["latest_tick_index"]: row for row in rgb},
    }


def rgb_path(payload: dict, tick: int) -> Path:
    row = payload["rgb_by_tick"].get(tick)
    if row is None:
        raise RuntimeError(
            f"missing RGB tick {tick}: {payload['episode']['episode_id']}")
    path = payload["session"] / row["path"]
    with Image.open(path) as image:
        if image.size != (WIDTH, HEIGHT):
            raise RuntimeError(f"unexpected RGB size: {path}: {image.size}")
    return path


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def mask_tensor(path: Path) -> tuple[torch.Tensor, list[int]]:
    with Image.open(path) as image:
        mask = np.array(
            image.convert("L"), dtype=np.float32, copy=True) / 255.0
    bbox = Image.fromarray(
        (mask > 0).astype(np.uint8) * 255, mode="L").getbbox()
    if bbox is None:
        raise RuntimeError(f"empty v7 mask: {path}")
    return torch.from_numpy(mask), [int(value) for value in bbox]


def downsample_masks(mask: torch.Tensor) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    value = mask[None, None]
    patch = F.interpolate(
        value, size=(PATCH_H, PATCH_W), mode="area")[0, 0]
    latent = F.interpolate(
        value, size=(LATENT_H, LATENT_W), mode="area")[0, 0]
    exact_binary = (patch > 0).float()
    support = F.max_pool2d(
        exact_binary[None, None], kernel_size=3,
        stride=1, padding=1)[0, 0]
    boundary = (support - exact_binary).clamp(0.0, 1.0)
    if (float(patch.max()) <= 0.0 or float(latent.sum()) <= 0.0
            or torch.any(patch > support + 1.0e-6)):
        raise RuntimeError("invalid v7 downsampled mask/support")
    return patch, latent, support, boundary


def camera_signature(row: dict) -> tuple[float, ...]:
    return (
        *[float(value) for value in row["player"]["eye_position"]],
        float(row["player"]["yaw_deg"]),
        float(row["player"]["pitch_deg"]),
        70.0,
    )


def wrap_degrees(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def pose_features(
        row: dict, anchor_row: dict,
        target_bbox: list[int], source_bbox: list[int]) -> torch.Tensor:
    target_area = (
        (target_bbox[2] - target_bbox[0])
        * (target_bbox[3] - target_bbox[1]))
    source_area = (
        (source_bbox[2] - source_bbox[0])
        * (source_bbox[3] - source_bbox[1]))
    if min(target_area, source_area) <= 0:
        raise RuntimeError("invalid reference/target mask area")
    target_x = (target_bbox[0] + target_bbox[2]) / 2.0
    target_y = (target_bbox[1] + target_bbox[3]) / 2.0
    values = [
        wrap_degrees(
            float(row["player"]["yaw_deg"])
            - float(anchor_row["player"]["yaw_deg"])) / 180.0,
        (float(row["player"]["pitch_deg"])
         - float(anchor_row["player"]["pitch_deg"])) / 90.0,
        float(np.clip(
            math.log2(target_area / source_area) / 2.0, -1.0, 1.0)),
        2.0 * target_x / WIDTH - 1.0,
        2.0 * target_y / HEIGHT - 1.0,
        1.0,
    ]
    tensor = torch.tensor(values, dtype=torch.float32)
    if tensor.shape != (POSE_DIM,) or not torch.isfinite(tensor).all():
        raise RuntimeError("invalid v7 pose features")
    return tensor


def state_vector(
        row: dict, episode: dict, scene_number: int,
        bbox: list[int], state_class: str) -> torch.Tensor:
    origin = np.asarray(
        row["local_voxels"]["origin_world_xyz"], dtype=np.float32)
    camera_world = np.asarray(
        row["player"]["eye_position"], dtype=np.float32)
    target_world = np.asarray(
        episode["target_block_pos"], dtype=np.float32) + 0.5
    palette = np.asarray([
        map_block(value) for value in row["local_voxels"]["palette"]],
        dtype=np.int64)
    indices = np.asarray(
        row["local_voxels"]["indices"], dtype=np.int64)
    shape = tuple(row["local_voxels"]["shape_yzx"])
    voxels = palette[indices].reshape(shape)
    target_block = map_block(episode["target_block_id"])
    tracked = row["tracked_voxel"]
    present = bool(tracked["present"])
    if present != (state_class == "intact"):
        raise RuntimeError(
            f"tracked state mismatch: {episode['episode_id']}:{row['index']}")
    selected_item = row["input_state"]["selected_item_id"]
    if selected_item not in TOOL_ID:
        raise RuntimeError(f"unknown selected tool: {selected_item}")
    hit = row["center_hit"]
    hit_block = (
        map_block(hit["block_id"]) if hit["type"] == "block" else 0)
    hit_target = (
        hit["type"] == "block"
        and hit.get("block_pos") == episode["target_block_pos"]
        and present)
    center_x = (bbox[0] + bbox[2]) / 2.0
    center_y = (bbox[1] + bbox[3]) / 2.0
    snapshot = {
        "camera": [
            *(camera_world - origin).tolist(),
            float(row["player"]["yaw_deg"]),
            float(row["player"]["pitch_deg"]),
            70.0,
        ],
        "selected_tool": TOOL_ID[selected_item],
        "selected_hotbar_slot": int(
            row["input_state"]["selected_hotbar_slot"]),
        "target_block": target_block,
        "target_instance_id": scene_number + 1,
        "target_position": (target_world - origin).tolist(),
        "target_present": present,
        "break_progress": 0.0 if present else 1.0,
        "center_hit": {
            "block_id": hit_block,
            "instance_id": scene_number + 1 if hit_target else 0,
            "depth": float(hit.get("eye_distance", 0.0)),
        },
        "voxels": voxels,
        "inventory": ({target_block: 1} if not present else {}),
        "state_version": int(tracked["version"]),
        "target_projection": {
            "x": 2.0 * center_x / WIDTH - 1.0,
            "y": 2.0 * center_y / HEIGHT - 1.0,
            "visible": present,
        },
    }
    vector = BridgeStateV1(snapshot=snapshot, event_kinds=()).pack()
    return torch.from_numpy(vector)


def latent_box(bbox: list[int]) -> tuple[int, int, int, int]:
    x0 = max(0, min(LATENT_W, math.floor(bbox[0] * LATENT_W / WIDTH)))
    y0 = max(0, min(LATENT_H, math.floor(bbox[1] * LATENT_H / HEIGHT)))
    x1 = max(0, min(LATENT_W, math.ceil(bbox[2] * LATENT_W / WIDTH)))
    y1 = max(0, min(LATENT_H, math.ceil(bbox[3] * LATENT_H / HEIGHT)))
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError(f"empty latent box from pixel bbox: {bbox}")
    return x0, y0, x1, y1


def align_reference_latent(
        reference: torch.Tensor,
        source_bbox: list[int],
        target_bbox: list[int]) -> torch.Tensor:
    sx0, sy0, sx1, sy1 = latent_box(source_bbox)
    tx0, ty0, tx1, ty1 = latent_box(target_bbox)
    crop = reference[:, sy0:sy1, sx0:sx1][None]
    resized = F.interpolate(
        crop, size=(ty1 - ty0, tx1 - tx0),
        mode="bilinear", align_corners=False)[0]
    aligned = torch.zeros_like(reference)
    aligned[:, ty0:ty1, tx0:tx1] = resized
    return aligned


def encode_images(paths: list[Path]) -> tuple[dict[str, torch.Tensor], dict]:
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    model = VAE_models["vit-l-20-shallow-encoder"]()
    checkpoint = torch.load(
        VAE_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False).eval().to(device)
    unique_paths: dict[str, Path] = {}
    for path in paths:
        unique_paths.setdefault(sha256(path), path)
    encoded = {}
    durations = {}
    for index, (digest, path) in enumerate(sorted(unique_paths.items())):
        array = load_rgb(path).astype(np.float32) / 255.0
        image = torch.from_numpy(array).permute(2, 0, 1)[None].to(device)
        started = time.perf_counter()
        with torch.inference_mode():
            latent = model.encode(image * 2.0 - 1.0).mean * SCALING
            latent = rearrange(
                latent, "b (h w) c -> b c h w",
                h=LATENT_H, w=LATENT_W)[0]
        if device.type == "mps":
            torch.mps.synchronize()
        durations[digest] = time.perf_counter() - started
        latent = latent.float().cpu()
        if (latent.shape != (16, LATENT_H, LATENT_W)
                or not torch.isfinite(latent).all()):
            raise RuntimeError(f"invalid VAE latent: {path}")
        encoded[digest] = latent
        if (index + 1) % 8 == 0:
            print(json.dumps({
                "phase": "vae_encode",
                "unique_encoded": index + 1,
                "unique_total": len(unique_paths),
            }), flush=True)

    audit = []
    audit_digests = list(sorted(encoded))[:12]
    with torch.inference_mode():
        for digest in audit_digests:
            latent = encoded[digest].to(device)
            decoded = (
                model.decode(
                    rearrange(
                        latent[None], "b c h w -> b (h w) c") / SCALING)
                + 1.0) / 2.0
            source = torch.from_numpy(
                load_rgb(unique_paths[digest]).astype(np.float32) / 255.0
            ).permute(2, 0, 1)[None].to(device)
            mae = float((decoded - source).abs().mean().cpu())
            if not math.isfinite(mae) or mae > 0.30:
                raise RuntimeError(
                    f"VAE round-trip audit failed: {unique_paths[digest]}={mae}")
            audit.append({
                "rgb_path": str(unique_paths[digest].relative_to(ROOT)),
                "rgb_sha256": digest,
                "normalized_rgb_mae": mae,
            })
    del model, checkpoint
    if device.type == "mps":
        torch.mps.empty_cache()
    return encoded, {
        "device": str(device),
        "unique_images": len(unique_paths),
        "mean_encode_seconds": sum(durations.values()) / len(durations),
        "roundtrip_samples": audit,
        "roundtrip_mae_max": max(
            row["normalized_rgb_mae"] for row in audit),
    }


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "v7 Train cache output must be new or empty; do not overwrite")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    anchor_mask_dir = OUTPUT / "anchor_masks"
    anchor_mask_dir.mkdir()
    plans = source_plans()
    episodes = all_episodes(plans)
    records = []
    states = []
    actions = []
    patch_masks = []
    latent_masks = []
    support_masks = []
    boundary_masks = []
    poses = []
    target_paths = []
    reference_paths = []
    scene_anchors = {}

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
        intact_anchor_path = rgb_path(
            intact_payload, intact_anchor_tick)
        intact_anchor_row = intact_payload["ticks"][intact_anchor_tick]
        anchor_mask_image, anchor_pixels, anchor_bbox = changed_mask(
            intact_anchor_path, destroyed_anchor_path)
        if anchor_bbox is None or not 0.005 <= len(anchor_pixels) / (
                WIDTH * HEIGHT) <= 0.15:
            raise RuntimeError(f"invalid calibration anchor mask: {scene_id}")
        anchor_mask_path = anchor_mask_dir / f"{scene_id}.png"
        anchor_mask_image.save(anchor_mask_path)
        source_bbox = [int(value) for value in anchor_bbox]
        scene_anchors[scene_id] = {
            "intact": {
                "path": intact_anchor_path,
                "row": intact_anchor_row,
            },
            "destroyed": {
                "path": destroyed_anchor_path,
                "row": destroyed_anchor_row,
            },
            "bbox": source_bbox,
            "mask_path": anchor_mask_path,
        }

        stage_root = STAGE2 if scene_id == "v7_t00" else STAGE3
        scene_report = json.loads(
            (stage_root / (
                "report.json" if scene_id == "v7_t00"
                else f"scene_reports/{scene_id}.json")
             ).read_text(encoding="utf-8"))
        for direction in ("right", "left"):
            stable_ticks = tuple(
                scene_report["metrics"]["directions"][direction][
                    "stable_mask_ticks"])
            if stable_ticks != STABLE_TICKS:
                raise RuntimeError(
                    f"stable tick contract changed: {scene_id}:{direction}")
            correct = session_payload(
                episodes[
                    f"{scene_id}_{direction}_correct_tool_attack"])
            intact = session_payload(
                episodes[f"{scene_id}_{direction}_no_attack"])
            for tick_offset, tick in enumerate(stable_ticks):
                mask_path = (
                    stage_root / "paired_masks" / scene_id / direction
                    / f"tick_{tick:03d}.png")
                mask, target_bbox = mask_tensor(mask_path)
                patch, latent, support, boundary = downsample_masks(mask)
                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                sequence_id = (
                    f"{scene_id}_{direction}_seq{tick_offset // 4:02d}")
                paths = {
                    "destroyed": rgb_path(correct, tick),
                    "intact": rgb_path(intact, tick),
                }
                payloads = {
                    "destroyed": correct,
                    "intact": intact,
                }
                for state_class in ("destroyed", "intact"):
                    payload = payloads[state_class]
                    row = payload["ticks"][tick]
                    reference = scene_anchors[scene_id][state_class]
                    state = state_vector(
                        row, payload["episode"], scene_number,
                        target_bbox, state_class)
                    action = torch.tensor(
                        row["derived_action_25d"], dtype=torch.float32)
                    if torch.count_nonzero(action):
                        raise RuntimeError(
                            f"stable training action is nonzero: {pair_id}")
                    pose = pose_features(
                        row, reference["row"], target_bbox, source_bbox)
                    record = {
                        "sample_index": len(records),
                        "pair_id": pair_id,
                        "sequence_id": sequence_id,
                        "sequence_offset": tick_offset % 4,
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
                    }
                    records.append(record)
                    states.append(state)
                    actions.append(action)
                    patch_masks.append(patch)
                    latent_masks.append(latent)
                    support_masks.append(support)
                    boundary_masks.append(boundary)
                    poses.append(pose)
                    target_paths.append(paths[state_class])
                    reference_paths.append(reference["path"])

    if len(records) != 384:
        raise RuntimeError(f"expected 384 Train records, got {len(records)}")
    if {row["scene_id"] for row in records} != set(TRAIN_SCENES):
        raise RuntimeError("six-scene Train cache coverage failed")
    if any(
            row["split"] != "train"
            or row["scene_id"].startswith(("v7_d", "v7_x"))
            for row in records):
        raise RuntimeError("Dev/Test leakage into v7 Train cache")

    encoded, encoding_report = encode_images(
        target_paths + reference_paths)
    targets = torch.stack([
        encoded[row["target_rgb_sha256"]] for row in records])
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
        "target_latents": targets,
        "reference_latents": references,
    }
    expected_shapes = {
        "states": (384, BRIDGE_STATE_DIM),
        "actions": (384, 25),
        "patch_masks": (384, PATCH_H, PATCH_W),
        "latent_masks": (384, LATENT_H, LATENT_W),
        "support_masks": (384, PATCH_H, PATCH_W),
        "boundary_masks": (384, PATCH_H, PATCH_W),
        "pose_features": (384, POSE_DIM),
        "target_latents": (384, 16, LATENT_H, LATENT_W),
        "reference_latents": (384, 16, LATENT_H, LATENT_W),
    }
    for key, shape in expected_shapes.items():
        if tensors[key].shape != shape or not torch.isfinite(
                tensors[key]).all():
            raise RuntimeError(
                f"invalid cache tensor {key}: {tuple(tensors[key].shape)}")
    if torch.any(
            tensors["patch_masks"] > tensors["support_masks"] + 1.0e-6):
        raise RuntimeError("v7 hard support does not contain exact mask")

    torch.save(tensors, OUTPUT / "train_cache.pt")
    (OUTPUT / "train_manifest.jsonl").write_text(
        "".join(
            json.dumps(row, separators=(",", ":")) + "\n"
            for row in records),
        encoding="utf-8")
    report = {
        "status": "PASS_V7_TRAIN_CACHE",
        "protocol_id": PROTOCOL_ID,
        "scope": "v7_t00-v7_t05 Train only; no Dev/Test path opened",
        "scenes": len(TRAIN_SCENES),
        "pairs": len(records) // 2,
        "records": len(records),
        "four_frame_sequences": len(
            {row["sequence_id"] for row in records}),
        "counts_by_scene_state": {
            f"{key[0]}:{key[1]}": value
            for key, value in sorted(Counter(
                (row["scene_id"], row["state"])
                for row in records).items())
        },
        "tensor_shapes": {
            key: list(tensors[key].shape) for key in expected_shapes},
        "encoding": encoding_report,
        "reference_policy": {
            "destroyed": "one separate frontal calibration per Train scene",
            "intact": "initial observed intact state",
            "time_aligned_reference_bank": False,
            "aligned_outside_target_box_is_zero": True,
        },
        "source_reports": {
            "v7_t00": str((STAGE2 / "report.json").relative_to(ROOT)),
            "v7_t01_t05": str((STAGE3 / "report.json").relative_to(ROOT)),
        },
        "checkpoint_sha256": {
            "vae": sha256(VAE_CHECKPOINT),
            "oasis": sha256(OASIS_CHECKPOINT),
        },
        "artifacts": {
            "cache": "train_cache.pt",
            "manifest": "train_manifest.jsonl",
            "anchor_masks": "anchor_masks/",
        },
        "claim_boundary": (
            "frozen-VAE Train cache construction only; no learned or "
            "cross-scene OASIS result"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
