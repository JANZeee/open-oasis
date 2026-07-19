"""Evaluate physical screen-center alignment on a paired Minecraft attack view.

The crosshair/raycast origin is fixed at the 640x360 image center.  This test
uses two official captures with identical camera poses: the target voxel is
present in one and destroyed in the other.  No image translation is allowed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from oasis_engine import OasisEngine
from prepare_minecraft_spatial_adapter_data import make_state, read_jsonl
from video_io import write_video


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/minecraft_controlled_v2"
INTACT_EPISODE = DATASET / "episodes/g00_no_attack_revisit"
DESTROYED_EPISODE = DATASET / "episodes/g00_break_revisit"
FRAME_NAME = "frame_000025.png"
CHECKPOINT = ROOT / "outputs/spatial_adapter_transition_ddim10/transition_cached_adapter.pt"
OUTPUT = ROOT / "outputs/spatial_adapter_centered_attack"
WIDTH, HEIGHT = 640, 360
CENTER = (WIDTH // 2, HEIGHT // 2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def load_row(episode: Path) -> dict:
    rows = [row for row in read_jsonl(episode / "transitions.jsonl")
            if Path(row["rgb_path"]).name == FRAME_NAME]
    if len(rows) != 1:
        raise ValueError(f"expected one {FRAME_NAME} row in {episode}, got {len(rows)}")
    row = rows[0]
    image_path = episode / row["rgb_path"]
    if sha256(image_path) != row["rgb_sha256"]:
        raise ValueError(f"RGB hash mismatch: {image_path}")
    return row


def paired_target_mask(intact: np.ndarray, destroyed: np.ndarray) -> np.ndarray:
    raw = np.max(np.abs(intact.astype(np.int16) - destroyed.astype(np.int16)), axis=2) > 16
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), 8)
    candidates = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if x <= CENTER[0] < x + width and y <= CENTER[1] < y + height:
            candidates.append((int(area), label))
    if not candidates:
        raise RuntimeError("no paired-difference component contains the physical screen center")
    _, label = max(candidates)
    mask = labels == label
    # Fill tiny texture holes while keeping the mask derived from the real pair.
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8)).astype(bool)
    return mask


def bbox_xyxy(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    values = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weights = mask.astype(np.float32)[..., None]
    return float((values * weights).sum() / (weights.sum() * 3.0))


def tile(array: np.ndarray, label: str) -> np.ndarray:
    canvas = Image.new("RGB", (320, 206), "black")
    canvas.paste(Image.fromarray(array).resize((320, 180), Image.Resampling.LANCZOS), (0, 26))
    ImageDraw.Draw(canvas).text((8, 7), label, fill="white")
    return np.asarray(canvas)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    intact_row = load_row(INTACT_EPISODE)
    destroyed_row = load_row(DESTROYED_EPISODE)
    intact_path = INTACT_EPISODE / intact_row["rgb_path"]
    destroyed_path = DESTROYED_EPISODE / destroyed_row["rgb_path"]
    gt_intact = load_rgb(intact_path)
    gt_destroyed = load_rgb(destroyed_path)

    camera_fields = ("position", "yaw_deg", "pitch_deg", "vertical_fov_deg")
    for field in camera_fields:
        if intact_row["camera"][field] != destroyed_row["camera"][field]:
            raise AssertionError(f"paired camera mismatch: {field}")
    if intact_row["center_hit"].get("block_pos") != intact_row["target_block_pos"]:
        raise AssertionError("intact center ray does not hit the authoritative target")
    if float(intact_row["target_view_angle_deg"]) > 0.01:
        raise AssertionError("target is not centered in the intact capture")

    mask = paired_target_mask(gt_intact, gt_destroyed)
    bbox = bbox_xyxy(mask)
    crosshair_inside = bool(mask[CENTER[1], CENTER[0]])
    if not crosshair_inside:
        raise AssertionError("physical screen center is outside the paired target mask")
    mask_tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    patch_mask = F.interpolate(mask_tensor, size=(9, 16), mode="area")[0, 0]
    intact_state = torch.from_numpy(make_state(intact_row, 0, bbox))
    destroyed_state = torch.from_numpy(make_state(destroyed_row, 0, bbox))

    engine = OasisEngine(context_frames=8, ddim_steps=10,
                         window_mode="exact", sampler="ddim")
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    trained_gate = float(adapter.gate.detach().cpu())
    engine.base_seed = 7120713

    prompt_relative = intact_path.relative_to(ROOT)

    def generate(state: torch.Tensor, spatial_mask: torch.Tensor, gate: float):
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt_relative)
        engine.set_next_spatial_state_condition(state, spatial_mask)
        result = engine.step(torch.zeros(25))
        return result["frame"], engine.latents[:, -1:].detach().cpu(), result

    baseline, baseline_latent, baseline_meta = generate(intact_state, patch_mask, 0.0)
    neutral, neutral_latent, neutral_meta = generate(
        intact_state, torch.zeros_like(patch_mask), trained_gate)
    generated_intact, _, intact_meta = generate(intact_state, patch_mask, trained_gate)
    generated_destroyed, _, destroyed_meta = generate(
        destroyed_state, patch_mask, trained_gate)

    outside = ~mask
    intact_correct = region_mae(generated_intact, gt_intact, mask)
    intact_swapped = region_mae(generated_intact, gt_destroyed, mask)
    destroyed_correct = region_mae(generated_destroyed, gt_destroyed, mask)
    destroyed_swapped = region_mae(generated_destroyed, gt_intact, mask)
    inside_effect = region_mae(generated_intact, generated_destroyed, mask)
    outside_effect = region_mae(generated_intact, generated_destroyed, outside)
    neutrality = {
        "rgb_bitwise_equal": bool(np.array_equal(baseline, neutral)),
        "latent_bitwise_equal": bool(torch.equal(baseline_latent, neutral_latent)),
        "rgb_max_abs_difference": int(np.abs(
            baseline.astype(np.int16) - neutral.astype(np.int16)).max()),
        "latent_max_abs_difference": float((baseline_latent - neutral_latent).abs().max()),
    }
    acceptance = {
        "paired_camera_exact": True,
        "authoritative_center_ray_hits_target": True,
        "crosshair_inside_target_mask": crosshair_inside,
        "zero_mask_rgb_bitwise_neutral": neutrality["rgb_bitwise_equal"],
        "zero_mask_latent_bitwise_neutral": neutrality["latent_bitwise_equal"],
        "intact_state_wins": intact_correct < intact_swapped,
        "destroyed_state_wins": destroyed_correct < destroyed_swapped,
        "effect_stronger_inside_mask": inside_effect > outside_effect,
        "intact_mask_mae_at_most_20": intact_correct <= 20.0,
        "destroyed_mask_mae_at_most_20": destroyed_correct <= 20.0,
    }
    status = "PASS" if all(acceptance.values()) else "NO_GO"

    mask_visual = np.zeros_like(gt_intact)
    mask_visual[..., 0] = mask.astype(np.uint8) * 255
    diff = np.clip(np.abs(generated_intact.astype(np.int16) -
                          generated_destroyed.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    artifacts = {
        "gt_intact.png": gt_intact,
        "gt_destroyed.png": gt_destroyed,
        "generated_intact.png": generated_intact,
        "generated_destroyed.png": generated_destroyed,
        "baseline.png": baseline,
        "neutral_zero_mask.png": neutral,
        "mask.png": mask_visual,
        "condition_diff_x4.png": diff,
    }
    for name, array in artifacts.items():
        Image.fromarray(array).save(OUTPUT / name)
    contact = np.concatenate([
        np.concatenate([tile(gt_intact, "GT intact / centered"),
                        tile(generated_intact, "Adapter: intact"),
                        tile(generated_destroyed, "Adapter: destroyed")], axis=1),
        np.concatenate([tile(gt_destroyed, "GT destroyed / centered"),
                        tile(mask_visual, "paired target mask"),
                        tile(diff, "|intact-destroyed| x4")], axis=1),
    ], axis=0)
    Image.fromarray(contact).save(OUTPUT / "contact_sheet.png")
    video_info = write_video(OUTPUT / "centered_ab.mp4",
                             np.stack([contact] * 24), fps=12)

    report = {
        "status": status,
        "claim_boundary": (
            "one same-noise generated frame per state on an official paired, "
            "screen-centered Minecraft view; no image translation or crosshair relocation"),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "source": {
            "intact": str(intact_path.relative_to(ROOT)),
            "destroyed": str(destroyed_path.relative_to(ROOT)),
            "source_tick_index": intact_row["source_tick_index"],
            "camera": intact_row["camera"],
            "target_block_pos": intact_row["target_block_pos"],
            "target_view_angle_deg": intact_row["target_view_angle_deg"],
            "center_hit": intact_row["center_hit"],
        },
        "alignment": {
            "screen_center_xy": list(CENTER),
            "mask_bbox_xyxy": bbox,
            "mask_pixels": int(mask.sum()),
            "crosshair_inside_target_mask": crosshair_inside,
            "image_translation_applied": False,
        },
        "metrics": {
            "intact_correct_mask_mae": intact_correct,
            "intact_swapped_mask_mae": intact_swapped,
            "destroyed_correct_mask_mae": destroyed_correct,
            "destroyed_swapped_mask_mae": destroyed_swapped,
            "state_effect_inside_mask_mae": inside_effect,
            "state_effect_outside_mask_mae": outside_effect,
            "state_effect_inside_outside_ratio": inside_effect / max(outside_effect, 1e-12),
        },
        "neutrality": neutrality,
        "trained_gate": trained_gate,
        "acceptance": acceptance,
        "generation_seconds": {
            "baseline": baseline_meta["seconds_raw"],
            "neutral": neutral_meta["seconds_raw"],
            "intact": intact_meta["seconds_raw"],
            "destroyed": destroyed_meta["seconds_raw"],
        },
        "video": video_info,
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
