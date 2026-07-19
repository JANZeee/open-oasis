"""Ten-frame persistence test with the target on the physical center ray."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from eval_spatial_adapter_centered_attack import (
    CHECKPOINT,
    DESTROYED_EPISODE,
    INTACT_EPISODE,
    ROOT,
    bbox_xyxy,
    load_rgb,
    load_row,
    paired_target_mask,
    region_mae,
    sha256,
)
from oasis_engine import OasisEngine
from prepare_minecraft_spatial_adapter_data import make_state
from video_io import write_video


OUTPUT = ROOT / "outputs/spatial_adapter_centered_persistence"
ROLLOUT_FRAMES = 10
FPS = 5


def labeled(array: np.ndarray, text: str) -> np.ndarray:
    canvas = Image.new("RGB", (array.shape[1], array.shape[0] + 28), "black")
    canvas.paste(Image.fromarray(array), (0, 28))
    ImageDraw.Draw(canvas).text((10, 8), text, fill="white")
    return np.asarray(canvas)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    intact_row = load_row(INTACT_EPISODE)
    destroyed_row = load_row(DESTROYED_EPISODE)
    prompt_path = INTACT_EPISODE / intact_row["rgb_path"]
    destroyed_path = DESTROYED_EPISODE / destroyed_row["rgb_path"]
    gt_intact = load_rgb(prompt_path)
    gt_destroyed = load_rgb(destroyed_path)
    mask = paired_target_mask(gt_intact, gt_destroyed)
    outside = ~mask
    bbox = bbox_xyxy(mask)
    patch_mask = F.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None],
        size=(9, 16), mode="area")[0, 0]
    destroyed_state = torch.from_numpy(make_state(destroyed_row, 0, bbox))

    engine = OasisEngine(context_frames=8, ddim_steps=10,
                         window_mode="exact", sampler="ddim")
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    trained_gate = float(adapter.gate.detach().cpu())
    engine.base_seed = 7120717

    def rollout(gate: float, apply_state: bool):
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt_path.relative_to(ROOT))
        frames, seconds = [], []
        for _ in range(ROLLOUT_FRAMES):
            if apply_state:
                engine.set_next_spatial_state_condition(destroyed_state, patch_mask)
            result = engine.step(torch.zeros(25))
            frames.append(result["frame"])
            seconds.append(result["seconds_raw"])
        return frames, seconds

    baseline, baseline_seconds = rollout(0.0, False)
    conditioned, conditioned_seconds = rollout(trained_gate, True)
    frame_reports, rows, video_frames = [], [], []
    initial = np.concatenate([
        labeled(gt_intact, "Initial centered prompt"),
        labeled(gt_intact, "Initial centered prompt"),
        labeled(gt_destroyed, "Minecraft destroyed reference"),
    ], axis=1)
    video_frames.extend([initial] * FPS)
    previous = gt_intact
    for index, (base, cond) in enumerate(zip(baseline, conditioned), start=1):
        Image.fromarray(base).save(OUTPUT / f"frame_{index:02d}_baseline.png")
        Image.fromarray(cond).save(OUTPUT / f"frame_{index:02d}_conditioned.png")
        destroyed_mae = region_mae(cond, gt_destroyed, mask)
        intact_mae = region_mae(cond, gt_intact, mask)
        record = {
            "frame": index,
            "destroyed_mask_mae": destroyed_mae,
            "intact_mask_mae": intact_mae,
            "destroyed_state_wins": destroyed_mae < intact_mae,
            "condition_effect_outside_mask_mae": region_mae(cond, base, outside),
            "conditioned_temporal_mask_mae": region_mae(cond, previous, mask),
            "baseline_seconds": baseline_seconds[index - 1],
            "conditioned_seconds": conditioned_seconds[index - 1],
        }
        frame_reports.append(record)
        row = np.concatenate([
            labeled(base, f"Frame {index}: original OASIS"),
            labeled(cond, f"Frame {index}: destroyed state / centered"),
            labeled(gt_destroyed, "Minecraft destroyed reference"),
        ], axis=1)
        if index in {1, 3, 5, 8, 10}:
            rows.append(row)
        video_frames.extend([row, row])
        previous = cond

    Image.fromarray(np.concatenate(rows, axis=0)).save(
        OUTPUT / "persistence_contact_sheet.png")
    video_info = write_video(
        OUTPUT / "persistence_demo.mp4", np.stack(video_frames), fps=FPS)
    mean = lambda key: sum(item[key] for item in frame_reports) / len(frame_reports)
    destroyed_wins = sum(item["destroyed_state_wins"] for item in frame_reports)
    acceptance = {
        "physical_center_inside_target_mask": bool(mask[180, 320]),
        "destroyed_wins_at_least_8_of_10_frames": destroyed_wins >= 8,
        "mean_destroyed_mask_mae_at_most_20": mean("destroyed_mask_mae") <= 20.0,
        "final_destroyed_mask_mae_at_most_20": frame_reports[-1]["destroyed_mask_mae"] <= 20.0,
        "mean_outside_effect_mae_at_most_5": mean("condition_effect_outside_mask_mae") <= 5.0,
        "final_error_not_over_10pct_worse_than_first": (
            frame_reports[-1]["destroyed_mask_mae"]
            <= 1.10 * frame_reports[0]["destroyed_mask_mae"]),
    }
    report = {
        "status": "PASS" if all(acceptance.values()) else "NO_GO",
        "claim_boundary": (
            "g00 static-camera, screen-centered ten-frame rollout; no image "
            "translation and no viewpoint-change/held-out claim"),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "mask_bbox_xyxy": bbox,
        "screen_center_xy": [320, 180],
        "image_translation_applied": False,
        "rollout_frames": ROLLOUT_FRAMES,
        "destroyed_state_wins": destroyed_wins,
        "aggregate": {
            "mean_destroyed_mask_mae": mean("destroyed_mask_mae"),
            "final_destroyed_mask_mae": frame_reports[-1]["destroyed_mask_mae"],
            "mean_outside_effect_mae": mean("condition_effect_outside_mask_mae"),
            "mean_conditioned_seconds": mean("conditioned_seconds"),
        },
        "acceptance": acceptance,
        "frames": frame_reports,
        "video": video_info,
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
