"""Short same-noise persistence rollout for a trained spatial Adapter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from oasis_engine import OasisEngine
from video_io import write_video


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/spatial_state_adapter"
CHECKPOINT = ROOT / "outputs/spatial_adapter_transition_ddim10/transition_cached_adapter.pt"
OUTPUT = ROOT / "outputs/spatial_adapter_transition_ddim10_persistence"
GROUP_ID = "g00"
ROLLOUT_FRAMES = 10
FPS = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def region_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    error = np.abs(left.astype(np.float32) - right.astype(np.float32))
    weight = mask.astype(np.float32)[..., None]
    return float((error * weight).sum() / (weight.sum() * 3.0))


def labeled(array: np.ndarray, text: str) -> np.ndarray:
    canvas = Image.new("RGB", (array.shape[1], array.shape[0] + 28), "black")
    canvas.paste(Image.fromarray(array), (0, 28))
    ImageDraw.Draw(canvas).text((10, 8), text, fill="white")
    return np.asarray(canvas)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = torch.load(SOURCE / "canonical_latents.pt", weights_only=True)
    records = [
        json.loads(line)
        for line in (SOURCE / "canonical_manifest.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    scenarios = {
        record["scenario"]: index
        for index, record in enumerate(records)
        if record["group_id"] == GROUP_ID
    }
    intact_index = scenarios["no_attack_revisit"]
    destroyed_index = scenarios["break_revisit"]
    intact_record = records[intact_index]
    destroyed_record = records[destroyed_index]
    prompt = intact_record["rgb_path"]
    gt_intact = load_rgb(ROOT / prompt)
    gt_destroyed = load_rgb(ROOT / destroyed_record["rgb_path"])
    mask = np.asarray(
        Image.open(ROOT / intact_record["mask_path"]).convert("L"),
        dtype=np.uint8,
    ) > 0
    outside = ~mask
    state = cache["states"][destroyed_index]
    patch_mask = cache["patch_masks"][intact_index]

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim")
    adapter = engine.install_spatial_state_adapter(CHECKPOINT)
    trained_gate = float(adapter.gate.detach().cpu())
    engine.base_seed = 7120717

    def rollout(gate: float, apply_state: bool) -> tuple[list[np.ndarray], list[float]]:
        engine.set_spatial_state_adapter_gate(gate, recache=False)
        engine.reset(prompt)
        frames, seconds = [], []
        for _ in range(ROLLOUT_FRAMES):
            if apply_state:
                engine.set_next_spatial_state_condition(state, patch_mask)
            result = engine.step(torch.zeros(25))
            frames.append(result["frame"])
            seconds.append(result["seconds_raw"])
        return frames, seconds

    baseline, baseline_seconds = rollout(0.0, False)
    conditioned, conditioned_seconds = rollout(trained_gate, True)
    rows, video_frames, frame_reports = [], [], []
    initial_row = np.concatenate([
        labeled(gt_intact, "Initial intact prompt"),
        labeled(gt_intact, "Initial intact prompt"),
        labeled(gt_destroyed, "Minecraft destroyed reference"),
    ], axis=1)
    video_frames.extend([initial_row] * FPS)

    previous = gt_intact
    for index, (base, cond) in enumerate(zip(baseline, conditioned), start=1):
        Image.fromarray(base).save(OUTPUT / f"frame_{index:02d}_baseline.png")
        Image.fromarray(cond).save(OUTPUT / f"frame_{index:02d}_conditioned.png")
        destroyed_mae = region_mae(cond, gt_destroyed, mask)
        intact_mae = region_mae(cond, gt_intact, mask)
        row = np.concatenate([
            labeled(base, f"Frame {index}: original OASIS"),
            labeled(cond, f"Frame {index}: destroyed BridgeState"),
            labeled(gt_destroyed, "Minecraft destroyed reference"),
        ], axis=1)
        if index in {1, 3, 5, 8, 10}:
            rows.append(row)
        video_frames.extend([row, row])
        frame_reports.append({
            "frame": index,
            "destroyed_mask_mae": destroyed_mae,
            "intact_mask_mae": intact_mae,
            "destroyed_state_wins": destroyed_mae < intact_mae,
            "condition_effect_outside_mask_mae": region_mae(cond, base, outside),
            "conditioned_temporal_mask_mae": region_mae(cond, previous, mask),
            "baseline_seconds": baseline_seconds[index - 1],
            "conditioned_seconds": conditioned_seconds[index - 1],
        })
        previous = cond

    contact_path = OUTPUT / "persistence_contact_sheet.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(contact_path)
    video_info = write_video(
        OUTPUT / "persistence_demo.mp4", np.stack(video_frames), fps=FPS)
    destroyed_wins = sum(item["destroyed_state_wins"] for item in frame_reports)
    mean = lambda key: sum(item[key] for item in frame_reports) / len(frame_reports)
    acceptance = {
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
            "one trained g00 pair, static camera, ten generated frames; "
            "not viewpoint-change/revisit or held-out generalization"),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "trained_gate": trained_gate,
        "group_id": GROUP_ID,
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
        "artifacts": {
            "contact_sheet": contact_path.name,
            "video": "persistence_demo.mp4",
            "conditioned_frames": "frame_01_conditioned.png ... frame_10_conditioned.png",
        },
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
