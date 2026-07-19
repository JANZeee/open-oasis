"""Build matched side-by-side videos for the official-style OASIS baseline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_visual_coupler_large_angle_closed_loop import large_angle_trajectory
from video_io import probe_video, read_video, write_video


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/official_oasis_large_angle_matched_baseline"
BASELINE = OUTPUT / "official_oasis_full_window.mp4"
ENHANCED_ROOT = (
    ROOT / "outputs/visual_coupler_f02_large_angle_object_transport_pilot")


def load_rgb_video(path: Path) -> np.ndarray:
    frames = read_video(path)[0]
    return frames.numpy() if hasattr(frames, "numpy") else np.asarray(frames)


def font(size: int):
    path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def compose(right: np.ndarray, right_label: str, output: Path) -> dict:
    baseline = load_rgb_video(BASELINE)
    stages = [name for name, _ in large_angle_trajectory()]
    if len(baseline) != len(stages) + 1 or len(right) != len(stages):
        raise RuntimeError(
            f"frame mismatch: baseline={len(baseline)}, right={len(right)}, "
            f"stages={len(stages)}")

    height, width = baseline.shape[1:3]
    top, bottom = 48, 28
    frames = []
    title_font, stage_font = font(18), font(15)
    for index in range(len(baseline)):
        # Frame zero is deliberately identical on both sides. It is the shared
        # VAE-decoded prompt; generated trajectories begin on frame one.
        right_frame = baseline[0] if index == 0 else right[index - 1]
        canvas = Image.new("RGB", (width * 2, top + height + bottom), (18, 20, 24))
        canvas.paste(Image.fromarray(baseline[index]), (0, top))
        canvas.paste(Image.fromarray(right_frame), (width, top))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, width - 1, top - 1), fill=(48, 52, 60))
        draw.rectangle((width, 0, width * 2 - 1, top - 1), fill=(19, 92, 86))
        draw.text((16, 14), "Official OASIS | full-window DDIM10 | no additions",
                  fill="white", font=title_font)
        draw.text((width + 16, 14), right_label, fill="white", font=title_font)
        stage = "COMMON INITIAL FRAME" if index == 0 else stages[index - 1]
        footer = (
            f"Same prompt / seed / actions / DDIM10 / 8-frame context   |   {stage}")
        draw.text((16, top + height + 5), footer, fill=(225, 228, 232), font=stage_font)
        frames.append(np.asarray(canvas, dtype=np.uint8))
    info = write_video(output, np.stack(frames), fps=9)
    return {
        "path": str(output.relative_to(ROOT)),
        "frames": len(frames),
        "first_frame_sources_equal": True,
        "video": info,
    }


def main() -> None:
    world = load_rgb_video(ENHANCED_ROOT / "large_angle_closed_loop_world.mp4")
    presentation = load_rgb_video(ENHANCED_ROOT / "demo_large_angle_closed_loop.mp4")
    world_result = compose(
        world, "Ours | enhanced OASIS world only (no HUD)",
        OUTPUT / "comparison_world_only.mp4")
    full_result = compose(
        presentation, "Ours | State Spine + Visual Coupler + traditional HUD",
        OUTPUT / "comparison_full_system.mp4")

    timing = json.loads((Path(str(BASELINE) + ".timing.json")).read_text())
    enhanced = json.loads((ENHANCED_ROOT / "report.json").read_text())
    baseline_info = probe_video(BASELINE)[0]
    report = {
        "comparison_definition": {
            "same": ["initial prompt", "seed 2026071502", "83 generated actions",
                     "DDIM10", "8-frame context", "9 FPS"],
            "official_baseline_disabled": [
                "KV cache", "State Spine", "Visual Coupler", "WorldMem",
                "latent/reference recall", "traditional hand/tool/HUD"],
            "note": "Labels are post-generation presentation only and never feed either model.",
        },
        "official_baseline": {
            "path": str(BASELINE.relative_to(ROOT)),
            "video": baseline_info,
            "generated_frame_seconds_mean": float(np.mean(timing["timings_sec"])),
            "generated_frame_seconds_total": float(np.sum(timing["timings_sec"])),
        },
        "enhanced_cached_seconds_mean": enhanced["inference"]["oasis_seconds_mean"],
        "outputs": [world_result, full_result],
    }
    (OUTPUT / "comparison_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
