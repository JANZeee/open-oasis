"""Validate Stage-3A RGB files and their frame/tick alignment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageStat


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path)
    parser.add_argument("--sessions", type=Path,
                        default=Path("minecraft_recorder_mod/run/oasis_recorder/sessions"))
    parser.add_argument("--expected-ticks", type=int, default=80)
    parser.add_argument("--require-motion", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/minecraft_recorder_rgb/report.json"))
    args = parser.parse_args()

    if args.session:
        session = args.session
    else:
        session = sorted(path for path in args.sessions.iterdir() if path.is_dir())[-1]

    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = jsonl(session / "ticks.jsonl")
    frames = jsonl(session / "frames.jsonl")
    rgb = jsonl(session / "rgb.jsonl")
    drops_path = session / "rgb_drops.jsonl"
    drops = jsonl(drops_path) if drops_path.is_file() else []
    interval = manifest.get("rgb_interval_ticks")
    last_rendered_tick = max((row["latest_tick_index"] for row in frames), default=-1)
    expected_rgb_ticks = (list(range(interval, last_rendered_tick + 1, interval))
                          if isinstance(interval, int) and interval > 0 else [])

    image_metrics = []
    readable = True
    for row in rgb:
        path = session / row["path"]
        try:
            with Image.open(path) as image:
                image.load()
                rgb_image = image.convert("RGB")
                pixels = list(rgb_image.get_flattened_data())
                black_fraction = sum(max(pixel) < 5 for pixel in pixels) / len(pixels)
                saturated_green_fraction = sum(
                    green > 180 and green > red * 1.5 and green > blue * 1.5
                    for red, green, blue in pixels
                ) / len(pixels)
                channel_stddev = ImageStat.Stat(rgb_image).stddev
                luminance_stddev = ImageStat.Stat(rgb_image.convert("L")).stddev[0]
                source_frame = frames[row["source_frame_index"]]
                image_metrics.append({
                    "path": row["path"],
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "black_fraction": black_fraction,
                    "saturated_green_fraction": saturated_green_fraction,
                    "channel_stddev": channel_stddev,
                    "luminance_stddev": luminance_stddev,
                    "camera_pitch_deg": source_frame["camera"]["pitch_deg"],
                    "camera_yaw_deg": source_frame["camera"]["yaw_deg"],
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
        except (OSError, ValueError):
            readable = False

    paths = [session / row["path"] for row in rgb]
    source_frames = [row["source_frame_index"] for row in rgb]
    rgb_ticks = [row["latest_tick_index"] for row in rgb]
    drop_ticks = [row["latest_tick_index"] for row in drops]
    scheduled_ticks = sorted(rgb_ticks + drop_ticks)
    completed_times = [row["completed_monotonic_time_ns"] for row in rgb]
    sizes = {(metric["width"], metric["height"]) for metric in image_metrics}
    max_black = max((metric["black_fraction"] for metric in image_metrics), default=1.0)
    max_saturated_green = max(
        (metric["saturated_green_fraction"] for metric in image_metrics), default=1.0)
    minimum_luminance_stddev = min(
        (metric["luminance_stddev"] for metric in image_metrics), default=0.0)
    unique_images = len({metric["sha256"] for metric in image_metrics})
    pitches = [metric["camera_pitch_deg"] for metric in image_metrics]
    yaws = [metric["camera_yaw_deg"] for metric in image_metrics]

    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "expected_tick_count": len(ticks) == args.expected_ticks,
        "rgb_capture_enabled": manifest.get("rgb_capture_enabled") is True,
        "rgb_candidate_declared": "rgb_candidate" in manifest.get("captured_fields", [])
                                  and "rgb" not in manifest.get("not_yet_captured", []),
        "rgb_count_manifest": len(rgb) == manifest.get("rgb_records"),
        "rgb_drop_count_manifest": len(drops) == manifest.get("rgb_drop_records", 0),
        "rgb_indices_sequential": [row.get("index") for row in rgb] == list(range(len(rgb))),
        "rgb_drop_indices_sequential": [row.get("index") for row in drops]
                                       == list(range(len(drops))),
        "rgb_tick_schedule_accounted": scheduled_ticks == expected_rgb_ticks,
        "rgb_drop_rate_bounded": len(drops) / len(expected_rgb_ticks) <= 0.10
                                 if expected_rgb_ticks else not drops,
        "source_frames_increasing": source_frames == sorted(set(source_frames)),
        "source_frame_alignment": all(
            0 <= frame_index < len(frames)
            and frames[frame_index]["latest_tick_index"] == tick_index
            for frame_index, tick_index in zip(source_frames, rgb_ticks)
        ),
        "drop_markers_valid": all(
            row.get("reason") == "previous_gpu_readback_in_flight"
            and 0 <= row["source_frame_index"] < len(frames)
            and frames[row["source_frame_index"]]["latest_tick_index"]
            == row["latest_tick_index"]
            for row in drops
        ),
        "completion_times_increasing": completed_times == sorted(set(completed_times)),
        "all_png_paths_exist": len(paths) == len(set(paths)) and all(path.is_file() for path in paths),
        "all_png_files_readable": readable and len(image_metrics) == len(rgb),
        "image_size_640x360": sizes == {(640, 360)},
        "downscale_matches_viewport": manifest.get("rgb_downscale_factor") == 2
                                      and manifest["viewport_at_start"]["framebuffer_width"] == 1280
                                      and manifest["viewport_at_start"]["framebuffer_height"] == 720,
        "no_partial_black_frames": max_black < 0.05,
        "no_saturated_green_screen": max_saturated_green < 0.50,
        # Repeated hashes are valid while the player is stationary. The live
        # exercise must nevertheless contain several distinct observations.
        "temporal_image_diversity": unique_images >= 3,
        "camera_motion_coverage": not args.require_motion or (
            bool(pitches) and bool(yaws)
            and max(pitches) - min(pitches) >= 20.0
            and max(yaws) - min(yaws) >= 20.0
        ),
    }

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "Stage-3A RGB integrity/alignment; depth, masks, actions and voxel deferred",
        "session": str(session),
        "metrics": {
            "ticks": len(ticks),
            "render_frames": len(frames),
            "rgb_frames": len(rgb),
            "rgb_drops": len(drops),
            "rgb_drop_rate": len(drops) / len(expected_rgb_ticks)
                             if expected_rgb_ticks else None,
            "rgb_tick_indices": rgb_ticks,
            "image_sizes": sorted(sizes),
            "max_black_fraction": max_black,
            "max_saturated_green_fraction": max_saturated_green,
            "minimum_luminance_stddev": minimum_luminance_stddev,
            "unique_image_hashes": unique_images,
            "pitch_range_deg": [min(pitches), max(pitches)] if pitches else None,
            "yaw_range_deg": [min(yaws), max(yaws)] if yaws else None,
        },
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
