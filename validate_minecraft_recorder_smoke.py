"""Validate the Stage-2 Minecraft recorder metadata smoke test."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return rows


def finite(values):
    return all(math.isfinite(float(value)) for value in values)


def sequential(rows):
    return [row.get("index") for row in rows] == list(range(len(rows)))


def strictly_increasing(values):
    return all(left < right for left, right in zip(values, values[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=Path,
                        default=Path("minecraft_recorder_mod/run/oasis_recorder/sessions"))
    parser.add_argument("--session", type=Path)
    parser.add_argument("--expected-ticks", type=int, default=80)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/minecraft_recorder_smoke/report.json"))
    args = parser.parse_args()

    if args.session:
        session = args.session
    else:
        candidates = sorted(path for path in args.sessions.iterdir() if path.is_dir())
        if not candidates:
            raise FileNotFoundError(f"no sessions under {args.sessions}")
        session = candidates[-1]

    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = load_jsonl(session / "ticks.jsonl")
    frames = load_jsonl(session / "frames.jsonl")
    tick_times = [row["monotonic_time_ns"] for row in ticks]
    frame_times = [row["monotonic_time_ns"] for row in frames]
    aligned_ticks = [row["latest_tick_index"] for row in frames]
    quaternions = [row["camera"]["quaternion_xyzw"] for row in frames]
    quaternion_errors = [abs(math.sqrt(sum(float(x) ** 2 for x in q)) - 1.0)
                         for q in quaternions]
    fovs = [float(row["camera"]["vertical_fov_deg"]) for row in frames]
    world_clocks = [row["world_clock"] for row in ticks]
    frame_world_clocks = [row["world_clock"] for row in frames]
    hit_types = Counter(row["center_hit"]["type"] for row in ticks)
    miss_rows_clean = all(
        row["center_hit"]["type"] != "miss" or "block_id" not in row["center_hit"]
        for row in ticks
    )
    block_rows = [row for row in ticks if row["center_hit"]["type"] == "block"]
    block_rows_complete = all(
        isinstance(row["center_hit"].get("block_pos"), list)
        and len(row["center_hit"]["block_pos"]) == 3
        and all(isinstance(value, int) for value in row["center_hit"]["block_pos"])
        and isinstance(row["center_hit"].get("face"), str)
        and row["center_hit"].get("block_id") == "minecraft:grass_block"
        for row in block_rows
    )
    privacy_keys = {"player_name", "player_uuid", "access_token", "chat",
                    "multiplayer_server"}
    recorded_keys = set()
    for row in ticks + frames:
        recorded_keys.update(row.keys())
        recorded_keys.update(row.get("player", {}).keys())
        recorded_keys.update(row.get("camera", {}).keys())
        recorded_keys.update(row.get("center_hit", {}).keys())

    viewport_pairs = Counter(
        (row["viewport"]["screen_width"], row["viewport"]["screen_height"],
         row["viewport"]["framebuffer_width"], row["viewport"]["framebuffer_height"])
        for row in frames
    )
    frames_per_tick = Counter(aligned_ticks)
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_version_1": manifest.get("schema_version") == 1
                            and all(row.get("schema_version") == 1 for row in ticks + frames),
        "version_lock": manifest.get("minecraft_version") == "26.2"
                        and manifest.get("fabric_loader_version") == "0.19.3"
                        and manifest.get("fabric_api_version") == "0.154.2+26.2"
                        and manifest.get("recorder_version") == "0.1.0",
        "expected_tick_count": len(ticks) == args.expected_ticks
                               == manifest.get("tick_records"),
        "frame_count_nonzero": len(frames) > 0 and len(frames) == manifest.get("frame_records"),
        "tick_indices_sequential": sequential(ticks),
        "frame_indices_sequential": sequential(frames),
        "tick_timestamps_strict": strictly_increasing(tick_times),
        "frame_timestamps_strict": strictly_increasing(frame_times),
        "frame_tick_alignment": bool(aligned_ticks)
                                and aligned_ticks == sorted(aligned_ticks)
                                and min(aligned_ticks) >= 0
                                and max(aligned_ticks) < len(ticks),
        "pose_values_finite": all(
            finite(row["player"]["position"] + row["player"]["eye_position"]
                   + [row["player"]["yaw_deg"], row["player"]["pitch_deg"]])
            for row in ticks
        ),
        "camera_values_finite": all(
            finite(row["camera"]["position"] + row["camera"]["quaternion_xyzw"]
                   + [row["camera"]["yaw_deg"], row["camera"]["pitch_deg"],
                      row["camera"]["vertical_fov_deg"]])
            for row in frames
        ),
        "camera_quaternion_unit": max(quaternion_errors, default=999.0) < 1e-4,
        "camera_fov_stable_after_warmup": bool(fovs) and max(fovs) - min(fovs) < 0.1,
        "world_clock_frozen": bool(world_clocks)
                              and len(set(world_clocks + frame_world_clocks)) == 1,
        "raycast_types_valid": set(hit_types) <= {"miss", "block", "entity"},
        "block_raycast_exercised": bool(block_rows),
        "block_raycast_payload_complete": bool(block_rows) and block_rows_complete,
        "miss_rows_do_not_claim_blocks": miss_rows_clean,
        "viewport_consistent": len(viewport_pairs) == 1
                               and next(iter(viewport_pairs))[0:2] == (640, 360),
        "privacy_fields_absent": not (privacy_keys & recorded_keys),
        "rgb_explicitly_deferred": "rgb" in manifest.get("not_yet_captured", []),
    }

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "Stage-2 metadata alignment only; RGB/depth/masks/actions not captured",
        "session": str(session),
        "manifest": manifest,
        "metrics": {
            "ticks": len(ticks),
            "frames": len(frames),
            "frame_to_tick_ratio": len(frames) / len(ticks) if ticks else None,
            "first_aligned_tick": min(aligned_ticks) if aligned_ticks else None,
            "last_aligned_tick": max(aligned_ticks) if aligned_ticks else None,
            "ticks_with_render_frames": len(frames_per_tick),
            "frames_per_tick_min": min(frames_per_tick.values()) if frames_per_tick else None,
            "frames_per_tick_max": max(frames_per_tick.values()) if frames_per_tick else None,
            "max_quaternion_norm_error": max(quaternion_errors, default=None),
            "fov_min_deg": min(fovs) if fovs else None,
            "fov_max_deg": max(fovs) if fovs else None,
            "world_clock_unique_values": sorted(set(world_clocks + frame_world_clocks)),
            "center_hit_types": dict(hit_types),
            "viewport_counts": {str(key): value for key, value in viewport_pairs.items()},
        },
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
