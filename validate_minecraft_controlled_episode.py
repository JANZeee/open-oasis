"""Validate one deterministic controlled Minecraft collection episode."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from PIL import Image


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def voxel_at(snapshot: dict, world_xyz: list[int]) -> str | None:
    origin = snapshot["origin_world_xyz"]
    x = world_xyz[0] - origin[0]
    y = world_xyz[1] - origin[1]
    z = world_xyz[2] - origin[2]
    sy, sz, sx = snapshot["shape_yzx"]
    if not (0 <= x < sx and 0 <= y < sy and 0 <= z < sz):
        return None
    flat = (y * sz + z) * sx + x
    return snapshot["palette"][snapshot["indices"][flat]]


def target_angle(row: dict, target: list[int]) -> float:
    eye = row["player"]["eye_position"]
    point = [value + 0.5 for value in target]
    yaw = math.radians(row["player"]["yaw_deg"])
    pitch = math.radians(row["player"]["pitch_deg"])
    forward = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
               math.cos(yaw) * math.cos(pitch))
    offset = [point[index] - eye[index] for index in range(3)]
    norm = math.sqrt(sum(value * value for value in offset))
    cosine = sum(forward[index] * offset[index] for index in range(3)) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def has_exit_and_revisit(angles: list[float]) -> bool:
    inside = [angle <= 50.0 for angle in angles]
    if not inside or not inside[0]:
        return False
    exit_index = next((index for index, value in enumerate(inside) if not value), None)
    if exit_index is None:
        return False
    return any(inside[exit_index + 10:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--scenario", required=True,
                        choices=("break_revisit", "no_attack_revisit", "attack_miss"))
    parser.add_argument("--variant", type=int, required=True, choices=range(4))
    parser.add_argument("--expected-block-id", default="minecraft:grass_block")
    parser.add_argument("--expected-target", type=int, nargs=3,
                        default=[5, -60, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--expected-group-id")
    parser.add_argument("--expected-arena-variant", type=int)
    parser.add_argument("--expected-layout-variant", type=int)
    parser.add_argument("--expected-scene-id")
    parser.add_argument("--expected-scene-seed", type=int)
    parser.add_argument("--expected-blueprint-sha256")
    parser.add_argument("--expected-scene-contract-sha256")
    parser.add_argument("--expected-target-eye-distance", type=float)
    parser.add_argument("--expected-session-namespace")
    parser.add_argument("--expected-revisit-yaw-offset", type=float)
    parser.add_argument("--expected-revisit-pitch-offset", type=float)
    parser.add_argument("--expected-ticks", type=int, default=240)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = jsonl(session / "ticks.jsonl")
    frames = jsonl(session / "frames.jsonl")
    rgb = jsonl(session / "rgb.jsonl")
    drops = jsonl(session / "rgb_drops.jsonl")
    target = manifest.get("controlled_target_block_pos")
    expected_target = list(args.expected_target)
    attack_ticks = [row["index"] for row in ticks if row["input_state"]["attack"]]
    expected_start = (48 + args.variant * 2 if args.scenario == "break_revisit"
                      else 126 + args.variant * 2)
    expected_attacks = ([] if args.scenario == "no_attack_revisit"
                        else list(range(expected_start, expected_start + 3)))
    events = [(row["index"], event) for row in ticks
              for event in row["tracked_voxel"]["events"]]
    tracked_states = [(row["tracked_voxel"]["block_id"],
                       row["tracked_voxel"]["present"],
                       row["tracked_voxel"]["version"]) for row in ticks]
    angles = [target_angle(row, target) for row in ticks] if target else []

    voxel_matches = bool(target) and all(
        voxel_at(row["local_voxels"], target) == row["tracked_voxel"]["block_id"]
        for row in ticks
    )
    if args.scenario == "break_revisit":
        scenario_state_ok = (
            len(events) == 1 and events[0][0] == expected_start
            and events[0][1]["type"] == "block_destroyed"
            and events[0][1]["from_block_id"] == args.expected_block_id
            and events[0][1]["to_block_id"] == "minecraft:air"
            and all(state == (args.expected_block_id, True, 0)
                    for state in tracked_states[:expected_start])
            and all(state == ("minecraft:air", False, 1)
                    for state in tracked_states[expected_start:])
        )
    else:
        scenario_state_ok = not events and all(
            state == (args.expected_block_id, True, 0) for state in tracked_states)

    optional_identity_ok = True
    if args.expected_group_id is not None:
        optional_identity_ok &= manifest.get("controlled_group_id") == args.expected_group_id
    if args.expected_arena_variant is not None:
        optional_identity_ok &= (
            manifest.get("controlled_arena_variant") == args.expected_arena_variant)
    if args.expected_layout_variant is not None:
        optional_identity_ok &= (
            manifest.get("controlled_layout_variant") == args.expected_layout_variant)
    if args.expected_scene_id is not None:
        optional_identity_ok &= (
            manifest.get("controlled_scene_id") == args.expected_scene_id)
    if args.expected_scene_seed is not None:
        optional_identity_ok &= (
            manifest.get("controlled_scene_seed") == args.expected_scene_seed)
    if args.expected_blueprint_sha256 is not None:
        optional_identity_ok &= (
            manifest.get("controlled_blueprint_sha256")
            == args.expected_blueprint_sha256)
    if args.expected_scene_contract_sha256 is not None:
        optional_identity_ok &= (
            manifest.get("controlled_scene_contract_sha256")
            == args.expected_scene_contract_sha256)
    if args.expected_session_namespace is not None:
        optional_identity_ok &= (
            manifest.get("session_namespace") == args.expected_session_namespace)
    if args.expected_revisit_yaw_offset is not None:
        optional_identity_ok &= math.isclose(
            manifest.get("controlled_revisit_yaw_offset_deg"),
            args.expected_revisit_yaw_offset,
            abs_tol=1e-6,
        )
    if args.expected_revisit_pitch_offset is not None:
        optional_identity_ok &= math.isclose(
            manifest.get("controlled_revisit_pitch_offset_deg"),
            args.expected_revisit_pitch_offset,
            abs_tol=1e-6,
        )
    if "controlled_target_block_id" in manifest:
        optional_identity_ok &= (
            manifest.get("controlled_target_block_id") == args.expected_block_id)

    distance_ticks = ticks[:48 + args.variant * 2]
    measured_target_distances = [
        float(row["center_hit"]["eye_distance"])
        for row in distance_ticks
        if row["center_hit"].get("type") == "block"
        and row["center_hit"].get("block_pos") == expected_target
    ]
    target_distance_error_max = None
    target_distance_contract = True
    if args.expected_target_eye_distance is not None:
        requested = manifest.get("controlled_target_eye_distance")
        target_distance_error_max = max(
            (abs(value - args.expected_target_eye_distance)
             for value in measured_target_distances),
            default=float("inf"),
        )
        target_distance_contract = (
            isinstance(requested, (int, float))
            and math.isclose(requested, args.expected_target_eye_distance, abs_tol=1e-9)
            and len(measured_target_distances) == len(distance_ticks)
            and target_distance_error_max <= 0.005
        )
        optional_identity_ok &= target_distance_contract

    initial_scene_fingerprint = manifest.get(
        "controlled_initial_scene_fingerprint_sha256")
    arena_context_fingerprint = manifest.get(
        "controlled_arena_context_fingerprint_sha256")
    fingerprint_contract = True
    render_contract = True
    if args.expected_layout_variant is not None:
        fingerprint_contract = (
            isinstance(initial_scene_fingerprint, str)
            and isinstance(arena_context_fingerprint, str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", initial_scene_fingerprint))
            and bool(re.fullmatch(r"[0-9a-f]{64}", arena_context_fingerprint))
        )
        optional_identity_ok &= fingerprint_contract
        viewport = manifest.get("viewport_at_start", {})
        render_contract = (
            manifest.get("fov_option_deg") == 70
            and viewport.get("framebuffer_width") == 1280
            and viewport.get("framebuffer_height") == 720
            and viewport.get("screen_width") == 640
            and viewport.get("screen_height") == 360
            and manifest.get("render_distance_chunks") == 16
            and manifest.get("simulation_distance_chunks") == 12
        )
        optional_identity_ok &= render_contract

    readable = True
    max_black = 0.0
    max_green = 0.0
    for row in rgb:
        path = session / row["path"]
        try:
            with Image.open(path) as image:
                image.load()
                readable &= image.size == (640, 360)
                pixels = list(image.convert("RGB").get_flattened_data())
                max_black = max(max_black,
                                sum(max(pixel) < 5 for pixel in pixels) / len(pixels))
                max_green = max(max_green, sum(
                    green > 180 and green > red * 1.5 and green > blue * 1.5
                    for red, green, blue in pixels) / len(pixels))
        except OSError:
            readable = False

    interval = manifest.get("rgb_interval_ticks")
    last_rendered_tick = max((row["latest_tick_index"] for row in frames), default=-1)
    expected_rgb_ticks = list(range(interval, last_rendered_tick + 1, interval))
    scheduled = sorted([row["latest_tick_index"] for row in rgb]
                       + [row["latest_tick_index"] for row in drops])
    rgb_alignment = all(
        0 <= row["source_frame_index"] < len(frames)
        and frames[row["source_frame_index"]]["latest_tick_index"]
        == row["latest_tick_index"] for row in rgb + drops
    )

    action_finite = all(
        len(row["derived_action_25d"]) == 25
        and all(math.isfinite(float(value)) for value in row["derived_action_25d"])
        for row in ticks
    )
    privacy_terms = {"player_name", "player_uuid", "access_token", "chat",
                     "multiplayer_server"}
    recorded_keys = set()
    for row in ticks + frames + rgb + drops:
        recorded_keys.update(row.keys())
        for value in row.values():
            if isinstance(value, dict):
                recorded_keys.update(value.keys())

    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "version_lock": manifest.get("minecraft_version") == "26.2"
                        and manifest.get("fabric_loader_version") == "0.19.3",
        "scenario_identity": manifest.get("controlled_scenario") == args.scenario
                             and manifest.get("controlled_scenario_variant") == args.variant
                             and target == expected_target
                             and optional_identity_ok,
        "target_raycast_distance_exact": target_distance_contract,
        "scene_fingerprints_present": fingerprint_contract,
        "render_contract_exact": render_contract,
        "expected_tick_count": len(ticks) == args.expected_ticks
                               == manifest.get("tick_records"),
        "tick_indices_sequential": [row["index"] for row in ticks]
                                   == list(range(len(ticks))),
        "input_precedes_state": all(
            row["input_sample_monotonic_time_ns"] < row["monotonic_time_ns"]
            < row["state_sample_monotonic_time_ns"] for row in ticks),
        "action_shape_finite": action_finite,
        "attack_schedule_exact": attack_ticks == expected_attacks,
        "tracked_target_locked_from_start": all(
            row["tracked_voxel"]["locked"]
            and row["tracked_voxel"]["block_pos"] == target for row in ticks),
        "voxel_target_matches_tracked_state": voxel_matches,
        "scenario_state_transition": scenario_state_ok,
        "view_exit_and_revisit": has_exit_and_revisit(angles),
        "rgb_manifest_counts": len(rgb) == manifest.get("rgb_records")
                               and len(drops) == manifest.get("rgb_drop_records"),
        "rgb_schedule_accounted": scheduled == expected_rgb_ticks,
        "rgb_drop_rate_below_5pct": len(drops) / len(expected_rgb_ticks) < 0.05,
        "rgb_frame_alignment": rgb_alignment,
        "rgb_files_clean": readable and max_black < 0.05 and max_green < 0.50,
        "privacy_fields_absent": not (privacy_terms & recorded_keys),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "session": str(session),
        "scenario": args.scenario,
        "variant": args.variant,
        "metrics": {
            "ticks": len(ticks),
            "render_frames": len(frames),
            "rgb_frames": len(rgb),
            "rgb_drops": len(drops),
            "attack_ticks": attack_ticks,
            "events": events,
            "target_view_angle_range_deg": [min(angles), max(angles)] if angles else None,
            "max_black_fraction": max_black,
            "max_saturated_green_fraction": max_green,
            "session_bytes": sum(path.stat().st_size for path in session.rglob("*")
                                 if path.is_file()),
            "target_raycast_distance_range_m": (
                [min(measured_target_distances), max(measured_target_distances)]
                if measured_target_distances else None),
            "target_raycast_distance_error_max_m": target_distance_error_max,
            "initial_scene_fingerprint_sha256": initial_scene_fingerprint,
            "arena_context_fingerprint_sha256": arena_context_fingerprint,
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
