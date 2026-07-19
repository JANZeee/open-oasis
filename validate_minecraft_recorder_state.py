"""Validate Stage-3B input ordering, local voxels and tracked-object persistence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ACTION_KEYS = [
    "inventory", "ESC", "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4",
    "hotbar.5", "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "forward", "back", "left", "right", "cameraX", "cameraY", "jump",
    "sneak", "sprint", "swapHands", "attack", "use", "pickItem", "drop",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def fingerprint(voxels: dict) -> str:
    palette = voxels["palette"]
    ids = [palette[index] for index in voxels["indices"]]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path)
    parser.add_argument("--sessions", type=Path,
                        default=Path("minecraft_recorder_mod/run/oasis_recorder/sessions"))
    parser.add_argument("--expected-ticks", type=int, default=40)
    parser.add_argument("--require-revisit", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/minecraft_recorder_state/report.json"))
    args = parser.parse_args()
    session = args.session or sorted(
        path for path in args.sessions.iterdir() if path.is_dir())[-1]

    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = load_jsonl(session / "ticks.jsonl")
    actions = [row["derived_action_25d"] for row in ticks]
    voxels = [row["local_voxels"] for row in ticks]
    tracked = [row["tracked_voxel"] for row in ticks]
    attack_ticks = [row["index"] for row in ticks if row["input_state"]["attack"]]
    events = [(row["index"], event) for row in ticks
              for event in row["tracked_voxel"]["events"]]
    locked = [(row["index"], row["tracked_voxel"]) for row in ticks
              if row["tracked_voxel"]["locked"]]
    locked_rows = [row for row in ticks if row["tracked_voxel"]["locked"]]
    versions = [snapshot["state_version"] for snapshot in voxels]

    discrete_mapping = [
        (0, "inventory"), (11, "forward"), (12, "back"), (13, "left"),
        (14, "right"), (17, "jump"), (18, "sneak"), (19, "sprint"),
        (20, "swap_hands"), (21, "attack"), (22, "use"),
        (23, "pick_item"), (24, "drop"),
    ]
    action_mapping_ok = True
    for row, action in zip(ticks, actions):
        state = row["input_state"]
        for index, key in discrete_mapping:
            action_mapping_ok &= action[index] == (1.0 if state[key] else 0.0)
        action_mapping_ok &= action[1] == 0.0
        action_mapping_ok &= action[2:11] == [1.0 if value else 0.0
                                             for value in state["hotbar_keys"]]
        action_mapping_ok &= abs(action[15] - state["derived_yaw_delta_deg"]) < 1e-6
        action_mapping_ok &= abs(action[16] - state["derived_pitch_delta_deg"]) < 1e-6

    voxel_payload_ok = all(
        snapshot["shape_yzx"] == [5, 7, 7]
        and snapshot["flatten_order"] == "y,z,x;x_fastest"
        and len(snapshot["origin_world_xyz"]) == 3
        and len(snapshot["indices"]) == 245
        and snapshot["palette"]
        and all(isinstance(index, int) and 0 <= index < len(snapshot["palette"])
                for index in snapshot["indices"])
        and snapshot["fingerprint_sha256"] == fingerprint(snapshot)
        for snapshot in voxels
    )
    event_ok = len(events) == 1 and events[0][1]["type"] == "block_destroyed"
    destroyed_tick = events[0][0] if event_ok else None
    persistence_ok = bool(locked) and len({item["object_id"] for _, item in locked}) == 1
    if persistence_ok and destroyed_tick is not None:
        persistence_ok &= all(
            item["block_id"] == "minecraft:air"
            and item["present"] is False
            and item["version"] == 1
            for index, item in locked if index >= destroyed_tick
        )

    view_angles = []
    if locked_rows:
        target = [coordinate + 0.5
                  for coordinate in locked_rows[0]["tracked_voxel"]["block_pos"]]
        for row in locked_rows:
            eye = row["player"]["eye_position"]
            yaw = math.radians(row["player"]["yaw_deg"])
            pitch = math.radians(row["player"]["pitch_deg"])
            forward = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
                       math.cos(yaw) * math.cos(pitch))
            offset = [target[index] - eye[index] for index in range(3)]
            norm = math.sqrt(sum(value * value for value in offset))
            cosine = sum(forward[index] * offset[index] for index in range(3)) / norm
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            view_angles.append((row["index"], angle))
    inside = [angle <= 50.0 for _, angle in view_angles]
    revisit_ok = False
    if inside and inside[0]:
        first_exit = next((index for index, value in enumerate(inside) if not value), None)
        if first_exit is not None:
            first_return = next((index for index in range(first_exit + 1, len(inside))
                                 if inside[index]), None)
            revisit_ok = first_return is not None and first_return - first_exit >= 10

    attack_burst_ok = bool(attack_ticks) and len(attack_ticks) <= 10 \
        and attack_ticks == list(range(attack_ticks[0], attack_ticks[-1] + 1))

    required_fields = {
        "start_tick_input_state", "derived_action_25d",
        "local_voxel_snapshot_5x7x7", "tracked_voxel_memory",
    }
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "expected_tick_count": len(ticks) == args.expected_ticks
                               == manifest.get("tick_records"),
        "state_fields_declared": required_fields <= set(manifest.get("captured_fields", [])),
        "honest_raw_input_deferral": {"raw_input", "action_25d"}
                                     <= set(manifest.get("not_yet_captured", []))
                                     and all(not row["input_state"]["raw_mouse_delta_available"]
                                             for row in ticks),
        "input_precedes_state": all(
            row["input_sample_monotonic_time_ns"] < row["monotonic_time_ns"]
            < row["state_sample_monotonic_time_ns"] for row in ticks
        ),
        "action_shape_and_finite": all(
            len(action) == len(ACTION_KEYS)
            and all(math.isfinite(float(value)) for value in action)
            for action in actions
        ),
        "action_mapping_exact": action_mapping_ok,
        "single_attack_burst_recorded": attack_burst_ok,
        "voxel_payload_valid": voxel_payload_ok,
        "voxel_versions_monotonic": versions == sorted(versions)
                                    and versions[0] == 0 and versions[-1] >= 1,
        "tracked_voxel_locked": bool(locked) and bool(attack_ticks)
                                and locked[0][0] == attack_ticks[0],
        "single_destroy_event": event_ok,
        "destroyed_state_persists": persistence_ok,
        "view_exit_and_revisit": not args.require_revisit or revisit_ok,
    }

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "Stage-3B derived input/local voxel/tracked object; raw mouse and server event hook deferred",
        "session": str(session),
        "metrics": {
            "ticks": len(ticks),
            "action_dimension": len(actions[0]) if actions else None,
            "attack_ticks": attack_ticks,
            "local_voxel_shape_yzx": [5, 7, 7],
            "voxels_per_tick": 245,
            "local_state_versions": sorted(set(versions)),
            "tracked_first_tick": locked[0][0] if locked else None,
            "tracked_last_tick": locked[-1][0] if locked else None,
            "events": events,
            "target_view_angle_range_deg": [
                min(angle for _, angle in view_angles),
                max(angle for _, angle in view_angles),
            ] if view_angles else None,
            "view_exit_and_revisit_detected": revisit_ok,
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
