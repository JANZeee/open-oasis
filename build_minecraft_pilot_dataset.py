"""Convert one validated official recorder session into a versioned pilot episode."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ACTION_KEYS = [
    "inventory", "ESC", "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4",
    "hotbar.5", "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "forward", "back", "left", "right", "cameraX", "cameraY", "jump",
    "sneak", "sprint", "swapHands", "attack", "use", "pickItem", "drop",
]
CAMERA_INDICES = {15, 16}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*")
                       if item.is_file() and item.name != "session.lock"):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def aggregate_actions(rows: list[dict]) -> list[float]:
    result = []
    for index in range(len(ACTION_KEYS)):
        values = [float(row["derived_action_25d"][index]) for row in rows]
        result.append(sum(values) if index in CAMERA_INDICES else max(values, default=0.0))
    return result


def target_view_angle(row: dict) -> float | None:
    tracked = row["tracked_voxel"]
    if not tracked["locked"]:
        return None
    target = [value + 0.5 for value in tracked["block_pos"]]
    eye = row["player"]["eye_position"]
    yaw = math.radians(row["player"]["yaw_deg"])
    pitch = math.radians(row["player"]["pitch_deg"])
    forward = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch),
               math.cos(yaw) * math.cos(pitch))
    offset = [target[index] - eye[index] for index in range(3)]
    norm = math.sqrt(sum(value * value for value in offset))
    cosine = sum(forward[index] * offset[index] for index in range(3)) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/minecraft_pilot_v1"))
    args = parser.parse_args()
    session = args.session.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")

    source_manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = jsonl(session / "ticks.jsonl")
    frames = jsonl(session / "frames.jsonl")
    rgb = jsonl(session / "rgb.jsonl")
    drops = jsonl(session / "rgb_drops.jsonl")
    if not source_manifest.get("complete") or drops:
        raise ValueError("source session must be complete and have zero RGB drops")

    audit = json.loads((ROOT / "outputs/minecraft_env_audit/report.json")
                       .read_text(encoding="utf-8"))
    episode_id = "episode_000001_break_revisit"
    episode_dir = output / "episodes" / episode_id
    rgb_dir = episode_dir / "rgb"
    rgb_dir.mkdir(parents=True)

    transitions = []
    previous_tick = -1
    for index, rgb_row in enumerate(rgb):
        tick_index = rgb_row["latest_tick_index"]
        tick = ticks[tick_index]
        source_frame = frames[rgb_row["source_frame_index"]]
        action_rows = ticks[previous_tick + 1:tick_index + 1]
        events = [event for row in action_rows for event in row["tracked_voxel"]["events"]]
        source_image = session / rgb_row["path"]
        image_name = f"frame_{index:06d}.png"
        destination = rgb_dir / image_name
        shutil.copy2(source_image, destination)
        view_angle = target_view_angle(tick)
        transitions.append({
            "schema_version": 1,
            "index": index,
            "rgb_path": f"rgb/{image_name}",
            "rgb_sha256": sha256(destination),
            "source_rgb_index": rgb_row["index"],
            "source_frame_index": rgb_row["source_frame_index"],
            "source_tick_index": tick_index,
            "action_tick_range_inclusive": [previous_tick + 1, tick_index],
            "derived_action_25d": aggregate_actions(action_rows),
            "camera": source_frame["camera"],
            "player": tick["player"],
            "center_hit": tick["center_hit"],
            "local_voxels": tick["local_voxels"],
            "tracked_voxel": tick["tracked_voxel"],
            "events_since_previous_observation": events,
            "target_view_angle_deg": view_angle,
            "target_in_view_approx": view_angle is not None and view_angle <= 50.0,
            "observation_monotonic_time_ns": source_frame["monotonic_time_ns"],
        })
        previous_tick = tick_index

    with (episode_dir / "transitions.jsonl").open("w", encoding="utf-8") as handle:
        for row in transitions:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    source_hashes = {
        name: sha256(session / name)
        for name in ("manifest.json", "ticks.jsonl", "frames.jsonl", "rgb.jsonl",
                     "rgb_drops.jsonl")
    }
    world_dir = ROOT / "minecraft_recorder_mod/official_run/saves/OASIS_RECORDER_DEV"
    events = [event for row in transitions for event in row["events_since_previous_observation"]]
    dataset = {
        "schema_version": 1,
        "dataset_id": "minecraft_pilot_v1",
        "status": "PILOT_SINGLE_EPISODE_NOT_TRAIN_READY",
        "purpose": "validate synchronized RGB/action/voxel/object-memory conversion",
        "episodes": 1,
        "split_policy": "unassigned; no train/validation/test claims with one world trajectory",
        "action_keys": ACTION_KEYS,
        "action_semantics": {
            "discrete": "max over client ticks since previous RGB observation",
            "cameraX_cameraY": "sum of pose-derived yaw/pitch deltas in degrees",
            "warning": "derived action proxy; not raw mouse delta or calibrated OASIS action",
        },
        "observation_semantics": "post-tick clean world RGB candidate without HUD/hand/text",
        "voxel_semantics": "post-tick client view of integrated-server state; palette-compressed YZX",
        "provenance": {
            "source_type": "user-owned official Minecraft Java local single-player session",
            "redistribution": "not granted; local research artifact",
            "minecraft_version": source_manifest["minecraft_version"],
            "fabric_loader_version": source_manifest["fabric_loader_version"],
            "fabric_api_version": source_manifest["fabric_api_version"],
            "recorder_version": source_manifest["recorder_version"],
            "world_seed": audit["world"]["seed"],
            "source_session": str(session.relative_to(ROOT)),
            "source_hashes_sha256": source_hashes,
            "post_session_world_sha256": directory_sha256(world_dir),
            "privacy": "no account, token, player name/UUID, chat, or server fields",
        },
        "known_limitations": [
            "single world, single interaction, no counterfactual control",
            "no raw mouse delta; camera action is pose-derived",
            "no depth, semantic mask, or instance mask",
            "voxel truth is observed from the integrated-server client view, not a server event hook",
            "target visibility is a conservative 50-degree view-angle approximation",
        ],
    }
    (output / "dataset.json").write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    episode_manifest = {
        "schema_version": 1,
        "episode_id": episode_id,
        "split": "unassigned",
        "transitions": len(transitions),
        "source_tick_start": transitions[0]["source_tick_index"],
        "source_tick_end": transitions[-1]["source_tick_index"],
        "rgb_resolution_wh": [rgb[0]["width"], rgb[0]["height"]],
        "nominal_rgb_fps": 20 / source_manifest["rgb_interval_ticks"],
        "rgb_drop_records": source_manifest["rgb_drop_records"],
        "destroy_events": sum(event["type"] == "block_destroyed" for event in events),
        "tracked_object_id": next(
            (row["tracked_voxel"]["object_id"] for row in transitions
             if row["tracked_voxel"]["locked"]), None),
    }
    (episode_dir / "manifest.json").write_text(
        json.dumps(episode_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    in_view = sum(row["target_in_view_approx"] for row in transitions)
    tracked_count = sum(row["tracked_voxel"]["locked"] for row in transitions)
    statistics = {
        "episodes": 1,
        "rgb_observations": len(transitions),
        "source_ticks": len(ticks),
        "duration_seconds": (source_manifest["tick_records"] / 20),
        "attack_active_ticks": sum(row["input_state"]["attack"] for row in ticks),
        "forward_active_ticks": sum(row["input_state"]["forward"] for row in ticks),
        "back_active_ticks": sum(row["input_state"]["back"] for row in ticks),
        "destroy_events": episode_manifest["destroy_events"],
        "tracked_observations": tracked_count,
        "tracked_in_view_approx": in_view,
        "tracked_out_of_view_approx": tracked_count - in_view,
        "rgb_bytes": sum((episode_dir / row["rgb_path"]).stat().st_size
                         for row in transitions),
    }
    (output / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "BUILT", "output": str(output), **statistics},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
