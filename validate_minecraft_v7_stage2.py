"""Fail-closed per-scene validation for the locked multiscene-v7 capture."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

from PIL import Image, ImageChops


PROTOCOL_ID = "state_spine_visual_coupler_multiscene_v7_20260725"
SCENARIOS = ("correct_tool_attack", "wrong_tool_attack", "no_attack")
DIRECTIONS = ("right", "left")
WIDTH, HEIGHT = 640, 360
PIXELS = WIDTH * HEIGHT


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_angle(row: dict, target: list[int]) -> float:
    eye = row["player"]["eye_position"]
    point = [value + 0.5 for value in target]
    yaw = math.radians(row["player"]["yaw_deg"])
    pitch = math.radians(row["player"]["pitch_deg"])
    forward = (
        -math.sin(yaw) * math.cos(pitch),
        -math.sin(pitch),
        math.cos(yaw) * math.cos(pitch),
    )
    offset = [point[index] - eye[index] for index in range(3)]
    norm = math.sqrt(sum(value * value for value in offset))
    cosine = sum(forward[index] * offset[index] for index in range(3)) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def rgb_by_tick(session: Path) -> dict[int, dict]:
    return {
        row["latest_tick_index"]: row
        for row in read_jsonl(session / "rgb.jsonl")
    }


def changed_mask(
        left_path: Path, right_path: Path, threshold: int = 16
) -> tuple[Image.Image, set[int], tuple[int, int, int, int] | None]:
    with Image.open(left_path) as left, Image.open(right_path) as right:
        difference = ImageChops.difference(left.convert("RGB"), right.convert("RGB"))
        changed = {
            index
            for index, pixel in enumerate(difference.get_flattened_data())
            if max(pixel) > threshold
        }
        mask = Image.new("L", (WIDTH, HEIGHT))
        mask.putdata([255 if index in changed else 0 for index in range(PIXELS)])
        return mask, changed, mask.getbbox()


def image_mae(left_path: Path, right_path: Path) -> float:
    with Image.open(left_path) as left, Image.open(right_path) as right:
        difference = ImageChops.difference(left.convert("RGB"), right.convert("RGB"))
        values = list(difference.get_flattened_data())
    return sum(sum(pixel) / 3.0 for pixel in values) / len(values)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def load_episode(root: Path, episode: dict) -> dict:
    session = root / episode["session"]
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    ticks = read_jsonl(session / "ticks.jsonl")
    frames = read_jsonl(session / "frames.jsonl")
    rgb = read_jsonl(session / "rgb.jsonl")
    drops = read_jsonl(session / "rgb_drops.jsonl")
    return {
        "episode": episode,
        "session": session,
        "manifest": manifest,
        "ticks": ticks,
        "frames": frames,
        "rgb": rgb,
        "rgb_by_tick": {row["latest_tick_index"]: row for row in rgb},
        "drops": drops,
    }


def state_signature(row: dict) -> tuple[str, bool, int]:
    state = row["tracked_voxel"]
    return state["block_id"], state["present"], state["version"]


def expected_tool(block_id: str, scenario: str) -> str:
    if scenario == "wrong_tool_attack":
        return {
            "minecraft:stone": "minecraft:diamond_shovel",
            "minecraft:oak_log": "minecraft:diamond_pickaxe",
        }.get(block_id, "minecraft:diamond_pickaxe")
    return {
        "minecraft:stone": "minecraft:diamond_pickaxe",
        "minecraft:oak_log": "minecraft:diamond_axe",
    }.get(block_id, "minecraft:diamond_shovel")


def validate_episode(data: dict, target: list[int]) -> tuple[dict, dict]:
    episode = data["episode"]
    manifest = data["manifest"]
    ticks = data["ticks"]
    frames = data["frames"]
    rgb = data["rgb"]
    drops = data["drops"]
    scenario = episode["scenario"]
    block_id = episode["target_block_id"]
    calibration = scenario == "destroyed_calibration"
    expected_ticks = 60 if calibration else 320
    attack_ticks = [
        row["index"] for row in ticks if row["input_state"]["attack"]
    ]
    events = [
        (row["index"], event)
        for row in ticks for event in row["tracked_voxel"]["events"]
    ]
    required_tool = expected_tool(block_id, scenario)
    selected_tools = {
        row["input_state"]["selected_item_id"] for row in ticks[5:]
    }
    if calibration:
        state_ok = (
            not events
            and all(state_signature(row) == ("minecraft:air", False, 0)
                    for row in ticks)
        )
    elif scenario == "correct_tool_attack":
        state_ok = (
            len(events) == 1
            and events[0][0] == 160
            and events[0][1]["type"] == "block_destroyed"
            and events[0][1]["from_block_id"] == block_id
            and events[0][1]["to_block_id"] == "minecraft:air"
            and all(state_signature(row) == (block_id, True, 0)
                    for row in ticks[:160])
            and all(state_signature(row) == ("minecraft:air", False, 1)
                    for row in ticks[160:])
        )
    else:
        state_ok = (
            not events
            and all(state_signature(row) == (block_id, True, 0)
                    for row in ticks)
        )
    expected_attacks = (
        [] if scenario in {"no_attack", "destroyed_calibration"}
        else [160, 161, 162]
    )
    rgb_ticks = [row["latest_tick_index"] for row in rgb]
    accounted = sorted(
        rgb_ticks + [row["latest_tick_index"] for row in drops]
    )
    last_rendered = max(
        (row["latest_tick_index"] for row in frames), default=-1
    )
    interval = manifest["rgb_interval_ticks"]
    scheduled = list(range(interval, last_rendered + 1, interval))
    angles = [target_angle(row, target) for row in ticks]
    trajectory_ok = True
    centered_hit_rate = None
    if not calibration:
        centered_hits = [
            row["center_hit"].get("type") == "block"
            and row["center_hit"].get("block_pos") == target
            for row in ticks[145:158]
        ]
        centered_hit_rate = sum(centered_hits) / len(centered_hits)
        trajectory_ok = (
            max(angles[80:100]) >= 100.0
            and max(angles[220:240]) >= 100.0
            and all(centered_hits)
            and 10.0 <= mean(angles[288:]) <= 18.0
        )
    readable = True
    sequence_digest = hashlib.sha256()
    for row in rgb:
        path = data["session"] / row["path"]
        try:
            with Image.open(path) as image:
                image.load()
                readable &= image.size == (WIDTH, HEIGHT)
        except OSError:
            readable = False
        sequence_digest.update(
            f"{row['latest_tick_index']}:{sha256(path)}\n".encode("ascii")
        )
    identity_exact = (
        manifest.get("controlled_protocol") == PROTOCOL_ID
        and manifest.get("controlled_scene_id") == episode["scene_id"]
        and manifest.get("controlled_scenario") == scenario
        and manifest.get("controlled_trajectory_direction")
            == episode["trajectory_direction"]
        and manifest.get("controlled_target_block_id") == block_id
        and manifest.get("controlled_target_block_pos") == target
        and math.isclose(
            manifest.get("controlled_target_eye_distance", -1.0),
            episode["target_eye_distance"],
            abs_tol=1e-9,
        )
    )
    if "layout_class" in episode:
        identity_exact &= (
            manifest.get("controlled_layout_class") == episode["layout_class"])
    if "target_lateral_offset_m" in episode:
        identity_exact &= math.isclose(
            manifest.get("controlled_target_lateral_offset_m", float("inf")),
            episode["target_lateral_offset_m"],
            abs_tol=1e-9,
        )
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "identity_exact": identity_exact,
        "tick_count_exact": (
            len(ticks) == expected_ticks
            and manifest.get("tick_records") == expected_ticks
            and [row["index"] for row in ticks] == list(range(expected_ticks))
        ),
        "attack_schedule_exact": attack_ticks == expected_attacks,
        "selected_tool_exact": selected_tools == {required_tool},
        "state_transition_exact": state_ok,
        "trajectory_two_exits_and_revisits": trajectory_ok,
        "rgb_schedule_accounted": accounted == scheduled,
        "rgb_frame_alignment": all(
            0 <= row["source_frame_index"] < len(frames)
            and frames[row["source_frame_index"]]["latest_tick_index"]
                == row["latest_tick_index"]
            for row in rgb + drops
        ),
        "rgb_drop_rate_below_5pct": (
            len(drops) / max(len(scheduled), 1) < 0.05
        ),
        "rgb_files_readable": readable,
    }
    metrics = {
        "ticks": len(ticks),
        "rgb_frames": len(rgb),
        "rgb_drops": len(drops),
        "attack_ticks": attack_ticks,
        "events": events,
        "selected_tools": sorted(selected_tools),
        "target_angle_range_deg": [min(angles), max(angles)],
        "first_away_angle_max_deg": max(angles[80:100]) if not calibration else None,
        "intact_revisit_angle_max_deg": max(angles[145:158])
            if not calibration else None,
        "intact_revisit_center_hit_rate": centered_hit_rate,
        "second_away_angle_max_deg": max(angles[220:240])
            if not calibration else None,
        "final_revisit_angle_mean_deg": mean(angles[288:])
            if not calibration else None,
        "rgb_sequence_sha256": sequence_digest.hexdigest(),
    }
    return checks, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--scene-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    args.output = args.output.resolve()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    root = args.plan.parent.parent.parent
    if plan.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("protocol mismatch")
    scene_id = args.scene_id
    if scene_id is None:
        scene_id = plan.get("scene", {}).get("scene_id")
    if not scene_id:
        raise RuntimeError("--scene-id is required for a multi-scene plan")
    scene_episodes = [
        episode for episode in plan.get("episodes", [])
        if episode["scene_id"] == scene_id
    ]
    if len(scene_episodes) != 7:
        raise RuntimeError(
            f"one v7 scene requires exactly seven episodes: {scene_id}")
    target_values = {tuple(episode["target_block_pos"]) for episode in scene_episodes}
    if len(target_values) != 1:
        raise RuntimeError(f"target position changed within scene: {scene_id}")
    target = list(next(iter(target_values)))
    data = {
        episode["episode_id"]: load_episode(root, episode)
        for episode in scene_episodes
    }
    episode_checks = {}
    episode_metrics = {}
    for episode_id, value in data.items():
        checks, metrics = validate_episode(value, target)
        episode_checks[episode_id] = checks
        episode_metrics[episode_id] = metrics

    direction_metrics = {}
    direction_checks = {}
    artifact_root = (
        args.output.parent.parent
        if args.output.parent.name == "scene_reports"
        else args.output.parent
    )
    mask_root = artifact_root / "paired_masks" / scene_id
    for direction in DIRECTIONS:
        by_scenario = {
            scenario: data[f"{scene_id}_{direction}_{scenario}"]
            for scenario in SCENARIOS
        }
        schedules = [
            [row["latest_tick_index"] for row in value["rgb"]]
            for value in by_scenario.values()
        ]
        camera_sequences = [
            [
                value["frames"][row["source_frame_index"]]["camera"]
                for row in value["rgb"]
            ]
            for value in by_scenario.values()
        ]
        player_sequences = [
            [
                (
                    row["player"]["position"],
                    row["player"]["yaw_deg"],
                    row["player"]["pitch_deg"],
                )
                for row in value["ticks"]
            ]
            for value in by_scenario.values()
        ]
        correct = by_scenario["correct_tool_attack"]
        control = by_scenario["no_attack"]
        common_ticks = sorted(
            set(correct["rgb_by_tick"]) & set(control["rgb_by_tick"])
        )
        pre_event = []
        first_away = []
        second_away = []
        stable_mask_fractions = []
        stable_mask_bboxes = []
        stable_mask_sets = []
        stable_ticks = []
        output_dir = mask_root / direction
        output_dir.mkdir(parents=True, exist_ok=True)
        for tick in common_ticks:
            left_row = correct["rgb_by_tick"][tick]
            right_row = control["rgb_by_tick"][tick]
            left_path = correct["session"] / left_row["path"]
            right_path = control["session"] / right_row["path"]
            difference = image_mae(left_path, right_path)
            if tick < 160:
                pre_event.append(difference)
            if 82 <= tick <= 98:
                first_away.append(difference)
            if 222 <= tick <= 238:
                second_away.append(difference)
            if tick >= 288:
                mask, changed, bbox = changed_mask(left_path, right_path)
                stable_mask_fractions.append(len(changed) / PIXELS)
                stable_mask_bboxes.append(bbox)
                stable_mask_sets.append(changed)
                stable_ticks.append(tick)
                mask.save(output_dir / f"tick_{tick:03d}.png")
        ious = []
        if stable_mask_sets:
            reference = stable_mask_sets[0]
            for current in stable_mask_sets[1:]:
                union = reference | current
                ious.append(
                    len(reference & current) / len(union) if union else 1.0
                )
        stable_nonempty = (
            bool(stable_mask_fractions)
            and all(0.005 <= value <= 0.15
                    for value in stable_mask_fractions)
            and all(bbox is not None for bbox in stable_mask_bboxes)
        )
        direction_checks[direction] = {
            "rgb_tick_schedule_exact": schedules[0] == schedules[1] == schedules[2],
            "camera_sequence_exact": (
                camera_sequences[0] == camera_sequences[1] == camera_sequences[2]
            ),
            "player_sequence_exact": (
                player_sequences[0] == player_sequences[1] == player_sequences[2]
            ),
            "pre_event_counterfactual_match": (
                bool(pre_event) and mean(pre_event) < 0.10
            ),
            "first_fully_out_counterfactual_match": (
                bool(first_away) and mean(first_away) < 0.10
            ),
            "second_fully_out_counterfactual_match": (
                bool(second_away) and mean(second_away) < 0.10
            ),
            "paired_mask_nonempty_bounded": stable_nonempty,
            "paired_mask_temporally_stable": (
                bool(ious) and mean(ious) >= 0.85
            ),
        }
        direction_metrics[direction] = {
            "pre_event_mean_mae": mean(pre_event),
            "first_fully_out_mean_mae": mean(first_away),
            "second_fully_out_mean_mae": mean(second_away),
            "stable_mask_ticks": stable_ticks,
            "stable_mask_fraction_mean": mean(stable_mask_fractions),
            "stable_mask_fraction_range": (
                [min(stable_mask_fractions), max(stable_mask_fractions)]
                if stable_mask_fractions else None
            ),
            "stable_mask_iou_mean": mean(ious),
            "stable_mask_bboxes": stable_mask_bboxes,
        }

    calibration_id = f"{scene_id}_destroyed_calibration"
    calibration = data[calibration_id]
    eligible = [
        row for row in calibration["rgb"]
        if 30 <= row["latest_tick_index"] <= 50
    ]
    calibration_checks = {
        "one_separate_calibration_episode": bool(eligible),
        "calibration_not_evaluation_trajectory": (
            calibration["episode"]["trajectory_direction"] == "calibration"
        ),
        "calibration_target_absent": all(
            state_signature(row) == ("minecraft:air", False, 0)
            for row in calibration["ticks"]
        ),
    }
    anchor = eligible[len(eligible) // 2] if eligible else None
    anchor_record = None
    if anchor is not None:
        source = calibration["session"] / anchor["path"]
        anchor_dir = artifact_root / "calibration"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        destination = anchor_dir / f"{scene_id}_destroyed_frontal.png"
        shutil.copy2(source, destination)
        anchor_record = {
            "scene_id": scene_id,
            "split": calibration["episode"]["split"],
            "source_episode": calibration_id,
            "source_tick": anchor["latest_tick_index"],
            "path": str(destination.relative_to(root)),
            "sha256": sha256(destination),
            "policy": (
                "single frontal destroyed-state calibration RGB; separate "
                "from all evaluation trajectories"
            ),
        }
        (anchor_dir / f"{scene_id}_destroyed_frontal.json").write_text(
            json.dumps(anchor_record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    all_checks = [
        value
        for checks in episode_checks.values() for value in checks.values()
    ] + [
        value
        for checks in direction_checks.values() for value in checks.values()
    ] + list(calibration_checks.values())
    if all(all_checks):
        split = calibration["episode"]["split"]
        if plan.get("stage") == 2 and scene_id == "v7_t00":
            status = "PASS_STAGE2_V7_T00_CAPTURE_PILOT"
        elif split == "train":
            status = "PASS_V7_TRAIN_SCENE_CAPTURE"
        elif split == "dev":
            status = "PASS_V7_DEV_SCENE_CAPTURE"
        else:
            raise RuntimeError(
                f"semantic v7 validation is not enabled for split={split}")
    else:
        status = "FAIL"
    report = {
        "schema_version": 1,
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "stage": plan.get("stage"),
        "scene_id": scene_id,
        "split": calibration["episode"]["split"],
        "checks": {
            "episodes": episode_checks,
            "directions": direction_checks,
            "calibration": calibration_checks,
        },
        "metrics": {
            "episodes": episode_metrics,
            "directions": direction_metrics,
        },
        "artifacts": {
            "paired_masks": str(mask_root.relative_to(root)),
            "calibration_anchor": anchor_record,
        },
        "progression_rule": (
            "A scene may enter its locked split only when every episode, "
            "synchronization, mask and calibration check passes."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
