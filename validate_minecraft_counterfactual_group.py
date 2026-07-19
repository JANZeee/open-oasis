"""Validate one three-episode Minecraft counterfactual collection group."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from build_minecraft_pilot_dataset import jsonl, target_view_angle


SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")


def image_mae(left: Path, right: Path) -> float:
    with Image.open(left) as a, Image.open(right) as b:
        difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        return sum(ImageStat.Stat(difference).mean) / 3.0


def changed_pixels(left: Path, right: Path, threshold: int = 16) -> tuple[set[int], tuple | None]:
    with Image.open(left) as a, Image.open(right) as b:
        difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        changed = {
            index
            for index, pixel in enumerate(difference.get_flattened_data())
            if max(pixel) > threshold
        }
        mask = Image.new("L", difference.size)
        mask.putdata([255 if index in changed else 0 for index in range(difference.width * difference.height)])
        return changed, mask.getbbox()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--group-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.plan.resolve().parent.parent.parent
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validation_policy = plan.get("protocol", {}).get(
        "group_validation_policy", {})
    mask_fraction_min, mask_fraction_max = validation_policy.get(
        "stable_mask_fraction_range", [0.001, 0.20])
    mask_iou_min = float(validation_policy.get("mask_temporal_iou_min", 0.85))
    stable_observation_min = int(validation_policy.get(
        "stable_revisit_observations_min", 12))
    rgb_drop_max = int(validation_policy.get("rgb_drop_max_per_episode", 999999))
    bbox_min_margin = int(validation_policy.get("bbox_min_margin_px", 0))
    bbox_temporal_exact = bool(validation_policy.get("bbox_temporal_exact", False))
    group_matches = [item for item in plan["groups"] if item["group_id"] == args.group_id]
    if len(group_matches) != 1:
        raise KeyError(args.group_id)
    group = group_matches[0]
    episode_rows = [
        item for item in plan["episodes"] if item["group_id"] == args.group_id
    ]
    by_scenario = {item["scenario"]: item for item in episode_rows}
    complete_triplet = set(by_scenario) == set(SCENARIOS) and all(
        item["status"] == "PASS" for item in episode_rows
    )
    if not complete_triplet:
        raise ValueError(f"group is not a complete PASS triplet: {args.group_id}")

    data = {}
    manifests = {}
    rgb_sequence_sha256 = {}
    rgb_drop_counts = {}
    for scenario, episode in by_scenario.items():
        session = root / episode["session"]
        manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
        ticks = jsonl(session / "ticks.jsonl")
        frames = jsonl(session / "frames.jsonl")
        rgb = jsonl(session / "rgb.jsonl")
        drops = jsonl(session / "rgb_drops.jsonl")
        data[scenario] = (session, ticks, frames, rgb)
        manifests[scenario] = manifest
        rgb_drop_counts[scenario] = len(drops)
        sequence = hashlib.sha256()
        for row in rgb:
            content_sha256 = hashlib.sha256(
                (session / row["path"]).read_bytes()).hexdigest()
            sequence.update(
                f"{row['latest_tick_index']}:{content_sha256}\n".encode("ascii"))
        rgb_sequence_sha256[scenario] = sequence.hexdigest()
    rgb_drop_contract = all(
        count <= rgb_drop_max for count in rgb_drop_counts.values())

    break_dir, break_ticks, break_frames, break_rgb = data["break_revisit"]
    no_dir, no_ticks, no_frames, no_rgb = data["no_attack_revisit"]
    miss_dir, miss_ticks, miss_frames, miss_rgb = data["attack_miss"]
    rgb_sets = (break_rgb, no_rgb, miss_rgb)
    tick_schedules = [[row["latest_tick_index"] for row in rows] for rows in rgb_sets]
    camera_sequences = []
    for (_, _, frames, rows) in data.values():
        camera_sequences.append(
            [frames[row["source_frame_index"]]["camera"] for row in rows]
        )
    player_sequences = [
        [(row["player"]["position"], row["player"]["yaw_deg"], row["player"]["pitch_deg"])
         for row in ticks]
        for _, ticks, _, _ in data.values()
    ]

    variant = group["camera_variant"]
    destroy_tick = 48 + variant * 2
    return_end_tick = 182 + variant * 2
    stable_revisit_start = return_end_tick + 6
    target_angles = [target_view_angle(row) for row in break_ticks]
    exit_ticks = [
        index for index, angle in enumerate(target_angles)
        if index > destroy_tick and angle is not None and angle >= 70.0
    ]
    exit_tick = min(exit_ticks) if exit_ticks else None

    pre_event: list[float] = []
    pre_event_high_amplitude_fraction: list[float] = []
    stable_revisit: list[float] = []
    fully_out: list[float] = []
    fully_out_high_amplitude_fraction: list[float] = []
    no_vs_miss: list[float] = []
    mask_fractions: list[float] = []
    mask_sets: list[set[int]] = []
    mask_bboxes: list[tuple | None] = []
    stable_ticks: list[int] = []
    for broken, control, miss in zip(break_rgb, no_rgb, miss_rgb):
        tick = broken["latest_tick_index"]
        break_path = break_dir / broken["path"]
        no_path = no_dir / control["path"]
        miss_path = miss_dir / miss["path"]
        difference = image_mae(break_path, no_path)
        no_vs_miss.append(image_mae(no_path, miss_path))
        angle = target_angles[tick]
        if tick < destroy_tick:
            pre_event.append(difference)
            changed, _ = changed_pixels(break_path, no_path, threshold=8)
            pre_event_high_amplitude_fraction.append(len(changed) / (640 * 360))
        if angle is not None and angle >= 70.0:
            fully_out.append(difference)
            changed, _ = changed_pixels(break_path, no_path, threshold=8)
            fully_out_high_amplitude_fraction.append(len(changed) / (640 * 360))
        if tick >= stable_revisit_start and angle is not None and angle <= 50.0:
            stable_revisit.append(difference)
            changed, bbox = changed_pixels(break_path, no_path)
            mask_sets.append(changed)
            mask_bboxes.append(bbox)
            mask_fractions.append(len(changed) / (640 * 360))
            stable_ticks.append(tick)

    mask_ious: list[float] = []
    if mask_sets:
        reference = mask_sets[0]
        for current in mask_sets[1:]:
            union = reference | current
            mask_ious.append(len(reference & current) / len(union) if union else 1.0)

    stable_target_states = {
        scenario: {
            ticks[index]["tracked_voxel"]["block_id"]
            for index in stable_ticks
        }
        for scenario, (_, ticks, _, _) in data.items()
    }
    manifest_identity = all(
        manifest.get("controlled_group_id") == args.group_id
        and manifest.get("controlled_arena_variant") == group["arena_variant"]
        and manifest.get("controlled_target_block_id") == group["target_block_id"]
        and manifest.get("controlled_target_block_pos") == group["target_block_pos"]
        and manifest.get("controlled_scenario_variant") == group["camera_variant"]
        and manifest.get("controlled_revisit_yaw_offset_deg")
            == group["revisit_yaw_offset_deg"]
        and manifest.get("controlled_revisit_pitch_offset_deg")
            == group["revisit_pitch_offset_deg"]
        for manifest in manifests.values()
    )
    optional_scene_fields = (
        ("layout_variant", "controlled_layout_variant"),
        ("scene_id", "controlled_scene_id"),
        ("scene_seed", "controlled_scene_seed"),
        ("blueprint_sha256", "controlled_blueprint_sha256"),
        ("scene_contract_sha256", "controlled_scene_contract_sha256"),
        ("session_namespace", "session_namespace"),
    )
    for group_field, manifest_field in optional_scene_fields:
        if group_field in group:
            manifest_identity &= all(
                manifest.get(manifest_field) == group[group_field]
                for manifest in manifests.values())
    if "target_eye_distance" in group:
        manifest_identity &= all(
            abs(float(manifest.get("controlled_target_eye_distance", float("inf")))
                - float(group["target_eye_distance"])) <= 1.0e-9
            for manifest in manifests.values())
    initial_scene_fingerprints = {
        manifest.get("controlled_initial_scene_fingerprint_sha256")
        for manifest in manifests.values()
    }
    arena_context_fingerprints = {
        manifest.get("controlled_arena_context_fingerprint_sha256")
        for manifest in manifests.values()
    }
    v4_scene = "layout_variant" in group
    scene_fingerprint_contract = (
        not v4_scene
        or (len(initial_scene_fingerprints) == 1
            and None not in initial_scene_fingerprints
            and len(arena_context_fingerprints) == 1
            and None not in arena_context_fingerprints)
    )
    bbox_margins = [
        min(bbox[0], bbox[1], 640 - bbox[2], 360 - bbox[3])
        for bbox in mask_bboxes if bbox is not None
    ]
    bbox_contract = (
        bool(bbox_margins)
        and min(bbox_margins) >= bbox_min_margin
        and (not bbox_temporal_exact or len(set(mask_bboxes)) == 1)
    )
    stable_to_pre_ratio = mean(stable_revisit) / max(mean(pre_event), 1e-6)
    checks = {
        "complete_pass_triplet": complete_triplet,
        "rgb_drop_contract": rgb_drop_contract,
        "manifest_identity_exact": manifest_identity,
        "scene_fingerprint_triplet_exact": scene_fingerprint_contract,
        "rgb_tick_schedule_exact": tick_schedules[0] == tick_schedules[1] == tick_schedules[2],
        "camera_sequence_exact": camera_sequences[0] == camera_sequences[1] == camera_sequences[2],
        "player_sequence_exact": player_sequences[0] == player_sequences[1] == player_sequences[2],
        "exit_revisit_protocol_present": (
            exit_tick is not None and len(stable_ticks) >= stable_observation_min),
        "final_target_is_spatially_offset": 5.0 <= target_angles[-1] <= 25.0,
        "pre_event_visual_match": (
            bool(pre_event)
            and mean(pre_event) < 0.25
            and max(pre_event_high_amplitude_fraction, default=1.0) < 0.0005
        ),
        "fully_out_visual_match": (
            bool(fully_out)
            and mean(fully_out) < 0.10
            and max(fully_out_high_amplitude_fraction, default=1.0) < 0.0005
        ),
        "negative_action_visual_match": bool(no_vs_miss) and mean(no_vs_miss) < 0.15,
        "stable_revisit_state_contrast": (
            bool(stable_revisit)
            and mean(stable_revisit) > 0.50
            and stable_to_pre_ratio > 5.0
        ),
        "stable_revisit_states_correct": (
            stable_target_states["break_revisit"] == {"minecraft:air"}
            and stable_target_states["no_attack_revisit"] == {group["target_block_id"]}
            and stable_target_states["attack_miss"] == {group["target_block_id"]}
        ),
        "counterfactual_mask_nonempty_bounded": (
            bool(mask_fractions)
            and all(mask_fraction_min <= value <= mask_fraction_max
                    for value in mask_fractions)
            and all(value is not None for value in mask_bboxes)
        ),
        "counterfactual_mask_temporally_stable": (
            bool(mask_ious) and mean(mask_ious) >= mask_iou_min
        ),
        "counterfactual_bbox_contract": bbox_contract,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "group_id": args.group_id,
        "group": group,
        "source_sessions": {
            scenario: str(session.relative_to(root))
            for scenario, (session, _, _, _) in data.items()
        },
        "phase_policy": {
            "destroy_tick": destroy_tick,
            "first_fully_out_tick": exit_tick,
            "scripted_return_end_tick": return_end_tick,
            "stable_revisit_start_tick": stable_revisit_start,
            "unstable_handling": (
                "retain raw frames; exclude destroy-through-return from stable state loss"
            ),
        },
        "validation_policy": {
            "stable_mask_fraction_range": [
                mask_fraction_min, mask_fraction_max],
            "mask_temporal_iou_min": mask_iou_min,
            "stable_revisit_observations_min": stable_observation_min,
            "rgb_drop_max_per_episode": rgb_drop_max,
            "bbox_min_margin_px": bbox_min_margin,
            "bbox_temporal_exact": bbox_temporal_exact,
        },
        "metrics": {
            "rgb_per_episode": len(break_rgb),
            "rgb_drop_counts_raw": rgb_drop_counts,
            "pre_event_mean_mae": mean(pre_event),
            "pre_event_high_amplitude_fraction_max": max(
                pre_event_high_amplitude_fraction, default=float("nan")
            ),
            "fully_out_mean_mae": mean(fully_out),
            "fully_out_high_amplitude_fraction_max": max(
                fully_out_high_amplitude_fraction, default=float("nan")
            ),
            "no_attack_vs_attack_miss_mean_mae": mean(no_vs_miss),
            "stable_revisit_mean_mae": mean(stable_revisit),
            "stable_to_pre_event_mae_ratio": stable_to_pre_ratio,
            "stable_revisit_observations": len(stable_ticks),
            "stable_revisit_ticks": stable_ticks,
            "final_target_view_angle_deg": target_angles[-1],
            "mask_fraction_mean": mean(mask_fractions),
            "mask_fraction_range": [min(mask_fractions), max(mask_fractions)]
                if mask_fractions else None,
            "mask_temporal_iou_mean": mean(mask_ious),
            "mask_bbox_range": mask_bboxes,
            "mask_bbox_margin_min_px": min(bbox_margins) if bbox_margins else None,
            "initial_scene_fingerprint_sha256": next(
                iter(initial_scene_fingerprints))
                if len(initial_scene_fingerprints) == 1 else None,
            "arena_context_fingerprint_sha256": next(
                iter(arena_context_fingerprints))
                if len(arena_context_fingerprints) == 1 else None,
            "rgb_sequence_sha256": rgb_sequence_sha256,
        },
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
