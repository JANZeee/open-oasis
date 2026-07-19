"""Integrity, pairing, mask and split audit for minecraft_controlled_v2."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops

from build_minecraft_pilot_dataset import jsonl, sha256


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")


def voxel_hash(snapshot: dict) -> str:
    block_ids = [snapshot["palette"][index] for index in snapshot["indices"]]
    return hashlib.sha256("\n".join(block_ids).encode()).hexdigest()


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


def mask_indices(path: Path) -> tuple[set[int], tuple[int, int, int, int] | None]:
    with Image.open(path) as image:
        converted = image.convert("L")
        values = converted.get_flattened_data()
        return {index for index, value in enumerate(values) if value > 0}, converted.getbbox()


def difference_indices(left: Path, right: Path, threshold: int = 16) -> set[int]:
    with Image.open(left) as a, Image.open(right) as b:
        difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        return {
            index
            for index, pixel in enumerate(difference.get_flattened_data())
            if max(pixel) > threshold
        }


def visibility_class(angle: float | None) -> str:
    if angle is None:
        return "unknown"
    if angle <= 50.0:
        return "confidently_in_view"
    if angle >= 70.0:
        return "confidently_out_of_view"
    return "ambiguous_boundary"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/minecraft_controlled_v2")
    )
    args = parser.parse_args()
    root = args.dataset.resolve()
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    statistics = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    schema_version = int(dataset.get("schema_version", 0))
    if schema_version not in {2, 3}:
        raise ValueError(f"unsupported dataset schema: {schema_version}")
    expected_groups = 16 if schema_version == 2 else 32
    expected_episodes = expected_groups * len(SCENARIOS)
    group_prefix = "g" if schema_version == 2 else "f"

    group_manifests = {}
    group_masks = {}
    mask_integrity = True
    mask_centers = []
    for group_dir in sorted((root / "groups").iterdir()):
        if not group_dir.is_dir():
            continue
        manifest = json.loads((group_dir / "manifest.json").read_text(encoding="utf-8"))
        group_id = manifest["group_id"]
        path = group_dir / manifest["mask_path"]
        try:
            with Image.open(path) as image:
                image.verify()
            indices, bbox = mask_indices(path)
            mask_integrity &= sha256(path) == manifest["mask_sha256"]
            mask_integrity &= len(indices) == manifest["mask_pixels"]
            mask_integrity &= list(bbox) == manifest["mask_bbox_xyxy"]
            mask_integrity &= 0.001 < manifest["mask_fraction"] < 0.20
            mask_integrity &= "not a native" in manifest["mask_semantics"]
        except (OSError, TypeError):
            mask_integrity = False
            indices, bbox = set(), None
        group_manifests[group_id] = manifest
        group_masks[group_id] = (path, indices)
        if bbox is not None:
            mask_centers.append(((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))

    episodes = {}
    manifests = {}
    image_integrity = True
    voxel_integrity = True
    target_voxel_integrity = True
    source_hash_integrity = True
    policy_integrity = True
    scenario_state_ok = True
    privacy_ok = True
    observed_rgb_bytes = 0
    observed_eligible = 0
    observed_transient = 0
    observed_events = 0
    privacy_terms = {"player_name", "player_uuid", "access_token", "chat", "multiplayer_server"}
    for episode_dir in sorted((root / "episodes").iterdir()):
        if not episode_dir.is_dir():
            continue
        manifest = json.loads((episode_dir / "manifest.json").read_text(encoding="utf-8"))
        rows = jsonl(episode_dir / "transitions.jsonl")
        key = (manifest["group_id"], manifest["scenario"])
        episodes[key] = (episode_dir, rows)
        manifests[key] = manifest
        group = group_manifests[manifest["group_id"]]
        stable_ticks = set(group["source_stable_ticks"])
        phase_report = json.loads(
            (ROOT / manifest["source_group_validation_report"]).read_text(encoding="utf-8")
        )["phase_policy"]
        events = []
        states = []
        for row in rows:
            image_path = episode_dir / row["rgb_path"]
            try:
                with Image.open(image_path) as image:
                    image.verify()
                image_integrity &= sha256(image_path) == row["rgb_sha256"]
                observed_rgb_bytes += image_path.stat().st_size
            except OSError:
                image_integrity = False
            snapshot = row["local_voxels"]
            voxel_integrity &= snapshot["shape_yzx"] == [5, 7, 7]
            voxel_integrity &= len(snapshot["indices"]) == 245
            voxel_integrity &= voxel_hash(snapshot) == snapshot["fingerprint_sha256"]
            target_voxel_integrity &= (
                voxel_at(snapshot, row["target_block_pos"])
                == row["tracked_voxel"]["block_id"]
            )
            eligible = row["source_tick_index"] in stable_ticks
            policy_integrity &= row["state_supervision_eligible"] == eligible
            policy_integrity &= row["target_visibility_class"] == visibility_class(
                row["target_view_angle_deg"]
            )
            policy_integrity &= (row["counterfactual_protocol_phase"] == "stable_revisit") == eligible
            if eligible:
                policy_integrity &= row["counterfactual_target_mask_path"] is not None
                policy_integrity &= (
                    row["counterfactual_target_mask_sha256"] == group["mask_sha256"]
                )
                resolved_mask = (episode_dir / row["counterfactual_target_mask_path"]).resolve()
                policy_integrity &= resolved_mask == group_masks[manifest["group_id"]][0].resolve()
            else:
                policy_integrity &= row["counterfactual_target_mask_path"] is None
                policy_integrity &= row["counterfactual_target_mask_sha256"] is None
            expected_transient = (
                manifest["scenario"] == "break_revisit"
                and phase_report["destroy_tick"] <= row["source_tick_index"]
                < phase_report["stable_revisit_start_tick"]
            )
            policy_integrity &= row["break_visual_transient"] == expected_transient
            observed_eligible += int(eligible)
            observed_transient += int(expected_transient)
            events.extend(row["events_since_previous_observation"])
            states.append(
                (
                    row["source_tick_index"],
                    row["tracked_voxel"]["block_id"],
                    row["tracked_voxel"]["version"],
                )
            )
            recorded_keys = set(row)
            for value in row.values():
                if isinstance(value, dict):
                    recorded_keys.update(value)
            privacy_ok &= not (recorded_keys & privacy_terms)
        observed_events += len(events)
        expected_block = manifest["target_block_id"]
        destroy_tick = phase_report["destroy_tick"]
        if manifest["scenario"] == "break_revisit":
            scenario_state_ok &= len(events) == 1
            scenario_state_ok &= events[0]["from_block_id"] == expected_block
            scenario_state_ok &= events[0]["to_block_id"] == "minecraft:air"
            scenario_state_ok &= all(
                block_id == (expected_block if tick < destroy_tick else "minecraft:air")
                and version == (0 if tick < destroy_tick else 1)
                for tick, block_id, version in states
            )
        else:
            scenario_state_ok &= not events
            scenario_state_ok &= all(
                block_id == expected_block and version == 0
                for _, block_id, version in states
            )
        source_session = ROOT / manifest["source_session"]
        for name, expected_hash in manifest["source_hashes_sha256"].items():
            source_hash_integrity &= sha256(source_session / name) == expected_hash

    expected_grid = {
        (f"{group_prefix}{group:02d}", scenario)
        for group in range(expected_groups)
        for scenario in SCENARIOS
    }
    pairing_ok = True
    split_group_ok = True
    mask_pairing_ok = True
    mask_pair_iou_min = 1.0
    group_signal_ratios = []
    for group_id in sorted(group_manifests):
        break_dir, break_rows = episodes[(group_id, "break_revisit")]
        no_dir, no_rows = episodes[(group_id, "no_attack_revisit")]
        miss_dir, miss_rows = episodes[(group_id, "attack_miss")]
        row_sets = (break_rows, no_rows, miss_rows)
        pairing_ok &= [row["source_tick_index"] for row in break_rows] == [
            row["source_tick_index"] for row in no_rows
        ] == [row["source_tick_index"] for row in miss_rows]
        pairing_ok &= [row["camera"] for row in break_rows] == [
            row["camera"] for row in no_rows
        ] == [row["camera"] for row in miss_rows]
        pairing_ok &= [row["player"] for row in break_rows] == [
            row["player"] for row in no_rows
        ] == [row["player"] for row in miss_rows]
        group_splits = {row[0]["split"] for row in row_sets}
        split_group_ok &= len(group_splits) == 1
        mask_set = group_masks[group_id][1]
        for broken, control in zip(break_rows, no_rows):
            if not broken["state_supervision_eligible"]:
                continue
            difference = difference_indices(
                break_dir / broken["rgb_path"], no_dir / control["rgb_path"]
            )
            union = mask_set | difference
            iou = len(mask_set & difference) / len(union) if union else 1.0
            mask_pair_iou_min = min(mask_pair_iou_min, iou)
            mask_pairing_ok &= iou > 0.98
        source_group_report = json.loads(
            (ROOT / group_manifests[group_id]["source_group_report"]).read_text(
                encoding="utf-8"
            )
        )
        mask_pairing_ok &= source_group_report["status"] == "PASS"
        mask_pairing_ok &= all(source_group_report["checks"].values())
        group_signal_ratios.append(
            source_group_report["metrics"]["stable_to_pre_event_mae_ratio"]
        )

    split_ids = [episode_id for values in splits.values() for episode_id in values]
    if schema_version == 2:
        split_policy_ok = (
            len(split_ids) == len(set(split_ids)) == expected_episodes
            and {manifest["arena_variant"] for manifest in manifests.values()
                 if manifest["split"] == "train"} == {0, 1}
            and {manifest["arena_variant"] for manifest in manifests.values()
                 if manifest["split"] == "validation"} == {2}
            and {manifest["arena_variant"] for manifest in manifests.values()
                 if manifest["split"] == "test"} == {3})
    else:
        holdout_groups = {
            manifest["group_id"] for manifest in manifests.values()
            if manifest["split"] == "formal_holdout"}
        split_policy_ok = (
            len(split_ids) == len(set(split_ids)) == expected_episodes
            and set(splits) == {"train_pool", "formal_holdout"}
            and len(splits["train_pool"]) == 72
            and len(splits["formal_holdout"]) == 24
            and len(holdout_groups) == 8
            and all(sum(
                group_manifests[group_id]["target_block_id"] == block_id
                for group_id in holdout_groups) == 2
                for block_id in dataset["target_block_ids"]))
    x_values = [value[0] for value in mask_centers]
    y_values = [value[1] for value in mask_centers]
    x_span_fraction = (max(x_values) - min(x_values)) / 640.0
    y_span_fraction = (max(y_values) - min(y_values)) / 360.0
    screen_diversity = (
        len(mask_centers) == expected_groups
        and x_span_fraction >= 0.25
        and y_span_fraction >= 0.15
        and len(set(mask_centers)) >= (12 if schema_version == 2 else 16)
        and min(x_values) < 320 < max(x_values)
        and min(y_values) < 180 < max(y_values)
    )
    recomputed_statistics = {
        "episodes": len(manifests),
        "counterfactual_groups": len(group_manifests),
        "source_ticks": sum(item["source_ticks"] for item in manifests.values()),
        "rgb_observations": sum(item["transitions"] for item in manifests.values()),
        "rgb_drops": sum(item["rgb_drops"] for item in manifests.values()),
        "destroy_events": observed_events,
        "break_visual_transient_observations": observed_transient,
        "state_supervision_eligible_observations": observed_eligible,
        "counterfactual_masks": len(group_manifests),
        "rgb_bytes": observed_rgb_bytes,
        "splits": {name: len(values) for name, values in splits.items()},
        "scenario_counts": {
            scenario: sum(key[1] == scenario for key in manifests) for scenario in SCENARIOS
        },
        "arena_counts": {
            str(arena): sum(item["arena_variant"] == arena for item in manifests.values())
            for arena in range(4)
        },
        "block_counts": {
            block_id: sum(item["target_block_id"] == block_id for item in manifests.values())
            for block_id in dataset["target_block_ids"]
        },
    }
    checks = {
        "dataset_status_honest": dataset["status"]
        == "ADAPTER_ENGINEERING_BATCH_READY_NOT_RESEARCH_GRADE",
        "complete_counterfactual_grid": set(episodes) == expected_grid,
        "episode_and_group_counts": (
            len(episodes) == expected_episodes
            and len(group_manifests) == expected_groups),
        "balanced_conditions": (
            statistics["scenario_counts"] == {
                scenario: expected_groups for scenario in SCENARIOS}
            and statistics["arena_counts"] == {
                str(arena): expected_episodes // 4 for arena in range(4)}
            and all(value == expected_episodes // 4
                    for value in statistics["block_counts"].values())
        ),
        "zero_rgb_drops": statistics["rgb_drops"] == 0,
        "image_hash_integrity": image_integrity,
        "voxel_hash_integrity": voxel_integrity,
        "target_voxel_matches_tracked_state": target_voxel_integrity,
        "source_hash_integrity": source_hash_integrity,
        "scenario_state_outcomes": scenario_state_ok,
        "state_phase_and_mask_policy_exact": policy_integrity,
        "counterfactual_mask_integrity": mask_integrity,
        "paired_ticks_camera_player_exact": pairing_ok,
        "counterfactual_mask_matches_pairs": mask_pairing_ok,
        "complete_group_not_split": split_group_ok,
        "preregistered_group_split_exact": split_policy_ok,
        "screen_position_diversity": screen_diversity,
        "statistics_recompute_exact": statistics == recomputed_statistics,
        "privacy_fields_absent": privacy_ok,
        "limitations_explicit": (
            len(dataset["known_limitations"]) >= 8
            and dataset["mask_policy"]["warning"]
            == "not a Minecraft-native semantic or instance mask"
        ),
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "dataset": str(root),
        "statistics": statistics,
        "audit_metrics": {
            "mask_pair_iou_min": mask_pair_iou_min,
            "mask_center_x_range": [min(x_values), max(x_values)],
            "mask_center_y_range": [min(y_values), max(y_values)],
            "mask_center_x_span_fraction": x_span_fraction,
            "mask_center_y_span_fraction": y_span_fraction,
            "unique_mask_centers": len(set(mask_centers)),
            "stable_to_pre_event_mae_ratio_min": min(group_signal_ratios),
            "stable_to_pre_event_mae_ratio_max": max(group_signal_ratios),
        },
        "checks": checks,
    }
    (root / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
