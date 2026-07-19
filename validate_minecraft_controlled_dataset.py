"""Dataset-level causal-pairing and integrity audit for minecraft_controlled_v1."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def image_mae(left: Path, right: Path) -> float:
    with Image.open(left) as a, Image.open(right) as b:
        return sum(ImageStat.Stat(ImageChops.difference(
            a.convert("RGB"), b.convert("RGB"))).mean) / 3.0


def voxel_hash(snapshot: dict) -> str:
    ids = [snapshot["palette"][index] for index in snapshot["indices"]]
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/minecraft_controlled_v1"))
    args = parser.parse_args()
    root = args.dataset.resolve()
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    statistics = json.loads((root / "statistics.json").read_text(encoding="utf-8"))

    episodes = {}
    manifests = {}
    image_integrity = True
    voxel_integrity = True
    scenario_state_ok = True
    transient_policy_ok = True
    for episode_dir in sorted((root / "episodes").iterdir()):
        if not episode_dir.is_dir():
            continue
        manifest = json.loads((episode_dir / "manifest.json").read_text(encoding="utf-8"))
        rows = jsonl(episode_dir / "transitions.jsonl")
        key = (manifest["variant"], manifest["scenario"])
        episodes[key] = (episode_dir, rows)
        manifests[key] = manifest
        for row in rows:
            image = episode_dir / row["rgb_path"]
            try:
                with Image.open(image) as opened:
                    opened.verify()
                image_integrity &= hashlib.sha256(image.read_bytes()).hexdigest() == row["rgb_sha256"]
            except OSError:
                image_integrity = False
            voxel_integrity &= (
                row["local_voxels"]["shape_yzx"] == [5, 7, 7]
                and len(row["local_voxels"]["indices"]) == 245
                and voxel_hash(row["local_voxels"])
                == row["local_voxels"]["fingerprint_sha256"])
            age = row["event_age_ticks"]
            transient_policy_ok &= row["visual_transient"] == (
                age is not None and 0 <= age <= 12)
            transient_policy_ok &= row["state_supervision_eligible"] == (
                row["target_in_view_approx"] and not row["visual_transient"])
            transient_policy_ok &= row["target_fully_out_of_view_approx"] == (
                row["target_view_angle_deg"] >= 70.0)
        states = [(row["tracked_voxel"]["block_id"], row["tracked_voxel"]["version"])
                  for row in rows]
        events = [event for row in rows for event in row["events_since_previous_observation"]]
        if manifest["scenario"] == "break_revisit":
            first_air = next((i for i, state in enumerate(states)
                              if state == ("minecraft:air", 1)), None)
            scenario_state_ok &= len(events) == 1 and first_air is not None
            scenario_state_ok &= all(state == ("minecraft:air", 1)
                                     for state in states[first_air:])
        else:
            scenario_state_ok &= not events and all(
                state == ("minecraft:grass_block", 0) for state in states)

    expected_grid = {(variant, scenario) for variant in range(4) for scenario in SCENARIOS}
    split_ids = [episode_id for values in splits.values() for episode_id in values]
    variant_split = {}
    for split, ids in splits.items():
        for episode_id in ids:
            variant = int(episode_id[1:3])
            variant_split.setdefault(variant, set()).add(split)

    pair_metrics = {}
    pairing_ok = True
    causal_contrast_ok = True
    for variant in range(4):
        break_dir, break_rows = episodes[(variant, "break_revisit")]
        no_dir, no_rows = episodes[(variant, "no_attack_revisit")]
        miss_dir, miss_rows = episodes[(variant, "attack_miss")]
        tick_lists = [[row["source_tick_index"] for row in rows]
                      for rows in (break_rows, no_rows, miss_rows)]
        camera_lists = [[(row["camera"]["position"], row["camera"]["yaw_deg"],
                          row["camera"]["pitch_deg"]) for row in rows]
                        for rows in (break_rows, no_rows, miss_rows)]
        pairing_ok &= tick_lists[0] == tick_lists[1] == tick_lists[2]
        pairing_ok &= camera_lists[0] == camera_lists[1] == camera_lists[2]

        no_miss = []
        break_no_pre = []
        break_no_visible_stable = []
        break_no_out = []
        destroy_tick = manifests[(variant, "break_revisit")]["destroy_tick"]
        for broken, control, miss in zip(break_rows, no_rows, miss_rows):
            no_miss.append(image_mae(no_dir / control["rgb_path"],
                                     miss_dir / miss["rgb_path"]))
            difference = image_mae(break_dir / broken["rgb_path"],
                                   no_dir / control["rgb_path"])
            if broken["source_tick_index"] < destroy_tick:
                break_no_pre.append(difference)
            elif broken["state_supervision_eligible"]:
                break_no_visible_stable.append(difference)
            elif broken["target_fully_out_of_view_approx"]:
                break_no_out.append(difference)
        metrics = {
            "no_attack_vs_attack_miss_mean_mae": sum(no_miss) / len(no_miss),
            "break_vs_no_attack_pre_event_mean_mae": sum(break_no_pre) / len(break_no_pre),
            "break_vs_no_attack_visible_stable_mean_mae": (
                sum(break_no_visible_stable) / len(break_no_visible_stable)),
            "break_vs_no_attack_out_of_view_mean_mae": (
                sum(break_no_out) / len(break_no_out)),
        }
        pair_metrics[f"variant_{variant}"] = metrics
        causal_contrast_ok &= metrics["no_attack_vs_attack_miss_mean_mae"] < 0.10
        causal_contrast_ok &= metrics["break_vs_no_attack_pre_event_mean_mae"] < 0.10
        causal_contrast_ok &= metrics["break_vs_no_attack_visible_stable_mean_mae"] > 0.50
        causal_contrast_ok &= metrics["break_vs_no_attack_out_of_view_mean_mae"] < 0.10

    checks = {
        "dataset_status_honest": dataset["status"]
                                 == "ADAPTER_ENGINEERING_PILOT_READY_NOT_RESEARCH_GRADE",
        "complete_counterfactual_grid": set(episodes) == expected_grid,
        "episode_counts": len(episodes) == statistics["episodes"] == 12
                          and all(len(rows) == 79 for _, rows in episodes.values()),
        "scenario_balance": statistics["scenario_counts"]
                            == {scenario: 4 for scenario in SCENARIOS},
        "zero_rgb_drops": statistics["rgb_drops"] == 0,
        "image_hash_integrity": image_integrity,
        "voxel_hash_integrity": voxel_integrity,
        "scenario_state_outcomes": scenario_state_ok,
        "transient_policy_exact": transient_policy_ok,
        "splits_cover_once": len(split_ids) == len(set(split_ids)) == 12,
        "counterfactual_group_not_split": all(len(values) == 1
                                              for values in variant_split.values()),
        "paired_ticks_and_cameras_exact": pairing_ok,
        "causal_pixel_contrast": causal_contrast_ok,
        "limitations_explicit": len(dataset["known_limitations"]) >= 6,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "dataset": str(root),
        "statistics": statistics,
        "pair_metrics": pair_metrics,
        "checks": checks,
    }
    (root / "validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
