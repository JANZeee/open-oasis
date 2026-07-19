"""Build the 12-episode controlled Minecraft Adapter engineering pilot."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_minecraft_pilot_dataset import (
    ACTION_KEYS, aggregate_actions, jsonl, sha256, target_view_angle,
)


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path,
                        default=Path("outputs/minecraft_collection/plan.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/minecraft_controlled_v1"))
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("status") != "PASS" or len(plan.get("episodes", [])) != 12:
        raise ValueError("collection plan is not a complete 12-episode PASS")
    if any(episode["status"] != "PASS" for episode in plan["episodes"]):
        raise ValueError("every source episode must pass before dataset build")

    output.mkdir(parents=True)
    source_index = []
    episode_manifests = []
    total_rgb_bytes = 0
    total_eligible = 0
    total_transient = 0
    for episode in plan["episodes"]:
        session = ROOT / episode["session"]
        source_manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
        ticks = jsonl(session / "ticks.jsonl")
        frames = jsonl(session / "frames.jsonl")
        rgb = jsonl(session / "rgb.jsonl")
        drops = jsonl(session / "rgb_drops.jsonl")
        report = json.loads((ROOT / episode["report"]).read_text(encoding="utf-8"))
        if report["status"] != "PASS" or drops:
            raise ValueError(f"source failed or has drops: {episode['episode_id']}")

        episode_dir = output / "episodes" / episode["episode_id"]
        rgb_dir = episode_dir / "rgb"
        rgb_dir.mkdir(parents=True)
        event_ticks = [row["index"] for row in ticks if row["tracked_voxel"]["events"]]
        destroy_tick = event_ticks[0] if event_ticks else None
        transitions = []
        previous_tick = -1
        for index, rgb_row in enumerate(rgb):
            tick_index = rgb_row["latest_tick_index"]
            tick = ticks[tick_index]
            source_frame = frames[rgb_row["source_frame_index"]]
            action_rows = ticks[previous_tick + 1:tick_index + 1]
            events = [event for row in action_rows
                      for event in row["tracked_voxel"]["events"]]
            image_name = f"frame_{index:06d}.png"
            destination = rgb_dir / image_name
            shutil.copy2(session / rgb_row["path"], destination)
            total_rgb_bytes += destination.stat().st_size
            event_age = tick_index - destroy_tick if destroy_tick is not None else None
            transient = event_age is not None and 0 <= event_age <= 12
            angle = target_view_angle(tick)
            in_view = angle is not None and angle <= 50.0
            fully_out_of_view = angle is not None and angle >= 70.0
            eligible = in_view and not transient
            total_transient += int(transient)
            total_eligible += int(eligible)
            transitions.append({
                "schema_version": 1,
                "index": index,
                "scenario": episode["scenario"],
                "variant": episode["variant"],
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
                "target_view_angle_deg": angle,
                "target_in_view_approx": in_view,
                "target_fully_out_of_view_approx": fully_out_of_view,
                "event_age_ticks": event_age,
                "visual_transient": transient,
                "state_supervision_eligible": eligible,
                "observation_monotonic_time_ns": source_frame["monotonic_time_ns"],
            })
            previous_tick = tick_index
        with (episode_dir / "transitions.jsonl").open("w", encoding="utf-8") as handle:
            for row in transitions:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

        episode_manifest = {
            "schema_version": 1,
            "episode_id": episode["episode_id"],
            "scenario": episode["scenario"],
            "variant": episode["variant"],
            "split": "train" if episode["variant"] in (0, 1)
                     else "validation" if episode["variant"] == 2 else "test",
            "transitions": len(transitions),
            "source_ticks": len(ticks),
            "rgb_drops": len(drops),
            "destroy_tick": destroy_tick,
            "destroy_events": len(event_ticks),
            "visual_transient_observations": sum(row["visual_transient"] for row in transitions),
            "state_supervision_eligible_observations": sum(
                row["state_supervision_eligible"] for row in transitions),
            "source_session": episode["session"],
            "source_validation_report": episode["report"],
            "source_hashes_sha256": {
                name: sha256(session / name) for name in
                ("manifest.json", "ticks.jsonl", "frames.jsonl", "rgb.jsonl",
                 "rgb_drops.jsonl")
            },
        }
        (episode_dir / "manifest.json").write_text(
            json.dumps(episode_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        episode_manifests.append(episode_manifest)
        source_index.append({
            "episode_id": episode["episode_id"],
            "scenario": episode["scenario"],
            "variant": episode["variant"],
            "session": episode["session"],
            "validation_report": episode["report"],
        })

    splits = {
        "train": [item["episode_id"] for item in episode_manifests if item["split"] == "train"],
        "validation": [item["episode_id"] for item in episode_manifests
                       if item["split"] == "validation"],
        "test": [item["episode_id"] for item in episode_manifests if item["split"] == "test"],
    }
    dataset = {
        "schema_version": 1,
        "dataset_id": "minecraft_controlled_v1",
        "status": "ADAPTER_ENGINEERING_PILOT_READY_NOT_RESEARCH_GRADE",
        "episodes": 12,
        "counterfactual_groups": 4,
        "scenarios": ["break_revisit", "no_attack_revisit", "attack_miss"],
        "action_keys": ACTION_KEYS,
        "split_policy": {
            "unit": "complete camera-trajectory variant",
            "train_variants": [0, 1],
            "validation_variants": [2],
            "test_variants": [3],
            "warning": "all variants share one world and geometry; this is trajectory-held-out engineering evaluation, not environment generalization",
        },
        "transient_policy": {
            "event_window_ticks_inclusive": [0, 12],
            "handling": "retain raw frames, exclude from stable state-obedience loss",
            "reason": "Minecraft render/particle state lags authoritative voxel mutation for several frames",
        },
        "visibility_policy": {
            "in_view_angle_max_deg": 50.0,
            "fully_out_of_view_angle_min_deg": 70.0,
            "ambiguous_band_deg": [50.0, 70.0],
            "handling": "exclude ambiguous boundary frames from in-view/out-of-view causal checks",
        },
        "provenance": {
            "source": "real Minecraft 26.2 integrated-server rendering via isolated Fabric Loom client",
            "authentication": "offline development session; official Launcher parity separately validated",
            "world_reset": "fresh recursive copy of the same read-only baseline before each episode",
            "target_block_pos": [5, -60, 32],
            "redistribution": "not granted; local research artifact",
            "privacy": "no account/token/name/UUID/chat/server fields",
        },
        "known_limitations": [
            "single flat world and one target coordinate",
            "scripted camera trajectories rather than natural human control",
            "derived camera action, not raw mouse delta",
            "no depth, semantic mask, or instance mask",
            "client-observed integrated-server voxel state rather than a server event hook",
            "only four counterfactual groups; insufficient for publication-level claims",
        ],
    }
    (output / "dataset.json").write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "source_index.json").write_text(
        json.dumps(source_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    statistics = {
        "episodes": 12,
        "counterfactual_groups": 4,
        "source_ticks": sum(item["source_ticks"] for item in episode_manifests),
        "rgb_observations": sum(item["transitions"] for item in episode_manifests),
        "rgb_drops": sum(item["rgb_drops"] for item in episode_manifests),
        "destroy_events": sum(item["destroy_events"] for item in episode_manifests),
        "visual_transient_observations": total_transient,
        "state_supervision_eligible_observations": total_eligible,
        "rgb_bytes": total_rgb_bytes,
        "splits": {name: len(values) for name, values in splits.items()},
        "scenario_counts": {
            scenario: sum(item["scenario"] == scenario for item in episode_manifests)
            for scenario in dataset["scenarios"]
        },
    }
    (output / "statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "BUILT", "output": str(output), **statistics},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
