"""Build the 48-episode real-Minecraft controlled Adapter batch."""
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops

from build_minecraft_pilot_dataset import (
    ACTION_KEYS,
    aggregate_actions,
    jsonl,
    sha256,
    target_view_angle,
)


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def changed_indices(left: Path, right: Path, threshold: int = 16) -> tuple[set[int], tuple[int, int]]:
    with Image.open(left) as a, Image.open(right) as b:
        if a.size != b.size:
            raise ValueError(f"paired RGB size mismatch: {left} vs {right}")
        difference = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        changed = {
            index
            for index, pixel in enumerate(difference.get_flattened_data())
            if max(pixel) > threshold
        }
        return changed, difference.size


def build_group_mask(
    group: dict,
    episodes: dict[str, dict],
    group_report: dict,
    output: Path,
) -> dict:
    sources = {}
    for scenario in ("break_revisit", "no_attack_revisit"):
        directory = ROOT / episodes[scenario]["session"]
        rows = jsonl(directory / "rgb.jsonl")
        sources[scenario] = (
            directory,
            {row["latest_tick_index"]: row for row in rows},
        )
    stable_ticks = group_report["metrics"]["stable_revisit_ticks"]
    votes: Counter[int] = Counter()
    image_size = None
    for tick in stable_ticks:
        break_dir, break_rows = sources["break_revisit"]
        no_dir, no_rows = sources["no_attack_revisit"]
        changed, current_size = changed_indices(
            break_dir / break_rows[tick]["path"], no_dir / no_rows[tick]["path"]
        )
        if image_size is not None and image_size != current_size:
            raise ValueError(f"inconsistent RGB size in {group['group_id']}")
        image_size = current_size
        votes.update(changed)
    if image_size is None:
        raise ValueError(f"no stable paired observations for {group['group_id']}")
    required_votes = math.ceil(len(stable_ticks) / 2)
    majority = {index for index, count in votes.items() if count >= required_votes}
    width, height = image_size
    mask = Image.new("L", image_size)
    mask.putdata(
        [255 if index in majority else 0 for index in range(width * height)]
    )
    group_dir = output / "groups" / group["group_id"]
    group_dir.mkdir(parents=True, exist_ok=True)
    mask_path = group_dir / "counterfactual_target_mask.png"
    mask.save(mask_path, format="PNG", optimize=False)
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError(f"empty counterfactual mask for {group['group_id']}")
    metadata = {
        "schema_version": 2,
        **{key: value for key, value in group.items() if key not in {"metrics", "report"}},
        "mask_path": "counterfactual_target_mask.png",
        "mask_sha256": sha256(mask_path),
        "mask_semantics": (
            "majority high-amplitude RGB difference between paired destroyed and intact "
            "stable-revisit frames; not a native semantic or instance mask"
        ),
        "difference_threshold_max_channel": 16,
        "majority_votes_required": required_votes,
        "source_stable_ticks": stable_ticks,
        "mask_bbox_xyxy": list(bbox),
        "mask_pixels": len(majority),
        "mask_fraction": len(majority) / (width * height),
        "source_group_report": group["report"],
    }
    write_json(group_dir / "manifest.json", metadata)
    return metadata


def visibility_class(angle: float | None) -> str:
    if angle is None:
        return "unknown"
    if angle <= 50.0:
        return "confidently_in_view"
    if angle >= 70.0:
        return "confidently_out_of_view"
    return "ambiguous_boundary"


def protocol_phase(tick: int, angle: float | None, phase: dict) -> str:
    if tick < phase["destroy_tick"]:
        return "pre_event"
    if tick >= phase["stable_revisit_start_tick"] and angle is not None and angle <= 50.0:
        return "stable_revisit"
    if angle is not None and angle >= 70.0:
        return "fully_out_of_view"
    if tick < phase["first_fully_out_tick"]:
        return "event_to_exit_transient"
    if tick < phase["stable_revisit_start_tick"]:
        return "return_transition"
    return "ambiguous_transition"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("outputs/minecraft_collection_v2/plan.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("datasets/minecraft_controlled_v2")
    )
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("status") != "PASS":
        raise ValueError("collection v2 plan must be PASS")
    expected_sizes = {2: (48, 16), 3: (96, 32)}
    schema_version = int(plan.get("schema_version", 0))
    if schema_version not in expected_sizes:
        raise ValueError(f"unsupported controlled collection schema: {schema_version}")
    expected_episodes, expected_groups = expected_sizes[schema_version]
    if (len(plan.get("episodes", [])) != expected_episodes
            or len(plan.get("groups", [])) != expected_groups):
        raise ValueError(
            f"expected exactly {expected_episodes} episodes and "
            f"{expected_groups} groups")
    if any(item["status"] != "PASS" for item in plan["episodes"] + plan["groups"]):
        raise ValueError("all source episodes and counterfactual groups must pass")
    output.mkdir(parents=True)

    episodes_by_group: dict[str, dict[str, dict]] = {}
    for episode in plan["episodes"]:
        episodes_by_group.setdefault(episode["group_id"], {})[
            episode["scenario"]
        ] = episode

    group_masks = {}
    group_reports = {}
    for group in plan["groups"]:
        report = json.loads((ROOT / group["report"]).read_text(encoding="utf-8"))
        if report["status"] != "PASS":
            raise ValueError(f"group report is not PASS: {group['group_id']}")
        group_reports[group["group_id"]] = report
        group_masks[group["group_id"]] = build_group_mask(
            group, episodes_by_group[group["group_id"]], report, output
        )

    episode_manifests = []
    source_index = []
    total_rgb_bytes = 0
    total_eligible = 0
    total_break_transient = 0
    for episode in plan["episodes"]:
        session = ROOT / episode["session"]
        source_manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
        ticks = jsonl(session / "ticks.jsonl")
        frames = jsonl(session / "frames.jsonl")
        rgb = jsonl(session / "rgb.jsonl")
        drops = jsonl(session / "rgb_drops.jsonl")
        report = json.loads((ROOT / episode["report"]).read_text(encoding="utf-8"))
        if report["status"] != "PASS" or drops:
            raise ValueError(f"source failed or has RGB drops: {episode['episode_id']}")
        group_report = group_reports[episode["group_id"]]
        group_mask = group_masks[episode["group_id"]]
        phase_policy = group_report["phase_policy"]
        stable_ticks = set(group_report["metrics"]["stable_revisit_ticks"])

        split = episode.get("split_role")
        if split is None:
            split = (
                "train"
                if episode["arena_variant"] in (0, 1)
                else "validation"
                if episode["arena_variant"] == 2
                else "test")
        episode_dir = output / "episodes" / episode["episode_id"]
        rgb_dir = episode_dir / "rgb"
        rgb_dir.mkdir(parents=True)
        transitions = []
        previous_tick = -1
        for index, rgb_row in enumerate(rgb):
            tick_index = rgb_row["latest_tick_index"]
            tick = ticks[tick_index]
            source_frame = frames[rgb_row["source_frame_index"]]
            action_rows = ticks[previous_tick + 1 : tick_index + 1]
            events = [
                event
                for action_row in action_rows
                for event in action_row["tracked_voxel"]["events"]
            ]
            image_name = f"frame_{index:06d}.png"
            destination = rgb_dir / image_name
            shutil.copy2(session / rgb_row["path"], destination)
            total_rgb_bytes += destination.stat().st_size
            angle = target_view_angle(tick)
            phase = protocol_phase(tick_index, angle, phase_policy)
            eligible = tick_index in stable_ticks and phase == "stable_revisit"
            break_transient = (
                episode["scenario"] == "break_revisit"
                and phase_policy["destroy_tick"] <= tick_index
                < phase_policy["stable_revisit_start_tick"]
            )
            total_eligible += int(eligible)
            total_break_transient += int(break_transient)
            transitions.append(
                {
                    "schema_version": 2,
                    "index": index,
                    "episode_id": episode["episode_id"],
                    "group_id": episode["group_id"],
                    "scenario": episode["scenario"],
                    "split": split,
                    "arena_variant": episode["arena_variant"],
                    "camera_variant": episode["camera_variant"],
                    "target_block_id_expected": episode["target_block_id"],
                    "target_block_pos": episode["target_block_pos"],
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
                    "target_state_class": (
                        "destroyed"
                        if tick["tracked_voxel"]["block_id"] == "minecraft:air"
                        else "intact"
                    ),
                    "events_since_previous_observation": events,
                    "target_view_angle_deg": angle,
                    "target_visibility_class": visibility_class(angle),
                    "counterfactual_protocol_phase": phase,
                    "break_visual_transient": break_transient,
                    "state_supervision_eligible": eligible,
                    "counterfactual_target_mask_path": (
                        f"../../groups/{episode['group_id']}/counterfactual_target_mask.png"
                        if eligible
                        else None
                    ),
                    "counterfactual_target_mask_sha256": (
                        group_mask["mask_sha256"] if eligible else None
                    ),
                    "observation_monotonic_time_ns": source_frame["monotonic_time_ns"],
                }
            )
            previous_tick = tick_index
        with (episode_dir / "transitions.jsonl").open("w", encoding="utf-8") as handle:
            for row in transitions:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )

        episode_manifest = {
            "schema_version": 2,
            "episode_id": episode["episode_id"],
            "group_id": episode["group_id"],
            "scenario": episode["scenario"],
            "split": split,
            "arena_variant": episode["arena_variant"],
            "camera_variant": episode["camera_variant"],
            "target_block_id": episode["target_block_id"],
            "target_block_pos": episode["target_block_pos"],
            "revisit_yaw_offset_deg": episode["revisit_yaw_offset_deg"],
            "revisit_pitch_offset_deg": episode["revisit_pitch_offset_deg"],
            "transitions": len(transitions),
            "source_ticks": len(ticks),
            "rgb_drops": len(drops),
            "destroy_events": sum(
                len(row["tracked_voxel"]["events"]) for row in ticks
            ),
            "break_visual_transient_observations": sum(
                row["break_visual_transient"] for row in transitions
            ),
            "state_supervision_eligible_observations": sum(
                row["state_supervision_eligible"] for row in transitions
            ),
            "source_session": episode["session"],
            "source_validation_report": episode["report"],
            "source_group_validation_report": next(
                group["report"]
                for group in plan["groups"]
                if group["group_id"] == episode["group_id"]
            ),
            "source_manifest_identity": {
                "controlled_group_id": source_manifest["controlled_group_id"],
                "controlled_arena_variant": source_manifest["controlled_arena_variant"],
                "controlled_target_block_id": source_manifest[
                    "controlled_target_block_id"
                ],
                "controlled_target_block_pos": source_manifest[
                    "controlled_target_block_pos"
                ],
            },
            "source_hashes_sha256": {
                name: sha256(session / name)
                for name in (
                    "manifest.json",
                    "ticks.jsonl",
                    "frames.jsonl",
                    "rgb.jsonl",
                    "rgb_drops.jsonl",
                )
            },
        }
        write_json(episode_dir / "manifest.json", episode_manifest)
        episode_manifests.append(episode_manifest)
        source_index.append(
            {
                "episode_id": episode["episode_id"],
                "group_id": episode["group_id"],
                "scenario": episode["scenario"],
                "session": episode["session"],
                "episode_validation_report": episode["report"],
                "group_validation_report": episode_manifest[
                    "source_group_validation_report"
                ],
            }
        )

    split_names = sorted({item["split"] for item in episode_manifests})
    splits = {
        name: [
            item["episode_id"] for item in episode_manifests if item["split"] == name
        ]
        for name in split_names
    }
    split_policy = (
        {
            "unit": "complete counterfactual group",
            "train_pool_groups": 24,
            "formal_holdout_groups": 8,
            "lock_time": "before collection and before any v3 model training",
            "balance": "two formal holdout groups per material",
            "warning": (
                "all arenas share one flat world seed and scripted protocol; "
                "this is controlled compositional, not natural-world, generalization"),
        }
        if schema_version == 3 else
        {
            "unit": "complete counterfactual group",
            "train_arena_variants": [0, 1],
            "validation_arena_variants": [2],
            "test_arena_variants": [3],
            "warning": (
                "layout/position held out, but all arenas share one flat world seed and "
                "scripted protocol; this is not natural-environment generalization"),
        })
    dataset = {
        "schema_version": schema_version,
        "dataset_id": f"minecraft_controlled_v{schema_version}",
        "status": "ADAPTER_ENGINEERING_BATCH_READY_NOT_RESEARCH_GRADE",
        "episodes": len(episode_manifests),
        "counterfactual_groups": len(plan["groups"]),
        "scenarios": list(SCENARIOS),
        "target_block_ids": sorted({item["target_block_id"] for item in plan["episodes"]}),
        "action_keys": ACTION_KEYS,
        "split_policy": split_policy,
        "state_supervision_policy": {
            "eligible_phase": "stable_revisit only",
            "reason": (
                "Minecraft destruction particles persist beyond a fixed short tick window; "
                "training uses the clean post-exit revisit state"
            ),
            "all_other_phases": "retained as raw observations but excluded from stable state loss",
        },
        "mask_policy": {
            "type": "counterfactual target-change mask",
            "derivation": (
                "majority of max-channel RGB differences >16 across paired destroyed/intact "
                "stable-revisit frames"
            ),
            "warning": "not a Minecraft-native semantic or instance mask",
        },
        "visibility_policy": {
            "confidently_in_view_angle_max_deg": 50.0,
            "confidently_out_of_view_angle_min_deg": 70.0,
            "ambiguous_band_deg": [50.0, 70.0],
        },
        "provenance": {
            "source": (
                "real Minecraft Java 26.2 integrated-server rendering via isolated Fabric Loom client"
            ),
            "authentication": "offline development session; official Launcher parity separately validated",
            "world_seed": 20260713,
            "world_seed_policy": "fixed because flat-world seed changes do not add visible geometry",
            "world_reset": "fresh recursive copy of read-only baseline before every episode",
            "official_save_touched": False,
            "redistribution": "not granted; local research artifact",
            "privacy": "no account/token/name/UUID/chat/server fields",
        },
        "known_limitations": [
            "single fixed flat-world seed with four scripted arena layouts",
            "scripted trajectories rather than natural human control",
            "derived camera action, not raw mouse delta",
            "no depth buffer",
            "counterfactual RGB mask rather than native semantic or instance mask",
            "client-observed integrated-server voxel state rather than a server event hook",
            f"four target block classes and {len(plan['groups'])} controlled groups; "
            "insufficient for publication-level claims",
            "stable supervision focuses on post-revisit states and does not teach persistent partial damage",
            "mask centers cover the central 30.5% of image width and 19.9% of image height, not full-frame spatial generalization",
        ],
    }
    write_json(output / "dataset.json", dataset)
    write_json(output / "splits.json", splits)
    write_json(output / "source_index.json", source_index)
    statistics = {
        "episodes": len(episode_manifests),
        "counterfactual_groups": len(plan["groups"]),
        "source_ticks": sum(item["source_ticks"] for item in episode_manifests),
        "rgb_observations": sum(item["transitions"] for item in episode_manifests),
        "rgb_drops": sum(item["rgb_drops"] for item in episode_manifests),
        "destroy_events": sum(item["destroy_events"] for item in episode_manifests),
        "break_visual_transient_observations": total_break_transient,
        "state_supervision_eligible_observations": total_eligible,
        "counterfactual_masks": len(group_masks),
        "rgb_bytes": total_rgb_bytes,
        "splits": {name: len(values) for name, values in splits.items()},
        "scenario_counts": {
            scenario: sum(item["scenario"] == scenario for item in episode_manifests)
            for scenario in SCENARIOS
        },
        "arena_counts": {
            str(arena): sum(item["arena_variant"] == arena for item in episode_manifests)
            for arena in range(4)
        },
        "block_counts": {
            block_id: sum(item["target_block_id"] == block_id for item in episode_manifests)
            for block_id in dataset["target_block_ids"]
        },
    }
    write_json(output / "statistics.json", statistics)
    print(
        json.dumps(
            {"status": "BUILT", "output": str(output), **statistics},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
