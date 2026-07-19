"""Fail-closed 96-episode balanced-factorial Minecraft collection."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_collection_v3"
PLAN_PATH = OUTPUT / "plan.json"
SCENARIOS = core.SCENARIOS
BLOCK_IDS = core.BLOCK_IDS
TARGETS = core.TARGETS
YAW_OFFSETS = core.REVISIT_YAW_OFFSETS
PITCH_OFFSETS = core.REVISIT_PITCH_OFFSETS
REPLICATES = (0, 1)


def configure_core() -> None:
    # Reuse the already validated fail-closed execution/reset/validation path;
    # only the immutable plan and output namespace differ from v2.
    core.OUTPUT = OUTPUT
    core.PLAN_PATH = PLAN_PATH


def design_rows() -> list[dict]:
    rows = []
    index = 0
    for arena_variant, target in enumerate(TARGETS):
        for block_index, block_id in enumerate(BLOCK_IDS):
            for replicate in REPLICATES:
                camera_variant = (
                    arena_variant + block_index + 2 * replicate) % 4
                yaw_index = (arena_variant + block_index + replicate) % 4
                pitch_index = (2 * arena_variant + block_index + replicate) % 4
                # Eight groups (two per material) are locked before collection
                # as the new formal holdout.  The remaining 24 form the train
                # pool and can support inner-fold model selection.
                split_role = (
                    "formal_holdout"
                    if replicate == 1 and (arena_variant + block_index) % 2 == 0
                    else "train_pool")
                rows.append({
                    "group_id": f"f{index:02d}",
                    "arena_variant": arena_variant,
                    "replicate": replicate,
                    "split_role": split_role,
                    "target_block_id": block_id,
                    "target_block_pos": list(target),
                    "camera_variant": camera_variant,
                    "revisit_yaw_offset_deg": YAW_OFFSETS[yaw_index],
                    "revisit_pitch_offset_deg": PITCH_OFFSETS[pitch_index],
                    "status": "PENDING",
                })
                index += 1
    validate_design(rows)
    return rows


def validate_design(rows: list[dict]) -> None:
    if len(rows) != 32 or len({row["group_id"] for row in rows}) != 32:
        raise AssertionError("v3 design must contain 32 unique groups")
    if Counter(row["target_block_id"] for row in rows) != Counter(
            {block_id: 8 for block_id in BLOCK_IDS}):
        raise AssertionError("each target material must occur exactly eight times")
    if Counter(row["split_role"] for row in rows) != Counter(
            {"train_pool": 24, "formal_holdout": 8}):
        raise AssertionError("v3 split must be locked at 24 train / 8 holdout")
    for block_id in BLOCK_IDS:
        material = [row for row in rows if row["target_block_id"] == block_id]
        for key, expected_values in (
            ("arena_variant", set(range(4))),
            ("camera_variant", set(range(4))),
            ("revisit_yaw_offset_deg", set(YAW_OFFSETS)),
            ("revisit_pitch_offset_deg", set(PITCH_OFFSETS)),
        ):
            if {row[key] for row in material} != expected_values:
                raise AssertionError(f"material-factor coverage failed: {block_id} {key}")
        if Counter(row["camera_variant"] for row in material) != Counter(
                {value: 2 for value in range(4)}):
            raise AssertionError(f"camera balance failed: {block_id}")
    holdout = [row for row in rows if row["split_role"] == "formal_holdout"]
    if Counter(row["target_block_id"] for row in holdout) != Counter(
            {block_id: 2 for block_id in BLOCK_IDS}):
        raise AssertionError("formal holdout must contain two groups per material")


def initialize() -> dict:
    configure_core()
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        validate_design(plan["groups"])
        return plan
    groups = design_rows()
    episodes = []
    for group in groups:
        for scenario in SCENARIOS:
            episodes.append({
                "episode_id": f"{group['group_id']}_{scenario}",
                "group_id": group["group_id"],
                "scenario": scenario,
                **{
                    key: group[key]
                    for key in (
                        "camera_variant", "arena_variant", "replicate",
                        "split_role", "target_block_id", "target_block_pos",
                        "revisit_yaw_offset_deg", "revisit_pitch_offset_deg")
                },
                "status": "PENDING",
            })
    plan = {
        "schema_version": 3,
        "status": "IN_PROGRESS",
        "created_at_utc": core.utc_now(),
        "purpose": (
            "balanced-factorial real-engine counterfactual batch after v4.1 "
            "formal generalization failure"),
        "protocol": {
            "minecraft_version": "26.2",
            "world_seed": 20260713,
            "groups": 32,
            "episodes": 96,
            "replicates_per_arena_material": 2,
            "target_blocks": list(BLOCK_IDS),
            "target_positions": [list(value) for value in TARGETS],
            "camera_variants": list(range(4)),
            "revisit_yaw_offsets_deg": list(YAW_OFFSETS),
            "revisit_pitch_offsets_deg": list(PITCH_OFFSETS),
            "counterfactual_scenarios": list(SCENARIOS),
            "split_policy": (
                "locked before collection: 24 train_pool / 8 formal_holdout; "
                "holdout has two groups per material"),
            "factor_policy": (
                "material is crossed with every arena, camera, yaw and pitch; "
                "camera is exactly balanced within each material"),
            "ticks_per_episode": 240,
            "warmup_ticks": 40,
            "rgb_interval_ticks": 3,
            "baseline_world": str(core.BASELINE.relative_to(ROOT)),
            "reset_policy": "fresh recursive copy before every episode",
            "automation_scope": (
                "isolated Loom gameDir only; official save is never opened"),
        },
        "groups": groups,
        "episodes": episodes,
    }
    core.write_json(PLAN_PATH, plan)
    return plan


def summary(plan: dict) -> dict:
    return {
        "status": plan["status"],
        "groups": len(plan["groups"]),
        "episodes": len(plan["episodes"]),
        "group_status": dict(Counter(row["status"] for row in plan["groups"])),
        "episode_status": dict(Counter(row["status"] for row in plan["episodes"])),
        "split_groups": dict(Counter(row["split_role"] for row in plan["groups"])),
        "plan": str(PLAN_PATH.relative_to(ROOT)),
    }


def prepare_failed_group_retry(plan: dict, group_id: str,
                               warmup_ticks: int) -> None:
    if warmup_ticks < 40 or warmup_ticks > 200:
        raise ValueError("retry warmup_ticks must be in [40, 200]")
    matches = [row for row in plan["groups"] if row["group_id"] == group_id]
    if len(matches) != 1 or matches[0]["status"] != "FAIL":
        raise RuntimeError("retry requires exactly one failed group")
    group = matches[0]
    stamp = core.utc_now().replace(":", "").replace("+", "_")
    archive = OUTPUT / "failed_attempts" / f"{group_id}_{stamp}"
    archive.mkdir(parents=True, exist_ok=False)
    report_path = ROOT / group["report"]
    if report_path.exists():
        shutil.copy2(report_path, archive / "group_report.json")
    group.setdefault("attempts", []).append({
        "status": "FAIL",
        "warmup_ticks": 40,
        "report_archive": str((archive / "group_report.json").relative_to(ROOT)),
        "error": group.get("error"),
        "validated_at_utc": group.get("validated_at_utc"),
    })
    for key in ("error", "metrics", "validated_at_utc"):
        group.pop(key, None)
    group["status"] = "PENDING"
    for episode in [
            row for row in plan["episodes"] if row["group_id"] == group_id]:
        episode.setdefault("attempts", []).append({
            "status": episode["status"],
            "warmup_ticks": int(episode.get("warmup_ticks", 40)),
            "session": episode.get("session"),
            "report": episode.get("report"),
            "started_at_utc": episode.get("started_at_utc"),
            "completed_at_utc": episode.get("completed_at_utc"),
        })
        for key in (
                "session", "report", "started_at_utc", "completed_at_utc",
                "gradle_exit_code", "metrics", "error"):
            episode.pop(key, None)
        episode["warmup_ticks"] = warmup_ticks
        episode["status"] = "PENDING"
    plan["status"] = "IN_PROGRESS"
    plan.setdefault("retries", []).append({
        "group_id": group_id,
        "reason": (
            "pre-event left-edge startup rendering mismatch disappeared by tick 24"),
        "policy_change": f"warmup_ticks 40 -> {warmup_ticks}; thresholds unchanged",
        "prepared_at_utc": core.utc_now(),
        "archive": str(archive.relative_to(ROOT)),
    })
    core.write_json(PLAN_PATH, plan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--run-count", type=int)
    parser.add_argument("--group-id")
    parser.add_argument("--retry-failed-group")
    parser.add_argument("--retry-warmup-ticks", type=int, default=80)
    args = parser.parse_args()
    plan = initialize()
    if args.retry_failed_group:
        prepare_failed_group_retry(
            plan, args.retry_failed_group, args.retry_warmup_ticks)
        args.group_id = args.retry_failed_group
    if args.group_id:
        group_episodes = [
            row for row in plan["episodes"] if row["group_id"] == args.group_id]
        if len(group_episodes) != len(SCENARIOS):
            raise KeyError(args.group_id)
        for episode in group_episodes:
            if episode["status"] == "PENDING":
                core.execute_episode(plan, episode)
            elif episode["status"] != "PASS":
                raise RuntimeError(f"cannot resume {episode['episode_id']}")
    elif args.run_count is not None:
        if args.run_count <= 0:
            raise ValueError("--run-count must be positive")
        core.run_pending(plan, args.run_count)
    elif args.next:
        core.run_pending(plan, 1)
    elif not args.initialize:
        parser.error("choose --initialize, --next, --run-count or --group-id")
    print(json.dumps(summary(plan), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
