"""Collect two independent fixed-scene Minecraft test-GT trajectories.

This is a deliberately small wrapper around the already validated V2
collection/reset/validation path.  The resulting RGB is scoring-only: it must
not be encoded, injected, used to build a reference bank, or used to select a
checkpoint or threshold.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_independent_test_gt_v1"
PLAN_PATH = OUTPUT / "plan.json"
SESSION_NAMESPACE = "independent_test_gt_v1"
SCENARIOS = core.SCENARIOS


def configure_core() -> None:
    core.OUTPUT = OUTPUT
    core.PLAN_PATH = PLAN_PATH


def locked_groups() -> list[dict]:
    # Both groups retain the calibrated f02 arena/target but use camera paths
    # not previously evaluated as the fixed-f02 large-angle result.  Variant 0
    # turns right; variant 3 turns left and has different timing/away angle.
    return [
        {
            "group_id": "it00",
            "role": "independent_test_gt",
            "arena_variant": 0,
            "target_block_id": "minecraft:dirt",
            "target_block_pos": [5, -59, 32],
            "camera_variant": 0,
            "revisit_yaw_offset_deg": -12.0,
            "revisit_pitch_offset_deg": -4.0,
            "session_namespace": SESSION_NAMESPACE,
            "status": "PENDING",
        },
        {
            "group_id": "it01",
            "role": "independent_test_gt",
            "arena_variant": 0,
            "target_block_id": "minecraft:dirt",
            "target_block_pos": [5, -59, 32],
            "camera_variant": 3,
            "revisit_yaw_offset_deg": 12.0,
            "revisit_pitch_offset_deg": 4.0,
            "session_namespace": SESSION_NAMESPACE,
            "status": "PENDING",
        },
    ]


def validate_design(groups: list[dict]) -> None:
    if [row["group_id"] for row in groups] != ["it00", "it01"]:
        raise RuntimeError("independent Test GT group identities changed")
    if {row["role"] for row in groups} != {"independent_test_gt"}:
        raise RuntimeError("Test GT role changed")
    if {row["camera_variant"] for row in groups} != {0, 3}:
        raise RuntimeError("locked unseen camera paths changed")
    if any(row["session_namespace"] != SESSION_NAMESPACE for row in groups):
        raise RuntimeError("Test GT session namespace changed")
    if any(row["target_block_pos"] != [5, -59, 32] for row in groups):
        raise RuntimeError("fixed-scene target changed")


def initialize() -> dict:
    configure_core()
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        validate_design(plan["groups"])
        return plan

    groups = locked_groups()
    validate_design(groups)
    episodes = []
    for group in groups:
        for scenario in SCENARIOS:
            episodes.append({
                "episode_id": f"{group['group_id']}_{scenario}",
                "scenario": scenario,
                **{
                    key: value for key, value in group.items()
                    if key != "status"
                },
                "status": "PENDING",
            })
    plan = {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": core.utc_now(),
        "purpose": (
            "independent scoring-only Minecraft RGB for fixed-f02 unseen "
            "per-scene camera trajectories"),
        "independence_contract": {
            "collected_after_model_and_reference_selection": True,
            "allowed_uses": [
                "final visual scoring",
                "locked metric implementation validation",
            ],
            "forbidden_uses": [
                "training",
                "checkpoint or threshold selection",
                "VAE/OASIS encoding for inference input",
                "reference-bank or spatial-memory construction",
            ],
            "scope_limit": (
                "same f02 arena and target; tests trajectory/render "
                "independence, not scene or material generalization"),
        },
        "protocol": {
            "minecraft_version": "26.2",
            "world_seed": 20260713,
            "groups": 2,
            "episodes": 6,
            "counterfactual_scenarios": list(SCENARIOS),
            "ticks_per_episode": 240,
            "warmup_ticks": 40,
            "rgb_interval_ticks": 3,
            "baseline_world": str(core.BASELINE.relative_to(ROOT)),
            "reset_policy": "fresh recursive copy before every episode",
            "automation_scope": (
                "isolated Loom gameDir only; official save is never opened"),
            "group_validation_policy": {
                "stable_mask_fraction_range": [0.001, 0.20],
                "mask_temporal_iou_min": 0.85,
                "stable_revisit_observations_min": 12,
                "rgb_drop_max_per_episode": 0,
                "bbox_min_margin_px": 0,
                "bbox_temporal_exact": False,
            },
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
        "episode_status": dict(Counter(
            row["status"] for row in plan["episodes"])),
        "plan": str(PLAN_PATH.relative_to(ROOT)),
    }


def prepare_failed_group_retry(plan: dict, group_id: str,
                               warmup_ticks: int) -> None:
    if warmup_ticks < 40 or warmup_ticks > 160:
        raise ValueError("retry warmup_ticks must be in [40, 160]")
    matches = [row for row in plan["groups"] if row["group_id"] == group_id]
    if len(matches) != 1 or matches[0]["status"] != "FAIL":
        raise RuntimeError("retry requires exactly one failed Test-GT group")
    group = matches[0]
    report_path = ROOT / group["report"]
    archive = OUTPUT / "failed_attempts" / (
        f"{group_id}_warmup{int(group.get('warmup_ticks', 40))}_report.json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(archive)
    shutil.copy2(report_path, archive)
    group.setdefault("attempts", []).append({
        "status": "FAIL",
        "warmup_ticks": int(group.get("warmup_ticks", 40)),
        "report_archive": str(archive.relative_to(ROOT)),
        "reason": "pre-event horizon/chunk render mismatch at tick 12",
    })
    for key in ("error", "metrics", "report", "validated_at_utc"):
        group.pop(key, None)
    group["warmup_ticks"] = warmup_ticks
    group["status"] = "PENDING"
    for episode in [
            row for row in plan["episodes"] if row["group_id"] == group_id]:
        episode.setdefault("attempts", []).append({
            key: episode.get(key) for key in (
                "status", "session", "report", "started_at_utc",
                "completed_at_utc", "gradle_exit_code", "metrics")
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
        "warmup_ticks_before": 40,
        "warmup_ticks_after": warmup_ticks,
        "thresholds_changed": False,
        "prepared_at_utc": core.utc_now(),
    })
    core.write_json(PLAN_PATH, plan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--run-count", type=int)
    parser.add_argument("--group-id", choices=("it00", "it01"))
    parser.add_argument("--retry-failed-group", choices=("it00", "it01"))
    parser.add_argument("--retry-warmup-ticks", type=int, default=80)
    args = parser.parse_args()
    plan = initialize()
    if args.retry_failed_group:
        prepare_failed_group_retry(
            plan, args.retry_failed_group, args.retry_warmup_ticks)
        args.group_id = args.retry_failed_group
    if args.group_id:
        for episode in [
                row for row in plan["episodes"]
                if row["group_id"] == args.group_id]:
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
