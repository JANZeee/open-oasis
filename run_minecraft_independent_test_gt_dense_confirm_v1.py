"""Collect a dense, scoring-only confirmation of the it00 Test-GT path.

This collection was added only after the original preregistered evaluation
missed its 5-degree pose-matching gate (5.505 degrees) at the default
three-tick RGB cadence.  It changes capture cadence to one tick and nothing
about the model, generated rollouts, metric, or acceptance thresholds.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_independent_test_gt_dense_confirm_v1"
PLAN_PATH = OUTPUT / "plan.json"
GROUP_ID = "it00_dense"
SESSION_NAMESPACE = "independent_test_gt_dense_confirm_v1"
CAMERA_VARIANT = 0
REVISIT_YAW_OFFSET_DEG = -12.0
REVISIT_PITCH_OFFSET_DEG = -4.0
INITIAL_WARMUP_TICKS = 80


def configure_variant(left: bool) -> None:
    global OUTPUT, PLAN_PATH, GROUP_ID, SESSION_NAMESPACE
    global CAMERA_VARIANT, REVISIT_YAW_OFFSET_DEG, REVISIT_PITCH_OFFSET_DEG
    global INITIAL_WARMUP_TICKS
    if left:
        OUTPUT = ROOT / "outputs/minecraft_independent_test_gt_dense_left_confirm_v1"
        PLAN_PATH = OUTPUT / "plan.json"
        GROUP_ID = "it01_dense"
        SESSION_NAMESPACE = "independent_test_gt_dense_left_confirm_v1"
        CAMERA_VARIANT = 3
        REVISIT_YAW_OFFSET_DEG = 12.0
        REVISIT_PITCH_OFFSET_DEG = 4.0
        INITIAL_WARMUP_TICKS = 160


def configure_core() -> None:
    core.OUTPUT = OUTPUT
    core.PLAN_PATH = PLAN_PATH


def initialize() -> dict:
    configure_core()
    if PLAN_PATH.exists():
        return json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    group = {
        "group_id": GROUP_ID,
        "role": "dense_confirmatory_test_gt",
        "arena_variant": 0,
        "target_block_id": "minecraft:dirt",
        "target_block_pos": [5, -59, 32],
        "camera_variant": CAMERA_VARIANT,
        "revisit_yaw_offset_deg": REVISIT_YAW_OFFSET_DEG,
        "revisit_pitch_offset_deg": REVISIT_PITCH_OFFSET_DEG,
        "session_namespace": SESSION_NAMESPACE,
        "rgb_interval_ticks": 1,
        "warmup_ticks": INITIAL_WARMUP_TICKS,
        "status": "PENDING",
    }
    episodes = []
    for scenario in core.SCENARIOS:
        episodes.append({
            "episode_id": f"{GROUP_ID}_{scenario}",
            "scenario": scenario,
            **{key: value for key, value in group.items() if key != "status"},
            "status": "PENDING",
        })
    plan = {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": core.utc_now(),
        "purpose": (
            "post-hoc confirmatory pose-density repair for the original "
            "independent Test-GT evaluation"),
        "independence_contract": {
            "collected_after_model_and_reference_selection": True,
            "allowed_uses": ["confirmatory final visual scoring"],
            "forbidden_uses": [
                "training", "checkpoint or threshold selection",
                "VAE/OASIS encoding for inference input",
                "reference-bank or spatial-memory construction",
            ],
            "post_hoc_limitation": (
                "collected after observing a pose-sampling failure; cannot "
                "replace the original NO_GO"),
            "scope_limit": (
                f"same f02 arena, dirt target and variant-{CAMERA_VARIANT} "
                "camera path; improves measurement density only"),
        },
        "protocol": {
            "minecraft_version": "26.2",
            "world_seed": 20260713,
            "groups": 1,
            "episodes": 3,
            "counterfactual_scenarios": list(core.SCENARIOS),
            "ticks_per_episode": 240,
            "warmup_ticks": INITIAL_WARMUP_TICKS,
            "rgb_interval_ticks": 1,
            "baseline_world": str(core.BASELINE.relative_to(ROOT)),
            "reset_policy": "fresh recursive copy before every episode",
            "automation_scope": (
                "isolated Loom gameDir only; official save is never opened"),
            "group_validation_policy": {
                "stable_mask_fraction_range": [0.001, 0.20],
                "mask_temporal_iou_min": 0.85,
                "stable_revisit_observations_min": 36,
                "rgb_drop_max_per_episode": 0,
                "bbox_min_margin_px": 0,
                "bbox_temporal_exact": False,
            },
        },
        "groups": [group],
        "episodes": episodes,
    }
    core.write_json(PLAN_PATH, plan)
    return plan


def prepare_retry(plan: dict, warmup_ticks: int) -> None:
    group = plan["groups"][0]
    if group["status"] != "FAIL":
        raise RuntimeError("dense retry requires a failed group")
    report_path = ROOT / group["report"]
    previous_warmup = int(group["warmup_ticks"])
    archive = OUTPUT / "failed_attempts" / (
        f"{GROUP_ID}_warmup{previous_warmup}_report.json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(archive)
    shutil.copy2(report_path, archive)
    group.setdefault("attempts", []).append({
        "status": "FAIL",
        "warmup_ticks": previous_warmup,
        "report_archive": str(archive.relative_to(ROOT)),
        "reason": "pre-event horizon/chunk render mismatch",
    })
    for key in ("error", "metrics", "report", "validated_at_utc"):
        group.pop(key, None)
    group["warmup_ticks"] = warmup_ticks
    group["status"] = "PENDING"
    for episode in plan["episodes"]:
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
    plan["protocol"]["warmup_ticks"] = warmup_ticks
    plan.setdefault("retries", []).append({
        "warmup_ticks_before": previous_warmup,
        "warmup_ticks_after": warmup_ticks,
        "thresholds_changed": False,
        "prepared_at_utc": core.utc_now(),
    })
    core.write_json(PLAN_PATH, plan)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--left", action="store_true")
    args = parser.parse_args()
    configure_variant(args.left)
    plan = initialize()
    if args.retry:
        prepare_retry(plan, warmup_ticks=160)
        args.run = True
    if args.run:
        for episode in plan["episodes"]:
            if episode["status"] == "PENDING":
                core.execute_episode(plan, episode)
            elif episode["status"] != "PASS":
                raise RuntimeError(f"cannot resume {episode['episode_id']}")
    elif not args.initialize:
        parser.error("choose --initialize or --run")
    print(json.dumps({
        "status": plan["status"],
        "group_status": dict(Counter(
            row["status"] for row in plan["groups"])),
        "episode_status": dict(Counter(
            row["status"] for row in plan["episodes"])),
        "plan": str(PLAN_PATH.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
