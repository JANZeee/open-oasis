"""Locked v7 Train/Dev collection using the accepted Stage-3A contract."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import run_minecraft_collection_v7_stage2 as capture


ROOT = Path(__file__).resolve().parent
SPLIT_PATH = ROOT / "research/phase1_multiscene_split_v1.json"
PROTOCOL_ID = capture.PROTOCOL_ID
TARGET = [8, -59, 16]
LAYOUT_TO_ARENA = {
    "open": 0,
    "stripe": 1,
    "side_pillars": 2,
    "low_wall": 3,
}
ROLE_CONFIGS = {
    "train": {
        "output": "outputs/minecraft_collection_v7_stage3_train",
        "stage": "3A",
        "namespace": "v7_stage3_train",
        "seed_base": 2026072500,
        "scene_ids": [
            "v7_t01", "v7_t02", "v7_t03", "v7_t04", "v7_t05",
        ],
        "material_counts": {
            "minecraft:dirt": 1,
            "minecraft:stone": 2,
            "minecraft:oak_log": 2,
        },
        "scope": (
            "remaining five locked Train scenes only; no Dev/Test/training"
        ),
        "scene_status": "PASS_V7_TRAIN_SCENE_CAPTURE",
        "final_status": "PASS_STAGE3A_V7_TRAIN_COLLECTION",
        "claim_boundary": (
            "collection-contract evidence only; no Visual Coupler training or "
            "cross-scene OASIS result"
        ),
    },
    "dev": {
        "output": "outputs/minecraft_collection_v7_stage4_dev",
        "stage": "4A",
        "namespace": "v7_stage4_dev",
        "seed_base": 2026072600,
        "scene_ids": ["v7_d00", "v7_d01", "v7_d02"],
        "material_counts": {
            "minecraft:dirt": 1,
            "minecraft:stone": 1,
            "minecraft:oak_log": 1,
        },
        "scope": (
            "three locked Dev scenes only; collection/structural validation; "
            "no optimizer update or Test access"
        ),
        "scene_status": "PASS_V7_DEV_SCENE_CAPTURE",
        "final_status": "PASS_STAGE4A_V7_DEV_COLLECTION",
        "claim_boundary": (
            "Dev checkpoint-selection data only; no optimizer update and no "
            "sealed-Test result"
        ),
    },
}
COLLECTION_ROLE = "train"
ROLE_CONFIG = ROLE_CONFIGS[COLLECTION_ROLE]
OUTPUT = ROOT / ROLE_CONFIG["output"]
PLAN_PATH = OUTPUT / "plan.json"
SESSION_NAMESPACE = ROLE_CONFIG["namespace"]


def configure_role(role: str) -> None:
    global COLLECTION_ROLE, ROLE_CONFIG, OUTPUT, PLAN_PATH, SESSION_NAMESPACE
    COLLECTION_ROLE = role
    ROLE_CONFIG = ROLE_CONFIGS[role]
    OUTPUT = ROOT / ROLE_CONFIG["output"]
    PLAN_PATH = OUTPUT / "plan.json"
    SESSION_NAMESPACE = ROLE_CONFIG["namespace"]


def locked_scenes() -> list[dict]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if split.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("locked split protocol changed")
    scenes = [
        row for row in split["scenes"]
        if row["split"] == COLLECTION_ROLE
    ]
    if COLLECTION_ROLE == "train":
        scenes = [row for row in scenes if row["scene_id"] != "v7_t00"]
    if [row["scene_id"] for row in scenes] != ROLE_CONFIG["scene_ids"]:
        raise RuntimeError(f"locked {COLLECTION_ROLE} scene IDs changed")
    if Counter(row["material"] for row in scenes) != Counter(
            ROLE_CONFIG["material_counts"]):
        raise RuntimeError(
            f"locked {COLLECTION_ROLE} material balance changed")
    return scenes


def scene_hashes(scene: dict) -> tuple[str, str]:
    seed = ROLE_CONFIG["seed_base"] + int(scene["scene_id"][-2:])
    blueprint = {
        "generator": "ScenarioRunner.applyV7Arena.v1",
        "layout_class": scene["layout"],
        "scene_seed_parity": seed % 2,
        "target_cell": "<TARGET>",
    }
    blueprint_sha256 = capture.canonical_sha256(blueprint)
    contract = {
        "protocol_id": PROTOCOL_ID,
        **scene,
        "target_block_pos": TARGET,
        "scene_seed": seed,
        "blueprint_sha256": blueprint_sha256,
    }
    return blueprint_sha256, capture.canonical_sha256(contract)


def make_episode(
        scene: dict, *, direction: str, scenario: str,
        calibration: bool = False) -> dict:
    scene_id = scene["scene_id"]
    blueprint_sha256, contract_sha256 = scene_hashes(scene)
    return {
        "episode_id": (
            f"{scene_id}_destroyed_calibration" if calibration
            else f"{scene_id}_{direction}_{scenario}"
        ),
        "scene_id": scene_id,
        "group_id": scene_id,
        "split": COLLECTION_ROLE,
        "scenario": "destroyed_calibration" if calibration else scenario,
        "trajectory_direction": "calibration" if calibration else direction,
        "target_block_id": scene["material"],
        "target_block_pos": TARGET,
        "arena_variant": LAYOUT_TO_ARENA[scene["layout"]],
        "layout_variant": int(scene_id[-2:]),
        "layout_class": scene["layout"],
        "scene_seed": ROLE_CONFIG["seed_base"] + int(scene_id[-2:]),
        "blueprint_sha256": blueprint_sha256,
        "scene_contract_sha256": contract_sha256,
        "target_eye_distance": scene["distance_m"],
        "target_lateral_offset_m": scene["target_lateral_offset_m"],
        "revisit_yaw_offset_deg": (
            0.0 if calibration else (12.0 if direction == "right" else -12.0)
        ),
        "revisit_pitch_offset_deg": 0.0 if calibration else 4.0,
        "session_namespace": SESSION_NAMESPACE,
        "warmup_ticks": 80,
        "max_ticks": 60 if calibration else 320,
        "rgb_interval_ticks": 2,
        "status": "PENDING",
    }


def expected_plan() -> dict:
    scenes = []
    episodes = []
    for scene in locked_scenes():
        row = {
            **scene,
            "status": "PENDING",
            "report": None,
        }
        scenes.append(row)
        episodes.extend(
            make_episode(scene, direction=direction, scenario=scenario)
            for direction in capture.DIRECTIONS
            for scenario in capture.SCENARIOS
        )
        episodes.append(make_episode(
            scene,
            direction="calibration",
            scenario="destroyed_calibration",
            calibration=True,
        ))
    return {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": capture.utc_now(),
        "protocol_id": PROTOCOL_ID,
        "stage": ROLE_CONFIG["stage"],
        "scope": ROLE_CONFIG["scope"],
        "source_split": str(SPLIT_PATH.relative_to(ROOT)),
        "capture_contract": {
            "directions": list(capture.DIRECTIONS),
            "scenarios_per_direction": list(capture.SCENARIOS),
            "evaluation_ticks": 320,
            "calibration_ticks": 60,
            "rgb_interval_ticks": 2,
            "maximum_yaw_offset_deg": 105.0,
            "final_revisit_offset_deg": [12.0, 4.0],
            "isolated_world_reset_before_every_episode": True,
        },
        "scenes": scenes,
        "episodes": episodes,
    }


def immutable_projection(plan: dict) -> dict:
    scene_fields = (
        "scene_id", "split", "material", "layout", "distance_m",
        "target_lateral_offset_m",
    )
    episode_fields = (
        "episode_id", "scene_id", "group_id", "split", "scenario",
        "trajectory_direction", "target_block_id", "target_block_pos",
        "arena_variant", "layout_variant", "layout_class", "scene_seed",
        "blueprint_sha256", "scene_contract_sha256", "target_eye_distance",
        "target_lateral_offset_m", "revisit_yaw_offset_deg",
        "revisit_pitch_offset_deg", "session_namespace", "warmup_ticks",
        "max_ticks", "rgb_interval_ticks",
    )
    return {
        "protocol_id": plan["protocol_id"],
        "stage": plan["stage"],
        "scenes": [
            {key: row[key] for key in scene_fields}
            for row in plan["scenes"]
        ],
        "episodes": [
            {key: row[key] for key in episode_fields}
            for row in plan["episodes"]
        ],
    }


def initialize() -> dict:
    expected = expected_plan()
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        if immutable_projection(plan) != immutable_projection(expected):
            raise RuntimeError("Stage-3A locked plan identity changed")
        return plan
    capture.write_json(PLAN_PATH, expected)
    return expected


def configure_capture() -> None:
    capture.OUTPUT = OUTPUT
    capture.PLAN_PATH = PLAN_PATH


def validate_scene(plan: dict, scene_id: str) -> dict:
    report_path = OUTPUT / "scene_reports" / f"{scene_id}.json"
    result = subprocess.run(
        [
            "python3",
            str(ROOT / "validate_minecraft_v7_stage2.py"),
            "--plan",
            str(PLAN_PATH),
            "--scene-id",
            scene_id,
            "--output",
            str(report_path),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        scene = next(row for row in plan["scenes"] if row["scene_id"] == scene_id)
        scene["status"] = "FAIL"
        scene["report"] = str(report_path.relative_to(ROOT))
        scene["error"] = (result.stdout + result.stderr)[-12000:]
        plan["status"] = "FAIL"
        capture.write_json(PLAN_PATH, plan)
        raise RuntimeError(f"v7 {COLLECTION_ROLE} scene validation failed: {scene_id}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != ROLE_CONFIG["scene_status"]:
        raise RuntimeError(f"unexpected scene status: {report['status']}")
    scene = next(row for row in plan["scenes"] if row["scene_id"] == scene_id)
    scene["status"] = "PASS"
    scene["report"] = str(report_path.relative_to(ROOT))
    for episode in plan["episodes"]:
        if episode["scene_id"] == scene_id:
            episode["status"] = "PASS"
    capture.write_json(PLAN_PATH, plan)
    return report


def run_scene(plan: dict, scene_id: str) -> dict:
    configure_capture()
    scene = next(
        (row for row in plan["scenes"] if row["scene_id"] == scene_id), None)
    if scene is None:
        raise KeyError(scene_id)
    if scene["status"] == "PASS":
        return json.loads((ROOT / scene["report"]).read_text(encoding="utf-8"))
    for episode in plan["episodes"]:
        if episode["scene_id"] != scene_id:
            continue
        if episode["status"] == "PENDING":
            capture.execute_episode(plan, episode)
        elif episode["status"] not in {"CAPTURED", "PASS"}:
            raise RuntimeError(
                f"cannot continue {episode['episode_id']}={episode['status']}")
    return validate_scene(plan, scene_id)


def prepare_failed_scene_retry(plan: dict, scene_id: str) -> None:
    scene = next(
        (row for row in plan["scenes"] if row["scene_id"] == scene_id), None)
    if scene is None:
        raise KeyError(scene_id)
    episodes = [
        row for row in plan["episodes"] if row["scene_id"] == scene_id]
    failed = [row for row in episodes if row["status"] == "FAIL"]
    captured = [
        row for row in episodes if row["status"] in {"CAPTURED", "PASS"}]
    if len(failed) != 1 or captured:
        raise RuntimeError(
            "safe retry requires one pre-session failure and no captured episode")
    episode = failed[0]
    log_path = OUTPUT / "logs" / f"{episode['episode_id']}.log"
    archived_log = (
        OUTPUT / "failed_attempts"
        / f"{episode['episode_id']}_initial_yaw_failure.log")
    if log_path.is_file():
        archived_log.parent.mkdir(parents=True, exist_ok=True)
        if archived_log.exists():
            raise RuntimeError(f"retry archive already exists: {archived_log}")
        shutil.copy2(log_path, archived_log)
    episode.setdefault("attempts", []).append({
        "status": "FAIL",
        "error": episode.get("error"),
        "started_at_utc": episode.get("started_at_utc"),
        "completed_at_utc": episode.get("completed_at_utc"),
        "gradle_exit_code": episode.get("gradle_exit_code"),
        "reason": (
            "nonzero lateral offset required target-facing teleport yaw before "
            "the strict initial center-ray verification"
        ),
        "archived_log": (
            str(archived_log.relative_to(ROOT))
            if archived_log.is_file() else None),
    })
    for key in (
            "error", "started_at_utc", "completed_at_utc",
            "gradle_exit_code", "session"):
        episode.pop(key, None)
    episode["status"] = "PENDING"
    scene["status"] = "PENDING"
    plan["status"] = "IN_PROGRESS"
    plan.setdefault("retries", []).append({
        "scene_id": scene_id,
        "episode_id": episode["episode_id"],
        "prepared_at_utc": capture.utc_now(),
        "data_written_before_failure": False,
        "change": "teleport yaw now aims at target under lateral offsets",
        "thresholds_changed": False,
    })
    capture.write_json(PLAN_PATH, plan)


def finalize(plan: dict) -> dict:
    if not all(scene["status"] == "PASS" for scene in plan["scenes"]):
        return {"status": plan["status"]}
    reports = {
        scene["scene_id"]: json.loads(
            (ROOT / scene["report"]).read_text(encoding="utf-8"))
        for scene in plan["scenes"]
    }
    summary = {
        "schema_version": 1,
        "status": ROLE_CONFIG["final_status"],
        "protocol_id": PROTOCOL_ID,
        "scenes": len(reports),
        "episodes": sum(len(report["metrics"]["episodes"])
                        for report in reports.values()),
        "ticks": sum(
            metric["ticks"]
            for report in reports.values()
            for metric in report["metrics"]["episodes"].values()
        ),
        "rgb_frames": sum(
            metric["rgb_frames"]
            for report in reports.values()
            for metric in report["metrics"]["episodes"].values()
        ),
        "rgb_drops": sum(
            metric["rgb_drops"]
            for report in reports.values()
            for metric in report["metrics"]["episodes"].values()
        ),
        "scene_reports": {
            scene_id: str((OUTPUT / "scene_reports" / f"{scene_id}.json")
                          .relative_to(ROOT))
            for scene_id in reports
        },
        "mask_metrics": {
            scene_id: report["metrics"]["directions"]
            for scene_id, report in reports.items()
        },
        "claim_boundary": ROLE_CONFIG["claim_boundary"],
    }
    report_path = OUTPUT / "report.json"
    capture.write_json(report_path, summary)
    plan["status"] = summary["status"]
    plan["report"] = str(report_path.relative_to(ROOT))
    plan["completed_at_utc"] = capture.utc_now()
    capture.write_json(PLAN_PATH, plan)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--role", choices=tuple(ROLE_CONFIGS), default="train")
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--scene-id")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--validate-scene")
    parser.add_argument("--retry-failed-scene")
    args = parser.parse_args()
    configure_role(args.role)
    plan = initialize()
    if args.retry_failed_scene:
        prepare_failed_scene_retry(plan, args.retry_failed_scene)
        report = run_scene(plan, args.retry_failed_scene)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.scene_id:
        report = run_scene(plan, args.scene_id)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.run_all:
        for scene in plan["scenes"]:
            if scene["status"] != "PASS":
                report = run_scene(plan, scene["scene_id"])
                print(json.dumps({
                    "scene_id": scene["scene_id"],
                    "status": report["status"],
                }, ensure_ascii=False), flush=True)
        print(json.dumps(finalize(plan), ensure_ascii=False, indent=2))
    elif args.validate_scene:
        print(json.dumps(
            validate_scene(plan, args.validate_scene),
            ensure_ascii=False,
            indent=2,
        ))
    elif args.initialize:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        parser.error(
            "choose --initialize, --scene-id, --run-all, --validate-scene "
            "or --retry-failed-scene")


if __name__ == "__main__":
    main()
