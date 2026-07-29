"""Stage-2 single-scene capture pilot for the locked multiscene-v7 protocol.

This runner intentionally supports only the Train-role scene ``v7_t00``.
Batch Train/Dev/Test collection and model training remain out of scope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_collection_v7_stage2_v7_t00"
PLAN_PATH = OUTPUT / "plan.json"
PROTOCOL_ID = "state_spine_visual_coupler_multiscene_v7_20260725"
SCENE_ID = "v7_t00"
SCENARIOS = ("correct_tool_attack", "wrong_tool_attack", "no_attack")
DIRECTIONS = ("right", "left")
TARGET = [8, -59, 16]
SESSION_NAMESPACE = "v7_stage2_train"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def scene_contract() -> tuple[str, str]:
    blueprint = {
        "generator": "ScenarioRunner.applyV4Arena.v1",
        "arena_variant": 0,
        "layout_variant": 0,
        "scene_seed_parity": 0,
        "target_cell": "<TARGET>",
    }
    blueprint_sha256 = canonical_sha256(blueprint)
    contract = {
        "protocol_id": PROTOCOL_ID,
        "scene_id": SCENE_ID,
        "split": "train",
        "material": "minecraft:dirt",
        "layout": "open",
        "target_block_pos": TARGET,
        "target_eye_distance": 2.8,
        "target_lateral_offset_m": 0.0,
        "scene_seed": 2026072500,
        "blueprint_sha256": blueprint_sha256,
    }
    return blueprint_sha256, canonical_sha256(contract)


def make_episode(
        *, direction: str, scenario: str, calibration: bool = False) -> dict:
    blueprint_sha256, contract_sha256 = scene_contract()
    return {
        "episode_id": (
            f"{SCENE_ID}_destroyed_calibration" if calibration
            else f"{SCENE_ID}_{direction}_{scenario}"
        ),
        "scene_id": SCENE_ID,
        "group_id": SCENE_ID,
        "split": "train",
        "scenario": "destroyed_calibration" if calibration else scenario,
        "trajectory_direction": "calibration" if calibration else direction,
        "target_block_id": "minecraft:dirt",
        "target_block_pos": TARGET,
        "arena_variant": 0,
        "layout_variant": 0,
        "scene_seed": 2026072500,
        "blueprint_sha256": blueprint_sha256,
        "scene_contract_sha256": contract_sha256,
        "target_eye_distance": 2.8,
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
    episodes = [
        make_episode(direction=direction, scenario=scenario)
        for direction in DIRECTIONS
        for scenario in SCENARIOS
    ]
    episodes.append(make_episode(
        direction="calibration",
        scenario="destroyed_calibration",
        calibration=True,
    ))
    return {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": utc_now(),
        "protocol_id": PROTOCOL_ID,
        "stage": 2,
        "scope": "one Train-role collection pilot only",
        "scene": {
            "scene_id": SCENE_ID,
            "split": "train",
            "material": "minecraft:dirt",
            "layout": "open",
            "distance_m": 2.8,
            "target_lateral_offset_m": 0.0,
        },
        "capture_contract": {
            "resolution": [640, 360],
            "vertical_fov_deg": 70.0,
            "evaluation_trajectories": 6,
            "directions": list(DIRECTIONS),
            "scenarios_per_direction": list(SCENARIOS),
            "trajectory_sequence": [
                "intact_initial",
                "turn_fully_out_of_view",
                "return_to_center",
                "center_ray_gated_event",
                "turn_fully_out_of_view_again",
                "return_to_offset_revisit",
            ],
            "maximum_yaw_offset_deg": 105.0,
            "destroyed_revisit_yaw_offset_deg": 12.0,
            "destroyed_revisit_pitch_offset_deg": 4.0,
            "calibration": (
                "one separate frontal destroyed-state RGB; never a "
                "time-aligned trajectory bank"
            ),
            "official_save_accessed": False,
            "isolated_loom_world_reset_before_every_episode": True,
        },
        "episodes": episodes,
    }


def validate_plan_identity(plan: dict) -> None:
    expected = expected_plan()
    if plan.get("protocol_id") != PROTOCOL_ID or plan.get("stage") != 2:
        raise RuntimeError("Stage-2 plan identity changed")
    if plan.get("scene") != expected["scene"]:
        raise RuntimeError("v7_t00 scene contract changed")
    immutable = (
        "episode_id", "scene_id", "group_id", "split", "scenario",
        "trajectory_direction", "target_block_id", "target_block_pos",
        "arena_variant", "layout_variant", "scene_seed", "blueprint_sha256",
        "scene_contract_sha256", "target_eye_distance",
        "revisit_yaw_offset_deg", "revisit_pitch_offset_deg",
        "session_namespace", "warmup_ticks", "max_ticks", "rgb_interval_ticks",
    )
    actual_rows = [
        {key: row[key] for key in immutable} for row in plan["episodes"]
    ]
    expected_rows = [
        {key: row[key] for key in immutable} for row in expected["episodes"]
    ]
    if actual_rows != expected_rows:
        raise RuntimeError("Stage-2 episode design changed")


def initialize() -> dict:
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        validate_plan_identity(plan)
        return plan
    plan = expected_plan()
    write_json(PLAN_PATH, plan)
    return plan


def execute_episode(plan: dict, episode: dict) -> None:
    if episode["status"] != "PENDING":
        raise RuntimeError(
            f"episode must be PENDING: {episode['episode_id']}={episode['status']}"
        )
    core.reset_world()
    log_dir = OUTPUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    session_root = core.SESSIONS / episode["session_namespace"]
    before = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists() else set()
    )
    target_x, target_y, target_z = episode["target_block_pos"]
    command = [
        str(core.MOD_DIR / "gradle_mc.sh"),
        "runClient",
        "--console=plain",
        f"-PrecorderProtocol={PROTOCOL_ID}",
        f"-PrecorderTrajectoryDirection={episode['trajectory_direction']}",
        f"-PrecorderMaxTicks={episode['max_ticks']}",
        f"-PrecorderScenario={episode['scenario']}",
        "-PrecorderScenarioVariant=0",
        f"-PrecorderGroupId={episode['group_id']}",
        f"-PrecorderArenaVariant={episode['arena_variant']}",
        f"-PrecorderLayoutVariant={episode['layout_variant']}",
        f"-PrecorderLayoutClass={episode.get('layout_class', 'open')}",
        f"-PrecorderSceneId={episode['scene_id']}",
        f"-PrecorderSceneSeed={episode['scene_seed']}",
        f"-PrecorderBlueprintSha256={episode['blueprint_sha256']}",
        f"-PrecorderSceneContractSha256={episode['scene_contract_sha256']}",
        f"-PrecorderTargetEyeDistance={episode['target_eye_distance']}",
        f"-PrecorderTargetLateralOffsetM={episode.get('target_lateral_offset_m', 0.0)}",
        f"-PrecorderSessionNamespace={episode['session_namespace']}",
        f"-PrecorderTargetBlockId={episode['target_block_id']}",
        f"-PrecorderTargetX={target_x}",
        f"-PrecorderTargetY={target_y}",
        f"-PrecorderTargetZ={target_z}",
        f"-PrecorderRevisitYawOffsetDeg={episode['revisit_yaw_offset_deg']}",
        f"-PrecorderRevisitPitchOffsetDeg={episode['revisit_pitch_offset_deg']}",
        f"-PrecorderWarmupTicks={episode['warmup_ticks']}",
        f"-PrecorderRgbIntervalTicks={episode['rgb_interval_ticks']}",
    ]
    episode["status"] = "RUNNING"
    episode["started_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    log_path = log_dir / f"{episode['episode_id']}.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=core.MOD_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    after = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists() else set()
    )
    created = sorted(after - before)
    episode["gradle_exit_code"] = result.returncode
    episode["completed_at_utc"] = utc_now()
    if result.returncode != 0 or len(created) != 1:
        episode["status"] = "FAIL"
        episode["error"] = f"gradle={result.returncode}, new_sessions={created}"
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(
            f"{episode['episode_id']} failed; inspect {log_path}"
        )
    session = session_root / created[0]
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("complete") is not True
        or manifest.get("tick_records") != episode["max_ticks"]
        or manifest.get("controlled_protocol") != PROTOCOL_ID
        or manifest.get("controlled_scene_id") != episode["scene_id"]
    ):
        episode["status"] = "FAIL"
        episode["error"] = "raw session manifest failed the immediate structural gate"
        episode["session"] = str(session.relative_to(ROOT))
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(episode["error"])
    episode["session"] = str(session.relative_to(ROOT))
    episode["status"] = "CAPTURED"
    write_json(PLAN_PATH, plan)
    print(json.dumps({
        "episode": episode["episode_id"],
        "status": "CAPTURED",
        "ticks": manifest["tick_records"],
        "rgb": manifest["rgb_records"],
        "drops": manifest["rgb_drop_records"],
    }, ensure_ascii=False), flush=True)


def run_pending(plan: dict) -> None:
    for episode in plan["episodes"]:
        if episode["status"] == "PENDING":
            execute_episode(plan, episode)
        elif episode["status"] not in {"CAPTURED", "PASS"}:
            raise RuntimeError(
                f"cannot continue from {episode['episode_id']}={episode['status']}"
            )


def validate(plan: dict) -> None:
    report_path = OUTPUT / "report.json"
    result = subprocess.run(
        [
            "python3",
            str(ROOT / "validate_minecraft_v7_stage2.py"),
            "--plan",
            str(PLAN_PATH),
            "--output",
            str(report_path),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        plan["status"] = "FAIL"
        plan["validation_error"] = (result.stdout + result.stderr)[-12000:]
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"Stage-2 validation failed; inspect {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for episode in plan["episodes"]:
        episode["status"] = "PASS"
    plan["status"] = report["status"]
    plan["report"] = str(report_path.relative_to(ROOT))
    plan["completed_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    plan = initialize()
    if args.run_all:
        run_pending(plan)
        validate(plan)
    elif args.validate_only:
        validate(plan)
    elif args.initialize:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        parser.error("choose --initialize, --run-all or --validate-only")


if __name__ == "__main__":
    main()
