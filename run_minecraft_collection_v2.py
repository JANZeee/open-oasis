"""Fail-closed 48-episode real-Minecraft controlled collection (Stage B2.1)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_collection_v2"
PLAN_PATH = OUTPUT / "plan.json"
MOD_DIR = ROOT / "minecraft_recorder_mod"
SESSIONS = MOD_DIR / "run/oasis_recorder/sessions"
BASELINE = (
    ROOT
    / "outputs/minecraft_env_audit/backups/"
      "oasis_recorder_dev_pre_fabric_20260713T030416Z"
)
RUN_WORLD = MOD_DIR / "run/saves/OASIS_RECORDER_DEV"
SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")
BLOCK_IDS = (
    "minecraft:grass_block",
    "minecraft:dirt",
    "minecraft:stone",
    "minecraft:oak_log",
)
TARGETS = (
    (5, -59, 32),
    (4, -59, 32),
    (6, -59, 32),
    (5, -59, 31),
)
REVISIT_YAW_OFFSETS = (-18.0, -6.0, 6.0, 18.0)
REVISIT_PITCH_OFFSETS = (-7.0, -2.0, 3.0, 8.0)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def initialize() -> dict:
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        for group in plan.get("groups", []):
            group.setdefault("status", "PENDING")
        return plan
    episodes: list[dict] = []
    groups: list[dict] = []
    for arena_variant, target in enumerate(TARGETS):
        for block_index, block_id in enumerate(BLOCK_IDS):
            group_index = arena_variant * len(BLOCK_IDS) + block_index
            group_id = f"g{group_index:02d}"
            camera_variant = (arena_variant + block_index) % 4
            revisit_yaw_offset = REVISIT_YAW_OFFSETS[block_index]
            revisit_pitch_offset = REVISIT_PITCH_OFFSETS[arena_variant]
            groups.append(
                {
                    "group_id": group_id,
                    "arena_variant": arena_variant,
                    "target_block_id": block_id,
                    "target_block_pos": list(target),
                    "camera_variant": camera_variant,
                    "revisit_yaw_offset_deg": revisit_yaw_offset,
                    "revisit_pitch_offset_deg": revisit_pitch_offset,
                    "status": "PENDING",
                }
            )
            for scenario in SCENARIOS:
                episodes.append(
                    {
                        "episode_id": f"{group_id}_{scenario}",
                        "group_id": group_id,
                        "scenario": scenario,
                        "camera_variant": camera_variant,
                        "arena_variant": arena_variant,
                        "target_block_id": block_id,
                        "target_block_pos": list(target),
                        "revisit_yaw_offset_deg": revisit_yaw_offset,
                        "revisit_pitch_offset_deg": revisit_pitch_offset,
                        "status": "PENDING",
                    }
                )
    plan = {
        "schema_version": 2,
        "status": "IN_PROGRESS",
        "created_at_utc": utc_now(),
        "purpose": "Stage B2.1 real-engine multi-layout, multi-block counterfactual batch",
        "protocol": {
            "minecraft_version": "26.2",
            "world_seed": 20260713,
            "world_seed_policy": (
                "fixed; flat-world seed changes do not create useful visible variation"
            ),
            "arena_variants": 4,
            "target_blocks": list(BLOCK_IDS),
            "target_positions": [list(value) for value in TARGETS],
            "revisit_yaw_offsets_deg": list(REVISIT_YAW_OFFSETS),
            "revisit_pitch_offsets_deg": list(REVISIT_PITCH_OFFSETS),
            "counterfactual_scenarios": list(SCENARIOS),
            "ticks_per_episode": 240,
            "warmup_ticks": 40,
            "rgb_interval_ticks": 3,
            "baseline_world": str(BASELINE.relative_to(ROOT)),
            "reset_policy": "fresh recursive copy before every episode",
            "automation_scope": "isolated Loom gameDir only; official save is never opened",
        },
        "groups": groups,
        "episodes": episodes,
    }
    write_json(PLAN_PATH, plan)
    return plan


def assert_safe_environment() -> None:
    result = subprocess.run(
        [
            "pgrep",
            "-afil",
            "/Applications/Minecraft.app|minecraft/launcher|net.minecraft.client.main.Main",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    relevant = [
        line
        for line in result.stdout.splitlines()
        if "run_minecraft_collection_v2" not in line and "pgrep" not in line
    ]
    if relevant:
        raise RuntimeError("Minecraft/Launcher process is already running")
    if not BASELINE.joinpath("level.dat").is_file():
        raise FileNotFoundError(f"baseline world missing: {BASELINE}")
    expected_parent = (MOD_DIR / "run/saves").resolve()
    if RUN_WORLD.resolve().parent != expected_parent or RUN_WORLD.name != "OASIS_RECORDER_DEV":
        raise RuntimeError(f"unsafe reset destination: {RUN_WORLD}")


def reset_world() -> None:
    assert_safe_environment()
    if RUN_WORLD.exists():
        shutil.rmtree(RUN_WORLD)
    shutil.copytree(BASELINE, RUN_WORLD, copy_function=shutil.copy2)


def execute_episode(plan: dict, episode: dict) -> None:
    reset_world()
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "reports").mkdir(parents=True, exist_ok=True)
    session_namespace = episode.get("session_namespace", "")
    if session_namespace and not all(
            character.isalnum() or character in "_.-"
            for character in session_namespace):
        raise ValueError("unsafe session namespace")
    session_root = SESSIONS / session_namespace if session_namespace else SESSIONS
    before = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists()
        else set()
    )
    log_path = OUTPUT / "logs" / f"{episode['episode_id']}.log"
    target_x, target_y, target_z = episode["target_block_pos"]
    command = [
        str(MOD_DIR / "gradle_mc.sh"),
        "runClient",
        "--console=plain",
        "-PrecorderMaxTicks=240",
        f"-PrecorderScenario={episode['scenario']}",
        f"-PrecorderScenarioVariant={episode['camera_variant']}",
        f"-PrecorderGroupId={episode['group_id']}",
        f"-PrecorderArenaVariant={episode['arena_variant']}",
        f"-PrecorderTargetBlockId={episode['target_block_id']}",
        f"-PrecorderTargetX={target_x}",
        f"-PrecorderTargetY={target_y}",
        f"-PrecorderTargetZ={target_z}",
        f"-PrecorderRevisitYawOffsetDeg={episode['revisit_yaw_offset_deg']}",
        f"-PrecorderRevisitPitchOffsetDeg={episode['revisit_pitch_offset_deg']}",
        f"-PrecorderWarmupTicks={int(episode.get('warmup_ticks', 40))}",
    ]
    optional_properties = (
        ("rgb_interval_ticks", "recorderRgbIntervalTicks"),
        ("layout_variant", "recorderLayoutVariant"),
        ("scene_id", "recorderSceneId"),
        ("scene_seed", "recorderSceneSeed"),
        ("blueprint_sha256", "recorderBlueprintSha256"),
        ("scene_contract_sha256", "recorderSceneContractSha256"),
        ("target_eye_distance", "recorderTargetEyeDistance"),
        ("session_namespace", "recorderSessionNamespace"),
    )
    for field, property_name in optional_properties:
        if field in episode:
            command.append(f"-P{property_name}={episode[field]}")
    episode["status"] = "RUNNING"
    episode["started_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=MOD_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    episode["gradle_exit_code"] = result.returncode
    after = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists()
        else set()
    )
    created = sorted(after - before)
    if result.returncode != 0 or len(created) != 1:
        episode["status"] = "FAIL"
        episode["error"] = f"gradle={result.returncode}, new_sessions={created}"
        episode["completed_at_utc"] = utc_now()
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(episode["error"])

    session = session_root / created[0]
    report_path = OUTPUT / "reports" / f"{episode['episode_id']}.json"
    validate_command = [
        "python3",
        str(ROOT / "validate_minecraft_controlled_episode.py"),
        "--session",
        str(session),
        "--scenario",
        episode["scenario"],
        "--variant",
        str(episode["camera_variant"]),
        "--expected-block-id",
        episode["target_block_id"],
        "--expected-target",
        *(str(value) for value in episode["target_block_pos"]),
        "--expected-group-id",
        episode["group_id"],
        "--expected-arena-variant",
        str(episode["arena_variant"]),
        "--expected-revisit-yaw-offset",
        str(episode["revisit_yaw_offset_deg"]),
        "--expected-revisit-pitch-offset",
        str(episode["revisit_pitch_offset_deg"]),
        "--output",
        str(report_path),
    ]
    optional_validation_args = (
        ("layout_variant", "--expected-layout-variant"),
        ("scene_id", "--expected-scene-id"),
        ("scene_seed", "--expected-scene-seed"),
        ("blueprint_sha256", "--expected-blueprint-sha256"),
        ("scene_contract_sha256", "--expected-scene-contract-sha256"),
        ("target_eye_distance", "--expected-target-eye-distance"),
        ("session_namespace", "--expected-session-namespace"),
    )
    for field, flag in optional_validation_args:
        if field in episode:
            validate_command.extend([flag, str(episode[field])])
    validate = subprocess.run(
        validate_command, cwd=ROOT, text=True, capture_output=True, check=False
    )
    episode["session"] = str(session.relative_to(ROOT))
    episode["report"] = str(report_path.relative_to(ROOT))
    episode["completed_at_utc"] = utc_now()
    if validate.returncode != 0:
        episode["status"] = "FAIL"
        episode["error"] = (validate.stdout + validate.stderr)[-12000:]
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"validation failed for {episode['episode_id']}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    episode["status"] = "PASS"
    episode["metrics"] = report["metrics"]
    plan["status"] = "IN_PROGRESS"
    write_json(PLAN_PATH, plan)
    print(
        json.dumps(
            {
                "episode": episode["episode_id"],
                "status": "PASS",
                "session": episode["session"],
                "metrics": report["metrics"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        flush=True,
    )
    group_episodes = [
        item for item in plan["episodes"] if item["group_id"] == episode["group_id"]
    ]
    if all(item["status"] == "PASS" for item in group_episodes):
        validate_group(plan, episode["group_id"])


def validate_group(plan: dict, group_id: str) -> None:
    groups = [item for item in plan["groups"] if item["group_id"] == group_id]
    if len(groups) != 1:
        raise KeyError(group_id)
    group = groups[0]
    group["status"] = "RUNNING"
    report_path = OUTPUT / "group_reports" / f"{group_id}.json"
    write_json(PLAN_PATH, plan)
    result = subprocess.run(
        [
            "python3",
            str(ROOT / "validate_minecraft_counterfactual_group.py"),
            "--plan",
            str(PLAN_PATH),
            "--group-id",
            group_id,
            "--output",
            str(report_path),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    group["report"] = str(report_path.relative_to(ROOT))
    group["validated_at_utc"] = utc_now()
    if result.returncode != 0:
        group["status"] = "FAIL"
        group["error"] = (result.stdout + result.stderr)[-12000:]
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"counterfactual validation failed for {group_id}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    group["status"] = "PASS"
    group["metrics"] = report["metrics"]
    if (
        all(item["status"] == "PASS" for item in plan["episodes"])
        and all(item["status"] == "PASS" for item in plan["groups"])
    ):
        plan["status"] = "PASS"
        plan["completed_at_utc"] = utc_now()
    else:
        plan["status"] = "IN_PROGRESS"
    write_json(PLAN_PATH, plan)
    print(
        json.dumps(
            {"group": group_id, "status": "PASS", "metrics": report["metrics"]},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


def run_pending(plan: dict, count: int) -> None:
    completed = 0
    while completed < count:
        pending = [item for item in plan["episodes"] if item["status"] == "PENDING"]
        if not pending:
            return
        execute_episode(plan, pending[0])
        completed += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--run-count", type=int)
    parser.add_argument("--episode-id")
    parser.add_argument("--group-id")
    parser.add_argument("--validate-group")
    parser.add_argument("--revalidate-complete-groups", action="store_true")
    args = parser.parse_args()
    plan = initialize()
    if args.initialize and not (
        args.next or args.run_count or args.episode_id or args.group_id
        or args.validate_group or args.revalidate_complete_groups
    ):
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.episode_id:
        matches = [
            item for item in plan["episodes"] if item["episode_id"] == args.episode_id
        ]
        if len(matches) != 1:
            raise KeyError(args.episode_id)
        episode = matches[0]
        if episode["status"] != "PENDING":
            raise RuntimeError(
                f"episode must be PENDING, got {episode['status']}: {episode['episode_id']}"
            )
        execute_episode(plan, episode)
        return
    if args.validate_group:
        validate_group(plan, args.validate_group)
        return
    if args.revalidate_complete_groups:
        for group in plan["groups"]:
            group_episodes = [
                item for item in plan["episodes"]
                if item["group_id"] == group["group_id"]
            ]
            if all(item["status"] == "PASS" for item in group_episodes):
                validate_group(plan, group["group_id"])
        return
    if args.group_id:
        group_episodes = [
            item for item in plan["episodes"] if item["group_id"] == args.group_id
        ]
        if len(group_episodes) != len(SCENARIOS):
            raise KeyError(args.group_id)
        for episode in group_episodes:
            if episode["status"] == "PENDING":
                execute_episode(plan, episode)
            elif episode["status"] != "PASS":
                raise RuntimeError(
                    f"cannot resume non-PENDING group member: {episode['episode_id']}"
                )
        group = next(item for item in plan["groups"] if item["group_id"] == args.group_id)
        if group.get("status") != "PASS":
            validate_group(plan, args.group_id)
        return
    if args.run_count is not None:
        if args.run_count <= 0:
            raise ValueError("--run-count must be positive")
        run_pending(plan, args.run_count)
        return
    if args.next:
        run_pending(plan, 1)
        return
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
