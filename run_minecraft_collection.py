"""Plan and execute controlled episodes one at a time with fail-closed validation."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/minecraft_collection"
PLAN_PATH = OUTPUT / "plan.json"
MOD_DIR = ROOT / "minecraft_recorder_mod"
SESSIONS = MOD_DIR / "run/oasis_recorder/sessions"
BASELINE = ROOT / "outputs/minecraft_env_audit/backups/oasis_recorder_dev_pre_fabric_20260713T030416Z"
RUN_WORLD = MOD_DIR / "run/saves/OASIS_RECORDER_DEV"
SCENARIOS = ("break_revisit", "no_attack_revisit", "attack_miss")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def initialize() -> dict:
    if PLAN_PATH.exists():
        return json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    episodes = []
    for variant in range(4):
        for scenario in SCENARIOS:
            episodes.append({
                "episode_id": f"v{variant:02d}_{scenario}",
                "scenario": scenario,
                "variant": variant,
                "status": "PENDING",
            })
    plan = {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": utc_now(),
        "protocol": {
            "minecraft_version": "26.2",
            "ticks_per_episode": 240,
            "warmup_ticks": 40,
            "rgb_interval_ticks": 3,
            "target_block_pos": [5, -60, 32],
            "baseline_world": str(BASELINE.relative_to(ROOT)),
            "reset_policy": "fresh recursive copy before every episode",
        },
        "episodes": episodes,
    }
    write_json(PLAN_PATH, plan)
    return plan


def assert_safe_environment() -> None:
    result = subprocess.run(
        ["pgrep", "-afil", "/Applications/Minecraft.app|minecraft/launcher|net.minecraft.client.main.Main"],
        text=True, capture_output=True, check=False)
    relevant = [line for line in result.stdout.splitlines()
                if "run_minecraft_collection" not in line and "pgrep" not in line]
    if relevant:
        raise RuntimeError("official Minecraft/Launcher process is running")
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
    before = {path.name for path in SESSIONS.iterdir() if path.is_dir()} if SESSIONS.exists() else set()
    log_path = OUTPUT / "logs" / f"{episode['episode_id']}.log"
    command = [
        str(MOD_DIR / "gradle_mc.sh"), "runClient", "--console=plain",
        "-PrecorderMaxTicks=240",
        f"-PrecorderScenario={episode['scenario']}",
        f"-PrecorderScenarioVariant={episode['variant']}",
    ]
    episode["status"] = "RUNNING"
    episode["started_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=MOD_DIR, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    episode["gradle_exit_code"] = result.returncode
    after = {path.name for path in SESSIONS.iterdir() if path.is_dir()}
    created = sorted(after - before)
    if result.returncode != 0 or len(created) != 1:
        episode["status"] = "FAIL"
        episode["error"] = f"gradle={result.returncode}, new_sessions={created}"
        episode["completed_at_utc"] = utc_now()
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(episode["error"])

    session = SESSIONS / created[0]
    report_path = OUTPUT / "reports" / f"{episode['episode_id']}.json"
    validate = subprocess.run([
        "python3", str(ROOT / "validate_minecraft_controlled_episode.py"),
        "--session", str(session), "--scenario", episode["scenario"],
        "--variant", str(episode["variant"]), "--output", str(report_path),
    ], cwd=ROOT, text=True, capture_output=True, check=False)
    episode["session"] = str(session.relative_to(ROOT))
    episode["report"] = str(report_path.relative_to(ROOT))
    episode["completed_at_utc"] = utc_now()
    if validate.returncode != 0:
        episode["status"] = "FAIL"
        episode["error"] = validate.stdout + validate.stderr
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"validation failed for {episode['episode_id']}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    episode["status"] = "PASS"
    episode["metrics"] = report["metrics"]
    if all(item["status"] == "PASS" for item in plan["episodes"]):
        plan["status"] = "PASS"
        plan["completed_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    print(json.dumps({"episode": episode["episode_id"], "status": "PASS",
                      "session": episode["session"], "metrics": report["metrics"]},
                     ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--episode-id")
    args = parser.parse_args()
    plan = initialize()
    if args.initialize and not (args.next or args.episode_id):
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.episode_id:
        matches = [item for item in plan["episodes"] if item["episode_id"] == args.episode_id]
        if len(matches) != 1:
            raise KeyError(args.episode_id)
        episode = matches[0]
    else:
        pending = [item for item in plan["episodes"] if item["status"] == "PENDING"]
        if not pending:
            print(json.dumps({"status": plan["status"], "message": "no pending episodes"}))
            return
        episode = pending[0]
    if episode["status"] == "PASS":
        raise RuntimeError(f"episode already passed: {episode['episode_id']}")
    execute_episode(plan, episode)


if __name__ == "__main__":
    main()
