#!/usr/bin/env python3
"""Collect and validate the P4 natural-context camera-trajectory pilot.

This is a four-episode Train-only compatibility gate: two deterministic scenes
and left/right turns. It intentionally precedes the larger scene-level split.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import run_minecraft_collection_v2 as core


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_p4_natural_pose_pilot"
PLAN_PATH = OUTPUT / "plan.json"
PROTOCOL = "state_spine_pose_trajectory_p4_20260730"
NAMESPACE = "p4_natural_pose_pilot"
TARGET = [8, -59, 16]
SCENES = (
    {
        "scene_id": "p4_t00",
        "layout_class": "natural_grove",
        "layout_variant": 0,
        "material": "minecraft:dirt",
        "distance_m": 3.2,
        "lateral_m": 0.0,
        "seed": 2026073000,
    },
    {
        "scene_id": "p4_t01",
        "layout_class": "natural_ridge",
        "layout_variant": 1,
        "material": "minecraft:oak_log",
        "distance_m": 3.8,
        "lateral_m": -0.4,
        "seed": 2026073001,
    },
)
DIRECTIONS = ("right", "left")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def episode(scene: dict, direction: str) -> dict:
    blueprint = canonical_sha256({
        "generator": "ScenarioRunner.applyV7Arena.p4",
        "layout_class": scene["layout_class"],
        "scene_seed": scene["seed"],
        "target_cell": "<TARGET>",
    })
    contract = canonical_sha256({
        "protocol": PROTOCOL,
        "scene": scene,
        "direction": direction,
        "target": TARGET,
        "blueprint": blueprint,
    })
    return {
        "episode_id": f"{scene['scene_id']}_{direction}",
        "scene_id": scene["scene_id"],
        "split": "train_pilot",
        "scenario": "no_attack",
        "trajectory_direction": direction,
        "layout_class": scene["layout_class"],
        "layout_variant": scene["layout_variant"],
        "target_block_id": scene["material"],
        "target_eye_distance": scene["distance_m"],
        "target_lateral_offset_m": scene["lateral_m"],
        "scene_seed": scene["seed"],
        "blueprint_sha256": blueprint,
        "scene_contract_sha256": contract,
        "status": "PENDING",
    }


def expected_plan() -> dict:
    return {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "created_at_utc": utc_now(),
        "protocol": PROTOCOL,
        "scope": (
            "Train-only natural-context compatibility pilot; no Dev/Test and "
            "no model selection"),
        "capture": {
            "resolution": [640, 360],
            "hud_free_world_frame": True,
            "ticks": 140,
            "warmup_ticks": 80,
            "rgb_interval_ticks": 2,
            "turn": "40 hold, 40 smooth outward, 20 away, 40 smooth return",
        },
        "episodes": [
            episode(scene, direction)
            for scene in SCENES for direction in DIRECTIONS
        ],
    }


def initialize() -> dict:
    expected = expected_plan()
    if not PLAN_PATH.exists():
        write_json(PLAN_PATH, expected)
        return expected
    plan = json.loads(PLAN_PATH.read_text())
    immutable = ("episode_id", "scene_id", "split", "scenario",
                 "trajectory_direction", "layout_class", "layout_variant",
                 "target_block_id", "target_eye_distance",
                 "target_lateral_offset_m", "scene_seed",
                 "blueprint_sha256", "scene_contract_sha256")
    actual_rows = [
        {key: row[key] for key in immutable} for row in plan["episodes"]]
    expected_rows = [
        {key: row[key] for key in immutable}
        for row in expected["episodes"]]
    if plan.get("protocol") != PROTOCOL or actual_rows != expected_rows:
        raise RuntimeError("P4 pilot identity changed")
    return plan


def run_episode(plan: dict, row: dict) -> None:
    if row["status"] == "CAPTURED":
        return
    if row["status"] != "PENDING":
        raise RuntimeError(
            f"cannot run {row['episode_id']} from {row['status']}")
    core.reset_world()
    session_root = core.SESSIONS / NAMESPACE
    before = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists() else set())
    OUTPUT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / "logs" / f"{row['episode_id']}.log"
    command = [
        str(core.MOD_DIR / "gradle_mc.sh"),
        "runClient",
        "--console=plain",
        f"-PrecorderProtocol={PROTOCOL}",
        f"-PrecorderTrajectoryDirection={row['trajectory_direction']}",
        "-PrecorderMaxTicks=140",
        "-PrecorderScenario=no_attack",
        "-PrecorderScenarioVariant=0",
        f"-PrecorderGroupId={row['scene_id']}",
        "-PrecorderArenaVariant=0",
        f"-PrecorderLayoutVariant={row['layout_variant']}",
        f"-PrecorderLayoutClass={row['layout_class']}",
        f"-PrecorderSceneId={row['scene_id']}",
        f"-PrecorderSceneSeed={row['scene_seed']}",
        f"-PrecorderBlueprintSha256={row['blueprint_sha256']}",
        f"-PrecorderSceneContractSha256={row['scene_contract_sha256']}",
        f"-PrecorderTargetEyeDistance={row['target_eye_distance']}",
        f"-PrecorderTargetLateralOffsetM={row['target_lateral_offset_m']}",
        f"-PrecorderSessionNamespace={NAMESPACE}",
        f"-PrecorderTargetBlockId={row['target_block_id']}",
        f"-PrecorderTargetX={TARGET[0]}",
        f"-PrecorderTargetY={TARGET[1]}",
        f"-PrecorderTargetZ={TARGET[2]}",
        "-PrecorderRevisitYawOffsetDeg=0",
        "-PrecorderRevisitPitchOffsetDeg=0",
        "-PrecorderWarmupTicks=80",
        "-PrecorderRgbIntervalTicks=2",
    ]
    row["status"] = "RUNNING"
    row["started_at_utc"] = utc_now()
    write_json(PLAN_PATH, plan)
    with log_path.open("w") as log:
        result = subprocess.run(
            command, cwd=core.MOD_DIR, stdout=log,
            stderr=subprocess.STDOUT, check=False)
    after = (
        {path.name for path in session_root.iterdir() if path.is_dir()}
        if session_root.exists() else set())
    created = sorted(after - before)
    row["gradle_exit_code"] = result.returncode
    row["completed_at_utc"] = utc_now()
    if result.returncode != 0 or len(created) != 1:
        row["status"] = "FAIL"
        row["error"] = f"gradle={result.returncode}, sessions={created}"
        plan["status"] = "FAIL"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"capture failed; inspect {log_path}")
    row["session"] = str(
        (session_root / created[0]).relative_to(ROOT))
    row["status"] = "CAPTURED"
    write_json(PLAN_PATH, plan)
    print(json.dumps({
        "episode": row["episode_id"],
        "status": row["status"],
        "session": row["session"],
    }), flush=True)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text().splitlines()
        if line.strip()]


def validate_episode(row: dict) -> tuple[dict, list[tuple[int, np.ndarray]]]:
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = load_jsonl(session / "ticks.jsonl")
    rgb_rows = load_jsonl(session / "rgb.jsonl")
    commands = np.asarray([
        float(tick["camera_command"]["yaw_delta_deg"]) for tick in ticks])
    poses = np.asarray([
        float(tick["player"]["yaw_deg"]) for tick in ticks])
    expected_sign = 1.0 if row["trajectory_direction"] == "right" else -1.0
    outward = poses[80:100] - poses[0]
    final_error = abs(float(
        ((poses[-1] - poses[0] + 180.0) % 360.0) - 180.0))
    action_yaw = np.asarray([
        float(tick["controller_action_25d"][16]) for tick in ticks])
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_v2": manifest.get("schema_version") == 2,
        "tick_count": len(ticks) == 140,
        "rgb_count": len(rgb_rows) >= 68,
        "zero_rgb_drops": manifest.get("rgb_drop_records") == 0,
        "protocol": manifest.get("controlled_protocol") == PROTOCOL,
        "scene": manifest.get("controlled_scene_id") == row["scene_id"],
        "nonzero_commands": int(np.count_nonzero(np.abs(commands) > 1e-5))
        >= 70,
        "outward_pose": float(np.median(outward)) * expected_sign > 90.0,
        "return_pose": final_error < 1.0,
        "action_index_and_sign": bool(np.allclose(
            action_yaw, np.clip(commands / 40.0, -1.0, 1.0),
            atol=1e-6)),
    }
    selected = []
    for target_tick in (0, 40, 60, 80, 100, 120, 138):
        source = min(
            rgb_rows,
            key=lambda item: abs(
                int(item["latest_tick_index"]) - target_tick))
        image = np.asarray(
            Image.open(session / source["path"]).convert("RGB"))
        selected.append((int(source["latest_tick_index"]), image))
    gray = cv2.cvtColor(selected[0][1], cv2.COLOR_RGB2GRAY)
    edge_density = float(
        np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F)) > 12.0))
    report = {
        "episode_id": row["episode_id"],
        "checks": checks,
        "pass": all(checks.values()),
        "metrics": {
            "ticks": len(ticks),
            "rgb": len(rgb_rows),
            "nonzero_camera_commands": int(
                np.count_nonzero(np.abs(commands) > 1e-5)),
            "maximum_abs_pose_yaw_from_initial_deg": float(
                np.max(np.abs(((poses - poses[0] + 180.0) % 360.0) - 180.0))),
            "final_pose_yaw_error_deg": final_error,
            "initial_edge_density": edge_density,
        },
    }
    return report, selected


def make_contact(rows: list[tuple[str, list[tuple[int, np.ndarray]]]]) -> None:
    contact_rows = []
    for name, frames in rows:
        tiles = []
        for tick, frame in frames:
            tile = Image.fromarray(frame).resize((256, 144))
            canvas = Image.new("RGB", (256, 166), "white")
            canvas.paste(tile, (0, 22))
            ImageDraw.Draw(canvas).text(
                (4, 5), f"{name} | tick {tick}", fill="black")
            tiles.append(np.asarray(canvas))
        contact_rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(contact_rows)).save(OUTPUT / "contact.png")


def main() -> None:
    plan = initialize()
    subprocess.run(
        [str(core.MOD_DIR / "gradle_mc.sh"), "clean", "compileJava",
         "--console=plain"],
        cwd=core.MOD_DIR, check=True)
    for row in plan["episodes"]:
        run_episode(plan, row)
    reports = []
    contacts = []
    for row in plan["episodes"]:
        report, selected = validate_episode(row)
        reports.append(report)
        contacts.append((row["episode_id"], selected))
        row["status"] = "PASS" if report["pass"] else "FAIL"
    make_contact(contacts)
    status = (
        "PASS_P4_NATURAL_POSE_PILOT"
        if all(report["pass"] for report in reports)
        else "FAIL_P4_NATURAL_POSE_PILOT")
    final = {
        "protocol": PROTOCOL,
        "status": status,
        "scope": plan["scope"],
        "episodes": reports,
        "artifacts": {"contact": "contact.png", "plan": "plan.json"},
    }
    write_json(OUTPUT / "report.json", final)
    plan["status"] = status
    write_json(PLAN_PATH, plan)
    print(json.dumps({
        "status": status,
        "episodes": len(reports),
        "all_checks": all(report["pass"] for report in reports),
    }, indent=2))
    if status.startswith("FAIL"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
