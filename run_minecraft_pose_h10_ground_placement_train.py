#!/usr/bin/env python3
"""H10-B: Train-only grounded break/place RGB collection.

This intentionally follows the passed H10 Dev semantic pilot.  It captures no
depth and runs no visual model: the immediate question is whether the new
grounded presentation is a clean source pool for a later data-readiness audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import run_minecraft_pose_h9a_placement_pilot as h9a
import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_h10_ground_placement_train"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h10_ground_placement_train"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def expected_episodes() -> list[dict]:
    source_plan = json.loads(
        (ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    selected = [dict(row) for row in source_plan["episodes"]
                if row["split"] == "train" and row["trajectory_direction"] == "right"]
    if len(selected) != 6:
        raise RuntimeError("H10-B requires exactly six P4 Train/right source geometries")
    rows = []
    for source in selected:
        for key in ("status", "started_at_utc", "completed_at_utc", "gradle_exit_code",
                    "session", "error", "source"):
            source.pop(key, None)
        source.update({
            "episode_id": f"h10b_{source['scene_id']}_right_correct_tool_break_place",
            "scenario": "correct_tool_break_place",
            "ground_target": True,
            "capture_scene_voxels": True,
            "scene_voxel_radius_xz": 16,
            "scene_voxel_half_height": 8,
            "scene_voxel_warmup_ticks": 6,
            "status": "PENDING",
        })
        blueprint = {
            "source_p4_blueprint_sha256": source["blueprint_sha256"],
            "protocol": h9a.PROTOCOL,
            "placement_anchor": h9a.PLACEMENT_ANCHOR,
            "ground_plane": {"block_id": "minecraft:grass_block", "radius_xz": [12, 10, 14]},
        }
        source["blueprint_sha256"] = hashlib.sha256(
            json.dumps(blueprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        identity = {key: source[key] for key in (
            "episode_id", "scene_id", "scenario", "trajectory_direction", "layout_class",
            "layout_variant", "target_block_id", "target_eye_distance",
            "target_lateral_offset_m", "scene_seed", "blueprint_sha256")}
        source["scene_contract_sha256"] = hashlib.sha256(
            json.dumps({"identity": identity, "placement_anchor": h9a.PLACEMENT_ANCHOR},
                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        source["h10b_contract_sha256"] = hashlib.sha256(
            json.dumps({"identity": identity, "scene_contract_sha256": source["scene_contract_sha256"]},
                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        rows.append(source)
    return rows


def initialize() -> dict:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": h9a.PROTOCOL,
            "status": "IN_PROGRESS",
            "created_at_utc": now(),
            "data_split": "train",
            "development_or_test_accessed": False,
            "oasis_or_vae_called": False,
            "training_performed": False,
            "scope": "Six Train-only grounded valid break/place captures following PASS_H10_GROUND_PILOT.",
            "ground_surface": h9a.PLACEMENT_ANCHOR,
            "capture": {
                "max_ticks": h9a.MAX_TICKS,
                "warmup_ticks": 80,
                "rgb_interval_ticks": 2,
                "scene_voxel_versions": [0, 1, 2],
            },
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    keys = ("episode_id", "scene_id", "split", "scenario", "trajectory_direction",
            "layout_class", "layout_variant", "target_block_id", "target_eye_distance",
            "target_lateral_offset_m", "scene_seed", "blueprint_sha256",
            "scene_contract_sha256", "h10b_contract_sha256")
    if plan.get("protocol") != h9a.PROTOCOL or [
            {key: row[key] for key in keys} for row in plan["episodes"]] != [
            {key: row[key] for key in keys} for row in expected]:
        raise RuntimeError("H10-B plan identity changed")
    return plan


def validate(row: dict) -> dict:
    result = h9a.validate(row)
    session = ROOT / row["session"]
    sidecars = sorted(path.name for path in session.glob("scene_voxels_v*.json"))
    result["checks"]["train_split"] = row["split"] == "train"
    result["checks"]["three_versioned_sidecars"] = sidecars == [
        "scene_voxels_v000.json", "scene_voxels_v001.json", "scene_voxels_v002.json"]
    result["sidecars"] = sidecars
    result["pass"] = all(result["checks"].values())
    return result


def make_contact(rows: list[dict]) -> None:
    previous = h9a.OUTPUT
    try:
        h9a.OUTPUT = OUTPUT
        h9a.make_contact(rows)
        (OUTPUT / "h10g_engine_contact.png").replace(OUTPUT / "h10b_engine_contact.png")
    finally:
        h9a.OUTPUT = previous


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="capture only the first Train scene")
    parser.add_argument("--validate-existing", action="store_true")
    args = parser.parse_args()
    h9a.configure_ground_capture()
    plan = initialize()
    subprocess.run([str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
                   cwd=p4.core.MOD_DIR, check=True)
    p4.PROTOCOL = h9a.PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = OUTPUT, PLAN_PATH, NAMESPACE, h9a.MAX_TICKS
    selected = plan["episodes"][:1] if args.pilot else plan["episodes"]
    reports = {}
    for row in selected:
        if not args.validate_existing:
            p9.run_episode(plan, row)
        elif not row.get("session"):
            raise RuntimeError("--validate-existing requires a captured session")
        report = validate(row)
        reports[row["episode_id"]] = report
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(json.dumps(report, indent=2))
    make_contact(selected)
    status = "PASS_H10B_TRAIN_PILOT" if args.pilot else "PASS_H10B_TRAIN_CAPTURE"
    if not args.pilot:
        plan["status"] = status
        write_json(PLAN_PATH, plan)
    summary = {
        "protocol": h9a.PROTOCOL, "status": status, "data_split": "train",
        "development_or_test_accessed": False, "oasis_or_vae_called": False,
        "training_performed": False, "reports": reports,
        "artifacts": {"contact": "h10b_engine_contact.png"},
    }
    write_json(OUTPUT / ("pilot_report.json" if args.pilot else "report.json"), summary)
    print(json.dumps({"status": status, "episodes": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
