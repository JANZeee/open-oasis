#!/usr/bin/env python3
"""H9-B: six Train-only real-engine break/place captures.

This expands H9-A only after its semantic gate passed. It collects no Dev/Test
data and does not invoke OASIS/VAE or train a Visual Coupler.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import run_minecraft_pose_h9a_placement_pilot as h9a
import run_minecraft_pose_p4_pilot as p4
import run_minecraft_pose_p9_real_abab as p9


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_h9b_placement_train"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "state_spine_h9b_placement_train"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def expected_episodes() -> list[dict]:
    source_plan = json.loads((ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    selected = [dict(row) for row in source_plan["episodes"]
                if row["split"] == "train" and row["trajectory_direction"] == "right"]
    if len(selected) != 6:
        raise RuntimeError("H9-B requires exactly six P4 Train/right source geometries")
    rows = []
    for source in selected:
        for key in ("status", "started_at_utc", "completed_at_utc", "gradle_exit_code", "session", "error"):
            source.pop(key, None)
        source["episode_id"] = f"h9b_{source['scene_id']}_right_correct_tool_break_place"
        source["scenario"] = "correct_tool_break_place"
        source["capture_scene_voxels"] = True
        source["scene_voxel_radius_xz"] = 16
        source["scene_voxel_half_height"] = 8
        source["scene_voxel_warmup_ticks"] = 6
        blueprint = {
            "source_p4_blueprint_sha256": source["blueprint_sha256"],
            "protocol": h9a.PROTOCOL,
            "placement_anchor": h9a.PLACEMENT_ANCHOR,
        }
        source["blueprint_sha256"] = hashlib.sha256(
            json.dumps(blueprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        identity = {key: source[key] for key in (
            "episode_id", "scene_id", "scenario", "trajectory_direction",
            "layout_class", "layout_variant", "target_block_id",
            "target_eye_distance", "target_lateral_offset_m", "scene_seed",
            "blueprint_sha256")}
        source["scene_contract_sha256"] = hashlib.sha256(
            json.dumps({"identity": identity, "placement_anchor": h9a.PLACEMENT_ANCHOR},
                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        source["h9b_contract_sha256"] = hashlib.sha256(
            json.dumps({"identity": identity, "scene_contract_sha256": source["scene_contract_sha256"]},
                       sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        source["status"] = "PENDING"
        rows.append(source)
    return rows


def initialize() -> dict:
    expected = expected_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": h9a.PROTOCOL, "status": "IN_PROGRESS", "created_at_utc": now(),
            "data_split": "train", "development_or_test_accessed": False,
            "oasis_or_vae_called": False, "training_performed": False,
            "scope": "Six Train-only valid break/place trajectories following PASS_H9A_CAPTURE.",
            "placement_anchor": h9a.PLACEMENT_ANCHOR,
            "capture": {"max_ticks": h9a.MAX_TICKS, "warmup_ticks": 80,
                        "rgb_interval_ticks": 2, "scene_voxel_versions": [0, 1, 2]},
            "episodes": expected,
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    keys = ("episode_id", "scene_id", "split", "scenario", "trajectory_direction",
            "layout_class", "layout_variant", "target_block_id", "target_eye_distance",
            "target_lateral_offset_m", "scene_seed", "blueprint_sha256",
            "scene_contract_sha256", "h9b_contract_sha256")
    if plan.get("protocol") != h9a.PROTOCOL or [
            {key: row[key] for key in keys} for row in plan["episodes"]] != [
            {key: row[key] for key in keys} for row in expected]:
        raise RuntimeError("H9-B plan identity changed")
    return plan


def validate(row: dict) -> dict:
    result = h9a.validate(row)
    session = ROOT / row["session"]
    sidecars = sorted(path.name for path in session.glob("scene_voxels_v*.json"))
    checks = result["checks"]
    checks["train_split"] = row["split"] == "train"
    checks["three_versioned_sidecars"] = sidecars == [
        "scene_voxels_v000.json", "scene_voxels_v001.json", "scene_voxels_v002.json"]
    result["sidecars"] = sidecars
    result["pass"] = all(checks.values())
    return result


def make_contact(rows: list[dict]) -> None:
    """Reuse H9-A's small engine-only visual audit layout reproducibly."""
    previous = h9a.OUTPUT
    try:
        h9a.OUTPUT = OUTPUT
        h9a.make_contact(rows)
        (OUTPUT / "h9a_engine_contact.png").replace(OUTPUT / "h9b_engine_contact.png")
    finally:
        h9a.OUTPUT = previous


def main() -> None:
    plan = initialize()
    subprocess.run([str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileClientJava", "--console=plain"],
                   cwd=p4.core.MOD_DIR, check=True)
    p4.PROTOCOL = h9a.PROTOCOL
    p9.OUTPUT, p9.PLAN_PATH, p9.NAMESPACE, p9.MAX_TICKS = OUTPUT, PLAN_PATH, NAMESPACE, h9a.MAX_TICKS
    reports = {}
    for row in plan["episodes"]:
        p9.run_episode(plan, row)
        report = validate(row)
        reports[row["episode_id"]] = report
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(json.dumps(report, indent=2))
    plan["status"] = "PASS_H9B_TRAIN_CAPTURE"
    write_json(PLAN_PATH, plan)
    make_contact(plan["episodes"])
    summary = {"protocol": h9a.PROTOCOL, "status": plan["status"], "data_split": "train",
               "development_or_test_accessed": False, "oasis_or_vae_called": False,
               "training_performed": False, "reports": reports,
               "artifacts": {"contact": "h9b_engine_contact.png"}}
    write_json(OUTPUT / "report.json", summary)
    print(json.dumps({"status": summary["status"], "episodes": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
