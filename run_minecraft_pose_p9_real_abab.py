#!/usr/bin/env python3
"""Collect the existing P4 camera path through its real A->B->A->B phases."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import run_minecraft_pose_p4_pilot as p4


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_p9_real_abab_dev"
PLAN_PATH = OUTPUT / "plan.json"
NAMESPACE = "p9_real_abab_dev"
MAX_TICKS = 240
EPISODE_IDS = ("p4_d00_right", "p4_d00_left", "p4_d01_right", "p4_d01_left")
DATA_SPLIT = "dev"


def configure(split: str) -> None:
    """Select the immutable P4 split without changing the collection protocol."""
    global DATA_SPLIT, OUTPUT, PLAN_PATH, NAMESPACE, EPISODE_IDS
    DATA_SPLIT = split
    tag = "p9_real_abab_dev" if split == "dev" else "p11_real_abab_test"
    OUTPUT = ROOT / f"outputs/state_spine_{tag}"
    PLAN_PATH = OUTPUT / "plan.json"
    NAMESPACE = tag
    source = json.loads((ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    EPISODE_IDS = tuple(row["episode_id"] for row in source["episodes"] if row["split"] == split)
    if not EPISODE_IDS:
        raise RuntimeError(f"no P4 {split} episodes found")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def source_episodes() -> list[dict]:
    plan = json.loads((ROOT / "outputs/state_spine_p4_natural_pose_batch/plan.json").read_text())
    rows = {row["episode_id"]: row for row in plan["episodes"]}
    selected = [dict(rows[episode_id]) for episode_id in EPISODE_IDS]
    if any(row["split"] != DATA_SPLIT for row in selected):
        raise RuntimeError(f"collector split mismatch: expected {DATA_SPLIT}")
    return selected


def initialize() -> dict:
    expected = source_episodes()
    if not PLAN_PATH.exists():
        plan = {
            "protocol": f"state_spine_real_abab_{DATA_SPLIT}_v1",
            "status": "IN_PROGRESS", "created_at_utc": now(),
            "scope": f"P4 {DATA_SPLIT}-only real A->B->A->B capture",
            "capture": {"max_ticks": MAX_TICKS, "warmup_ticks": 80,
                        "rgb_interval_ticks": 2, "resolution": [640, 360]},
            "episodes": [{**row, "status": "PENDING"} for row in expected],
        }
        write_json(PLAN_PATH, plan)
        return plan
    plan = json.loads(PLAN_PATH.read_text())
    if [row["episode_id"] for row in plan["episodes"]] != list(EPISODE_IDS):
        raise RuntimeError("real A->B->A->B plan identity changed")
    return plan


def run_episode(plan: dict, row: dict) -> None:
    if row["status"] == "PASS":
        return
    if row["status"] != "PENDING":
        raise RuntimeError(f"cannot run {row['episode_id']} from {row['status']}")
    p4.core.reset_world()
    root = p4.core.SESSIONS / NAMESPACE
    before = {path.name for path in root.iterdir() if path.is_dir()} if root.exists() else set()
    log = OUTPUT / "logs" / f"{row['episode_id']}.log"
    scenario = str(row.get("scenario", "no_attack"))
    command = [
        str(p4.core.MOD_DIR / "gradle_mc.sh"), "runClient", "--console=plain",
        f"-PrecorderProtocol={p4.PROTOCOL}",
        f"-PrecorderTrajectoryDirection={row['trajectory_direction']}",
        f"-PrecorderMaxTicks={MAX_TICKS}", f"-PrecorderScenario={scenario}",
        f"-PrecorderScenarioVariant={int(row.get('scenario_variant', 0))}", f"-PrecorderGroupId={row['scene_id']}",
        "-PrecorderArenaVariant=0", f"-PrecorderLayoutVariant={row['layout_variant']}",
        f"-PrecorderLayoutClass={row['layout_class']}", f"-PrecorderSceneId={row['scene_id']}",
        f"-PrecorderSceneSeed={row['scene_seed']}",
        f"-PrecorderBlueprintSha256={row['blueprint_sha256']}",
        f"-PrecorderSceneContractSha256={row['scene_contract_sha256']}",
        f"-PrecorderTargetEyeDistance={row['target_eye_distance']}",
        f"-PrecorderTargetLateralOffsetM={row['target_lateral_offset_m']}",
        f"-PrecorderSessionNamespace={NAMESPACE}", f"-PrecorderTargetBlockId={row['target_block_id']}",
        f"-PrecorderTargetX={p4.TARGET[0]}", f"-PrecorderTargetY={p4.TARGET[1]}",
        f"-PrecorderTargetZ={p4.TARGET[2]}", "-PrecorderRevisitYawOffsetDeg=0",
        "-PrecorderRevisitPitchOffsetDeg=0", "-PrecorderWarmupTicks=80",
        "-PrecorderRgbIntervalTicks=2",
    ]
    # H12 reference/evaluation collection uses this explicit capture metadata
    # to select a different scripted camera schedule.  Historical callers do
    # not pass it and retain the Gradle default, so their invocation is
    # unchanged.
    if "capture_role" in row:
        command.append(f"-PrecorderCaptureRole={row['capture_role']}")
    # Opt-in only: later geometry studies may request two bounded static scene
    # voxel sidecars (initial state and each authoritative version change).
    # Historical P9/P13 captures do not set this flag and therefore keep their
    # exact recorder invocation unchanged.
    if bool(row.get("capture_scene_voxels", False)):
        command.append("-PrecorderCaptureSceneVoxels=true")
        if "scene_voxel_radius_xz" in row:
            command.append(f"-PrecorderSceneVoxelRadiusXZ={int(row['scene_voxel_radius_xz'])}")
        if "scene_voxel_half_height" in row:
            command.append(f"-PrecorderSceneVoxelHalfHeight={int(row['scene_voxel_half_height'])}")
        if "scene_voxel_warmup_ticks" in row:
            command.append(f"-PrecorderSceneVoxelWarmupTicks={int(row['scene_voxel_warmup_ticks'])}")
        if "scene_voxel_anchor_ticks" in row:
            anchor_ticks = ",".join(str(int(tick)) for tick in row["scene_voxel_anchor_ticks"])
            command.append(f"-PrecorderSceneVoxelAnchorTicks={anchor_ticks}")
    if bool(row.get("capture_depth", False)):
        command.extend(("-PrecorderCaptureDepth=true", f"-PrecorderDepthIntervalTicks={int(row.get('depth_interval_ticks', 4))}", f"-PrecorderDepthDownscale={int(row.get('depth_downscale', 4))}"))
    if bool(row.get("capture_surface_roi", False)):
        command.extend((
            "-PrecorderCaptureSurfaceRoi=true",
            f"-PrecorderSurfaceRoiIntervalTicks={int(row.get('surface_roi_interval_ticks', 14))}",
            f"-PrecorderSurfaceRoiPhaseTicks={int(row.get('surface_roi_phase_ticks', 0))}",
            f"-PrecorderSurfaceRoiMinimumStride={int(row.get('surface_roi_minimum_stride', 4))}",
            f"-PrecorderSurfaceRoiMaximumGridSide={int(row.get('surface_roi_maximum_grid_side', 96))}",
        ))
    row["status"], row["started_at_utc"] = "RUNNING", now()
    write_json(PLAN_PATH, plan)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        completed = subprocess.run(command, cwd=p4.core.MOD_DIR, stdout=handle,
                                   stderr=subprocess.STDOUT, check=False)
    after = {path.name for path in root.iterdir() if path.is_dir()} if root.exists() else set()
    created = sorted(after - before)
    row["gradle_exit_code"], row["completed_at_utc"] = completed.returncode, now()
    if completed.returncode != 0 or len(created) != 1:
        row["status"] = "FAIL"
        row["error"] = f"gradle={completed.returncode}, sessions={created}"
        write_json(PLAN_PATH, plan)
        raise RuntimeError(f"capture failed: inspect {log}")
    row["session"], row["status"] = str((root / created[0]).relative_to(ROOT)), "CAPTURED"
    write_json(PLAN_PATH, plan)


def validate(row: dict) -> tuple[dict, list[tuple[int, np.ndarray]]]:
    session = ROOT / row["session"]
    manifest = json.loads((session / "manifest.json").read_text())
    ticks = p4.load_jsonl(session / "ticks.jsonl")
    rgb = p4.load_jsonl(session / "rgb.jsonl")
    yaw = np.asarray([float(item["player"]["yaw_deg"]) for item in ticks])
    rel = ((yaw - yaw[0] + 180.0) % 360.0) - 180.0
    direction = 1.0 if row["trajectory_direction"] == "right" else -1.0
    commands = np.asarray([float(item["camera_command"]["yaw_delta_deg"]) for item in ticks])
    action_yaw = np.asarray([float(item["controller_action_25d"][16]) for item in ticks])
    checks = {
        "manifest_complete": manifest.get("complete") is True,
        "schema_v2": manifest.get("schema_version") == 2,
        "tick_count": len(ticks) == MAX_TICKS,
        "rgb_count": len(rgb) >= 118,
        "zero_rgb_drops": manifest.get("rgb_drop_records") == 0,
        "protocol": manifest.get("controlled_protocol") == p4.PROTOCOL,
        "scene": manifest.get("controlled_scene_id") == row["scene_id"],
        "b1_away": float(np.median(rel[78:94])) * direction > 90.0,
        "a1_return": abs(float(np.median(rel[136:152]))) < 1.0,
        "b2_away": float(np.median(rel[218:234])) * direction > 90.0,
        "action_index_and_sign": bool(np.allclose(action_yaw, np.clip(commands / 40.0, -1.0, 1.0), atol=1e-6)),
    }
    selected = []
    for tick in (0, 40, 80, 120, 140, 180, 220, 238):
        source = min(rgb, key=lambda item: abs(int(item["latest_tick_index"]) - tick))
        selected.append((int(source["latest_tick_index"]), np.asarray(Image.open(session / source["path"]).convert("RGB"))))
    return {"episode_id": row["episode_id"], "pass": all(checks.values()), "checks": checks,
            "metrics": {"ticks": len(ticks), "rgb": len(rgb), "b1_yaw_deg": float(np.median(rel[78:94])),
                        "return_yaw_deg": float(np.median(rel[136:152])), "b2_yaw_deg": float(np.median(rel[218:234]))}}, selected


def contact(reports: dict[str, tuple[dict, list[tuple[int, np.ndarray]]]]) -> None:
    rows = []
    for episode_id in EPISODE_IDS:
        tiles = []
        for tick, frame in reports[episode_id][1]:
            tile = Image.new("RGB", (256, 166), "white")
            tile.paste(Image.fromarray(frame).resize((256, 144)), (0, 22))
            ImageDraw.Draw(tile).text((4, 5), f"{episode_id} | tick {tick}", fill="black")
            tiles.append(np.asarray(tile))
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).save(OUTPUT / "real_abab_contact.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--pilot", action="store_true", help="capture only the first selected episode")
    parsed = parser.parse_args()
    configure(parsed.split)
    plan = initialize()
    subprocess.run([str(p4.core.MOD_DIR / "gradle_mc.sh"), "compileJava", "--console=plain"], cwd=p4.core.MOD_DIR, check=True)
    selected = [row for row in plan["episodes"] if not parsed.pilot or row["episode_id"] == EPISODE_IDS[0]]
    for row in selected:
        run_episode(plan, row)
        report, _ = validate(row)
        row["status"] = "PASS" if report["pass"] else "FAIL"
        write_json(PLAN_PATH, plan)
        if not report["pass"]:
            raise RuntimeError(f"P9 pilot/episode validation failed: {report}")
    if parsed.pilot:
        print(json.dumps({"status": f"PASS_{DATA_SPLIT.upper()}_PILOT", "episode": EPISODE_IDS[0]}, indent=2))
        return
    reports = {row["episode_id"]: validate(row) for row in plan["episodes"]}
    contact(reports)
    final = {"protocol": f"state_spine_real_abab_{DATA_SPLIT}_v1", "status": "PASS_REAL_ABAB_CAPTURE",
             "test_accessed": DATA_SPLIT == "test", "reports": {key: value[0] for key, value in reports.items()},
             "artifacts": {"contact": "real_abab_contact.png", "plan": "plan.json"}}
    write_json(OUTPUT / "report.json", final)
    print(json.dumps({"status": final["status"], "test_accessed": final["test_accessed"]}, indent=2))


if __name__ == "__main__":
    main()
