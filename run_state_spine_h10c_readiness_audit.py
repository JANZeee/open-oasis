#!/usr/bin/env python3
"""Read-only H10 training-readiness gate for grounded de-occlusion data."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/state_spine_h10_ground_placement_train"
COVERAGE = ROOT / "outputs/state_spine_h10c_ground_readiness_audit/coverage/report.json"
OUTPUT = ROOT / "outputs/state_spine_h10c_ground_readiness_audit"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def target_id(snapshot: dict, target: list[int]) -> str:
    origin = snapshot["origin_world_xyz"]
    height, width, _ = snapshot["shape_yzx"]
    x, y, z = (target[0] - origin[0], target[1] - origin[1], target[2] - origin[2])
    if not (0 <= x < width and 0 <= y < height and 0 <= z < width):
        raise RuntimeError("controlled target is outside a H10 sidecar")
    index = int(y * width * width + z * width + x)
    return snapshot["palette"][int(snapshot["indices"][index])]


def main() -> None:
    plan = json.loads((SOURCE / "plan.json").read_text())
    capture = json.loads((SOURCE / "report.json").read_text())
    coverage = json.loads(COVERAGE.read_text())
    rows = []
    for episode in plan["episodes"]:
        session = ROOT / episode["session"]
        ticks = read_jsonl(session / "ticks.jsonl")
        rgb = read_jsonl(session / "rgb.jsonl")
        target = ticks[0]["tracked_voxel"]["block_pos"]
        snapshots = [json.loads((session / f"scene_voxels_v{version:03d}.json").read_text())
                     for version in range(3)]
        events = [(int(tick["index"]), event["type"]) for tick in ticks
                  for event in tick["tracked_voxel"]["events"]]
        ids = [target_id(snapshot, target) for snapshot in snapshots]
        support_id = target_id(
            snapshots[1], [target[0], target[1] - 1, target[2]])
        rgb_ticks = {int(item["latest_tick_index"]) for item in rgb}
        placement_hit = ticks[169]["center_hit"]
        rows.append({
            "episode": episode["episode_id"], "scene_id": episode["scene_id"],
            "target_block_id": episode["target_block_id"], "ticks": len(ticks),
            "rgb": len(rgb), "events": events, "sidecar_target_ids": ids,
            "grounded_lifecycle": ids == [episode["target_block_id"], "minecraft:air", episode["target_block_id"]],
            "supervision_rgb_ticks_available": all(tick in rgb_ticks for tick in (138, 164, 172)),
            "destroyed_support_is_grass": support_id == "minecraft:grass_block",
            "placement_hits_grass_top": (
                placement_hit.get("block_pos") == [target[0], target[1] - 1, target[2]]
                and placement_hit.get("face") == "up"
                and placement_hit.get("block_id") == "minecraft:grass_block"),
        })
    checks = {
        "h10b_capture_pass": capture.get("status") == "PASS_H10B_TRAIN_CAPTURE",
        "six_train_only_episodes": len(rows) == 6 and all(row["scene_id"].startswith("p4_t") for row in rows),
        "rgb_state_geometry_aligned": all(
            row["ticks"] == 280 and row["rgb"] >= 138
            and row["events"] == [(160, "block_destroyed"), (170, "block_placed")]
            and row["grounded_lifecycle"] and row["supervision_rgb_ticks_available"]
            and row["destroyed_support_is_grass"] and row["placement_hits_grass_top"]
            for row in rows),
        "geometry_coverage_pass": coverage.get("status") == "PASS_DEOCCLUSION_GEOMETRY_COVERAGE",
        "coverage_mean_ge_0p95": (
            float(coverage["aggregate"]["center_return_mean_resolved_coverage"]) >= 0.95),
    }
    status = "PASS_H10C_GROUND_TRAIN_CACHE_AUTHORIZED" if all(checks.values()) else "NO_GO_H10C_GROUND_TRAIN_CACHE"
    result = {
        "protocol": "state_spine_h10c_readiness_audit_v1", "status": status,
        "data_split": "train", "development_or_test_accessed": False,
        "oasis_or_vae_called": False, "training_performed": False,
        "checks": checks, "episodes": rows, "coverage": coverage["aggregate"],
        "decision": {
            "build_train_cache": all(checks.values()),
            "train_visual_coupler": False,
            "reason": (
                "H10's grounded grass makes de-occluded target rays locally resolvable. "
                "The next necessary gate is frozen-VAE cache construction; no old v7 checkpoint is reused."),
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": status, "checks": checks, "coverage": result["coverage"]}, indent=2))


if __name__ == "__main__":
    main()
