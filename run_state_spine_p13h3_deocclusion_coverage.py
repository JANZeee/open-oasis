#!/usr/bin/env python3
"""P13-H3: read-only ray coverage audit for Train scene-voxel sidecars."""

from __future__ import annotations

import json
import math
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import run_state_spine_p13h0_voxel_visibility_audit as h0


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/state_spine_p13h2_train_scene_voxel_batch/plan.json"
OUTPUT = ROOT / "outputs/state_spine_p13h3_deocclusion_coverage"
SAMPLES_PER_FOOTPRINT = 225
PROBES = ((0, "a0_intact", "v000"), (120, "a1_intact", "v000"),
          (164, "post_destroy", "v001"), (220, "b2_destroyed", "v001"),
          (279, "a2_destroyed", "v001"))
AIR = {"minecraft:air", "minecraft:void_air"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def point_to_ray(player: dict, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    eye, forward, right, up = h0.camera_basis(player)
    horizontal = -(u - h0.WIDTH / 2.0) / (h0.WIDTH / 2.0) * h0.TAN_HORIZONTAL
    vertical = -(v - h0.HEIGHT / 2.0) / (h0.HEIGHT / 2.0) * h0.TAN_VERTICAL
    direction = forward + horizontal * right + vertical * up
    return eye, direction / np.linalg.norm(direction)


def aabb_exit(eye: np.ndarray, direction: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float | None:
    inverse = np.where(np.abs(direction) > 1.0e-9, 1.0 / direction, np.inf)
    enter = np.maximum.reduce(np.minimum((lo - eye) * inverse, (hi - eye) * inverse))
    leave = np.minimum.reduce(np.maximum((lo - eye) * inverse, (hi - eye) * inverse))
    return float(leave) if leave >= max(enter, 0.0) else None


def map_block(snapshot: dict, point: np.ndarray) -> tuple[str | None, str | None]:
    origin = np.asarray(snapshot["origin_world_xyz"], dtype=np.int64)
    shape = snapshot["shape_yzx"]
    x, y, z = np.floor(point).astype(np.int64) - origin
    height, width, _ = shape
    if not (0 <= x < width and 0 <= y < height and 0 <= z < width):
        if y >= height:
            return None, "top_exit_open_sky"
        if y < 0:
            return None, "bottom_exit_unresolved"
        return None, "side_exit_unresolved"
    index = int(y * width * width + z * width + x)
    return snapshot["palette"][snapshot["indices"][index]], None


def sample_pixels(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float64)
    stride = max(1, int(math.ceil(len(xs) / SAMPLES_PER_FOOTPRINT)))
    return np.stack((xs[::stride], ys[::stride]), axis=1).astype(np.float64)


def traverse(snapshot: dict, tick: dict, pixel: np.ndarray) -> str:
    lo, hi = h0.target_bounds(tick)
    eye, direction = point_to_ray(tick["player"], float(pixel[0]), float(pixel[1]))
    leave = aabb_exit(eye, direction, lo, hi)
    if leave is None:
        return "invalid"
    # Small fixed increments are sufficient for an audit over one bounded map;
    # no rendered result is produced from this traversal.
    for distance in np.arange(leave + 0.03, 56.0, 0.08):
        block, exited = map_block(snapshot, eye + direction * distance)
        if exited:
            return exited
        if block not in AIR:
            return "mapped_surface"
    return "no_exit_or_invalid"


def nearest_rgb(session: Path, tick_index: int) -> np.ndarray:
    rgb = read_jsonl(session / "rgb.jsonl")
    row = min(rgb, key=lambda item: abs(int(item["latest_tick_index"]) - tick_index))
    return np.asarray(Image.open(session / row["path"]).convert("RGB"))


def visual(rgb: np.ndarray, mask: np.ndarray, categories: dict[str, int], label: str) -> np.ndarray:
    image = rgb.copy()
    image[mask > 0] = (0.68 * image[mask > 0] + 0.32 * np.array([0, 190, 255])).astype(np.uint8)
    tile = Image.new("RGB", (320, 204), "white")
    tile.paste(Image.fromarray(image).resize((320, 180)), (0, 24))
    draw = ImageDraw.Draw(tile)
    resolved = categories["mapped_surface"] + categories["top_exit_open_sky"]
    total = max(sum(categories.values()), 1)
    draw.text((3, 3), f"{label} | resolved {resolved / total:.2f}", fill="black")
    return np.asarray(tile)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-plan", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--expected-episodes", type=int, default=6)
    args = parser.parse_args()
    plan = json.loads(args.source_plan.read_text())
    if not str(plan.get("status", "")).startswith("PASS_") or plan.get("data_split") != "train":
        raise RuntimeError("P13-H3 requires a passing Train-only sidecar batch")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for episode in plan["episodes"]:
        session = ROOT / episode["session"]
        ticks = read_jsonl(session / "ticks.jsonl")
        maps = {key: json.loads((session / f"scene_voxels_{key}.json").read_text()) for key in ("v000", "v001")}
        for index, phase, version in PROBES:
            tick = ticks[index]
            # After destruction recorder state remains locked, so H0 can still
            # project the same counterfactual object AABB at destroyed probes.
            mask, geometry = h0.cube_mask(tick)
            pixels = sample_pixels(mask)
            categories = {key: 0 for key in ("mapped_surface", "top_exit_open_sky", "side_exit_unresolved", "bottom_exit_unresolved", "no_exit_or_invalid", "invalid")}
            for pixel in pixels:
                categories[traverse(maps[version], tick, pixel)] += 1
            total = sum(categories.values())
            resolved = (categories["mapped_surface"] + categories["top_exit_open_sky"]) / max(total, 1)
            row = {"episode": episode["episode_id"], "scene_id": episode["scene_id"], "target_block_id": episode["target_block_id"], "tick": index, "phase": phase, "version": version, "footprint_visible": geometry["visible"], "sample_count": total, "resolved_coverage": resolved, "categories": categories}
            rows.append(row)
            if geometry["visible"] and phase in {"a1_intact", "a2_destroyed"}:
                tiles.append(visual(nearest_rgb(session, index), mask, categories, f"{episode['scene_id']} {phase}"))
    visible = [row for row in rows if row["footprint_visible"] and row["sample_count"]]
    center_return = [row for row in visible if row["phase"] in {"a1_intact", "a2_destroyed"}]
    by_episode = {episode["episode_id"]: [row for row in center_return if row["episode"] == episode["episode_id"]] for episode in plan["episodes"]}
    checks = {
        "expected_train_episode_count": len(by_episode) == args.expected_episodes,
        "all_center_return_visible": all(len(values) == 2 for values in by_episode.values()),
        "mean_resolved_coverage_ge_0p80": bool(center_return) and float(np.mean([row["resolved_coverage"] for row in center_return])) >= 0.80,
        "every_episode_mean_ge_0p60": all(float(np.mean([row["resolved_coverage"] for row in values])) >= 0.60 for values in by_episode.values() if values),
    }
    if tiles:
        columns = 3
        strips = []
        for start in range(0, len(tiles), columns):
            group = tiles[start:start + columns]
            while len(group) < columns:
                group.append(np.full_like(tiles[0], 255))
            strips.append(np.hstack(group))
        Image.fromarray(np.vstack(strips)).save(output / "coverage_contact.png")
    result = {
        "protocol": "state_spine_p13h3_deocclusion_coverage_v1", "data_split": "train",
        "dev_test_p14_accessed": False, "oasis_or_vae_called": False, "training_performed": False,
        "rows": rows,
        "aggregate": {
            "visible_probes": len(visible),
            "center_return_mean_resolved_coverage": float(np.mean([row["resolved_coverage"] for row in center_return])) if center_return else None,
            "per_episode_center_return_mean": {key: float(np.mean([row["resolved_coverage"] for row in values])) for key, values in by_episode.items() if values},
        },
        "checks": checks,
        "status": "PASS_DEOCCLUSION_GEOMETRY_COVERAGE" if all(checks.values()) else "NO_GO_DEOCCLUSION_GEOMETRY_COVERAGE",
        "artifact": "coverage_contact.png",
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "aggregate": result["aggregate"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
