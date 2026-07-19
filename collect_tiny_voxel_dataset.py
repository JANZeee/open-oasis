"""Generate a tiny, fully synchronized voxel-interaction dataset.

This is a pipeline/bridge validation set, not a Minecraft visual replacement.
All colors and geometry are generated locally without external game assets.

Output: datasets/tiny_voxel_interactions_v1/
  dataset.json, manifest.jsonl, splits.json, preview.png, preview.mp4
  episodes/<scene>_<variant>.npz
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from video_io import write_video
from voxel_schema import ACTION_KEYS, BLOCK_NAMES, CORRECT_TOOL, KEY_IDX, TOOL_NAMES


COLORS = np.array([
    [0, 0, 0], [92, 145, 65], [126, 91, 57], [125, 130, 134],
    [142, 102, 60], [205, 191, 126],
], np.float32)
def build_world(seed, target_block):
    """Return voxel/instance arrays [Y,Z,X] and the target index."""
    rng = np.random.default_rng(seed)
    y_size, z_size, x_size = 7, 18, 18
    voxels = np.zeros((y_size, z_size, x_size), np.uint8)
    instances = np.zeros_like(voxels, np.uint16)
    # Ground is deliberately simple; the target interaction is the supervision.
    voxels[0] = 2
    voxels[1] = 1
    instances[0:2] = 1
    # A few reproducible landmarks make turn-away/return observable.
    next_id = 10
    for _ in range(6):
        x = int(rng.integers(1, x_size - 1))
        z = int(rng.integers(7, z_size - 1))
        height = int(rng.integers(1, 4))
        block = int(rng.choice([3, 4, 5]))
        voxels[2:2 + height, z, x] = block
        instances[2:2 + height, z, x] = next_id
        next_id += 1
    target = (2, 5, x_size // 2)  # y,z,x; directly ahead of the camera
    voxels[target] = target_block
    instances[target] = 100
    return voxels, instances, target


def camera_rays(width, height, yaw_deg, pitch_deg, fov_deg=75.0):
    yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
    forward = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                        np.cos(yaw) * np.cos(pitch)], np.float32)
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)], np.float32)
    up = np.cross(forward, right).astype(np.float32)
    xs = (np.arange(width, dtype=np.float32) + 0.5) / width * 2 - 1
    ys = 1 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2
    xx, yy = np.meshgrid(xs, ys)
    tan_y = np.tan(np.deg2rad(fov_deg) / 2)
    tan_x = tan_y * width / height
    rays = (forward + xx[..., None] * tan_x * right + yy[..., None] * tan_y * up)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True) + 1e-8
    return rays


def render(voxels, instances, camera, width, height, max_depth=16.0):
    """Vectorized first-hit voxel ray marcher."""
    cx, cy, cz, yaw, pitch, fov = camera
    rays = camera_rays(width, height, yaw, pitch, fov)
    origin = np.array([cx, cy, cz], np.float32)
    depth = np.full((height, width), max_depth, np.float32)
    semantic = np.zeros((height, width), np.uint8)
    instance = np.zeros((height, width), np.uint16)
    unresolved = np.ones((height, width), bool)
    y_size, z_size, x_size = voxels.shape
    x_offset = x_size // 2
    for distance in np.arange(0.15, max_depth, 0.12, dtype=np.float32):
        if not unresolved.any():
            break
        p = origin + rays * distance
        xi = np.floor(p[..., 0] + x_offset).astype(np.int16)
        yi = np.floor(p[..., 1]).astype(np.int16)
        zi = np.floor(p[..., 2]).astype(np.int16)
        valid = ((xi >= 0) & (xi < x_size) & (yi >= 0) & (yi < y_size)
                 & (zi >= 0) & (zi < z_size))
        sampled = np.zeros((height, width), np.uint8)
        sampled_inst = np.zeros((height, width), np.uint16)
        sampled[valid] = voxels[yi[valid], zi[valid], xi[valid]]
        sampled_inst[valid] = instances[yi[valid], zi[valid], xi[valid]]
        hit = unresolved & (sampled > 0)
        depth[hit] = distance
        semantic[hit] = sampled[hit]
        instance[hit] = sampled_inst[hit]
        unresolved[hit] = False

    # Original pixel-art palette and a deterministic sky gradient.
    row = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    sky_top = np.array([104, 159, 226], np.float32)
    sky_bottom = np.array([190, 213, 235], np.float32)
    rgb = np.broadcast_to(sky_top * (1 - row) + sky_bottom * row,
                          (height, width, 3)).copy()
    hit = semantic > 0
    shade = np.clip(1.12 - depth / max_depth * 0.45, 0.58, 1.0)
    rgb[hit] = COLORS[semantic[hit]] * shade[hit, None]
    # Subtle code-generated checker gives the raycaster spatial detail.
    yy, xx = np.indices((height, width))
    checker = (((xx // 4 + yy // 4) & 1) * 7 - 3).astype(np.float32)
    rgb[hit] += checker[hit, None]
    return np.clip(rgb, 0, 255).astype(np.uint8), depth, semantic, instance


def episode(scene_id, variant, frames=32, width=128, height=72):
    seed = 1000 + scene_id
    target_block = [2, 3, 4, 5][scene_id % 4]
    correct_tool = CORRECT_TOOL[target_block]
    selected_tool = correct_tool if variant == "break" else (
        (correct_tool % 3) + 1 if variant == "wrong_tool" else correct_tool)
    voxels, instances, target = build_world(seed, target_block)
    initial_voxels = voxels.copy()
    camera = np.array([0.0, 2.55, 0.4, 0.0, -4.0, 75.0], np.float32)
    break_progress = 0.0

    rgb_seq, depth_seq, semantic_seq, instance_seq = [], [], [], []
    action_seq, camera_seq, voxel_seq = [], [], []
    target_present, progress_seq, hit_id_seq, hit_depth_seq = [], [], [], []
    tool_seq = []
    for t in range(frames):
        rgb, depth, semantic, instance = render(voxels, instances, camera, width, height)
        action = np.zeros(len(ACTION_KEYS), np.float32)
        if t == 1:
            action[KEY_IDX[f"hotbar.{selected_tool}"]] = 1.0
        if 5 <= t <= 9 and variant != "no_attack":
            action[KEY_IDX["attack"]] = 1.0
        if 11 <= t <= 18:
            action[KEY_IDX["cameraY"]] = 0.30
        elif 21 <= t <= 28:
            action[KEY_IDX["cameraY"]] = -0.30

        rgb_seq.append(rgb)
        depth_seq.append(depth.astype(np.float16))
        semantic_seq.append(semantic)
        instance_seq.append(instance)
        action_seq.append(action.astype(np.float16))
        camera_seq.append(camera.copy())
        voxel_seq.append(voxels.copy())
        present = bool(voxels[target] != 0)
        target_present.append(present)
        progress_seq.append(break_progress)
        tool_seq.append(selected_tool)
        hit_id_seq.append(int(instance[height // 2, width // 2]))
        hit_depth_seq.append(float(depth[height // 2, width // 2]))

        # Apply action_t after observing frame/state_t, producing state_(t+1).
        camera[3] += float(action[KEY_IDX["cameraY"]]) * (10.0 / 0.30)
        if action[KEY_IDX["attack"]] and present:
            gain = 0.40 if selected_tool == correct_tool else 0.08
            break_progress = min(1.0, break_progress + gain)
            if break_progress >= 1.0:
                voxels[target] = 0
                instances[target] = 0

    arrays = {
        "rgb": np.stack(rgb_seq), "depth": np.stack(depth_seq),
        "semantic": np.stack(semantic_seq), "instance": np.stack(instance_seq),
        "actions": np.stack(action_seq), "camera": np.stack(camera_seq),
        "local_voxels": np.stack(voxel_seq), "initial_voxels": initial_voxels,
        "target_present": np.asarray(target_present, np.uint8),
        "break_progress": np.asarray(progress_seq, np.float16),
        "selected_tool": np.asarray(tool_seq, np.uint8),
        "center_hit_instance": np.asarray(hit_id_seq, np.uint16),
        "center_hit_depth": np.asarray(hit_depth_seq, np.float16),
        "target_index_yzx": np.asarray(target, np.int16),
    }
    summary = {
        "episode_id": f"scene{scene_id:02d}_{variant}", "scene_id": scene_id,
        "world_seed": seed, "variant": variant, "frames": frames,
        "target_block": BLOCK_NAMES[target_block], "selected_tool": TOOL_NAMES[selected_tool],
        "correct_tool": TOOL_NAMES[correct_tool], "target_broken": not bool(target_present[-1]),
    }
    return arrays, summary


def main(args):
    root = Path(args.output)
    episode_dir = root / "episodes"
    episode_dir.mkdir(parents=True, exist_ok=True)
    summaries, preview_frames = [], []
    variants = ("break", "wrong_tool", "no_attack")
    # Scene-level split: every split contains multiple counterfactual triplets.
    # Train sees all four target block classes; val/test use entirely unseen layouts.
    split_scenes = {"train": list(range(6)), "val": list(range(6, 9)),
                    "test": list(range(9, 12))}
    splits = {name: [] for name in split_scenes}
    for scene_id in range(12):
        for variant in variants:
            arrays, summary = episode(scene_id, variant, args.frames, args.width, args.height)
            path = episode_dir / f"{summary['episode_id']}.npz"
            np.savez_compressed(path, **arrays)
            summary["path"] = str(path.relative_to(root))
            summary["bytes"] = path.stat().st_size
            summaries.append(summary)
            split = next(name for name, scenes in split_scenes.items() if scene_id in scenes)
            splits[split].append(summary["episode_id"])
            if scene_id == 0 and variant == "break":
                preview_frames = list(arrays["rgb"])

    dataset = {
        "name": "tiny_voxel_interactions_v1", "version": 1,
        "purpose": "bridge/condition-adapter pipeline validation; not photorealistic training",
        "provenance": "fully procedural; no external textures or Minecraft assets",
        "resolution": [args.height, args.width], "fps": 8, "frames_per_episode": args.frames,
        "episodes": len(summaries), "total_frames": len(summaries) * args.frames,
        "action_keys": ACTION_KEYS, "block_names": BLOCK_NAMES, "tool_names": TOOL_NAMES,
        "action_alignment": "action[t] transitions state[t] to state[t+1]",
        "camera_layout": ["x", "eye_y", "z", "yaw_deg", "pitch_deg", "vertical_fov_deg"],
        "array_schema": {
            "rgb": "uint8[T,H,W,3]", "depth": "float16[T,H,W], block units",
            "semantic": "uint8[T,H,W]", "instance": "uint16[T,H,W]",
            "actions": "float16[T,25]", "camera": "float32[T,6]",
            "local_voxels": "uint8[T,Y,Z,X]", "target_present": "uint8[T]",
            "break_progress": "float16[T]",
        },
    }
    (root / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    (root / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in summaries:
            f.write(json.dumps(row) + "\n")

    preview = np.stack(preview_frames)
    preview_up = np.stack([cv2.resize(x, (args.width * 4, args.height * 4),
                                      interpolation=cv2.INTER_NEAREST) for x in preview])
    write_video(root / "preview.mp4", preview_up, fps=8)
    picks = [0, 5, 10, 15, 20, 25, 31]
    contact = np.concatenate([preview_up[min(i, len(preview_up) - 1)] for i in picks], axis=1)
    cv2.imwrite(str(root / "preview.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    total_mb = sum(x["bytes"] for x in summaries) / 1024 ** 2
    print(json.dumps({**dataset, "compressed_episode_mb": round(total_mb, 2)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="datasets/tiny_voxel_interactions_v1")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=72)
    p.add_argument("--frames", type=int, default=32)
    main(p.parse_args())
