"""稀疏 yaw 关键帧记忆：验证不同返回速度与 latent 插值。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import endpoint_metrics
from exp_reverse_control import restore, snapshot
from oasis_engine import OasisEngine, make_action
from trajectory_memory import YawKeyframeMemory, visual_yaw_step
from video_io import write_video

ROOT = Path(__file__).resolve().parent


def temporal_metrics(frames):
    diffs = [float(np.abs(frames[i].astype(np.int16) -
                          frames[i - 1].astype(np.int16)).mean())
             for i in range(1, len(frames))]
    return dict(diff_mean=round(float(np.mean(diffs)), 3),
                diff_max=round(float(np.max(diffs)), 3))


def replay_variant(eng, ref, away, memory, action_magnitude):
    target = memory.max_yaw
    step_size = max(memory.step_size_for_action(action_magnitude), 0.05)
    frames = [away]
    times = []
    while target > 1e-6:
        target = max(0.0, target - step_size)
        latent = memory.sample(target)
        result = eng.step_replay_latent(latent, make_action(yaw=-action_magnitude))
        frames.append(result["frame"])
        times.append(result["seconds_raw"])
    returned = frames[-1]
    for _ in range(8):
        frames.append(eng.step(make_action())["frame"])
    return dict(frames=frames, returned=returned, replay_steps=len(times),
                sec_per_replay_frame=float(np.mean(times)), step_size=step_size)


def run(args):
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    ref = eng.reset(args.prompt)
    memory = YawKeyframeMemory(interval=args.interval)
    memory.start(eng.latents[:, -1:], action_magnitude=0.30)
    departure_frames = [ref]
    prev = ref
    for i in range(20):
        frame = eng.step(make_action(yaw=0.30))["frame"]
        delta = visual_yaw_step(prev, frame)
        memory.record_step(delta, eng.latents[:, -1:], force=(i == 19))
        departure_frames.append(frame)
        prev = frame
    memory.finalize(eng.latents[:, -1:])
    for _ in range(4):
        away = eng.step(make_action())["frame"]
    branch = snapshot(eng)

    report = dict(interval=args.interval, keyframes=len(memory.latents),
                  memory_mb=round(memory.memory_mb, 3),
                  departure_yaw=round(memory.max_yaw, 3),
                  median_step_deg=round(memory.median_step_deg, 3), variants=[])
    rows = []
    for name, magnitude in [("half_speed", 0.15), ("same_speed", 0.30),
                            ("fast_return", 0.40)]:
        restore(eng, branch)
        result = replay_variant(eng, ref, away, memory, magnitude)
        returned_m, _ = endpoint_metrics(ref, result["returned"], away=away)
        tail_m, _ = endpoint_metrics(ref, result["frames"][-1])
        item = dict(name=name, action_magnitude=magnitude,
                    replay_steps=result["replay_steps"],
                    step_size_deg=round(result["step_size"], 3),
                    sec_per_replay_frame=round(result["sec_per_replay_frame"], 4),
                    temporal=temporal_metrics(result["frames"]),
                    returned=returned_m, tail8=tail_m)
        report["variants"].append(item)
        print(item)
        full = departure_frames + [away] + result["frames"][1:]
        write_video(outdir / f"{name}.mp4", full, fps=8)
        picks = [0, 20, 21,
                 21 + max(1, result["replay_steps"] // 2),
                 21 + result["replay_steps"], len(full) - 1]
        tiles = []
        for idx in picks:
            tile = cv2.cvtColor(cv2.resize(full[idx], (256, 144)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{name} f{idx}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 0), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(json.dumps(report, ensure_ascii=False))
    print(f"[keyframe-replay] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/keyframe_replay")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--interval", type=int, default=3)
    run(p.parse_args())
