"""短期轨迹 latent replay：物体出画后沿精确反向动作恢复历史视角。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import endpoint_metrics
from exp_reverse_control import restore, snapshot
from oasis_engine import OasisEngine, make_action
from video_io import write_video

ROOT = Path(__file__).resolve().parent


def finish_baseline(eng, ref, away, reverse_steps=20):
    frames = [ref, away]
    for _ in range(reverse_steps):
        frames.append(eng.step(make_action(yaw=-0.30))["frame"])
    return_frame = frames[-1]
    for _ in range(8):
        frames.append(eng.step(make_action())["frame"])
    return frames, return_frame


def finish_replay(eng, ref, away, memory):
    frames = [ref, away]
    times = []
    # memory[0]=reset latent, memory[20]=转开后的 latent；每步回退一个历史状态。
    for idx in range(len(memory) - 2, -1, -1):
        result = eng.step_replay_latent(memory[idx], make_action(yaw=-0.30))
        frames.append(result["frame"])
        times.append(result["seconds_raw"])
    return_frame = frames[-1]
    for _ in range(8):
        frames.append(eng.step(make_action())["frame"])
    return frames, return_frame, times


def run(args):
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    ref = eng.reset(args.prompt)
    memory = [eng.latents[:, -1:].clone()]
    departure_frames = [ref]
    for _ in range(20):
        frame = eng.step(make_action(yaw=0.30))["frame"]
        departure_frames.append(frame)
        memory.append(eng.latents[:, -1:].clone())
    for _ in range(4):
        away = eng.step(make_action())["frame"]
    branch = snapshot(eng)

    baseline_frames, baseline_return = finish_baseline(eng, ref, away)
    baseline_return_m, _ = endpoint_metrics(ref, baseline_return, away=away)
    baseline_tail_m, _ = endpoint_metrics(ref, baseline_frames[-1])

    restore(eng, branch)
    replay_frames, replay_return, replay_times = finish_replay(eng, ref, away, memory)
    replay_return_m, _ = endpoint_metrics(ref, replay_return, away=away)
    replay_tail_m, _ = endpoint_metrics(ref, replay_frames[-1])

    latent_mb = sum(x.numel() * x.element_size() for x in memory) / (1024 ** 2)
    report = dict(memory_frames=len(memory), memory_mb=round(latent_mb, 3),
                  baseline=dict(returned=baseline_return_m, tail8=baseline_tail_m),
                  replay=dict(returned=replay_return_m, tail8=replay_tail_m,
                              sec_per_replay_frame=round(float(np.mean(replay_times)), 4)))
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    # 视频保留完整 departure，之后接 baseline/replay 的 return+tail。
    rows = []
    for name, branch_frames in [("baseline", baseline_frames), ("replay", replay_frames)]:
        full = departure_frames + [away] + branch_frames[2:]
        write_video(outdir / f"{name}.mp4", full, fps=8)
        picks = [0, 20, 21, 21 + 10, 21 + 20, len(full) - 1]
        tiles = []
        for idx in picks:
            tile = cv2.cvtColor(cv2.resize(full[idx], (256, 144)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{name} f{idx}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 255, 0), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(json.dumps(report, ensure_ascii=False))
    print(f"[trajectory-replay] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/trajectory_replay")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
