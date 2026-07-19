"""测量模型实际可达到的视觉转角，而不是动作常数标称角度。

对 yaw 幅度/action_scale 做同噪声扫描，逐帧用上半幅中位光流积分视觉 yaw，
并输出接触表和 JSON。目标是找到“物体确实能出画且画面未崩”的最大转向配置。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import endpoint_metrics
from oasis_engine import DEFAULT_FOV_DEG, OasisEngine, make_action

ROOT = Path(__file__).resolve().parent


def visual_yaw_step(prev_rgb, cur_rgb):
    prev = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    cur = cv2.cvtColor(cur_rgb, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    h, w = prev.shape
    # 排除 HUD、边缘和手持物，使用静态世界的稳健中位数。
    roi = flow[int(h * 0.08):int(h * 0.78), int(w * 0.08):int(w * 0.82), 0]
    dx = float(np.median(roi))
    return -dx / (w / DEFAULT_FOV_DEG)


def run(args):
    configs = [
        dict(name="yaw20_scale10", yaw=0.20, scale=1.0),
        dict(name="yaw30_scale10", yaw=0.30, scale=1.0),
        dict(name="yaw35_scale15", yaw=0.35, scale=1.5),
        dict(name="yaw35_scale20", yaw=0.35, scale=2.0),
    ]
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    report, rows = [], []
    for cfg in configs:
        eng.action_scale = cfg["scale"]
        ref = eng.reset(args.prompt)
        frames = [ref]
        yaw_steps = []
        action = make_action(yaw=cfg["yaw"])
        for _ in range(args.frames):
            frame = eng.step(action)["frame"]
            yaw_steps.append(visual_yaw_step(frames[-1], frame))
            frames.append(frame)
        cumulative = np.cumsum(yaw_steps)
        end_metrics, _ = endpoint_metrics(ref, frames[-1])
        item = {**cfg,
                "visual_yaw_deg": round(float(cumulative[-1]), 3),
                "peak_visual_yaw_deg": round(float(cumulative.max()), 3),
                "last5_deg_per_frame": round(float(np.mean(yaw_steps[-5:])), 4),
                "yaw_steps": [round(float(x), 4) for x in yaw_steps],
                "end_world_ssim": end_metrics["world_ssim"],
                "end_registration_inliers": end_metrics["registration"]["inliers"],
                "lat_std": round(float(eng.latents[:, -1].std().item()), 4)}
        report.append(item)
        print(item)
        tiles = []
        for idx in [0, 5, 10, 15, args.frames]:
            tile = cv2.cvtColor(cv2.resize(frames[idx], (256, 144)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{cfg['name']} f{idx}", (4, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(f"[turn-capacity] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/turn_capacity")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=20)
    run(p.parse_args())
