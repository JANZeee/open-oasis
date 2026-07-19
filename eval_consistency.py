"""短期实例一致性评测：静止保持 + 转开/转回。

与 eval_rollout.py 的全局锐度/直方图互补。本脚本先用 ORB+RANSAC 把终帧
配准回首帧，再分别检查世界区域、左右区域、HUD 与手持物区域；因此不会把
几像素的相机残差误判成世界漂移，也能抓到“木块消失、手持物变栅栏”这类
全局统计看不见的身份变化。

    .venv/bin/python eval_consistency.py

输出 outputs/consistency_sampling/{metrics.json,contact.png}
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_spin import _ssim
from oasis_engine import OasisEngine, make_action

ROOT = Path(__file__).resolve().parent


def yaw_loop_script():
    """21 步：安顿→右转→停→镜像转回；终帧应接近起始视角。"""
    return ([make_action()] * 2 +
            [make_action(yaw=0.08)] * 8 +
            [make_action()] * 3 +
            [make_action(yaw=-0.08)] * 8)


def still_script(n=21):
    return [make_action()] * n


def _align_to_ref(ref, cur):
    """估计 cur→ref 的 2D 相似变换，并返回对齐帧与配准诊断。"""
    h, w = ref.shape[:2]
    roi_h = int(h * 0.88)  # 排除 HUD
    a = cv2.cvtColor(ref[:roi_h], cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(cur[:roi_h], cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return cur, dict(ok=False, inliers=0, dx=0.0, dy=0.0,
                         rotation_deg=0.0, matrix=None)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da)
    matches = sorted(matches, key=lambda m: m.distance)[:500]
    if len(matches) < 12:
        return cur, dict(ok=False, inliers=0, dx=0.0, dy=0.0,
                         rotation_deg=0.0, matrix=None)
    src = np.float32([kb[m.queryIdx].pt for m in matches])
    dst = np.float32([ka[m.trainIdx].pt for m in matches])
    mat, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if mat is None or mask is None or int(mask.sum()) < 12:
        return cur, dict(ok=False, inliers=0, dx=0.0, dy=0.0,
                         rotation_deg=0.0, matrix=None)
    aligned = cv2.warpAffine(cur, mat, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    rotation = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
    return aligned, dict(ok=True, inliers=int(mask.sum()),
                         dx=round(float(mat[0, 2]), 3),
                         dy=round(float(mat[1, 2]), 3),
                         rotation_deg=round(rotation, 3),
                         matrix=np.round(mat, 8).tolist())


def endpoint_metrics(ref, end, away=None):
    aligned, reg = _align_to_ref(ref, end)
    h, w = ref.shape[:2]
    hud_y = int(h * 0.88)
    left_x, right_x = int(w * 0.45), int(w * 0.55)
    hand_y, hand_x = int(h * 0.58), int(w * 0.68)
    result = {
        "raw_ssim": round(_ssim(ref, end), 5),
        "world_ssim": round(_ssim(ref[:hud_y], aligned[:hud_y]), 5),
        "left_ssim": round(_ssim(ref[:hud_y, :left_x], aligned[:hud_y, :left_x]), 5),
        "right_ssim": round(_ssim(ref[:hud_y, right_x:], aligned[:hud_y, right_x:]), 5),
        "hud_mae": round(float(np.abs(ref[hud_y:].astype(np.int16) -
                                          aligned[hud_y:].astype(np.int16)).mean()), 3),
        "hand_mae": round(float(np.abs(ref[hand_y:, hand_x:].astype(np.int16) -
                                           aligned[hand_y:, hand_x:].astype(np.int16)).mean()), 3),
        "registration": reg,
    }
    if away is not None:
        result["away_ssim"] = round(_ssim(ref[:hud_y], away[:hud_y]), 5)
        result["loop_gain"] = round(result["world_ssim"] - result["away_ssim"], 5)
    return result, aligned


def _set_sampling(eng, sampler, steps):
    eng.sampler = sampler
    eng.ddim_steps = steps
    eng.noise_range = torch.linspace(-1, 999, steps + 1, device=eng.device)


def run(args):
    configs = [
        dict(name="dpm4", sampler="dpm2m", steps=4),
        dict(name="dpm6", sampler="dpm2m", steps=6),
        dict(name="ddim6", sampler="ddim", steps=6),
    ]
    scenarios = [("still", still_script()), ("yaw_loop", yaw_loop_script())]
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=args.ctx, ddim_steps=4, sampler="dpm2m",
                      window_mode=args.window, context_noise=True, stab_t=args.stab_t)
    eng.base_seed = args.seed
    eng.memory = False
    eng.reproject_every = 0

    rows = []
    report = {"seed": args.seed, "prompt": args.prompt,
              "ctx": args.ctx, "window": args.window, "stab_t": args.stab_t,
              "results": []}
    for cfg in configs:
        _set_sampling(eng, cfg["sampler"], cfg["steps"])
        for scenario, actions in scenarios:
            ref = eng.reset(args.prompt)
            frames = [ref]
            times = []
            for action in actions:
                result = eng.step(action)
                frames.append(result["frame"])
                times.append(result["seconds_raw"])
            away = frames[10] if scenario == "yaw_loop" else None
            metrics, aligned = endpoint_metrics(ref, frames[-1], away=away)
            metrics["sec_per_frame"] = round(float(np.mean(times)), 4)
            item = {**cfg, "scenario": scenario, **metrics}
            report["results"].append(item)
            print(cfg["name"], scenario, metrics)

            picks = [0, 10, len(frames) - 1]
            tiles = []
            for idx in picks:
                tile = cv2.cvtColor(cv2.resize(frames[idx], (256, 144)), cv2.COLOR_RGB2BGR)
                cv2.putText(tile, f"{cfg['name']} {scenario} f{idx}", (4, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                tiles.append(tile)
            tile = cv2.cvtColor(cv2.resize(aligned, (256, 144)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, "end aligned", (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 0), 1)
            tiles.append(tile)
            rows.append(np.hstack(tiles))

    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(f"[consistency] wrote {outdir}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/consistency_sampling")
    parser.add_argument("--prompt", default="sample_data/seed_open_field.png")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ctx", type=int, default=8)
    parser.add_argument("--window", choices=["stream", "exact"], default="stream")
    parser.add_argument("--stab-t", type=int, default=50)
    run(parser.parse_args())
