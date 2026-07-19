"""强转向重访：目标明确出画后再转回，比较 baseline 与对齐历史锚点。

协议不使用动作常数标注角度：逐帧光流积分视觉 yaw，右转到约 34°（木柱完全
出画），反向生成直到累计视觉 yaw 回到零附近，再检查原物体是否恢复。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import endpoint_metrics
from eval_turn_capacity import visual_yaw_step
from exp_loop_anchor import aligned_background_blend
from oasis_engine import OasisEngine, make_action
from video_io import write_video

ROOT = Path(__file__).resolve().parent


def generate(eng, prompt, reverse_steps=None, anchor_alpha=0.0):
    ref = eng.reset(prompt)
    frames = [ref]
    yaw_total = 0.0
    # 两帧安顿，不计入视觉 yaw。
    for _ in range(2):
        frames.append(eng.step(make_action())["frame"])
    # 强转向：容量扫描确认 yaw=.30/scale=1 能保持健康且约转 34°。
    for _ in range(20):
        frame = eng.step(make_action(yaw=0.30))["frame"]
        yaw_total += visual_yaw_step(frames[-1], frame)
        frames.append(frame)
    away_idx = len(frames) - 1
    for _ in range(4):
        frames.append(eng.step(make_action())["frame"])
    # baseline 自适应找到视觉 yaw 回零点；anchor 复用同样步数保证严格配对。
    n_reverse = 0
    max_reverse = reverse_steps or 30
    for _ in range(max_reverse):
        frame = eng.step(make_action(yaw=-0.30))["frame"]
        yaw_total += visual_yaw_step(frames[-1], frame)
        frames.append(frame)
        n_reverse += 1
        if reverse_steps is None and n_reverse >= 12 and yaw_total <= 0.5:
            break
    return_idx = len(frames) - 1

    correction = None
    if anchor_alpha > 0:
        corrected, reg = aligned_background_blend(ref, frames[-1], anchor_alpha)
        correction = dict(applied=corrected is not None, registration=reg)
        if corrected is not None:
            frames[-1] = eng.replace_latest_from_rgb(corrected)
    for _ in range(8):
        frames.append(eng.step(make_action())["frame"])
    return dict(ref=ref, frames=frames, away_idx=away_idx, return_idx=return_idx,
                reverse_steps=n_reverse, final_visual_yaw=round(float(yaw_total), 3),
                correction=correction)


def summarize(run):
    f, ref = run["frames"], run["ref"]
    away, _ = endpoint_metrics(ref, f[run["away_idx"]])
    returned, _ = endpoint_metrics(ref, f[run["return_idx"]], away=f[run["away_idx"]])
    tail, _ = endpoint_metrics(ref, f[-1])
    return dict(away=away, returned=returned, tail8=tail,
                away_idx=run["away_idx"], return_idx=run["return_idx"],
                reverse_steps=run["reverse_steps"],
                final_visual_yaw=run["final_visual_yaw"],
                correction=run["correction"])


def run(args):
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    eng.action_scale = 1.0

    baseline = generate(eng, args.prompt)
    anchored = generate(eng, args.prompt, reverse_steps=baseline["reverse_steps"],
                        anchor_alpha=args.alpha)
    report = dict(alpha=args.alpha, baseline=summarize(baseline),
                  anchored=summarize(anchored))
    with open(outdir / "metrics.json", "w") as fp:
        json.dump(report, fp, indent=2)

    rows = []
    for name, result in [("baseline", baseline), ("anchor", anchored)]:
        picks = [0, result["away_idx"], result["return_idx"], len(result["frames"]) - 1]
        tiles = []
        for idx in picks:
            tile = cv2.cvtColor(cv2.resize(result["frames"][idx], (320, 180)),
                                cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{name} f{idx}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
        write_video(outdir / f"{name}.mp4", result["frames"], fps=8)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(json.dumps(report, ensure_ascii=False))
    print(f"[strong-revisit] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/strong_revisit")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.65)
    run(p.parse_args())
