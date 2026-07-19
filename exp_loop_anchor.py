"""高置信回望时的运动对齐历史锚点实验。

生成 yaw loop，在 f21 视觉回到首帧附近时：
1. ORB+RANSAC 估计 current→reference 的相似变换；
2. 把 reference warp 到当前视角；
3. 仅混合世界区域，排除 HUD 与手持物；
4. VAE encode 校正帧、替换最新 latent、整窗 recache；
5. 再静止生成 8 帧，检查修复是否能留在自回归状态里。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import _align_to_ref, endpoint_metrics, still_script, yaw_loop_script
from make_demo_clip import camera_tour_script
from oasis_engine import OasisEngine
from video_io import write_video

ROOT = Path(__file__).resolve().parent


def aligned_background_blend(ref, cur, alpha):
    _, reg = _align_to_ref(ref, cur)
    if (not reg["ok"] or reg["inliers"] < 180 or abs(reg["dx"]) > 14 or
            abs(reg["dy"]) > 8 or abs(reg["rotation_deg"]) > 1.5):
        return None, reg
    mat_cur_to_ref = np.asarray(reg["matrix"], dtype=np.float32)
    mat_ref_to_cur = cv2.invertAffineTransform(mat_cur_to_ref)
    h, w = cur.shape[:2]
    ref_warp = cv2.warpAffine(ref, mat_ref_to_cur, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
    corrected = cur.copy()
    mask = np.zeros((h, w), np.float32)
    mask[:int(h * 0.88)] = 1.0       # HUD 不动
    mask[int(h * 0.58):, int(w * 0.68):] = 0.0  # 手持物不注入历史
    # 边缘羽化，避免矩形接缝。
    mask = cv2.GaussianBlur(mask, (0, 0), 7.0)[..., None]
    weight = alpha * mask
    corrected = np.clip(cur * (1 - weight) + ref_warp * weight, 0, 255).astype(np.uint8)
    return corrected, reg


def run(args):
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    variants = [("baseline", 0.0), ("anchor35", 0.35), ("anchor65", 0.65)]
    report, rows = [], []
    for name, alpha in variants:
        ref = eng.reset(args.prompt)
        frames = [ref]
        for action in yaw_loop_script():
            frames.append(eng.step(action)["frame"])
        reg = None
        if alpha > 0:
            corrected, reg = aligned_background_blend(ref, frames[-1], alpha)
            if corrected is not None:
                frames[-1] = eng.replace_latest_from_rgb(corrected)
        loop_metrics, _ = endpoint_metrics(ref, frames[-1], away=frames[10])
        for action in still_script(8):
            frames.append(eng.step(action)["frame"])
        tail_metrics, _ = endpoint_metrics(ref, frames[-1])
        item = dict(name=name, alpha=alpha, registration=reg,
                    loop=loop_metrics, tail8=tail_metrics)
        report.append(item)
        print(name, json.dumps(item, ensure_ascii=False))

        tiles = []
        for idx in [0, 10, 21, 29]:
            tile = cv2.cvtColor(cv2.resize(frames[idx], (320, 180)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{name} f{idx}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(f"[loop-anchor] wrote {outdir}")
    return report


def run_full(args):
    """完整 79 步 camera-tour，在四个镜头回环末端做一次校正。"""
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    ref = eng.reset(args.prompt)
    frames = [ref]
    events = []
    loop_ends = {21, 37, 56, 73}
    for i, action in enumerate(camera_tour_script(79), start=1):
        frame = eng.step(action)["frame"]
        if i in loop_ends:
            before, _ = endpoint_metrics(ref, frame)
            corrected, reg = aligned_background_blend(ref, frame, args.alpha)
            if corrected is not None:
                frame = eng.replace_latest_from_rgb(corrected)
            after, _ = endpoint_metrics(ref, frame)
            events.append(dict(frame=i, registration=reg,
                               before=before, after=after,
                               applied=corrected is not None))
        frames.append(frame)
    final, _ = endpoint_metrics(ref, frames[-1])
    report = dict(alpha=args.alpha, events=events, final=final,
                  recache_events=eng._recache_events)
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    write_video(outdir / "clip.mp4", frames, fps=8)
    picks = np.linspace(0, 79, 16).round().astype(int)
    tiles = []
    for idx in picks:
        tile = cv2.cvtColor(cv2.resize(frames[idx], (320, 180)), cv2.COLOR_RGB2BGR)
        cv2.putText(tile, f"f{idx}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2)
        tiles.append(tile)
    cv2.imwrite(str(outdir / "contact.png"),
                np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]))
    print(json.dumps(report, ensure_ascii=False))
    print(f"[loop-anchor-full] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/loop_anchor")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.65)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.full:
        if args.out == "outputs/loop_anchor":
            args.out = "outputs/loop_anchor_full"
        run_full(args)
    else:
        run(args)
