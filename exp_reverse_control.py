"""从同一强转向离开状态分叉，寻找能让视觉相机真正转回的推理配置。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_consistency import endpoint_metrics
from eval_turn_capacity import visual_yaw_step
from oasis_engine import OasisEngine, make_action

ROOT = Path(__file__).resolve().parent


def snapshot(eng):
    return dict(
        latents=eng.latents.clone(), actions=eng.actions.clone(),
        ctx_noise=eng._ctx_noise.clone(), pos_base=eng.pos_base,
        frames_generated=eng.frames_generated,
        caches=[(c.k.clone(), c.v.clone()) for c in eng.caches],
        sample_state=eng._g_sample.get_state(), context_state=eng._g_context.get_state(),
        memory_state=eng._g_memory.get_state(),
    )


def restore(eng, state):
    eng.latents = state["latents"].clone()
    eng.actions = state["actions"].clone()
    eng._ctx_noise = state["ctx_noise"].clone()
    eng.pos_base = state["pos_base"]
    eng.frames_generated = state["frames_generated"]
    for cache, (k, v) in zip(eng.caches, state["caches"]):
        cache.k, cache.v = k.clone(), v.clone()
    eng._g_sample.set_state(state["sample_state"])
    eng._g_context.set_state(state["context_state"])
    eng._g_memory.set_state(state["memory_state"])


def reconfigure(eng, cfg):
    eng.action_scale = cfg["scale"]
    eng.stab_t = cfg["stab_t"]
    eng.context_frames = cfg["ctx"]
    if eng.latents.shape[1] > cfg["ctx"]:
        drop = eng.latents.shape[1] - cfg["ctx"]
        eng.latents = eng.latents[:, drop:]
        eng.actions = eng.actions[:, drop:]
        eng._ctx_noise = eng._ctx_noise[:, drop:]
        eng.pos_base += drop
    # action_scale/stab_t/context 都会改变历史表示，必须整窗重算。
    eng._prefill()


def run(args):
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    ref = eng.reset(args.prompt)
    prev = ref
    for _ in range(2):
        prev = eng.step(make_action())["frame"]
    departure_yaw = 0.0
    for _ in range(20):
        cur = eng.step(make_action(yaw=0.30))["frame"]
        departure_yaw += visual_yaw_step(prev, cur)
        prev = cur
    for _ in range(4):
        prev = eng.step(make_action())["frame"]
    away = prev
    state = snapshot(eng)

    configs = [
        dict(name="baseline", yaw=-0.30, scale=1.0, stab_t=50, ctx=8),
        dict(name="yaw40", yaw=-0.40, scale=1.0, stab_t=50, ctx=8),
        dict(name="yaw35_scale12", yaw=-0.35, scale=1.2, stab_t=50, ctx=8),
        dict(name="yaw35_noise100", yaw=-0.35, scale=1.0, stab_t=100, ctx=8),
        dict(name="yaw35_ctx4", yaw=-0.35, scale=1.0, stab_t=50, ctx=4),
    ]
    report, rows = [], []
    for cfg in configs:
        restore(eng, state)
        reconfigure(eng, cfg)
        frames = [away]
        cumulative = departure_yaw
        yaw_curve = []
        for _ in range(args.reverse_frames):
            cur = eng.step(make_action(yaw=cfg["yaw"]))["frame"]
            cumulative += visual_yaw_step(frames[-1], cur)
            yaw_curve.append(float(cumulative))
            frames.append(cur)
        best_step = int(np.argmin(np.abs(yaw_curve))) + 1
        best_frame = frames[best_step]
        metrics, _ = endpoint_metrics(ref, best_frame, away=away)
        item = {**cfg, "departure_yaw": round(departure_yaw, 3),
                "best_step": best_step,
                "best_abs_yaw": round(abs(yaw_curve[best_step - 1]), 3),
                "final_yaw": round(yaw_curve[-1], 3),
                "returned": bool(metrics["registration"]["ok"] and
                                 metrics["registration"]["inliers"] >= 100 and
                                 abs(yaw_curve[best_step - 1]) <= 3.0),
                "metrics_at_best": metrics,
                "yaw_curve": [round(x, 3) for x in yaw_curve]}
        report.append(item)
        print(item)
        tiles = []
        for label, frame in [("f0", ref), ("away", away),
                             (f"best{best_step}", best_frame),
                             (f"end{args.reverse_frames}", frames[-1])]:
            tile = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_RGB2BGR)
            cv2.putText(tile, f"{cfg['name']} {label}", (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    with open(outdir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))
    print(f"[reverse-control] wrote {outdir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/reverse_control")
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reverse-frames", type=int, default=30)
    run(p.parse_args())
