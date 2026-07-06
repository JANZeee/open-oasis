"""Long-horizon rollout evaluation harness.

Fixed seed + fixed action script -> per-frame metrics + milestone filmstrips.
All stability experiments MUST go through this so they compare fairly.

    .venv/bin/python eval_rollout.py --name baseline --frames 200
    .venv/bin/python eval_rollout.py --name ctxnoise100 --frames 200 --stab-t 100

Outputs under outputs/rollouts/<name>/:
    metrics.json     per-frame: sharpness, latent stats, flicker, action response
    milestones.png   frames 1/10/30/50/100/150/200
    rollout.mp4      full video
    config.json      full config for reproducibility

Metrics (all no-reference, cheap):
    sharp        Laplacian variance (oversharpening tracker; real frame ~1400)
    hist_drift   Bhattacharyya distance of RGB hists vs real frame 0
    flicker      mean |frame_t - frame_{t-1}| on still segments (temporal jitter)
    lat_std      latent per-frame std (training dist ~1.0)
    lat_kurt     latent kurtosis (heavy tails = local blowups that std misses)
    edge_density Canny edge pixel fraction (texture-chaos tracker)
    flow_dx/dy   Farneback mean flow (action-response check on yaw segments)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oasis_engine import OasisEngine, make_action

ROOT = Path(__file__).resolve().parent
MILESTONES = [1, 10, 30, 50, 100, 150, 200]


def loitering_script(n):
    """Realistic mixed exploration: walk, turn, look, stop. Repeats every 40."""
    block = ([make_action(forward=1, sprint=1)] * 8 +
             [make_action(yaw=0.3)] * 6 +
             [make_action(forward=1)] * 8 +
             [make_action()] * 4 +          # still segment -> flicker metric here
             [make_action(pitch=-0.25)] * 3 +
             [make_action(pitch=0.25)] * 3 +
             [make_action(yaw=-0.3)] * 8)
    reps = (n + len(block) - 1) // len(block)
    return (block * reps)[:n], [i for i in range(n) if (i % len(block)) in range(22, 26)]


def frame_metrics(f, f_prev, ref):
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    hd = 0.0
    for ch in range(3):
        ha = cv2.calcHist([ref], [ch], None, [32], [0, 256]); ha /= ha.sum()
        hb = cv2.calcHist([f], [ch], None, [32], [0, 256]); hb /= hb.sum()
        hd += cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)
    edges = float((cv2.Canny(g, 100, 200) > 0).mean())
    diff = float(np.abs(f.astype(np.int16) - f_prev.astype(np.int16)).mean()) if f_prev is not None else 0.0
    ga = cv2.cvtColor(f_prev, cv2.COLOR_RGB2GRAY) if f_prev is not None else g
    flow = cv2.calcOpticalFlowFarneback(ga, g, None, 0.5, 3, 25, 3, 5, 1.2, 0)
    return dict(sharp=sharp, hist_drift=hd / 3, edge_density=edges, frame_diff=diff,
                flow_dx=float(flow[..., 0].mean()), flow_dy=float(flow[..., 1].mean()))


def run(args, engine_kwargs=None):
    torch.manual_seed(args.seed)
    kw = dict(context_frames=args.ctx, ddim_steps=args.ddim, sampler=args.sampler,
              window_mode=args.window, context_noise=not args.no_context_noise,
              stab_t=args.stab_t)
    if engine_kwargs:
        kw.update(engine_kwargs)
    eng = OasisEngine(**kw)
    if args.lowpass > 0:
        eng.lowpass_alpha = args.lowpass
    if args.reproject_every > 0:
        eng.reproject_every = args.reproject_every
    if args.eps_scale != 1.0:
        eng.eps_scale = args.eps_scale
    if args.color_anchor > 0:
        eng.color_anchor = args.color_anchor

    ref = eng.reset()
    script, still_idx = loitering_script(args.frames)

    outdir = ROOT / "outputs" / "rollouts" / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    rows, frames_keep, prev = [], {}, ref
    all_frames = [ref]
    for i, act in enumerate(script):
        r = eng.step(act)
        f = r["frame"]
        m = frame_metrics(f, prev, ref)
        m.update(n=i + 1, seconds=r["seconds"],
                 lat_std=float(eng.latents[:, -1].std().item()),
                 lat_kurt=float(torch.kurtosis(eng.latents[:, -1].flatten()).item())
                 if hasattr(torch, "kurtosis") else float(
                     (((eng.latents[:, -1] - eng.latents[:, -1].mean()) /
                       eng.latents[:, -1].std()) ** 4).mean().item()))
        rows.append(m)
        if i + 1 in MILESTONES:
            frames_keep[i + 1] = f
        all_frames.append(f)
        prev = f

    # summary
    def seg(a, b, key):
        vals = [r[key] for r in rows if a <= r["n"] <= b]
        return float(np.mean(vals)) if vals else None
    still_flicker = float(np.mean([rows[i]["frame_diff"] for i in still_idx if i < len(rows)]))
    summary = dict(
        name=args.name, frames=args.frames, sec_per_frame=float(np.mean([r["seconds"] for r in rows])),
        sharp_ref=frame_metrics(ref, None, ref)["sharp"],
        sharp_at={str(k): seg(k - 4, k + 5, "sharp") for k in (30, 50, 100, 150, 200)},
        drift_at={str(k): seg(k - 4, k + 5, "hist_drift") for k in (30, 50, 100, 150, 200)},
        edge_at={str(k): seg(k - 4, k + 5, "edge_density") for k in (30, 50, 100, 150, 200)},
        lat_std_at={str(k): seg(k - 4, k + 5, "lat_std") for k in (30, 50, 100, 150, 200)},
        still_flicker=still_flicker, nan_events=eng.nan_events,
    )
    json.dump(dict(summary=summary, rows=rows), open(outdir / "metrics.json", "w"), indent=1)
    json.dump({**vars(args), **{k: str(v) for k, v in (engine_kwargs or {}).items()}},
              open(outdir / "config.json", "w"), indent=1)

    # milestones strip
    keys = sorted(frames_keep)
    strip = []
    for k in keys:
        fr = np.ascontiguousarray(frames_keep[k].copy())
        cv2.putText(fr, f"f{k}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        strip.append(fr)
    rows_img = [np.concatenate(strip[i:i + 4], axis=1) for i in range(0, len(strip), 4)]
    wmax = max(r.shape[1] for r in rows_img)
    rows_img = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0)), constant_values=250)
                for r in rows_img]
    cv2.imwrite(str(outdir / "milestones.png"),
                cv2.cvtColor(np.concatenate(rows_img, axis=0), cv2.COLOR_RGB2BGR))

    h, w, _ = ref.shape
    vw = cv2.VideoWriter(str(outdir / "rollout.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
    for f in all_frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()

    print(f"[eval] {args.name}: {summary['sec_per_frame']:.2f}s/frame")
    print(f"  sharp  ref={summary['sharp_ref']:.0f} @30={summary['sharp_at']['30']:.0f} "
          f"@100={summary['sharp_at']['100']:.0f} @200={summary['sharp_at']['200']:.0f}")
    print(f"  drift  @30={summary['drift_at']['30']:.3f} @100={summary['drift_at']['100']:.3f} "
          f"@200={summary['drift_at']['200']:.3f}")
    print(f"  edge   @30={summary['edge_at']['30']:.3f} @100={summary['edge_at']['100']:.3f} "
          f"@200={summary['edge_at']['200']:.3f}   still_flicker={still_flicker:.1f}")
    print(f"  latstd @30={summary['lat_std_at']['30']:.2f} @100={summary['lat_std_at']['100']:.2f} "
          f"@200={summary['lat_std_at']['200']:.2f}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ctx", type=int, default=8)
    p.add_argument("--ddim", type=int, default=4)
    p.add_argument("--sampler", choices=["ddim", "dpm2m"], default="dpm2m")
    p.add_argument("--window", choices=["exact", "stream"], default="stream")
    p.add_argument("--no-context-noise", action="store_true")
    p.add_argument("--stab-t", type=int, default=None,
                   help="context noise level t (default engine's 14)")
    p.add_argument("--lowpass", type=float, default=0.0,
                   help="latent spatial low-pass strength 0..1")
    p.add_argument("--reproject-every", type=int, default=0,
                   help="VAE decode->encode reprojection every N frames")
    p.add_argument("--eps-scale", type=float, default=1.0,
                   help="Epsilon Scaling lambda (1.005-1.02); eps /= lambda")
    p.add_argument("--color-anchor", type=float, default=0.0,
                   help="pixel-domain color stat matching to ref frame at reprojection (0..1)")
    run(p.parse_args())
