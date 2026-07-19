"""Apply the deterministic hybrid foreground to an existing rollout."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hybrid_renderer import HybridRenderer, HybridUIState
from video_io import read_video, write_video


def main(args):
    src = read_video(args.input)[0].numpy()
    source_copy = src.copy()
    renderer = HybridRenderer(erase_generated=not args.no_erase)
    out, timings = [], []
    for i, frame in enumerate(src):
        # Exercise deterministic item selection and attack animation in the demo.
        slot = min(8, (i * 3) // max(len(src), 1)) + 2
        state = HybridUIState(selected_slot=slot, attack=(len(src) // 3 <= i < len(src) // 3 + 6))
        out.append(renderer.compose(frame, state, i))
        timings.append(renderer.last_ms)
    out = np.stack(out)
    # A fixed-state pass isolates foreground stability from the deliberately
    # changing item/attack demo above.
    fixed = np.stack([
        renderer.compose(frame, HybridUIState(selected_slot=3), i)
        for i, frame in enumerate(src)
    ])
    hud = np.s_[314:360, 218:429]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    info = write_video(outdir / "hybrid.mp4", out, fps=args.fps)

    picks = np.linspace(0, len(out) - 1, min(6, len(out)), dtype=int)
    contact = np.concatenate([out[i] for i in picks], axis=1)
    cv2.imwrite(str(outdir / "contact.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    report = {
        "input": args.input,
        "frames": len(out),
        "compose_ms_mean": round(float(np.mean(timings)), 3),
        "compose_ms_p95": round(float(np.percentile(timings, 95)), 3),
        "mask_fraction": round(float((renderer.mask > 0).mean()), 4),
        "hud_temporal_std_before": round(float(src[:, hud[0], hud[1]].std(axis=0).mean()), 3),
        "hud_temporal_std_after": round(float(fixed[:, hud[0], hud[1]].std(axis=0).mean()), 3),
        "world_buffer_unchanged": bool(np.array_equal(src, source_copy)),
        "video": info,
    }
    (outdir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="outputs/keyframe_replay/half_speed.mp4")
    p.add_argument("--outdir", default="outputs/hybrid_overlay")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--no-erase", action="store_true")
    main(p.parse_args())
