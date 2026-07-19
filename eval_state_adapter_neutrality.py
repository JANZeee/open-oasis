"""Paired multi-step proof that a zero-gated adapter is rollout-neutral."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oasis_engine import OasisEngine, make_action


def main(args):
    eng = OasisEngine(context_frames=args.ctx, ddim_steps=4, window_mode="stream",
                      context_noise=True, sampler="dpm2m", stab_t=50)
    eng.base_seed = args.seed
    actions = ([make_action()] * 2 + [make_action(yaw=0.08)] * 4
               + [make_action()] * 2 + [make_action(yaw=-0.08)] * 2)[:args.frames]

    eng.reset(args.prompt)
    baseline = []
    for action in actions:
        result = eng.step(action)
        baseline.append((result["frame"].copy(), eng.latents.clone()))

    # Install before the paired reset so state history is initialized through the
    # same reset path that production use should follow.
    adapter = eng.install_state_adapter(args.state_dim, 128)
    eng.reset(args.prompt)
    assert float(adapter.gate.detach()) == 0.0
    comparisons = []
    for i, action in enumerate(actions):
        state = torch.linspace(-1, 1, args.state_dim) * ((i + 1) / len(actions))
        eng.set_next_state_condition(state)
        result = eng.step(action)
        frame_ref, latent_ref = baseline[i]
        comparisons.append({
            "frame": i + 1,
            "frame_equal": bool(np.array_equal(frame_ref, result["frame"])),
            "latent_max_abs_diff": float((latent_ref - eng.latents).abs().max()),
            "state_len": int(eng.state_conditions.shape[1]),
            "latent_len": int(eng.latents.shape[1]),
        })
    report = {
        "status": "PASS" if all(x["frame_equal"] and x["latent_max_abs_diff"] == 0
                                  and x["state_len"] == x["latent_len"]
                                  for x in comparisons) else "FAIL",
        "window": "stream", "context_noise": True, "frames": len(actions),
        "crossed_sliding_window": len(actions) >= args.ctx,
        "max_latent_abs_diff": max(x["latent_max_abs_diff"] for x in comparisons),
        "all_frames_bitwise_equal": all(x["frame_equal"] for x in comparisons),
        "comparisons": comparisons,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--ctx", type=int, default=8)
    p.add_argument("--state-dim", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="outputs/state_adapter/neutrality.json")
    main(p.parse_args())
