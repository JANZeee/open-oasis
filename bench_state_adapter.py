"""Numerical-neutrality and M2 overhead check for the zero-gated adapter."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oasis_engine import OasisEngine, make_action


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def measure(fn, device, repeats=8):
    for _ in range(2):
        fn()
    sync(device)
    values = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync(device)
        values.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(values)), "p95_ms": float(np.percentile(values, 95))}


def measure_interleaved(fns, device, repeats=20):
    """Rotate execution order to reduce warmup/thermal bias between modes."""
    names = list(fns)
    for fn in fns.values():
        fn()
    sync(device)
    values = {name: [] for name in names}
    for i in range(repeats):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            t0 = time.perf_counter()
            fns[name]()
            sync(device)
            values[name].append((time.perf_counter() - t0) * 1000)
    return {name: {"mean_ms": float(np.mean(v)), "median_ms": float(np.median(v)),
                   "p95_ms": float(np.percentile(v, 95))}
            for name, v in values.items()}


@torch.no_grad()
def main(args):
    torch.manual_seed(123)
    eng = OasisEngine(context_frames=8, ddim_steps=4, window_mode="exact",
                      context_noise=False, sampler="dpm2m")
    eng.reset(args.prompt)
    act = make_action().to(eng.device).view(1, 1, -1)
    g = torch.Generator(device=eng.device).manual_seed(999)
    x = torch.randn((1, 1, *eng.latents.shape[-3:]), generator=g, device=eng.device)
    pos = eng.pos_base + eng.latents.shape[1]

    baseline_preinstall = eng._forward_one(x, 500, act, pos)

    adapter = eng.install_state_adapter(args.state_dim, args.bottleneck)
    state = torch.linspace(-0.5, 0.5, args.state_dim, device=eng.device)[None, None]
    zero_gate = eng._forward_one(x, 500, act, pos, state_cond=state)

    # Isolate the adapter branch while keeping exactly the same K/V cache.
    eng.state_adapter = None
    baseline_same_cache = eng._forward_one(x, 500, act, pos)
    eng.state_adapter = adapter
    zero_diff = float((baseline_same_cache - zero_gate).abs().max())
    recache_diff = float((baseline_preinstall - baseline_same_cache).abs().max())

    with torch.no_grad():
        adapter.gate.fill_(1.0)
    active = eng._forward_one(x, 500, act, pos, state_cond=state)
    def baseline_fn():
        eng.state_adapter = None
        out = eng._forward_one(x, 500, act, pos)
        eng.state_adapter = adapter
        return out

    def zero_fn():
        adapter.gate.zero_()
        return eng._forward_one(x, 500, act, pos, state_cond=state)

    def active_fn():
        adapter.gate.fill_(1.0)
        return eng._forward_one(x, 500, act, pos, state_cond=state)

    timings = measure_interleaved({"baseline": baseline_fn, "zero_gate": zero_fn,
                                   "active_gate": active_fn}, eng.device, args.repeats)
    baseline_timing, zero_timing, active_timing = (
        timings["baseline"], timings["zero_gate"], timings["active_gate"])
    params = sum(p.numel() for p in adapter.parameters())

    # Full lifecycle smoke test: reset RNG/cache, generate one frame, then repeat
    # with a newly installed zero-gate adapter and a non-zero queued state.
    eng.state_adapter = None
    eng.state_conditions = None
    eng.reset(args.prompt)
    baseline_step = eng.step(make_action())
    baseline_frame = baseline_step["frame"].copy()
    baseline_latent = eng.latents.clone()
    eng.reset(args.prompt)
    lifecycle_adapter = eng.install_state_adapter(args.state_dim, args.bottleneck)
    eng.set_next_state_condition(torch.linspace(-0.5, 0.5, args.state_dim,
                                                 device=eng.device))
    adapted_step = eng.step(make_action())
    lifecycle_latent_diff = float((baseline_latent - eng.latents).abs().max())
    lifecycle_frame_equal = bool(np.array_equal(baseline_frame, adapted_step["frame"]))
    report = {
        "device": str(eng.device), "state_dim": args.state_dim,
        "bottleneck": args.bottleneck, "parameters": params,
        "parameter_mb_fp32": params * 4 / 1024 ** 2,
        "zero_gate_max_abs_diff_same_cache": zero_diff,
        "zero_gate_bitwise_equal_same_cache": bool(torch.equal(baseline_same_cache, zero_gate)),
        "zero_gate_install_max_abs_diff": recache_diff,
        "active_output_finite": bool(torch.isfinite(active).all()),
        "active_delta_mean_abs": float((active - baseline_same_cache).abs().mean()),
        "full_step_zero_gate": {
            "latent_max_abs_diff": lifecycle_latent_diff,
            "frame_bitwise_equal": lifecycle_frame_equal,
            "baseline_seconds": baseline_step["seconds_raw"],
            "adapter_seconds": adapted_step["seconds_raw"],
        },
        "baseline": baseline_timing, "zero_gate": zero_timing, "active_gate": active_timing,
        "zero_gate_overhead_pct_paired_mean": 100 * (
            zero_timing["mean_ms"] / baseline_timing["mean_ms"] - 1),
        "active_gate_overhead_pct_paired_mean": 100 * (
            active_timing["mean_ms"] / baseline_timing["mean_ms"] - 1),
        "timing_interpretation": "small signed differences are MPS measurement noise, not acceleration",
        "scope": "one cached DiT forward; excludes VAE and full rollout",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if (zero_diff != 0 or lifecycle_latent_diff != 0 or not lifecycle_frame_equal
            or not report["active_output_finite"]):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="sample_data/seed_open_field.png")
    p.add_argument("--state-dim", type=int, default=64)
    p.add_argument("--bottleneck", type=int, default=128)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--output", default="outputs/state_adapter/benchmark.json")
    main(p.parse_args())
