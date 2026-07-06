"""Oasis 500M inference on Apple Silicon (MPS) — ported from generate.py.

Changes vs upstream:
  - device: mps (cpu fallback), no CUDA assert
  - fp32 everywhere (no autocast; MPS fp16 autocast is numerically risky here)
  - optional --snapshot-frame: capture the DDIM denoising trajectory of one
    frame (decoded x_start prediction at every noise step) for process viz
  - per-frame timing log saved alongside the video
"""
import argparse
import json
import os
import time
from pprint import pprint

import torch
from einops import rearrange
from safetensors.torch import load_model
from video_io import write_video
from tqdm import tqdm

from dit import DiT_models
from utils import load_actions, load_prompt, sigmoid_beta_schedule
from vae import VAE_models

device = "mps" if torch.backends.mps.is_available() else "cpu"


def main(args):
    torch.manual_seed(0)

    model = DiT_models["DiT-S/2"]()
    print(f"loading Oasis-500M ({device}, fp32)…")
    if args.oasis_ckpt.endswith(".pt"):
        model.load_state_dict(torch.load(args.oasis_ckpt, weights_only=True,
                                         map_location="cpu"), strict=False)
    else:
        load_model(model, args.oasis_ckpt)
    model = model.to(device).eval()

    vae = VAE_models["vit-l-20-shallow-encoder"]()
    if args.vae_ckpt.endswith(".pt"):
        vae.load_state_dict(torch.load(args.vae_ckpt, weights_only=True,
                                       map_location="cpu"))
    else:
        load_model(vae, args.vae_ckpt)
    vae = vae.to(device).eval()

    n_prompt_frames = args.n_prompt_frames
    total_frames = args.num_frames
    max_noise_level = 1000
    ddim_noise_steps = args.ddim_steps
    noise_range = torch.linspace(-1, max_noise_level - 1, ddim_noise_steps + 1)
    noise_abs_max = 20
    stabilization_level = 15

    x = load_prompt(args.prompt_path, video_offset=args.video_offset,
                    n_prompt_frames=n_prompt_frames)
    actions = load_actions(args.actions_path, action_offset=args.video_offset)[:, :total_frames]
    x = x.to(device)
    actions = actions.to(device)

    B = x.shape[0]
    H, W = x.shape[-2:]
    scaling_factor = 0.07843137255
    x = rearrange(x, "b t c h w -> (b t) c h w")
    with torch.no_grad():
        x = vae.encode(x * 2 - 1).mean * scaling_factor
    x = rearrange(x, "(b t) (h w) c -> b t c h w", t=n_prompt_frames,
                  h=H // vae.patch_size, w=W // vae.patch_size)
    x = x[:, :n_prompt_frames]

    betas = sigmoid_beta_schedule(max_noise_level).float().to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod = rearrange(alphas_cumprod, "T -> T 1 1 1")

    def decode_latents(lat):  # lat: [B,1,c,h,w] -> uint8 HWC
        z = rearrange(lat, "b t c h w -> (b t) (h w) c")
        with torch.no_grad():
            img = (vae.decode(z / scaling_factor) + 1) / 2
        img = rearrange(img, "(b t) c h w -> b t h w c", t=1)
        return (torch.clamp(img, 0, 1)[0, 0] * 255).byte().cpu()

    snapshots = []  # denoising trajectory of the snapshot frame
    timings = []

    for i in tqdm(range(n_prompt_frames, total_frames)):
        t0 = time.time()
        chunk = torch.randn((B, 1, *x.shape[-3:]), device=device)
        chunk = torch.clamp(chunk, -noise_abs_max, +noise_abs_max)
        x = torch.cat([x, chunk], dim=1)
        start_frame = max(0, i + 1 - model.max_frames)

        for noise_idx in reversed(range(1, ddim_noise_steps + 1)):
            t_ctx = torch.full((B, i), stabilization_level - 1, dtype=torch.long, device=device)
            t = torch.full((B, 1), noise_range[noise_idx], dtype=torch.long, device=device)
            t_next = torch.full((B, 1), noise_range[noise_idx - 1], dtype=torch.long, device=device)
            t_next = torch.where(t_next < 0, t, t_next)
            t = torch.cat([t_ctx, t], dim=1)
            t_next = torch.cat([t_ctx, t_next], dim=1)

            x_curr = x.clone()[:, start_frame:]
            t = t[:, start_frame:]
            t_next = t_next[:, start_frame:]

            with torch.no_grad():
                v = model(x_curr, t, actions[:, start_frame: i + 1])

            x_start = alphas_cumprod[t].sqrt() * x_curr - (1 - alphas_cumprod[t]).sqrt() * v
            x_noise = ((1 / alphas_cumprod[t]).sqrt() * x_curr - x_start) / (1 / alphas_cumprod[t] - 1).sqrt()

            alpha_next = alphas_cumprod[t_next]
            alpha_next[:, :-1] = torch.ones_like(alpha_next[:, :-1])
            if noise_idx == 1:
                alpha_next[:, -1:] = torch.ones_like(alpha_next[:, -1:])
            x_pred = alpha_next.sqrt() * x_start + x_noise * (1 - alpha_next).sqrt()
            x[:, -1:] = x_pred[:, -1:]

            if args.snapshot_frame is not None and i == args.snapshot_frame:
                snapshots.append({
                    "noise_idx": int(noise_idx),
                    "img": decode_latents(x_start[:, -1:]).numpy(),
                })

        timings.append(round(time.time() - t0, 2))

    x = rearrange(x, "b t c h w -> (b t) (h w) c")
    with torch.no_grad():
        x = (vae.decode(x / scaling_factor) + 1) / 2
    x = rearrange(x, "(b t) c h w -> b t h w c", t=total_frames)
    x = (torch.clamp(x, 0, 1) * 255).byte()
    write_video(args.output_path, x[0].cpu(), fps=args.fps)
    print(f"generation saved to {args.output_path}")

    meta = {"timings_sec": timings, "device": device,
            "ddim_steps": ddim_noise_steps, "frames": total_frames}
    with open(args.output_path + ".timing.json", "w") as f:
        json.dump(meta, f)
    print(f"per-frame seconds: {timings}")

    if snapshots:
        import numpy as np
        np.savez(args.output_path + ".snapshots.npz",
                 imgs=np.stack([s["img"] for s in snapshots]),
                 noise_idx=np.array([s["noise_idx"] for s in snapshots]))
        print(f"saved {len(snapshots)} denoising snapshots")


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument("--oasis-ckpt", type=str, default="oasis500m.pt")
    parse.add_argument("--vae-ckpt", type=str, default="vit-l-20.pt")
    parse.add_argument("--num-frames", type=int, default=32)
    parse.add_argument("--prompt-path", type=str, default="sample_data/sample_image_0.png")
    parse.add_argument("--actions-path", type=str,
                       default="sample_data/sample_actions_0.one_hot_actions.pt")
    parse.add_argument("--video-offset", type=int, default=None)
    parse.add_argument("--n-prompt-frames", type=int, default=1)
    parse.add_argument("--output-path", type=str, default="video_mps.mp4")
    parse.add_argument("--fps", type=int, default=20)
    parse.add_argument("--ddim-steps", type=int, default=10)
    parse.add_argument("--snapshot-frame", type=int, default=None,
                       help="capture DDIM denoising trajectory of this frame index")
    args = parse.parse_args()
    print("inference args:")
    pprint(vars(args))
    main(args)
