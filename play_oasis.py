"""Oasis interactive world model - pygame front-end.

Why pygame (not matplotlib): the MacOSX matplotlib backend starves redraws in a
busy loop (inference runs but the screen never updates) and can deadlock on
rapid key press/release. pygame polls events + blits synchronously.

    .venv/bin/python play_oasis.py [--ctx 8] [--ddim 4] [--turbo 1]

Controls:
    w a s d     move             shift        sprint
    j l         turn left/right  i k          look up/down
    space       jump             f / g        attack / use
    x           turbo toggle (2 model steps per shown frame)
    r           reset            q / ESC      quit & save MP4

Defaults are the drift-optimal config from the 12-run comparison
(outputs/drift_*.png): dpm2m sampler, 4 steps, stream window, context noise on.
Fewer denoise steps = less drift AND faster — sharpening feedback loop is
weaker (see INTERACTIVE.md "hallucination" section).
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
import torch

from oasis_engine import OasisEngine, make_action

TURN_STEP = 0.30   # 每帧偏航幅度(实测光流 ~9px/帧;真实数据 p90≈0.37)
PITCH_STEP = 0.25  # 俯仰略小,免得几帧就看天/看地
SCALE = 2          # 显示放大倍数(640x360 -> 1280x720)


def action_from_keys(k):
    return make_action(
        forward=k[pygame.K_w], back=k[pygame.K_s],
        left=k[pygame.K_a], right=k[pygame.K_d],
        jump=k[pygame.K_SPACE], attack=k[pygame.K_f], use=k[pygame.K_g],
        sprint=(k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]),
        pitch=(PITCH_STEP if k[pygame.K_k] else 0) - (PITCH_STEP if k[pygame.K_i] else 0),
        yaw=(TURN_STEP if k[pygame.K_l] else 0) - (TURN_STEP if k[pygame.K_j] else 0),
    )


def any_movement(k):
    return any(k[c] for c in (pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d,
                              pygame.K_SPACE, pygame.K_f, pygame.K_g,
                              pygame.K_i, pygame.K_k, pygame.K_j, pygame.K_l))


def main(args):
    print("[demo] loading Oasis 500M… (first frame needs ~10s warmup)")
    eng = OasisEngine(context_frames=args.ctx, ddim_steps=args.ddim,
                      window_mode=args.window, context_noise=not args.no_context_noise,
                      sampler=args.sampler, action_scale=args.action_scale,
                      stab_t=args.stab_t)
    eng.reproject_every = args.reproject_every
    eng.reproject_smooth = True   # 每帧半强度均摊,消 2 帧周期抖动(丝滑迭代结论)
    eng.color_anchor = args.color_anchor
    eng.memory = not args.no_memory
    frame = eng.reset()
    h, w, _ = frame.shape

    pygame.init()
    screen = pygame.display.set_mode((w * SCALE, h * SCALE))
    pygame.display.set_caption("Oasis 500M - Interactive Minecraft Dream")
    font = pygame.font.SysFont("Menlo,Monaco,monospace", 15)
    clock = pygame.time.Clock()

    def blit(fr, status):
        surf = pygame.surfarray.make_surface(np.transpose(fr, (1, 0, 2)))
        surf = pygame.transform.scale(surf, (w * SCALE, h * SCALE))
        screen.blit(surf, (0, 0))
        pad = 6
        for i, line in enumerate(status):
            txt = font.render(line, True, (255, 255, 255), (0, 0, 0))
            screen.blit(txt, (pad, pad + i * 19))
        pygame.display.flip()

    frames, times = [frame], []
    turbo = args.turbo
    running = True
    blit(frame, ["ready - hold wasd/jl/ik to walk, shift=sprint, x=turbo, r=reset, q=quit",
                 f"ctx={args.ctx} steps={args.ddim} sampler={args.sampler} ctx_noise={not args.no_context_noise}"])

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_x:
                    turbo = 2 if turbo == 1 else 1
                elif ev.key == pygame.K_r:
                    frame = eng.reset()
                    frames, times = [frame], []
                    blit(frame, ["reset to real frame"])
        if not running:
            break

        keys = pygame.key.get_pressed()
        if not any_movement(keys):
            clock.tick(30)  # 待机:不烧 GPU,画面保持
            continue

        act = action_from_keys(keys)
        t0 = time.time()
        for _ in range(turbo):  # 涡轮:同一动作连走多步,只显示最后一帧
            r = eng.step(act)
            frames.append(r["frame"])
        dt = time.time() - t0
        times.append(dt)
        fps = 1.0 / np.mean(times[-5:])
        held = [n for n, c in [("w", pygame.K_w), ("a", pygame.K_a), ("s", pygame.K_s),
                               ("d", pygame.K_d), ("j", pygame.K_j), ("l", pygame.K_l),
                               ("i", pygame.K_i), ("k", pygame.K_k), ("sp", pygame.K_SPACE),
                               ("sh", pygame.K_LSHIFT)] if keys[c]]
        blit(r["frame"], [
            f"frame {r['n']} - {dt:.2f}s/shown ({fps:.1f} fps) - turbo x{turbo}",
            f"keys [{'+'.join(held) or '-'}] - ctx {r['context_len']}"
            + (f" - mem hits {eng.mem_events}" if eng.memory else "")
            + (f" - nan fixed {eng.nan_events}" if eng.nan_events else ""),
        ])

    pygame.quit()
    if len(frames) > 1:
        out = Path(__file__).parent / "outputs"
        out.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mp4 = str(out / f"play_{ts}.mp4")
        import cv2
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        print(f"[demo] saved {len(frames)} frames to {mp4}")
        if times:
            print(f"[demo] mean {np.mean(times):.2f}s per shown frame")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ctx", type=int, default=8)
    p.add_argument("--ddim", type=int, default=4,
                   help="denoising steps (4 = fastest & least drift, tested)")
    p.add_argument("--sampler", choices=["ddim", "dpm2m"], default="dpm2m",
                   help="dpm2m = 2nd-order solver, better quality at few steps")
    p.add_argument("--window", choices=["exact", "stream"], default="stream")
    p.add_argument("--turbo", type=int, default=1, choices=[1, 2],
                   help="model steps per shown frame (toggle with x at runtime)")
    p.add_argument("--action-scale", type=float, default=1.0)
    p.add_argument("--no-context-noise", action="store_true",
                   help="disable context noising (old behavior: blur + motion decay)")
    p.add_argument("--reproject-every", type=int, default=2,
                   help="VAE decode->encode reprojection every N frames "
                        "(pulls latents back onto image manifold; 0 = off). "
                        "N=2 is the long-horizon winner: drift@200 0.447 vs 0.840 baseline")
    p.add_argument("--stab-t", type=int, default=50,
                   help="context noise level (14 = official; 50 = best mid-horizon "
                        "stability, slightly more flicker)")
    p.add_argument("--color-anchor", type=float, default=1.0,
                   help="pull colors toward the reset frame at each reprojection "
                        "(fixes slow purple-dusk theme drift; 0 = off; lower it "
                        "if you want day/night to be allowed to change)")
    p.add_argument("--no-memory", action="store_true",
                   help="disable pose-indexed latent replay (WorldMem-lite). "
                        "on by default: revisiting a place restores its earlier look "
                        "(SSIM 0.42->0.68 on look-back), only costs time on revisit frames")
    args = p.parse_args()
    torch.manual_seed(0)
    main(args)
    print("[demo] bye")
