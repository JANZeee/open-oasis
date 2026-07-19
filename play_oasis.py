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

from bridge_runtime import ProxyBridgeRuntime
from hybrid_renderer import HybridRenderer, HybridUIState
from oasis_engine import KEY_IDX, OasisEngine, make_action
from proxy_block_renderer import ProxyBlockRenderer
from trajectory_memory import YawKeyframeMemory, visual_yaw_step
from video_io import write_video

# 稳定交互默认值。旧值 yaw=0.30/pitch=0.25 连按十几帧容易进入静止吸引子；
# 0.12/0.10 仍有可见响应，但更适合 10 秒以内的连续片段。
TURN_STEP = 0.12
PITCH_STEP = 0.10
SCALE = 2          # 显示放大倍数(640x360 -> 1280x720)


def _sharp(frame):
    """整帧 Laplacian 方差(清晰度)。与 make_demo_clip.py 一致。"""
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _region_sharp(frame):
    """2×2 分块里最糊一块的清晰度——专抓'半边糊成白墙'(整帧均值会漏报)。"""
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    quad = [g[:H//2, :W//2], g[:H//2, W//2:], g[H//2:, :W//2], g[H//2:, W//2:]]
    return float(min(cv2.Laplacian(q, cv2.CV_64F).var() for q in quad))


def _health_tag(frame, prev, ref_sharp):
    """返回 (状态字符串, 是否告警)。实时 HUD 用,帮你看'什么时候开始崩、崩在哪'。"""
    import numpy as np
    s = _sharp(frame)
    reg = _region_sharp(frame)
    flags = []
    if s < 0.35 * ref_sharp: flags.append("BLUR")           # 整体糊
    if s > 2.5 * ref_sharp:  flags.append("OVERSHARP")      # 过锐化噪点
    if reg < 0.18 * ref_sharp: flags.append("WHITE-WALL")   # 局部白墙(最常见)
    if prev is not None:
        d = float(np.abs(frame.astype(np.int16) - prev.astype(np.int16)).mean())
        if d > 22: flags.append("JUMP")                     # 硬切
    status = "OK" if not flags else " ".join(flags)
    return f"health {status} | sharp {s:.0f}/{ref_sharp:.0f} region {reg:.0f}", bool(flags)


def action_from_keys(k, turn_step=TURN_STEP, pitch_step=PITCH_STEP):
    return make_action(
        forward=k[pygame.K_w], back=k[pygame.K_s],
        left=k[pygame.K_a], right=k[pygame.K_d],
        jump=k[pygame.K_SPACE], attack=k[pygame.K_f], use=k[pygame.K_g],
        sprint=(k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]),
        pitch=(pitch_step if k[pygame.K_k] else 0) - (pitch_step if k[pygame.K_i] else 0),
        yaw=(turn_step if k[pygame.K_l] else 0) - (turn_step if k[pygame.K_j] else 0),
    )


def any_movement(k):
    return any(k[c] for c in (pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d,
                              pygame.K_SPACE, pygame.K_f, pygame.K_g,
                              pygame.K_i, pygame.K_k, pygame.K_j, pygame.K_l))


def main(args):
    if args.memory and args.trajectory_replay:
        raise ValueError("--memory and --trajectory-replay cannot be enabled together")
    if args.world_bridge_proxy and (args.memory or args.trajectory_replay):
        raise ValueError("--world-bridge-proxy cannot be combined with memory/trajectory replay in M1")
    if args.replay_keyframe_interval < 1:
        raise ValueError("--replay-keyframe-interval must be >= 1")
    if args.replay_max_frames < args.replay_keyframe_interval:
        raise ValueError("--replay-max-frames must be >= --replay-keyframe-interval")
    if not 0 < args.replay_speed_cap <= 2:
        raise ValueError("--replay-speed-cap must be in (0, 2]")
    print("[demo] loading Oasis 500M… (first frame needs ~10s warmup)")
    eng = OasisEngine(context_frames=args.ctx, ddim_steps=args.ddim,
                      window_mode=args.window, context_noise=not args.no_context_noise,
                      sampler=args.sampler, action_scale=args.action_scale,
                      stab_t=args.stab_t)
    eng.reproject_every = args.reproject_every
    eng.reproject_smooth = args.reproject_smooth  # 默认开:同步稳定短片配方(消 2 帧周期抖动)
    eng.color_anchor = args.color_anchor
    eng.recache_every = args.recache_every
    eng.memory = args.memory      # 默认关闭(审计 E02:raw K/V 注入有已知误注入缺陷)
    eng.base_seed = args.seed
    bridge_runtime = (ProxyBridgeRuntime(selected_hotbar_slot=args.hybrid_slot)
                      if args.world_bridge_proxy else None)
    if bridge_runtime is not None:
        adapter = eng.install_state_adapter(state_dim=64, bottleneck=128)
        if float(adapter.gate.detach()) != 0.0:
            raise RuntimeError("M1 requires the untrained State Adapter gate to remain zero")
    frame = eng.reset(args.prompt)
    h, w, _ = frame.shape
    ref_sharp = _sharp(frame)     # 起始帧清晰度基线,HUD 崩坏检测用
    hybrid = HybridRenderer(w, h, erase_generated=not args.hybrid_keep_generated) \
        if (args.hybrid_overlay or args.world_bridge_proxy) else None
    proxy_renderer = ProxyBlockRenderer(w, h) if bridge_runtime is not None else None
    ui_state = HybridUIState(selected_slot=args.hybrid_slot - 1)
    pending_hotbar = None
    bridge_transition = bridge_runtime.last_transition if bridge_runtime else None

    def present(world, frame_index=0, attack=False, use=False, transition=None):
        display_world = world
        if proxy_renderer is not None:
            transition = transition or bridge_runtime.last_transition
            proxy_result = proxy_renderer.compose(
                world, transition.snapshot, transition.result)
            display_world = proxy_result.frame
        if hybrid is None:
            return display_world
        if transition is not None:
            ui_state.selected_slot = transition.snapshot["selected_hotbar_slot"] - 1
            ui_state.inventory = dict(transition.snapshot["inventory"])
            attack = attack or any(e.kind == "block_damaged" for e in transition.result.events)
        ui_state.attack = attack
        ui_state.use = use
        return hybrid.compose(display_world, ui_state, frame_index)

    presented = present(frame, transition=bridge_transition)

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

    frames, times = [presented], []
    world_frame = frame            # 模型拥有的干净世界帧；绝不写入传统 overlay
    prev_frame = frame             # 健康检测只比较世界帧
    yaw_memory = YawKeyframeMemory(args.replay_keyframe_interval)
    replay_direction = 0           # 记忆路径的正方向: -1/0/+1
    replay_target_yaw = None       # 非 None 表示正在关键帧路径上回放
    replay_hits = 0
    turbo = args.turbo
    running = True
    blit(presented, ["ready - hold wasd/jl/ik to walk, shift=sprint, x=turbo, r=reset, q=quit",
                 f"ctx={args.ctx} steps={args.ddim} sampler={args.sampler} "
                 f"reproj_smooth={args.reproject_smooth} color_anchor={args.color_anchor}"
                 + ("  MEMORY=EXPERIMENTAL" if eng.memory else "")
                 + ("  HYBRID UI" if hybrid else "")
                 + ("  BRIDGE PROXY" if bridge_runtime else ""),
                 "tip: 走开阔地、别贴近大物体; 底行 health 会提示何时/何处开始崩坏"])

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_x:
                    turbo = 2 if turbo == 1 else 1
                elif hybrid and pygame.K_1 <= ev.key <= pygame.K_9:
                    pending_hotbar = ev.key - pygame.K_1 + 1
                    if bridge_runtime is None:
                        ui_state.selected_slot = pending_hotbar - 1
                    presented = present(world_frame, eng.frames_generated,
                                        transition=bridge_transition)
                    blit(presented, [f"queued slot {pending_hotbar}: "
                                     f"{hybrid.ITEMS[pending_hotbar - 1]}"])
                elif ev.key == pygame.K_r:
                    frame = eng.reset(args.prompt)
                    if bridge_runtime is not None:
                        bridge_transition = bridge_runtime.reset()
                    world_frame = frame
                    presented = present(world_frame, transition=bridge_transition)
                    frames, times = [presented], []
                    prev_frame = frame
                    yaw_memory.clear()
                    replay_direction, replay_target_yaw, replay_hits = 0, None, 0
                    pending_hotbar = None
                    ref_sharp = _sharp(frame)   # 重置清晰度基线
                    blit(presented, ["reset to real frame"])
        if not running:
            break

        keys = pygame.key.get_pressed()
        if not any_movement(keys):
            clock.tick(30)  # 待机:不烧 GPU,画面保持
            continue

        act = action_from_keys(keys, args.turn_step, args.pitch_step)
        if pending_hotbar is not None:
            # UI responds immediately; the corresponding discrete event reaches
            # OASIS on its next generated step so both state paths stay aligned.
            act[KEY_IDX[f"hotbar.{pending_hotbar}"]] = 1.0
        if bridge_runtime is not None:
            act = torch.from_numpy(bridge_runtime.sanitize_action(act.cpu().numpy()))
        t0 = time.time()
        for turbo_index in range(turbo):  # 涡轮:同一动作连走多步,只显示最后一帧
            if bridge_runtime is not None:
                bridge_transition = bridge_runtime.step(act.cpu().numpy())
                eng.set_next_state_condition(bridge_transition.vector)
                if float(eng.state_adapter.gate.detach()) != 0.0:
                    raise RuntimeError("random/untrained State Adapter activation is forbidden")
            yaw_value = float(act[KEY_IDX["cameraY"]].item())
            other_strength = float(act.abs().sum().item()) - abs(yaw_value)
            pure_yaw = abs(yaw_value) > 1e-6 and other_strength < 1e-6
            direction = 1 if yaw_value > 0 else -1
            use_replay = False
            if args.trajectory_replay and pure_yaw:
                # 从路径起点继续向反方向转时，开始记录一条新的路径。
                if (replay_target_yaw is not None and replay_target_yaw <= 1e-5
                        and direction != replay_direction):
                    yaw_memory.start(eng.latents[:, -1:], abs(yaw_value))
                    replay_direction, replay_target_yaw = direction, None
                elif not yaw_memory.latents:
                    yaw_memory.start(eng.latents[:, -1:], abs(yaw_value))
                    replay_direction = direction
                elif replay_target_yaw is None and direction != replay_direction:
                    # 补存最后一个非 interval 边界的 latent，再开始反向回放。
                    yaw_memory.finalize(eng.latents[:, -1:])
                    replay_target_yaw = yaw_memory.max_yaw

                if replay_target_yaw is not None:
                    signed_step = yaw_memory.step_size_for_action(abs(yaw_value))
                    speed_cap = yaw_memory.median_step_deg * args.replay_speed_cap
                    signed_step = min(signed_step, speed_cap)
                    if direction == replay_direction:
                        replay_target_yaw = min(yaw_memory.max_yaw,
                                                replay_target_yaw + signed_step)
                    else:
                        replay_target_yaw = max(0.0, replay_target_yaw - signed_step)
                    latent = yaw_memory.sample(replay_target_yaw)
                    r = eng.step_replay_latent(latent, act)
                    replay_hits += 1
                    use_replay = True
                    # 到达记录末端后，下一步允许模型继续扩展路径。
                    if (direction == replay_direction
                            and replay_target_yaw >= yaw_memory.max_yaw - 1e-5):
                        replay_target_yaw = None

            if not use_replay:
                if args.trajectory_replay and not pure_yaw:
                    yaw_memory.clear()
                    replay_direction, replay_target_yaw = 0, None
                step_prev_frame = world_frame
                r = eng.step(act)
                if args.trajectory_replay and pure_yaw:
                    delta_yaw = visual_yaw_step(step_prev_frame, r["frame"])
                    yaw_memory.record_step(delta_yaw, eng.latents[:, -1:])
                    if yaw_memory.steps >= args.replay_max_frames:
                        # 固定容量：新片段从当前状态开始，避免反转时跳回过旧状态。
                        yaw_memory.start(eng.latents[:, -1:], abs(yaw_value))
                        replay_direction, replay_target_yaw = direction, None
            world_frame = r["frame"]
            presented = present(world_frame, r["n"],
                                attack=bool(keys[pygame.K_f]), use=bool(keys[pygame.K_g]),
                                transition=bridge_transition)
            frames.append(presented)
            if turbo_index == 0 and pending_hotbar is not None:
                act[KEY_IDX[f"hotbar.{pending_hotbar}"]] = 0.0
                pending_hotbar = None
            if args.max_output_seconds > 0:
                max_generated = max(1, int(round(args.max_output_seconds * args.record_fps)) - 1)
                if eng.frames_generated >= max_generated:
                    running = False
                    break
        dt = time.time() - t0
        times.append(dt)
        fps = 1.0 / np.mean(times[-5:])
        held = [n for n, c in [("w", pygame.K_w), ("a", pygame.K_a), ("s", pygame.K_s),
                               ("d", pygame.K_d), ("j", pygame.K_j), ("l", pygame.K_l),
                               ("i", pygame.K_i), ("k", pygame.K_k), ("sp", pygame.K_SPACE),
                               ("sh", pygame.K_LSHIFT)] if keys[c]]
        health_line, degraded = _health_tag(r["frame"], prev_frame, ref_sharp)
        prev_frame = r["frame"]
        blit(presented, [
            f"frame {r['n']} - {dt:.2f}s/shown ({fps:.1f} fps) - turbo x{turbo}",
            f"keys [{'+'.join(held) or '-'}] - ctx {r['context_len']}"
            + (f" - mem(EXP) hits {eng.mem_events}" if eng.memory else "")
            + (f" - replay {replay_hits} keys {len(yaw_memory.latents)}"
               f"/{yaw_memory.memory_mb:.2f}MB"
               if args.trajectory_replay else "")
            + (f" - compose {hybrid.last_ms:.1f}ms" if hybrid else "")
            + (f" - bridge v{bridge_runtime.bridge.state_version}"
               f" target={int(bridge_runtime.bridge.target_present)}"
               if bridge_runtime else "")
            + (f" - nan fixed {eng.nan_events}" if eng.nan_events else ""),
            health_line,
        ])

    pygame.quit()
    if len(frames) > 1:
        out = Path(__file__).parent / "outputs"
        out.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mp4 = str(out / f"play_{ts}.mp4")
        video_info = write_video(mp4, frames, fps=args.record_fps)
        print(f"[demo] saved {len(frames)} frames to {mp4} "
              f"({video_info['codec']}/{video_info['pix_fmt']}, verified)")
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
    p.add_argument("--turn-step", type=float, default=TURN_STEP,
                   help="camera yaw per model frame; stable default 0.12")
    p.add_argument("--pitch-step", type=float, default=PITCH_STEP,
                   help="camera pitch per model frame; stable default 0.10")
    p.add_argument("--no-context-noise", action="store_true",
                   help="disable context noising (old behavior: blur + motion decay)")
    p.add_argument("--reproject-every", type=int, default=0,
                   help="VAE decode->encode reprojection every N frames (0 = off, now DEFAULT). "
                        "⚠️ 2026-07-11 配对诊断:每帧回投是'彩色横条化/垂直结构丢失'的主因,"
                        "关闭后 100 帧场景连贯不横条。旧'N=2 是赢家'的结论基于旧配方(无开阔"
                        "起始帧/无 color_anchor),已被推翻。想抗塌缩可试 N=4/8 折中。")
    p.add_argument("--stab-t", type=int, default=50,
                   help="context noise level (14 = official; 50 = best mid-horizon "
                        "stability, slightly more flicker)")
    p.add_argument("--color-anchor", type=float, default=0.0,
                   help="pull colors toward the reset frame at each reprojection "
                        "(fixes slow purple-dusk theme drift; 0 = off; lower it "
                        "if you want day/night to be allowed to change)")
    p.add_argument("--memory", action="store_true",
                   help="[EXPERIMENTAL] enable pose-indexed latent replay (WorldMem-lite). "
                        "OFF by default: the raw-K/V injection has known mis-injection bugs "
                        "(see research/memory-misinjection-2026-07-07.md) — unaligned history "
                        "K/V can smear identity on turns. Opt in only for revisit experiments.")
    p.add_argument("--trajectory-replay", action="store_true",
                   help="[EXPERIMENTAL] remember a sparse, visual-yaw-indexed latent path and "
                        "interpolate it on reversal; clears on movement/pitch/other actions")
    p.add_argument("--replay-max-frames", type=int, default=32,
                   help="maximum pure-yaw source frames per remembered segment")
    p.add_argument("--replay-keyframe-interval", type=int, default=3,
                   help="save one latent every N source frames (3 uses about 0.28 MB/20 frames)")
    p.add_argument("--replay-speed-cap", type=float, default=1.0,
                   help="maximum return visual speed relative to the recorded path; values >1 "
                        "increase post-return drift (1.0 recommended)")
    p.add_argument("--hybrid-overlay", action="store_true",
                   help="draw deterministic HUD, hotbar and first-person viewmodel over the "
                        "Oasis world frame; number keys 1-9 select the exact item")
    p.add_argument("--hybrid-slot", type=int, default=4, choices=range(1, 10), metavar="1-9",
                   help="initial deterministic hotbar slot (default: 4/shovel)")
    p.add_argument("--hybrid-keep-generated", action="store_true",
                   help="do not presentation-inpaint the generated HUD/hand before overlay "
                        "(diagnostic A/B only; duplicates are expected)")
    p.add_argument("--world-bridge-proxy", action="store_true",
                   help="[EXPERIMENTAL M1] authoritative single proxy block near the crosshair; "
                        "yaw/pitch/attack/hotbar only, traditional occlusion approximation")
    p.add_argument("--recache-every", type=int, default=0,
                   help="optional deterministic stream-cache refresh; 0 keeps the fastest path")
    p.add_argument("--no-reproject-smooth", dest="reproject_smooth", action="store_false",
                   help="disable per-frame amortized reprojection. ON by default here to "
                        "match the stable demo-clip recipe (kills 2-frame odd/even jitter).")
    p.add_argument("--prompt", type=str, default="sample_data/seed_open_field.png",
                   help="start frame. sample_data/seed_open_field.png is obstacle-free "
                        "(open water/grass) and stays coherent much longer — recommended.")
    p.add_argument("--record-fps", type=int, default=8,
                   help="saved mp4 playback fps (independent of generation speed)")
    p.add_argument("--max-output-seconds", type=float, default=10.0,
                   help="auto-stop after this many saved-video seconds; 0 = unlimited")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    main(args)
    print("[demo] bye")
