"""生成一段 10 秒稳定交互 demo(记忆与 VAE 回投关闭)。

目标很窄:用加速引擎在 M2 Pro 本地跑出一小段结构连贯、不崩坏的视频,
并如实报告每帧推理耗时。不追求长时序稳定(几十帧内本就在良好区间),
不开实验性 memory(审计 E02:raw K/V 注入有已知误注入缺陷)。

    .venv/bin/python make_demo_clip.py                 # 80 帧 = 10s@8fps
    .venv/bin/python make_demo_clip.py --seconds 6 --fps 8

产出 outputs/stable_10s/:
    clip.mp4        短片(playback fps 可调,与推理速度无关)
    contact.png     抽帧接触表(供肉眼审查稳定性)
    timing.json     逐帧耗时 + p50/p95 + 配置 + 权重 hash(可复现)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from oasis_engine import OasisEngine, make_action
from video_io import write_video

ROOT = Path(__file__).resolve().parent


def openfield_script(n):
    """开阔起始帧专用(seed_open_field.png:右侧开阔水面+草地,物体在左侧)。
    策略:先右转把左侧结构转出视野,之后全程朝开阔的右/前方运动——前方无近景大物体,
    从根上避免白墙。仍走 walk、小幅 yaw、穿插停顿。"""
    block = (
        [make_action()] * 2 +                              # 安顿
        [make_action(yaw=0.12)] * 10 +                     # 右转:把左侧木结构转出视野,面向开阔侧
        [make_action()] * 2 +                              # 停,确认前方开阔
        [make_action(forward=1)] * 10 +                    # 朝开阔草地/水岸走
        [make_action(forward=1, pitch=-0.05)] * 4 +        # 边走边极缓抬头
        [make_action()] * 3 +                              # 停
        [make_action(yaw=0.08)] * 6 +                      # 继续同向缓摇(顺着开阔地,不摆回结构)
        [make_action(forward=1)] * 10 +                    # 继续走
        [make_action()] * 2 +                              # 停
        [make_action(pitch=0.05)] * 4 +                    # 缓低头回地平线
        [make_action(forward=1)] * 8 +                     # 再走
        [make_action()] * 3                                # 收尾
    )
    if n <= len(block):
        return block[:n]
    tail = [make_action(forward=1)] * 6 + [make_action()] * 2 + [make_action(yaw=0.05)] * 3
    out = block[:]
    while len(out) < n:
        out += tail
    return out[:n]


def gentle_script(n):
    """10 秒观光剧本:先把正前方的树/木箱转出视野,再朝开阔草地/水面一侧走+看。
    关键约束(全是实测教训):
      - 绝不朝起始帧正前方前进(冲近树/箱→糊白墙,模型近景固有短板);
      - 移动只走 walk(不 sprint,疾跑撞物更快),且都在'先转开再走'之后;
      - yaw 每段幅度小、方向常回摆,避免累计转角撞上 ~25° 静止吸引子;
      - 穿插停顿,让上下文窗刷进稳定帧,压自回归漂移。"""
    # 关键修正:上一版让树/箱一直卡在画面右缘、又贴着走 → 近景糊成白墙(f27+)。
    # 这版先"原地转到障碍完全出画"再动,且移动都在障碍已不在视野时进行。
    block = (
        [make_action()] * 2 +                              # 0  安顿
        [make_action(pitch=-0.14)] * 6 +                   # 先抬头看向开阔天空(离开前景物体)
        [make_action()] * 2 +                              # 停,看稳(纯天空/远景最稳)
        [make_action(pitch=0.10)] * 4 +                    # 缓缓低头回地平线(此时朝向已偏上)
        [make_action(yaw=-0.10)] * 10 +                    # 原地左摇一大段,把树/箱彻底转出视野
        [make_action()] * 2 +                              # 停,确认前方是开阔地
        [make_action(forward=1)] * 10 +                    # 现在才朝开阔草地走(前方无障碍)
        [make_action(pitch=-0.05)] * 4 +                   # 边走边极缓抬头
        [make_action()] * 3 +                              # 停
        [make_action(forward=1)] * 10 +                    # 继续走开阔地
        [make_action()] * 2 +                              # 停
        [make_action(yaw=-0.08)] * 8 +                     # 继续同向缓摇(不摆回撞原障碍)
        [make_action(forward=1)] * 8 +                     # 再走一段
        [make_action()] * 3                                # 收尾安顿
    )
    if n <= len(block):
        return block[:n]
    # 补足:走开阔地 + 停顿交替(维持前进体感,持续远离起点障碍)
    tail = [make_action(forward=1)] * 6 + [make_action()] * 2 + [make_action(yaw=-0.05)] * 3
    out = block[:]
    while len(out) < n:
        out += tail
    return out[:n]


def camera_tour_script(n):
    """10 秒稳定交互剧本：只做温和镜头控制，不贴近近景建筑。

    旧 openfield 剧本在 f14 后开始前进，但起始木柱仍在近景；模型把柱体逐帧
    放大成横跨画面的灰墙。这里用小幅往返 yaw/pitch + 停顿展示可交互性，
    同时避免当前 500M 模型最不稳定的“贴近大物体前进”路径。
    """
    block = (
        [make_action()] * 2 +
        [make_action(yaw=0.08)] * 8 +
        [make_action()] * 3 +
        [make_action(yaw=-0.08)] * 8 +
        [make_action()] * 3 +
        [make_action(pitch=-0.05)] * 5 +
        [make_action()] * 3 +
        [make_action(pitch=0.05)] * 5 +
        [make_action()] * 4 +
        [make_action(yaw=0.06)] * 6 +
        [make_action()] * 3 +
        [make_action(yaw=-0.06)] * 6 +
        [make_action()] * 4 +
        [make_action(pitch=-0.04)] * 5 +
        [make_action()] * 3 +
        [make_action(pitch=0.04)] * 5 +
        [make_action()] * 6
    )
    if n <= len(block):
        return block[:n]
    tail = [make_action(yaw=0.04)] * 4 + [make_action()] * 4 + \
           [make_action(yaw=-0.04)] * 4 + [make_action()] * 4
    out = block[:]
    while len(out) < n:
        out += tail
    return out[:n]


HUD_MASK = None  # 懒初始化:遮掉底部 HUD/物品栏(天然低纹理但不是崩坏)


def _flat_metrics(g, patch=32, flat_ratio=0.15):
    """审查 §6.4/§10.8:patch 级平坦区分析,替代粗糙的 2×2 最糊块。
    对每个 patch 算 Laplacian 方差,阈值 = 全图中位数 × flat_ratio;
    返回 (低纹理 patch 面积比例, 最大连通低纹理区域的 patch 数)。
    专抓'原本有结构的区域逐渐变成大块低信息'(白墙),不惩罚天然平滑的天空/水面
    ——因为阈值是相对全图中位数的,天然平滑区在基线里就平滑,不会突然'变'平。"""
    H, W = g.shape
    ny, nx = H // patch, W // patch
    lap = np.zeros((ny, nx), np.float32)
    for i in range(ny):
        for j in range(nx):
            blk = g[i*patch:(i+1)*patch, j*patch:(j+1)*patch]
            lap[i, j] = cv2.Laplacian(blk, cv2.CV_64F).var()
    med = float(np.median(lap)) + 1e-6
    flat = lap < (med * flat_ratio)          # 相对全图中位数的"异常平坦"
    frac = float(flat.mean())
    # 最大连通低纹理区(4 邻域 flood fill),单位:patch 数
    seen = np.zeros_like(flat, bool); best = 0
    for si in range(ny):
        for sj in range(nx):
            if flat[si, sj] and not seen[si, sj]:
                stack=[(si, sj)]; seen[si, sj]=True; sz=0
                while stack:
                    a, b = stack.pop(); sz += 1
                    for da, db in ((1,0),(-1,0),(0,1),(0,-1)):
                        na, nb = a+da, b+db
                        if 0<=na<ny and 0<=nb<nx and flat[na,nb] and not seen[na,nb]:
                            seen[na,nb]=True; stack.append((na,nb))
                best = max(best, sz)
    total = ny * nx
    return frac, best / total   # (低纹理面积比例, 最大连通低纹理块占比)


def health(frame, prev, ref_sharp, latent):
    """逐帧健康指标(全是廉价无参考量):
      sharp    整帧 Laplacian 方差(过锐化/糊化都异常;真实帧≈基线)
      dframe   帧间平均像素差(突变=硬切/崩坏)
      lat_std  latent 标准差(训练分布≈1.0,跌破=塌缩)
      flat_frac      低纹理 patch 面积比例(白墙扩散程度)
      flat_blob      最大连通低纹理块占比(单块白墙有多大——比面积更能区分
                     '一整块糊了'和'零散平滑')
      sharp_min_region  保留 2×2 最糊块(向后兼容旧告警)"""
    global HUD_MASK
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    H, W = g.shape
    # 遮掉底部 HUD(约底部 12%),避免物品栏的天然低纹理污染统计
    if HUD_MASK is None:
        HUD_MASK = int(H * 0.88)
    g_roi = g[:HUD_MASK]
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    quad = [g[:H // 2, :W // 2], g[:H // 2, W // 2:], g[H // 2:, :W // 2], g[H // 2:, W // 2:]]
    sharp_min_region = float(min(cv2.Laplacian(q, cv2.CV_64F).var() for q in quad))
    flat_frac, flat_blob = _flat_metrics(g_roi)
    dframe = float(np.abs(frame.astype(np.int16) - prev.astype(np.int16)).mean()) if prev is not None else 0.0
    lat_std = float(latent.std().item())
    return sharp, dframe, lat_std, sharp_min_region, flat_frac, flat_blob


def sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def main(args):
    if args.fps <= 0 or args.seconds <= 0:
        raise ValueError("--fps and --seconds must be positive")
    if args.frames is None:
        # reset 的真实首帧也写进视频，所以只需生成 total-1 帧。
        args.frames = max(1, int(round(args.seconds * args.fps)) - 1)
    elif args.frames <= 0:
        raise ValueError("--frames must be positive")
    torch.manual_seed(args.seed)
    print(f"[demo] loading accelerated engine (memory OFF)… first frame ~10s warmup")
    eng = OasisEngine(context_frames=args.ctx, ddim_steps=args.ddim, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.base_seed = args.seed
    eng.reproject_every = args.reproject_every
    eng.reproject_smooth = args.reproject_smooth
    eng.color_anchor = args.color_anchor
    eng.recache_every = args.recache_every   # 审查 §3.3:周期性确定性 recache(0=关)
    eng.profile = args.profile               # 分段计时
    eng.memory = False              # 短片不需要,且 raw K/V 有已知缺陷(审计)
    ref = eng.reset(args.prompt)
    script_fn = {"camera-tour": camera_tour_script,
                 "gentle": gentle_script, "openfield": openfield_script}[args.script]

    ref_sharp, _, _, ref_region, ref_flat_frac, ref_flat_blob = health(
        ref, None, None, eng.latents[:, -1])
    print(f"[demo] reference frame sharpness = {ref_sharp:.0f} (worst-quadrant {ref_region:.0f})")

    frames = [ref]
    times = []
    telem = []           # 逐帧 (n, sharp, dframe, lat_std)
    prof_agg = {}        # profiling:分段 -> [每帧耗时](丢 warmup)
    prev = ref
    warns = 0
    actions = script_fn(args.frames)
    for i, act in enumerate(actions):
        r = eng.step(act)
        f = r["frame"]
        frames.append(f)
        times.append(r["seconds"])
        if args.profile and r.get("timings") and i >= 5:   # 丢前 5 帧 warmup
            for k, v in r["timings"].items():
                prof_agg.setdefault(k, []).append(v)
        sharp, dframe, lat_std, region, flat_frac, flat_blob = health(f, prev, ref_sharp, eng.latents[:, -1])
        telem.append(dict(n=i + 1, sharp=round(sharp, 0), dframe=round(dframe, 1),
                          lat_std=round(lat_std, 3), region=round(region, 0),
                          flat_frac=round(flat_frac, 3), flat_blob=round(flat_blob, 3),
                          clip_frac=round(r.get("reproj_clip_frac", 0.0), 4), sec=r["seconds"]))
        # 崩坏早警。白墙判据改用 patch 级 flat 指标(审查 §6.4):最大连通低纹理块
        # 占比 >25% = 一大块糊了;低纹理面积 >40% = 大面积失结构。比 2×2 region 更准。
        flags = []
        if sharp < 0.35 * ref_sharp: flags.append("SHARP↓(糊)")
        if sharp > 2.5 * ref_sharp: flags.append("SHARP↑(过锐)")
        # 开阔 seed 本来就含大片天空/水面；0.25 会把健康远景误报成白墙。
        # 真正的白墙通常同时占据更大连通区域，阈值取 0.35/0.45。
        if flat_blob > 0.35: flags.append("WHITE-WALL(连通白墙)")
        if flat_frac > 0.45: flags.append("FLAT↑(大面积失结构)")
        # 连续 5 帧的大块低纹理区域相对首帧扩张，专抓旧视频中木柱被拉成灰墙。
        # 单帧阈值会把天空/水面误报，所以要求持续出现。
        if len(telem) >= 5:
            recent_blob = float(np.median([t["flat_blob"] for t in telem[-5:]]))
            if recent_blob > ref_flat_blob + 0.12:
                flags.append("LOCAL-DRIFT(局部结构拉伸)")
        if lat_std < 0.6: flags.append("LATENT↓(塌缩)")
        if dframe > 22: flags.append("JUMP(硬切)")
        if flags:
            warns += 1
            print(f"  ⚠ f{i+1:3d}  sharp={sharp:5.0f} flat={flat_frac:.2f} blob={flat_blob:.2f} "
                  f"lat_std={lat_std:.2f}  {' '.join(flags)}")
        elif (i + 1) % 10 == 0:
            print(f"    f{i+1:3d}  sharp={sharp:5.0f} flat={flat_frac:.2f} blob={flat_blob:.2f} "
                  f"lat_std={lat_std:.2f}  {r['seconds']:.2f}s  [ok]")
        prev = f
    print(f"[demo] health warnings: {warns}/{args.frames} frames")

    outdir = ROOT / "outputs" / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    h, w, _ = ref.shape

    # H.264/yuv420p:兼容 macOS QuickTime/硬件解码。旧 OpenCV mp4v 在部分
    # 播放器会显示纯绿色，即使逐帧软件解码内容正常。
    mp4 = outdir / "clip.mp4"
    video_info = write_video(mp4, frames, fps=args.fps)

    # 接触表:等间隔抽帧(长片抽 ~16 帧),带帧号(供肉眼审查稳定性)
    n_show = min(16, len(frames))
    idx = np.linspace(0, len(frames) - 1, n_show).round().astype(int)
    tiles = []
    for k in idx:
        t = cv2.cvtColor(cv2.resize(frames[k], (w // 2, h // 2)), cv2.COLOR_RGB2BGR)
        cv2.putText(t, f"f{k}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        tiles.append(t)
    per_row = 4
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0)), constant_values=40) for r in rows]
    cv2.imwrite(str(outdir / "contact.png"), np.vstack(rows))

    times = np.array(times)
    sharp_min = min(t["sharp"] for t in telem)
    sharp_max = max(t["sharp"] for t in telem)
    lat_std_min = min(t["lat_std"] for t in telem)
    lat_std_max = max(t["lat_std"] for t in telem)
    dframe_max = max(t["dframe"] for t in telem)
    blob_values = np.array([t["flat_blob"] for t in telem], dtype=np.float32)
    if len(blob_values) >= 5:
        rolling_blob = np.convolve(blob_values, np.ones(5, np.float32) / 5, mode="valid")
    else:
        rolling_blob = np.array([blob_values.mean()], dtype=np.float32)
    persistent_flat_growth = float(rolling_blob.max() - ref_flat_blob)
    stability_checks = {
        "finite": eng.nan_events == 0,
        "no_hard_cut": dframe_max < 22.0,
        "latent_in_band": lat_std_min >= 0.75 and lat_std_max <= 1.35,
        "sharpness_in_band": sharp_min >= 0.50 * ref_sharp and sharp_max <= 2.20 * ref_sharp,
        "no_persistent_local_drift": persistent_flat_growth <= 0.12,
    }
    stability_pass = all(stability_checks.values())
    interactive_steps = sum(bool(float(a.abs().sum().item())) for a in actions)
    timing = dict(
        frames=int(args.frames), fps_playback=args.fps,
        sec_per_frame_mean=round(float(times.mean()), 3),
        sec_per_frame_p50=round(float(np.percentile(times, 50)), 3),
        sec_per_frame_p95=round(float(np.percentile(times, 95)), 3),
        gen_wall_seconds=round(float(times.sum()), 1),
        clip_playback_seconds=round(len(frames) / args.fps, 1),
        nan_events=eng.nan_events,
        config=dict(ctx=args.ctx, ddim=args.ddim, sampler="dpm2m", window="stream",
                    context_noise=True, stab_t=50, reproject_every=args.reproject_every,
                    reproject_smooth=args.reproject_smooth, color_anchor=args.color_anchor,
                    memory=False, seed=args.seed, recache_every=args.recache_every,
                    prompt=args.prompt, script=args.script),
        weights=dict(dit=sha8(ROOT / "oasis500m.pt"), vae=sha8(ROOT / "vit-l-20.pt")),
        device=str(eng.device),
        video=video_info,
        ref_sharp=round(ref_sharp, 0), health_warnings=int(warns),
        ref_flat_frac=round(ref_flat_frac, 3), ref_flat_blob=round(ref_flat_blob, 3),
        persistent_flat_growth=round(persistent_flat_growth, 3),
        stability_pass=stability_pass, stability_checks=stability_checks,
        interactive_steps=interactive_steps,
        recache_events=int(eng._recache_events),
        sharp_min=round(sharp_min, 0),
        sharp_max=round(sharp_max, 0),
        flat_frac_max=round(max(t["flat_frac"] for t in telem), 3),
        flat_blob_max=round(max(t["flat_blob"] for t in telem), 3),
        clip_frac_max=round(max(t["clip_frac"] for t in telem), 4),
        lat_std_min=round(lat_std_min, 3),
        lat_std_max=round(lat_std_max, 3),
        dframe_max=round(dframe_max, 1),
        telemetry=telem,
    )
    json.dump(timing, open(outdir / "timing.json", "w"), indent=2)

    print(f"\n[demo] saved {len(frames)} frames -> {mp4}")
    print(f"[demo] contact sheet -> {outdir/'contact.png'}")
    print(f"[demo] speed: mean {timing['sec_per_frame_mean']}s/frame "
          f"(p50 {timing['sec_per_frame_p50']}, p95 {timing['sec_per_frame_p95']}); "
          f"{timing['gen_wall_seconds']}s wall for a {timing['clip_playback_seconds']}s clip"
          + (f"; NaN fixed {eng.nan_events}" if eng.nan_events else ""))
    print(f"[demo] health: {warns}/{args.frames} warnings; "
          f"flat_frac_max={timing['flat_frac_max']} flat_blob_max={timing['flat_blob_max']} "
          f"clip_frac_max={timing['clip_frac_max']}"
          + (f"; recache fired {timing['recache_events']}×" if args.recache_every else ""))
    print(f"[demo] stability gate: {'PASS' if stability_pass else 'FAIL'} "
          f"({stability_checks}); interactive steps {interactive_steps}/{args.frames}")
    if args.profile and prof_agg:
        print("[demo] 分段耗时(丢前5帧 warmup, 均值 ms):")
        means = {k: float(np.mean(v)) * 1000 for k, v in prof_agg.items() if v}
        tot = sum(means.values())
        for k in ("denoise_4step", "reproj_decode", "reproj_encode", "extend_cache",
                  "slide_window", "output_decode"):
            if k in means:
                print(f"         {k:16s} {means[k]:6.1f} ms  ({100*means[k]/(tot+1e-9):4.0f}%)")
        print(f"         {'measured sum':16s} {tot:6.1f} ms")
    return stability_pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=10.0,
                   help="target playback duration; ignored when --frames is supplied")
    p.add_argument("--frames", type=int, default=None,
                   help="generated frame count (the real prompt frame is added automatically)")
    p.add_argument("--fps", type=int, default=8, help="playback fps of the mp4 (not gen speed)")
    p.add_argument("--name", type=str, default="stable_10s", help="output subdir under outputs/")
    p.add_argument("--prompt", type=str, default="sample_data/seed_open_field.png",
                   help="start frame; sample_data/seed_open_field.png is obstacle-free")
    p.add_argument("--script", choices=["camera-tour", "gentle", "openfield"],
                   default="camera-tour",
                   help="camera-tour is the stable 10s preset; openfield includes walking")
    p.add_argument("--ctx", type=int, default=8)
    p.add_argument("--ddim", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    # 审查建议的可调项:
    # ⚠️ reproject 默认改为 0(关闭)。诊断结论(2026-07-11 四组配对对照):
    #   每帧 VAE decode→encode 回投是"彩色横条化"(垂直结构丢失)的主因——
    #   关掉后 100 帧场景连贯不横条(肉眼确认),而 color_anchor 与此无关。
    #   回投当初是在旧配方(无开阔起始帧/无 color_anchor)里为治"暗化塌缩"选的,
    #   在现配方下那个病已被 color_anchor+开阔帧解决,回投反而成了新病源。
    p.add_argument("--reproject-every", type=int, default=0)
    p.add_argument("--reproject-smooth", dest="reproject_smooth", action="store_true", default=True)
    p.add_argument("--no-reproject-smooth", dest="reproject_smooth", action="store_false",
                   help="§4.3:关掉每帧均摊,改按 period 触发(省 VAE 往返,测是否致模糊)")
    p.add_argument("--color-anchor", type=float, default=0.0,
                   help="§8.2:审查建议降到 0.1–0.3;0=关")
    p.add_argument("--recache-every", type=int, default=0,
                   help="§3.3:每 N 帧确定性 recache(0=关);建议试 16/32 看是否延缓退化")
    p.add_argument("--profile", action="store_true", help="§10.1:分段计时(会略慢)")
    p.add_argument("--strict", action="store_true",
                   help="return exit code 2 when the generated clip fails the stability gate")
    args = p.parse_args()
    ok = main(args)
    if args.strict and not ok:
        raise SystemExit(2)
