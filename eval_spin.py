"""转圈丝滑度 + 特征保持评测台。

固定 seed + 站定转 360° 剧本,跑任意引擎配置,输出:
  丝滑度指标(核心——不是帧差大小,而是帧差序列的"突刺"程度):
    jerk_p95   相邻帧差的一阶差分 |Δd| 的 p95(突然一卡/一跳的幅度)
    spikes     帧差超过 局部中位数×1.8 的帧数(硬切/闪回计数)
    odd_even   奇偶帧的平均帧差之比偏离 1 的程度(reproject 隔帧锯齿签名)
    flow_var   光流幅度的时间方差(转速不均→抖动)
  保真度:
    loop_ssim  末帧(转回起点)vs 首帧 SSIM,减去 away(转到最远)的 SSIM
               = 记忆闭环增益,越高越"转回来还是原来的世界"
  综合分 score = 越低越好的丝滑罚项 - 保真增益(自动选优用)

用法:
    from eval_spin import run_spin
    m = run_spin(dict(reproject_every=2, color_anchor=1.0, memory=True), label="baseline")
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from oasis_engine import OasisEngine, make_action  # noqa: E402


def _ssim(a, b):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = (11, 11)
    ma, mb = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    va = cv2.GaussianBlur(a * a, k, 1.5) - ma ** 2
    vb = cv2.GaussianBlur(b * b, k, 1.5) - mb ** 2
    vab = cv2.GaussianBlur(a * b, k, 1.5) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * vab + C2)) /
                 ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())


def _framediff(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _flow_mag(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    f = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 25, 3, 5, 1.2, 0)
    return float(np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2).mean())


SPIN_TURN = 60  # 0.3 * 20deg * 60 = 360deg


def spin_script(turn=SPIN_TURN):
    return [make_action()] * 2 + [make_action(yaw=0.3)] * turn + [make_action()] * 4


def build(cfg):
    torch.manual_seed(cfg.get("seed", 0))
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.reproject_every = cfg.get("reproject_every", 2)
    eng.color_anchor = cfg.get("color_anchor", 1.0)
    eng.memory = cfg.get("memory", True)
    for k in ("mem_pos_thresh", "mem_yaw_thresh", "mem_ramp", "mem_soft",
              "mem_topk", "reproject_smooth", "out_ema"):
        if k in cfg:
            setattr(eng, k, cfg[k])
    return eng


def run_spin(cfg, label="run", save_video=False, outdir=None):
    eng = build(cfg)
    f0 = eng.reset()
    frames = [f0]
    times = []
    for a in spin_script(cfg.get("turn", SPIN_TURN)):
        r = eng.step(a)
        frames.append(r["frame"])
        times.append(r["seconds"])

    diffs = np.array([_framediff(frames[i], frames[i - 1]) for i in range(1, len(frames))])
    flows = np.array([_flow_mag(frames[i - 1], frames[i]) for i in range(1, len(frames))])
    # jerk:帧差的一阶差分(突刺)
    jerk = np.abs(np.diff(diffs))
    jerk_p95 = float(np.percentile(jerk, 95))
    # spikes:超过局部(±3窗)中位数 1.8 倍的帧
    spikes = 0
    for i in range(len(diffs)):
        lo, hi = max(0, i - 3), min(len(diffs), i + 4)
        med = np.median(np.delete(diffs[lo:hi], min(i - lo, len(diffs[lo:hi]) - 1)))
        if med > 0 and diffs[i] > 1.8 * med:
            spikes += 1
    # odd/even 锯齿:奇偶帧的帧差均值比
    ev = diffs[0::2].mean() if len(diffs[0::2]) else 0.0
    od = diffs[1::2].mean() if len(diffs[1::2]) else 0.0
    odd_even = float(abs(ev - od) / (0.5 * (ev + od) + 1e-6))
    flow_var = float(np.var(flows))
    # loop closure:末尾稳定窗(转回起点后)vs 首帧锚,减去最远处
    anchor = frames[2]
    away = frames[2 + cfg.get("turn", SPIN_TURN) // 2]  # 半圈=最远
    ret = np.mean([_ssim(anchor, frames[-k]) for k in range(1, 4)])
    loop_ssim = float(ret)
    loop_gain = float(ret - _ssim(anchor, away))

    # 综合罚分(越低越好):丝滑罚项 - 保真增益;归一化到可比尺度
    score = (jerk_p95 / 10.0 + spikes * 0.5 + odd_even * 3.0
             + flow_var / 2.0 - loop_gain * 8.0)

    m = dict(label=label, jerk_p95=round(jerk_p95, 2), spikes=int(spikes),
             odd_even=round(odd_even, 3), flow_var=round(flow_var, 3),
             loop_ssim=round(loop_ssim, 3), loop_gain=round(loop_gain, 3),
             sec=round(float(np.mean(times)), 2), score=round(score, 2),
             mem_events=eng.mem_events)
    print(f"[{label:16s}] jerk95={m['jerk_p95']:5.2f} spikes={m['spikes']:2d} "
          f"odd/even={m['odd_even']:.2f} flowvar={m['flow_var']:5.2f} "
          f"loopΔ={m['loop_gain']:+.3f} sec={m['sec']:.2f} SCORE={m['score']:+.2f}")

    if save_video:
        outdir = Path(outdir or ROOT / "outputs")
        outdir.mkdir(parents=True, exist_ok=True)
        h, w, _ = frames[0].shape
        vw = cv2.VideoWriter(str(outdir / f"spin_{label}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (w * 2, h * 2))
        for f in frames:
            vw.write(cv2.cvtColor(cv2.resize(f, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR),
                                  cv2.COLOR_RGB2BGR))
        vw.release()
        np.save(outdir / f"spin_{label}_diffs.npy", diffs)
    del eng
    import gc; gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return m, frames, diffs


if __name__ == "__main__":
    run_spin(dict(memory=True), label="current_default")
