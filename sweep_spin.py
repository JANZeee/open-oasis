"""自动扫配置选丝滑最优。用光流突刺(感知丝滑主指标)+ loop 增益(保真)+ sec。
每配置跑一次转圈,打印分解 + 综合分,末尾给排名。"""
import sys
from pathlib import Path
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from oasis_engine import OasisEngine, make_action  # noqa
from eval_spin import spin_script, _ssim  # noqa


def flow_metrics(frames):
    dxs = []
    for i in range(3, len(frames)):
        ga = cv2.cvtColor(frames[i - 1], cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        fl = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 25, 3, 5, 1.2, 0)
        dxs.append(float(fl[..., 0].mean()))
    dxs = np.array(dxs)
    j = np.abs(np.diff(dxs))
    return dict(spikes=int((j > 2.5).sum()), jerk_p95=round(float(np.percentile(j, 95)), 2),
                jerk_med=round(float(np.median(j)), 2))


def run(cfg):
    torch.manual_seed(cfg.get("seed", 0))
    e = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                    window_mode="stream", context_noise=True, stab_t=50)
    e.reproject_every = cfg.get("rep", 1)
    e.color_anchor = cfg.get("ca", 1.0)
    e.memory = cfg.get("mem", True)
    e.reproject_smooth = cfg.get("smooth", True)
    e.reproject_beta = cfg.get("beta", 0.5)
    if "max_gain" in cfg:
        e.mem_max_gain = cfg["max_gain"]
    if "ramp" in cfg:
        e._mem_ramp = cfg["ramp"]
    f0 = e.reset()
    frames = [f0]
    times = []
    for a in spin_script():
        r = e.step(a)
        frames.append(r["frame"])
        times.append(r["seconds"])
    fm = flow_metrics(frames)
    anchor = frames[2]
    away = frames[2 + 30]
    ret = np.mean([_ssim(anchor, frames[-k]) for k in range(1, 4)])
    loop_gain = float(ret - _ssim(anchor, away))
    sec = float(np.mean(times))
    # 综合:丝滑(突刺+jerk)为主,保真做门限奖励,速度铰链
    score = fm["spikes"] * 1.0 + fm["jerk_p95"] / 3.0 - loop_gain * 4.0 + max(0, sec / 0.9 - 1) * 3
    m = dict(**fm, loop_gain=round(loop_gain, 3), sec=round(sec, 2),
             score=round(float(score), 2), events=e.mem_events)
    del e
    import gc; gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return m, frames


if __name__ == "__main__":
    CONFIGS = [
        ("A_off_baseline", dict(mem=False, rep=1, smooth=True, beta=0.5)),
        ("B_maxgain0.5",   dict(mem=True, max_gain=0.5)),
        ("C_maxgain0.35",  dict(mem=True, max_gain=0.35)),
        ("D_maxgain0.6_beta0.35", dict(mem=True, max_gain=0.6, beta=0.35)),
        ("E_maxgain0.4_ca0.6", dict(mem=True, max_gain=0.4, ca=0.6)),
    ]
    results = []
    best_frames = {}
    print(f"{'config':24s} spikes jerk95 jerkmed loopΔ  sec   SCORE  evt")
    for label, cfg in CONFIGS:
        m, frames = run(cfg)
        results.append((label, m))
        best_frames[label] = frames
        print(f"{label:24s}  {m['spikes']:2d}    {m['jerk_p95']:5.2f}  {m['jerk_med']:5.2f}  "
              f"{m['loop_gain']:+.3f} {m['sec']:.2f}  {m['score']:+.2f}  {m['events']}")
    results.sort(key=lambda r: r[1]["score"])
    win = results[0]
    print(f"\n最优: {win[0]}  score={win[1]['score']}")
    # 存最优的转圈视频 + 首尾对比
    fr = best_frames[win[0]]
    h, w, _ = fr[0].shape
    vw = cv2.VideoWriter(str(ROOT / "outputs" / "spin_best.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 10, (w * 2, h * 2))
    for f in fr:
        vw.write(cv2.cvtColor(cv2.resize(f, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR),
                              cv2.COLOR_RGB2BGR))
    vw.release()
    cmp = np.ascontiguousarray(np.concatenate([fr[2], fr[-1]], axis=1))
    cv2.putText(cmp, "start", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(cmp, "after 360", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(ROOT / "outputs" / "spin_best_startend.png"),
                cv2.cvtColor(cmp, cv2.COLOR_RGB2BGR))
    print(f"saved outputs/spin_best.mp4 ({win[0]})")
