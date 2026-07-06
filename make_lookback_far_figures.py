"""look_back_far(140°)分析:锚帧滑出上下文窗口后,世界还剩多少?

时间轴(剧本 54 帧 + load_actions 补 1 帧零动作 = 55 帧视频):
  帧 1..4    静止(锚窗)
  帧 5..24   右转 140°
  帧 25..28  停留(最远处)
  帧 29..48  镜像转回
  帧 49..54  静止(回望窗)
回望时(帧 49+)距锚帧 ~45 帧 > max_frames=32 → 锚帧不在上下文里。

对比三组 SSIM(锚窗 vs 回望窗):
  look_back(72°,锚在上下文内)  —— 上轮结果 0.489
  look_back_far(140°,锚出上下文)—— 本轮
  still 漂移基线                  —— 0.643
若 far 显著低于 72° 版,说明 72° 时残存的"大件家具"记忆确实来自上下文,
窗口一滑走就只剩先验编故事。
"""
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

SURFACE, INK, INK2, MUTED, GRID, BASELINE = ("#fcfcfb", "#0b0b0b", "#52514e",
                                             "#898781", "#e1e0d9", "#c3c2b7")
S1, S2, S3, S6 = "#2a78d6", "#1baf7a", "#eda100", "#e34948"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Helvetica Neue", "Arial"],
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": BASELINE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "600", "legend.frameon": False,
})


def read_frames(mp4):
    with av.open(str(mp4)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def gray(f):
    return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)


def ssim(a, b):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a, b = gray(a), gray(b)
    k = (11, 11)
    mu_a, mu_b = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    va = cv2.GaussianBlur(a * a, k, 1.5) - mu_a ** 2
    vb = cv2.GaussianBlur(b * b, k, 1.5) - mu_b ** 2
    vab = cv2.GaussianBlur(a * b, k, 1.5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * vab + C2)) / \
        ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))
    return float(s.mean())


def mean_pair_ssim(frames, idx_a, idx_b):
    return float(np.mean([ssim(frames[a], frames[b]) for a in idx_a for b in idx_b]))


def main():
    far = read_frames(OUT / "custom_look_back_far.mp4")
    near = read_frames(OUT / "custom_look_back.mp4")
    st = read_frames(OUT / "custom_still.mp4")
    print(f"far {len(far)} / near {len(near)} / still {len(st)} frames")

    ANCH_F, AWAY_F, RET_F = [1, 2, 3], [25, 26, 27], [50, 52, 54]
    s_far = mean_pair_ssim(far, ANCH_F, RET_F)
    s_far_away = mean_pair_ssim(far, ANCH_F, AWAY_F)
    s_near = mean_pair_ssim(near, [1, 2, 3], [34, 36, 38])
    s_near_away = mean_pair_ssim(near, [1, 2, 3], [14, 15, 16])
    st_ret = [i for i in (28, 30, 31) if i < len(st)]
    s_still = mean_pair_ssim(st, [1, 2, 3], st_ret)

    print(f"still 漂移基线      SSIM={s_still:.3f}")
    print(f"72°  锚vs回望       SSIM={s_near:.3f}(锚在上下文内)  负对照 {s_near_away:.3f}")
    print(f"140° 锚vs回望       SSIM={s_far:.3f}(锚出上下文)    负对照 {s_far_away:.3f}")

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8],
                          left=0.045, right=0.985, top=0.90, bottom=0.08,
                          wspace=0.08, hspace=0.3)

    show = [("140° 锚帧3(转头前)", far[3]), ("140° 最远处 帧26", far[26]),
            ("140° 回望 帧52", far[52]), ("72° 回望 帧36(对比)", near[36])]
    for j, (t, im) in enumerate(show):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im); ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xticks([]), ax.set_yticks([])

    pairs = [("140°: 锚3 − 回望52", far[3], far[52]),
             ("140°: 锚3 − 最远26", far[3], far[26]),
             ("72°: 锚3 − 回望36", near[3], near[36]),
             ("still: 3 − 31", st[3], st[min(31, len(st) - 1)])]
    for j, (t, a, b) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(np.abs(gray(a) - gray(b)), cmap="magma", vmin=0, vmax=80)
        ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xticks([]), ax.set_yticks([])

    ax = fig.add_subplot(gs[2, :])
    labels = ["still 首尾\n(漂移上限)", "72° 锚vs回望\n(锚在上下文)",
              "140° 锚vs回望\n(锚出上下文)", "72° 负对照\n(锚vs转开)",
              "140° 负对照\n(锚vs最远)"]
    vals = [s_still, s_near, s_far, s_near_away, s_far_away]
    colors = [S2, S1, S3, S6, S6]
    bars = ax.bar(labels, vals, color=colors, width=0.55, alpha=0.9)
    ax.axhline(s_still, color=S2, lw=1, ls="--", alpha=0.6)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_ylim(0, 1.05); ax.set_ylabel("SSIM")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)

    fig.suptitle("Oasis 世界恒常性 · 140° 回望(锚帧滑出 32 帧上下文)vs 72°(锚帧还在)",
                 x=0.045, ha="left", fontsize=14, fontweight="600")
    fig.savefig(OUT / "lookback_far_check.png", dpi=160, bbox_inches="tight")
    print(f"saved {OUT / 'lookback_far_check.png'}")


if __name__ == "__main__":
    main()
