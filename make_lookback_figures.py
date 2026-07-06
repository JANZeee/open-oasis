"""世界恒常性分析:look_back 剧本(右转 72°→停→镜像转回)。

问题:Oasis 的 max_frames=32 上下文里,转头离开再回来,原来的场景还在吗?

方法:
  锚窗   = 帧 1..3(转头前的稳定帧)
  回望窗 = 帧 33..38(转回后的稳定帧)
  对每对 (锚, 回望) 计算:
    a) 直接 SSIM / MAE
    b) 平移对齐 SSIM:用相位相关估计整体平移,对齐后再算——
       把「转回来差几度」(视角误差)和「场景本身变了」(失忆)分开
  基线:
    - still 剧本首尾同距离帧对(纯漂移下限)
    - 锚 vs 转头中段帧(完全不同视角,SSIM 下限/负对照)

输出 outputs/lookback_check.png:锚/回望并排 + 差异热图 + SSIM 汇总条。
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

# 剧本时间轴(compile 后 load_actions 又补 1 帧零动作,视频帧 = 剧本帧 +1)
ANCHOR = [1, 2, 3]          # 转头前
AWAY = [14, 15, 16]         # 右转到最远处(负对照)
RETURN = [34, 36, 38]       # 转回后稳定帧


def read_frames(mp4):
    with av.open(str(mp4)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def gray(f):
    return cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)


def ssim(a, b):
    """single-scale SSIM on grayscale (no scipy dependency)"""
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


def aligned_ssim(a, b):
    """相位相关估整体平移 → 平移 b 对齐 a → 只在重叠区算 SSIM"""
    ga, gb = gray(a), gray(b)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    b_shift = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]))
    x0, x1 = (int(np.ceil(-dx)), None) if dx < 0 else (None, -int(np.ceil(dx)) or None)
    y0, y1 = (int(np.ceil(-dy)), None) if dy < 0 else (None, -int(np.ceil(dy)) or None)
    crop_a, crop_b = a[y0:y1, x0:x1], b_shift[y0:y1, x0:x1]
    if min(crop_a.shape[:2]) < 32:
        return ssim(a, b), (dx, dy)
    return ssim(crop_a, crop_b), (dx, dy)


def pair_stats(frames, idx_a, idx_b):
    direct, aligned, shifts = [], [], []
    for ia in idx_a:
        for ib in idx_b:
            direct.append(ssim(frames[ia], frames[ib]))
            s, sh = aligned_ssim(frames[ia], frames[ib])
            aligned.append(s)
            shifts.append(sh)
    return np.mean(direct), np.mean(aligned), shifts


def main():
    lb = read_frames(OUT / "custom_look_back.mp4")
    st = read_frames(OUT / "custom_still.mp4")
    print(f"look_back: {len(lb)} frames, still: {len(st)} frames")

    d_ret, a_ret, shifts = pair_stats(lb, ANCHOR, RETURN)
    d_away, a_away, _ = pair_stats(lb, ANCHOR, AWAY)
    # still 基线:取它现有的最大间隔(~28 帧,略短于 look_back 的 ~33 帧,漂移只会被低估)
    st_ret = [i for i in (28, 30, 31) if i < len(st)]
    d_still, a_still, _ = pair_stats(st, [1, 2, 3], st_ret)

    print(f"锚 vs 回望   direct SSIM={d_ret:.3f}  aligned SSIM={a_ret:.3f}")
    print(f"锚 vs 转开   direct SSIM={d_away:.3f}(负对照,应最低)")
    print(f"still 首尾   direct SSIM={d_still:.3f}  aligned SSIM={a_still:.3f}(漂移上限)")
    print(f"回望平移残差: {[f'({dx:+.0f},{dy:+.0f})' for dx, dy in shifts[:3]]} px")

    # ---- figure ----
    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.75],
                          left=0.045, right=0.985, top=0.90, bottom=0.08,
                          wspace=0.08, hspace=0.3)

    show = [("锚帧 3(转头前)", lb[3]), ("转开最远 帧15", lb[15]),
            ("回望 帧36(转回后)", lb[36]), ("still 帧31(漂移基线)", st[31])]
    for j, (t, im) in enumerate(show):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im); ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xticks([]), ax.set_yticks([])

    # diff heatmaps
    pairs = [("锚3 − 回望36", lb[3], lb[36], S1),
             ("锚3 − 转开15", lb[3], lb[15], S6),
             ("still: 3 − 31", st[3], st[31], S2),
             ("锚3 − 锚2(相邻帧噪声)", lb[3], lb[2], S3)]
    for j, (t, a, b, _) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, j])
        d = np.abs(gray(a) - gray(b))
        ax.imshow(d, cmap="magma", vmin=0, vmax=80)
        ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xticks([]), ax.set_yticks([])

    # ssim bars
    ax = fig.add_subplot(gs[2, :])
    labels = ["锚 vs 回望\n(世界恒常性)", "锚 vs 回望\n(平移对齐后)",
              "锚 vs 转开\n(负对照)", "still 首尾\n(漂移上限)", "still 对齐后"]
    vals = [d_ret, a_ret, d_away, d_still, a_still]
    colors = [S1, S1, S6, S2, S2]
    bars = ax.bar(labels, vals, color=colors, width=0.55, alpha=0.9)
    ax.axhline(d_still, color=S2, lw=1, ls="--", alpha=0.6)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("SSIM")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)

    fig.suptitle("Oasis 世界恒常性 · 右转 72° 再转回,原来的世界还在吗?",
                 x=0.045, ha="left", fontsize=14, fontweight="600")
    fig.savefig(OUT / "lookback_check.png", dpi=160, bbox_inches="tight")
    print(f"saved {OUT / 'lookback_check.png'}")


if __name__ == "__main__":
    main()
