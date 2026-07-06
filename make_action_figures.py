"""Figures for the custom-action experiment: filmstrips + optical-flow check.

The flow check quantifies whether the dream OBEYED the script:
  pan_right  -> mean horizontal flow should be clearly negative (scene moves
                left when camera pans right) and consistent across frames
  still      -> near-zero flow (drift baseline)
  explore    -> flow direction should flip sign with the script's segments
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
    "ytick.color": MUTED, "axes.edgecolor": BASELINE, "axes.grid": True,
    "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "600", "legend.frameon": False,
})


def read_frames(mp4):
    frames = []
    with av.open(str(mp4)) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    return frames


def mean_flow(frames):
    """per-transition mean optical flow (dx, dy) via Farneback"""
    out = []
    prev = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    for f in frames[1:]:
        cur = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None,
                                            0.5, 3, 25, 3, 5, 1.2, 0)
        out.append((float(flow[..., 0].mean()), float(flow[..., 1].mean())))
        prev = cur
    return np.array(out)  # [T-1, 2]


def filmstrip(frames, picks, title, out_name, seg_labels=None):
    idx = np.linspace(0, len(frames) - 1, picks).astype(int)
    fig, axes = plt.subplots(1, picks, figsize=(2.55 * picks, 2.1))
    for ax, i in zip(axes, idx):
        ax.imshow(frames[i])
        ax.set_xticks([]), ax.set_yticks([])
        lab = f"帧 {i}"
        if seg_labels:
            for lo, hi, s in seg_labels:
                if lo <= i < hi:
                    lab += f"\n{s}"
                    break
        ax.set_title(lab, fontsize=9.5, color=INK2)
        ax.grid(visible=False)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12.5, fontweight="600")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT.parent / "outputs" / out_name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    runs = {
        "pan_right": OUT / "custom_pan_right.mp4",
        "tilt_down": OUT / "custom_tilt_down.mp4",
        "still": OUT / "custom_still.mp4",
        "explore": OUT / "custom_explore.mp4",
    }
    flows = {}
    for name, mp4 in runs.items():
        if not mp4.exists():
            print("skip", name)
            continue
        frames = read_frames(mp4)
        flows[name] = mean_flow(frames)
        if name == "explore":
            segs = [(0, 6, "→前进"), (6, 14, "→右环视"), (14, 22, "→左转回"),
                    (22, 28, "→前进"), (28, 34, "→抬头"), (34, 40, "→低头")]
            filmstrip(frames, 8, "自定义剧本 explore · 走近→环视→前进→看天",
                      "strip_explore.png", segs)
        else:
            filmstrip(frames, 6,
                      {"pan_right": "自定义剧本 pan_right · 站定向右匀速环视（yaw=+0.2）",
                       "tilt_down": "校准剧本 tilt_down · 匀速低头（pitch=+0.2，暴露了轴语义）",
                       "still": "对照剧本 still · 40 帧零动作（漂移基线）"}[name],
                      f"strip_{name}.png")

    # flow comparison: dx for yaw runs, dy for pitch runs, both for baseline
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=False)
    colors = {"pan_right": S1, "tilt_down": S3, "still": S2, "explore": S6}
    ax = axes[0]
    for name in ["pan_right", "explore", "still"]:
        if name not in flows:
            continue
        fl = flows[name]
        ax.plot(np.arange(1, len(fl) + 1), fl[:, 0], color=colors[name], lw=2,
                label=name)
    ax.axhline(0, color=BASELINE, lw=1)
    ax.set_xlabel("帧间转移")
    ax.set_ylabel("平均水平光流 dx（px/帧）")
    ax.set_title("水平运动 · 右转(yaw+)应给出负 dx", loc="left")
    ax.legend()
    ax = axes[1]
    for name in ["tilt_down", "explore", "still"]:
        if name not in flows:
            continue
        fl = flows[name]
        ax.plot(np.arange(1, len(fl) + 1), fl[:, 1], color=colors[name], lw=2,
                label=name)
    ax.axhline(0, color=BASELINE, lw=1)
    ax.set_xlabel("帧间转移")
    ax.set_ylabel("平均垂直光流 dy（px/帧）")
    ax.set_title("垂直运动 · 低头(pitch+)应给出负 dy", loc="left")
    ax.legend()
    for a in axes:
        a.set_axisbelow(True)
        a.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "flow_check.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    for name, fl in flows.items():
        print(f"{name:10s} mean_dx={fl[:, 0].mean():+.2f} px  "
              f"mean_dy={fl[:, 1].mean():+.2f} px")


if __name__ == "__main__":
    main()
