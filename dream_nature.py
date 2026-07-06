"""一键生成 Minecraft 自然场景梦境 —— VS Code 里 ▶ 运行本文件即可。

做的事：
  1. 用真实 Minecraft 视频（森林砍树片段）的前 4 帧当引子
  2. Oasis 500M 扩散世界模型按录制的玩家动作逐帧做梦 32 帧
  3. 保存到 outputs/：
     - forest_dream_*.mp4       梦境视频（360x640, 20fps 封装）
     - denoise_process_*.png    第 16 帧的 DDIM 去噪全过程（纯噪声→成图）
     - dream_filmstrip_*.png    整段梦境的胶片图 + 每帧耗时

想换场景：把 PROMPT/ACTIONS 换成 sample_data 里另一对 mp4/one_hot_actions.pt，
或者把 --video-offset 改到片段的其它位置。
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# 明亮的白桦草原场景（想要森林场景就换成 treechop 那对文件并加
# --video-offset 100 --n-prompt-frames 4）
PROMPT = "sample_data/sample_image_0.png"
ACTIONS = "sample_data/sample_actions_0.one_hot_actions.pt"
N_FRAMES = 32
SNAPSHOT_FRAME = 8

mp4 = OUT / f"grassland_dream_{TS}.mp4"
cmd = [str(PY), "generate_mps.py",
       "--prompt-path", PROMPT, "--actions-path", ACTIONS,
       "--num-frames", str(N_FRAMES), "--ddim-steps", "10",
       "--snapshot-frame", str(SNAPSHOT_FRAME),
       "--output-path", str(mp4)]
print("[dream] generating", N_FRAMES, "frames — 约", N_FRAMES * 4 // 60 + 1, "分钟…")
r = subprocess.run(cmd, cwd=ROOT)
if r.returncode != 0:
    sys.exit(r.returncode)

# ---- process figures --------------------------------------------------------
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Helvetica Neue", "Arial"],
    "text.color": INK,
})

snap = np.load(str(mp4) + ".snapshots.npz")
imgs, order = snap["imgs"], snap["noise_idx"]
n = len(imgs)
fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.2))
for ax, img, ni in zip(axes, imgs, order):
    ax.imshow(img)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"噪声级 {int(ni)}", fontsize=10, color=INK2)
fig.suptitle(f"Oasis 扩散去噪过程 · 第 {SNAPSHOT_FRAME} 帧从噪声到成图（DDIM 10 步，左→右）",
             x=0.02, ha="left", fontsize=13, fontweight="600")
fig.tight_layout(rect=[0, 0, 1, 0.93])
p1 = OUT / f"denoise_process_{TS}.png"
fig.savefig(p1, dpi=140, facecolor=SURFACE)

import av
frames = []
with av.open(str(mp4)) as c:
    for f in c.decode(video=0):
        frames.append(f.to_ndarray(format="rgb24"))
timing = json.loads(Path(str(mp4) + ".timing.json").read_text())["timings_sec"]

pick = np.linspace(0, len(frames) - 1, 8).astype(int)
fig, axes = plt.subplots(1, len(pick), figsize=(2.6 * len(pick), 2.3))
for ax, i in zip(axes, pick):
    ax.imshow(frames[i])
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"帧 {i}" + ("（引子）" if i < 4 else ""), fontsize=10, color=INK2)
fig.suptitle(f"梦境胶片 · 前 4 帧为真实引子，其后 {len(frames)-4} 帧全部由模型按玩家动作生成 · "
             f"均值 {np.mean(timing):.1f}s/帧（M2 Pro MPS fp32）",
             x=0.02, ha="left", fontsize=13, fontweight="600")
fig.tight_layout(rect=[0, 0, 1, 0.9])
p2 = OUT / f"dream_filmstrip_{TS}.png"
fig.savefig(p2, dpi=140, facecolor=SURFACE)

print(f"[dream] 完成:\n  {mp4}\n  {p1}\n  {p2}")
