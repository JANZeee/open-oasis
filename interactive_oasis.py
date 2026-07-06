"""Oasis 交互式世界模型 demo —— 键盘开梦,准实时(M2 Pro ~0.8s/帧)。

VS Code ▶ 运行本文件,或命令行:
    .venv/bin/python interactive_oasis.py [--ctx 8] [--ddim 6] [--window stream]

操作(焦点在弹出的 matplotlib 窗口上):
    w a s d     前/左/后/右移动          i k         抬头/低头
    j l         左转/右转                空格         跳
    f           攻击(挖)               g           使用/放置
    按住任意移动键连续生成;松开自动停。多键可叠加(如 w+l 边走边左转)。
    r           重置到初始画面           q           退出并保存 MP4

实现说明:
    matplotlib 的 key_press/release 事件驱动一个「按键状态集合」,
    主循环每帧把状态集合编译成 VPT 25 维动作向量喂给 OasisEngine.step()。
    生成期间到达的按键会更新状态,在下一帧生效(输入不丢失,只是延后)。
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
for _bk in ("MacOSX", "TkAgg", "QtAgg"):
    try:
        matplotlib.use(_bk)
        break
    except Exception:
        continue
import matplotlib.pyplot as plt
import numpy as np
import torch

from oasis_engine import OasisEngine, make_action

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
ACCENT = "#2a78d6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Helvetica Neue", "Arial"],
    "text.color": INK,
})

CAM_STEP = 0.20  # 每帧相机幅度(真实数据 p50≈0.10, p90≈0.37)


class InteractiveOasis:
    def __init__(self, args):
        print("[demo] 加载 Oasis 500M…(首帧生成前约 10s 预热)")
        self.eng = OasisEngine(context_frames=args.ctx, ddim_steps=args.ddim,
                               window_mode=args.window,
                               action_scale=args.action_scale)
        self.held = set()          # 当前按住的键
        self.frames = []           # 全部帧(存 MP4 用)
        self.times = []
        self.running = True

        self.fig, self.ax = plt.subplots(figsize=(11, 6.8), num="Oasis Interactive")
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03)
        self.ax.set_xticks([]), self.ax.set_yticks([])
        self.fig.suptitle("Oasis 500M · 交互式 Minecraft 梦境   "
                          "[wasd]=移动 [jl]=转向 [ik]=俯仰 [空格]=跳 [f]=挖 [g]=放 [r]=重置 [q]=退出",
                          x=0.02, y=0.97, ha="left", fontsize=11.5,
                          fontweight="600", color=INK)
        self.status = self.fig.text(0.02, 0.905, "加载中…", fontsize=10.5, color=INK2)
        self.im = None

        self.fig.canvas.mpl_connect("key_press_event", self.on_press)
        self.fig.canvas.mpl_connect("key_release_event", self.on_release)
        self.fig.canvas.mpl_connect("close_event", lambda e: setattr(self, "running", False))

    # --------------------------------------------------------------- controls
    def action_from_held(self):
        h = self.held
        return make_action(
            forward="w" in h, back="s" in h, left="a" in h, right="d" in h,
            jump=" " in h, attack="f" in h, use="g" in h,
            pitch=(CAM_STEP if "k" in h else 0) - (CAM_STEP if "i" in h else 0),
            yaw=(CAM_STEP if "l" in h else 0) - (CAM_STEP if "j" in h else 0),
        )

    def on_press(self, ev):
        if ev.key == "q":
            self.running = False
        elif ev.key == "r":
            self.held.clear()
            self.reset()
        elif ev.key is not None:
            self.held.add(ev.key)

    def on_release(self, ev):
        self.held.discard(ev.key)

    # ------------------------------------------------------------------ frame
    def reset(self):
        f = self.eng.reset()
        self.frames = [f]
        self.show(f, "已重置 · 按住 wasd/jl 开始行走")

    def show(self, frame, msg):
        if self.im is None:
            self.im = self.ax.imshow(frame, interpolation="nearest")
        else:
            self.im.set_data(frame)
        self.status.set_text(msg)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def loop(self):
        self.reset()
        idle_msg_shown = False
        while self.running:
            if not self.held:
                if not idle_msg_shown:
                    self.status.set_text(
                        f"待机 · 共 {len(self.frames)} 帧 · 按住键继续")
                    self.fig.canvas.draw_idle()
                    idle_msg_shown = True
                self.fig.canvas.flush_events()
                plt.pause(0.05)
                continue
            idle_msg_shown = False
            act = self.action_from_held()
            r = self.eng.step(act)
            self.frames.append(r["frame"])
            self.times.append(r["seconds"])
            keys = "+".join(sorted(self.held)) or "-"
            fps = 1.0 / np.mean(self.times[-5:]) if self.times else 0
            self.show(r["frame"],
                      f"帧 {r['n']} · {r['seconds']}s ({fps:.1f} fps 近5帧) · "
                      f"按键 [{keys}] · 上下文 {r['context_len']}")
        self.save()

    def save(self):
        if len(self.frames) < 2:
            plt.close(self.fig)
            return
        out = Path(__file__).parent / "outputs"
        out.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mp4 = str(out / f"interactive_{ts}.mp4")
        import cv2
        h, w, _ = self.frames[0].shape
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
        for f in self.frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        print(f"[demo] {len(self.frames)} 帧已存 {mp4}")
        if self.times:
            print(f"[demo] 平均 {np.mean(self.times):.2f}s/帧 "
                  f"(p50 {np.percentile(self.times, 50):.2f} / "
                  f"p90 {np.percentile(self.times, 90):.2f})")
        plt.close(self.fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ctx", type=int, default=8, help="上下文帧数(记忆长度,越大越慢)")
    p.add_argument("--ddim", type=int, default=6, help="DDIM 去噪步数(4=最快,10=官方)")
    p.add_argument("--window", choices=["exact", "stream"], default="stream",
                   help="滑窗模式:stream 恒速(默认),exact 逐位对齐官方")
    p.add_argument("--action-scale", type=float, default=1.0,
                   help="动作嵌入放大系数(>1 增强动作服从,1.5 起试)")
    args = p.parse_args()
    torch.manual_seed(0)
    demo = InteractiveOasis(args)
    demo.loop()
    print("[demo] bye")
