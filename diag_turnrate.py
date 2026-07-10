"""测真实转速:引擎航位推算 6°/帧,但模型画面到底转多快?
纯右转,逐帧测水平光流位移 dx(像素)。相机纯 yaw 旋转时,画面整体水平平移,
累计像素位移 / 全景宽度 = 转过的圈数。全景宽度 = frame_width * 360 / FOV。
Minecraft 默认 FOV≈70°(水平)。据此把像素位移换算成"视觉角度",与引擎信念比对。
"""
import numpy as np
import cv2
from oasis_engine import make_action
from eval_spin import build

YAW = 0.3
N = 66
SETTLE = 2
W = 640
FOV_DEG = 70.0                       # Minecraft 默认水平 FOV(标准值)
PX_PER_DEG = W / FOV_DEG             # 每度视觉角对应多少水平像素

eng = build(dict(memory=False))      # 关记忆,测纯生成的转速
eng.reset()
frames = []
for _ in range(SETTLE):
    frames.append(eng.step(make_action())["frame"])
for _ in range(N):
    frames.append(eng.step(make_action(yaw=YAW))["frame"])

def hflow(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    f = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    return float(np.median(f[..., 0]))   # 水平位移中位数(像素),右转→画面左移→dx<0

print(f"引擎信念: CAM_DEG_PER_UNIT=20 → yaw={YAW}×20 = {YAW*20:.1f}°/帧")
print(f"光流换算基准: FOV={FOV_DEG}°, {PX_PER_DEG:.2f} px/°\n")
print(f"{'f':>3} {'dx_px':>8} {'visual_deg/帧':>13} {'engine_yaw':>11} {'visual_yaw_累计':>15}")
vis_cum = 0.0
dxs = []
for i in range(SETTLE, len(frames)):
    dx = hflow(frames[i - 1], frames[i])
    dxs.append(abs(dx))
    vdeg = abs(dx) / PX_PER_DEG
    vis_cum += vdeg
    eng_yaw = (i - SETTLE + 1) * YAW * 20.0
    print(f"{i-SETTLE:>3} {dx:>8.2f} {vdeg:>13.2f} {eng_yaw:>11.1f} {vis_cum:>15.1f}")

med_dx = np.median(dxs)
vis_per_frame = med_dx / PX_PER_DEG
print(f"\n中位水平位移 {med_dx:.2f}px/帧 → 视觉转速 {vis_per_frame:.2f}°/帧")
print(f"引擎航位推算转速 6.0°/帧")
print(f"比值(视觉/引擎) = {vis_per_frame/6.0:.2f}")
print(f"若比值≈0.5 → 引擎转速快一倍,'360°'时画面才转半圈 = 你看到的现象")
print(f"真实转满360°需要 {360/vis_per_frame:.0f} 帧(引擎以为60帧)")
print(f"→ 正确 CAM_DEG_PER_UNIT ≈ {vis_per_frame/YAW:.1f}(现在写的20)")
