"""决定性对照:同一转圈剧本,记忆 ON vs OFF,拼 2 行 grid。
判定"画面乱"是不是记忆注入引入的副作用:
  若 OFF 平静、ON 从注入点(f~21)起扭曲 → 坐实是记忆的锅(flow_pose 修复的副作用)。
  若 OFF 也乱 → 是模型转不动圈后自身漂移,记忆非主因。
同时输出 ON 相对 OFF 基线的逐帧 SSIM(记忆让画面偏离无记忆生成多少)。
"""
import os
import cv2, numpy as np, torch
from oasis_engine import make_action
from eval_spin import build, _ssim

os.makedirs("outputs", exist_ok=True)

YAW = 0.3; N = 66; SETTLE = 2
SHOW = [0, 6, 12, 18, 21, 24, 30, 36, 42, 48, 54, 65]

def run(memory):
    torch.manual_seed(0)
    eng = build(dict(memory=memory))
    eng.reset()
    fired = []
    prev_ev = eng.mem_events
    frames = []
    for _ in range(SETTLE):
        eng.step(make_action())
    for _ in range(N):
        r = eng.step(make_action(yaw=YAW))
        frames.append(r["frame"])
        fired.append(eng.mem_events > prev_ev if memory else False)
        prev_ev = eng.mem_events
    return frames, fired

print("=== memory OFF ===")
off, _ = run(False)
print("=== memory ON ===")
on, fired = run(True)

# 逐帧 ON-vs-OFF SSIM(记忆偏离基线程度) + framediff(ON 内部突变)
print(f"\n{'f':>3} {'fired':>6} {'ON_vs_OFF_ssim':>15} {'ON_framediff':>13}")
for i in range(N):
    fd = float(np.abs(on[i].astype(np.int16) - on[i-1].astype(np.int16)).mean()) if i>0 else 0
    s = _ssim(on[i], off[i])
    mk = " <FIRED" if fired[i] else ""
    if i in SHOW or fired[i]:
        print(f"{i:>3} {str(fired[i]):>6} {s:>15.3f} {fd:>13.2f}{mk}")

# grid: 上行 OFF 下行 ON
h, w, _ = off[0].shape; sc = 0.42
def strip(frames, tag):
    ts = []
    for i in SHOW:
        t = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR), (int(w*sc), int(h*sc)))
        lab = f"{tag} f{i}" + ("*" if (tag=="ON" and fired[i]) else "")
        cv2.putText(t, lab, (5,18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        ts.append(t)
    return np.hstack(ts)
grid = np.vstack([strip(off,"OFF"), strip(on,"ON")])
cv2.imwrite("outputs/_grid_onoff.png", grid)
print(f"\nsaved outputs/_grid_onoff.png {grid.shape}  (上=OFF 下=ON, *=记忆触发帧)")
