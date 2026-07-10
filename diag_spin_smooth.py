"""量化转圈回望的"过渡是否平滑"。
测两条曲线(记忆 ON vs OFF):
  - ssim2start[t]: 每帧对起始帧的 SSIM(转满一圈该回升)
  - framediff[t]:  相邻帧像素差(注入若"暴力"会在触发帧尖峰)
输出数字表 + 尖峰位置,判断记忆注入是"平滑淡入"还是"硬糊突跳"。
"""
import numpy as np
from oasis_engine import make_action
from eval_spin import build, _ssim, _framediff

YAW = 0.3
N_TURN = 66
SETTLE = 2

def run(memory):
    eng = build(dict(memory=memory))
    f0 = eng.reset()
    frames = [f0]
    for _ in range(SETTLE):
        frames.append(eng.step(make_action())["frame"])
    for _ in range(N_TURN):
        frames.append(eng.step(make_action(yaw=YAW))["frame"])
    start = frames[SETTLE]  # 转圈开始那帧
    s2s = np.array([_ssim(f, start) for f in frames])
    fd = np.array([_framediff(frames[i], frames[i - 1]) for i in range(1, len(frames))])
    return frames, s2s, fd

print("跑 memory=OFF ...")
_, s_off, fd_off = run(False)
print("跑 memory=ON  ...")
_, s_on, fd_on = run(True)

print(f"\n{'idx':>3} {'ssim2start_OFF':>14} {'ssim2start_ON':>14} {'framediff_OFF':>14} {'framediff_ON':>14}")
for i in range(SETTLE, len(s_on)):
    fdi = i - 1
    mark = " <==注入区" if 60 <= i <= 68 else ""
    print(f"{i-SETTLE:>3} {s_off[i]:>14.3f} {s_on[i]:>14.3f} "
          f"{fd_off[fdi]:>14.2f} {fd_on[fdi]:>14.2f}{mark}")

print(f"\n[回望恢复] 末3帧对起点 SSIM 均值:  OFF={s_off[-3:].mean():.3f}  ON={s_on[-3:].mean():.3f}")
print(f"[过渡暴力度] framediff 峰值:        OFF={fd_off.max():.2f}  ON={fd_on.max():.2f}")
print(f"[过渡暴力度] framediff 峰值@帧:     OFF={fd_off.argmax()-SETTLE+1}  ON={fd_on.argmax()-SETTLE+1}")
print(f"[抖动] 注入区(58-65)framediff 标准差: ON={fd_on[58:66].std():.2f}  基线区(10-50)={fd_on[10:50].std():.2f}")
