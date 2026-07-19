"""转圈记忆触发逐帧诊断。
站定原地右转满 360°(+缓冲),逐帧打印:帧号 / 累计相机 yaw / 本帧是否触发记忆注入 /
注入 gain / 锁定的记忆帧号。用来定位"半圈就暴力拉取""过渡突变"到底发生在第几帧。
"""
import numpy as np
from oasis_engine import make_action
from eval_spin import build

# eval_spin 的转速:yaw=0.3 × 20deg/unit = 6deg/帧 → 360° 需 60 帧
YAW = 0.3
DEG_PER_FRAME = YAW * 20.0
N_TURN = 66          # 略超一圈,看回到起点后的行为
SETTLE = 2

# 用与 spin_final 完全相同的引擎配置(stream+dpm2m4+ctxnoise+reproject+color_anchor+memory)
eng = build(dict(memory=True))
eng.reset()

def dump(tag):
    print(f"[cfg] yaw_thresh={eng.mem_yaw_thresh} pos_thresh={eng.mem_pos_thresh} "
          f"min_gap={eng.mem_min_gap} inner_frac={eng.mem_inner_frac} "
          f"max_gain={eng.mem_max_gain} lock={eng.mem_lock}  ({tag})")
dump("defaults")

# monkeypatch 检索,抓每次真实返回的 soft gain + 锁定帧号
_last = {"soft": None, "idx": None}
_orig = eng._retrieve_memory
def _traced(pos_new):
    out = _orig(pos_new)
    if out is not None:
        _last["soft"] = out[1]
        _last["idx"] = eng._mem_lock_idx
    else:
        _last["soft"] = None
        _last["idx"] = None
    return out
eng._retrieve_memory = _traced

frames = []
prev_events = eng.mem_events
print(f"{'f':>3} {'yaw°':>7} {'fired':>6} {'soft_gain':>10} {'lockidx':>8} {'sec':>5}")
for i in range(SETTLE):
    r = eng.step(make_action()); frames.append(r["frame"])
for i in range(N_TURN):
    r = eng.step(make_action(yaw=YAW))
    frames.append(r["frame"])
    fired = eng.mem_events > prev_events
    prev_events = eng.mem_events
    yaw_now = eng._cam[2]
    soft = _last["soft"]
    lockidx = _last["idx"] if _last["idx"] is not None else -1
    softs = f"{soft:.3f}" if soft is not None else "-"
    tag = "  <== FIRED" if fired else ""
    print(f"{i:>3} {yaw_now:>7.1f} {str(fired):>6} {softs:>10} {lockidx:>8} {r['seconds']:>5}{tag}")

print(f"\n总触发帧数 mem_events={eng.mem_events}")
# 保存帧序列供肉眼看过渡
import cv2, os
os.makedirs("outputs", exist_ok=True)
out = "outputs/diag_spin_trace.mp4"
h, w, _ = frames[0].shape
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
for f in frames:
    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
vw.release()
print(f"视频: {out}  ({len(frames)} 帧)")
