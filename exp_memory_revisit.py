"""WorldMem-lite 消融:位姿索引 latent replay 对回望一致性的效果。

同一 reset、同一回望剧本(右转→停→镜像转回→看原处),开/关 memory 对比:
  锚 vs 回望 SSIM(越高=回到原位越像转身前,即世界被记住)
  锚 vs 转开 SSIM(负对照下限)
  still 漂移基线(上限,另跑)
纯转身(零位移)所以位姿一定回到原点,是记忆检索最干净的测试。

    .venv/bin/python exp_memory_revisit.py            # 72° 与 140° 两组
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from oasis_engine import OasisEngine, make_action  # noqa: E402


def ssim(a, b):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = (11, 11)
    ma, mb = cv2.GaussianBlur(a, k, 1.5), cv2.GaussianBlur(b, k, 1.5)
    va = cv2.GaussianBlur(a * a, k, 1.5) - ma ** 2
    vb = cv2.GaussianBlur(b * b, k, 1.5) - mb ** 2
    vab = cv2.GaussianBlur(a * b, k, 1.5) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * vab + C2)) /
                 ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())


def build_engine(memory):
    torch.manual_seed(0)
    eng = OasisEngine(context_frames=8, ddim_steps=4, sampler="dpm2m",
                      window_mode="stream", context_noise=True, stab_t=50)
    eng.reproject_every = 2
    eng.color_anchor = 1.0
    eng.memory = memory
    return eng


def revisit_script(turn_frames):
    # 4 静(锚窗)→ 右转 → 4 停 → 镜像转回 → 6 看原处(回望窗)
    return ([make_action()] * 4 + [make_action(yaw=0.3)] * turn_frames +
            [make_action()] * 4 + [make_action(yaw=-0.3)] * turn_frames +
            [make_action()] * 6)


def run_case(deg_label, turn_frames):
    anchor_i = 3                          # 转头前最后一帧
    away_i = 4 + turn_frames - 1          # 最远处
    script_len = 4 + turn_frames + 4 + turn_frames + 6
    return_is = list(range(script_len - 5, script_len))  # 回望窗最后 5 帧
    out = {}
    strips = {}
    for memory in (False, True):
        eng = build_engine(memory)
        f0 = eng.reset()
        frames = [f0]
        for a in revisit_script(turn_frames):
            frames.append(eng.step(a)["frame"])
        anc, away = frames[anchor_i], frames[away_i]
        s_ret = float(np.mean([ssim(anc, frames[i]) for i in return_is]))
        s_away = ssim(anc, away)
        out[memory] = dict(ret=s_ret, away=s_away, events=eng.mem_events)
        strips[memory] = [anc, away, frames[return_is[0]], frames[return_is[-1]]]
        print(f"  memory={memory}: 回望 SSIM={s_ret:.3f}  转开={s_away:.3f}  "
              f"mem_events={eng.mem_events}")
        del eng
        import gc; gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 并排图:上排 memory off,下排 on
    def row(frs, tag):
        r = np.ascontiguousarray(np.concatenate(frs, axis=1))
        for j, t in enumerate(["anchor", "away", "return-a", "return-b"]):
            cv2.putText(r, f"{tag} {t}", (j * 640 + 8, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return r
    grid = np.concatenate([row(strips[False], "mem-off"), row(strips[True], "mem-on")], axis=0)
    p = ROOT / "outputs" / f"memory_revisit_{deg_label}.png"
    cv2.imwrite(str(p), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"  saved {p}")
    return out


if __name__ == "__main__":
    print("=== 72° 回望(锚在上下文边缘)===")
    r72 = run_case("72deg", 12)
    print("=== 140° 回望(锚远超上下文窗)===")
    r140 = run_case("140deg", 23)
    print("\n汇总(Oasis 原始基线: 72°→0.489, 140°→0.460, 负对照≈0.44):")
    for label, r in [("72°", r72), ("140°", r140)]:
        off, on = r[False], r[True]
        gain = on["ret"] - off["ret"]
        print(f"  {label}: memory off 回望={off['ret']:.3f} → on={on['ret']:.3f} "
              f"(Δ{gain:+.3f}, {on['events']} 次注入)")
