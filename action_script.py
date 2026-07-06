"""自定义 Oasis 动作脚本：人类可读的「剧本」→ VPT 25 维 one-hot 动作流。

格式约定（对齐 utils.py 的 ACTION_KEYS / one_hot_actions）：
  - 25 维中按键位是 0/1（forward/back/left/right/jump/attack/use/...）
  - cameraX/cameraY 是连续值，约定 [-1, 1]；真实数据校准：单帧典型幅度
    p50≈0.10、p90≈0.37
  - ⚠️ 轴语义（2026-07-04 实测校准，勿信字面名）：VPT camera = (pitch, yaw)，
    所以 cameraX = 俯仰（正值 = 低头），cameraY = 偏航（正值 = 向右转）。
    校准方法：只给 cameraX=0.2 生成 32 帧，光流 dx=0.45px / dy=8.15px，
    画面向地面俯冲——字面上的 X≠水平。
  - load_actions 会在最前面自动补一帧零动作，脚本不用自己补

剧本 DSL：list[Segment]，Segment = (帧数, {动作: 值})，例：
    SCRIPT = [
        (8, {"forward": 1}),                  # 向前走 8 帧
        (8, {"cameraX": 0.2}),                # 原地向右环视
        (8, {"forward": 1, "cameraX": -0.2}), # 边走边向左转
    ]

命令行：python action_script.py <script_name> <out.one_hot_actions.pt>
内置剧本见 SCRIPTS。
"""
import sys
from pathlib import Path

import torch

from utils import ACTION_KEYS

KEY_IDX = {k: i for i, k in enumerate(ACTION_KEYS)}


def compile_script(segments):
    """[(n_frames, {action: value})] -> [T, 25] float tensor"""
    rows = []
    for n, acts in segments:
        row = torch.zeros(len(ACTION_KEYS))
        for k, v in acts.items():
            if k not in KEY_IDX:
                raise KeyError(f"未知动作 {k!r}，合法动作: {sorted(KEY_IDX)}")
            if k.startswith("camera"):
                if not -1 <= v <= 1:
                    raise ValueError(f"{k}={v} 超出 [-1,1]")
            elif v not in (0, 1):
                raise ValueError(f"{k}={v} 按键位只能是 0/1")
            row[KEY_IDX[k]] = float(v)
        rows.extend([row.clone() for _ in range(n)])
    return torch.stack(rows)


# 语义化别名：写剧本用这两个，别直接碰 cameraX/cameraY
PITCH, YAW = "cameraX", "cameraY"  # pitch 正=低头, yaw 正=右转（实测校准）

# ---------------------------------------------------------------- 内置剧本
SCRIPTS = {
    # 校准用：站定不动，只向右匀速环视（yaw）
    "pan_right": [
        (4, {}),
        (28, {YAW: 0.2}),
    ],
    # 校准用：只低头（pitch）——2026-07-04 第一轮已跑，确认了轴语义
    "tilt_down": [
        (4, {}),
        (28, {PITCH: 0.2}),
    ],
    # 主片：走近→环视→继续走→抬头看天
    "explore": [
        (6, {"forward": 1}),                # 向前走
        (8, {YAW: 0.25}),                   # 站定向右环视
        (8, {YAW: -0.25}),                  # 转回来
        (6, {"forward": 1}),                # 继续前进
        (6, {PITCH: -0.3}),                 # 抬头看天
        (6, {PITCH: 0.3}),                  # 低头回来
    ],
    # 对照：完全静止（漂移基线——没有任何动作时世界应该基本不动）
    "still": [
        (40, {}),
    ],
    # 世界恒常性测试：右转 72°（0.3×20°/帧 ×12 帧）→ 停 4 帧 → 精确镜像转回 → 稳 6 帧。
    # 若模型有场景记忆，帧 3（锚）和帧 32+（回望）应是同一个世界
    "look_back": [
        (4, {}),
        (12, {YAW: 0.3}),
        (4, {}),
        (12, {YAW: -0.3}),
        (6, {}),
    ],
    # 加强版：右转 140°（0.35×20°/帧 ×20 帧）——场景完全离开 ~100° 水平 FOV，
    # 且回望时（帧 ~48+）锚帧已滑出 max_frames=32 的上下文窗口 → 真·失忆测试。
    # 0.35 幅度贴着真实数据 p90≈0.37，不算 OOD
    "look_back_far": [
        (4, {}),
        (20, {YAW: 0.35}),
        (4, {}),
        (20, {YAW: -0.35}),
        (6, {}),
    ],
}


def main():
    name, out = sys.argv[1], sys.argv[2]
    acts = compile_script(SCRIPTS[name])
    torch.save(acts, out)
    print(f"{name}: {acts.shape[0]} frames -> {out}")
    nz = [(ACTION_KEYS[i], f"{acts[:, i].abs().max():.2f}")
          for i in range(25) if acts[:, i].abs().max() > 0]
    print("使用的动作维度:", nz)


if __name__ == "__main__":
    main()
