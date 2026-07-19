# Minecraft controlled collection v1 验收报告

状态：`PASS / ADAPTER_ENGINEERING_PILOT_READY_NOT_RESEARCH_GRADE`

## 范围

阶段 A 建立了逐 episode 的计划、只读基线恢复、真实 Minecraft integrated-server 运行、
失败即停、逐条验收和统计流程。阶段 B 采集 4 组相机 variant，每组包含破坏重访、
不攻击重访和攻击未命中三条配对轨迹。正式启动器与原始世界不参与自动控制。

## 数据结果

- 12/12 episode 通过；
- 2,880 tick，948 张 640×360 RGB；
- RGB drop 为 0；
- `break_revisit` 4 条，各有且仅有一次 `grass_block -> air`；
- `no_attack_revisit` 4 条和 `attack_miss` 4 条均无目标状态误变；
- 18 张事件邻近图标记为 `visual_transient`；
- 636 张图可用于稳定的目标在视野内状态监督；
- RGB 体量 236,411,029 bytes；
- 工程 split 为 train 6 / validation 3 / test 3，按完整 variant 分组。

## 发现并处理的问题

1. 权威 voxel 在破坏 tick 已变为 air，但渲染仍会短暂保留方块残影和破坏粒子。
   原始帧不删除；事件后 0–12 tick 明确标记为瞬态，并排除于稳定状态服从损失。
2. 50° 接近当前水平半视场边界，有限大小方块可能仍部分可见。
   因此 ≤50° 用于“明确在视野内”，≥70° 用于“明确离屏”，50–70° 为歧义区。
3. 首次采用 50° 作为离屏阈值时，数据集级因果检查失败。失败产物与报告保留在
   `outputs/minecraft_collection/failed_dataset_visibility50/`，修正定义后重新构建并通过。

## Counterfactual 像素检查

四个 variant 的全图平均绝对像素误差（0–255 标度）：

| variant | no-attack vs attack-miss | break vs no-attack，事件前 | break vs no-attack，稳定可见 | break vs no-attack，明确离屏 |
|---:|---:|---:|---:|---:|
| 0 | 0.001636 | 0.003949 | 1.269191 | 0.000316 |
| 1 | 0.001930 | 0.004273 | 1.304737 | 0.004848 |
| 2 | 0.002618 | 0.003012 | 1.305071 | 0.001604 |
| 3 | 0.002220 | 0.004867 | 1.289765 | 0.004137 |

相机与玩家姿态在同一 variant 的三条轨迹中逐 tick 完全一致。差异在目标稳定可见时出现，
明确离屏时恢复接近零，支持“视觉差异主要来自目标 voxel 状态”这一工程判断。

## 结论边界

该数据集足以开始冻结 OASIS、小于百万参数空间 Adapter 的 Go/No-Go 工程实验；
它尚不足以证明环境泛化、自然玩家动作泛化或论文级统计结论。当前仍缺 raw mouse、
depth、semantic/instance mask 和独立世界 seed。
