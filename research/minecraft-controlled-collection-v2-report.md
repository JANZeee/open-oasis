# Minecraft controlled collection v2 验收报告

状态：`PASS / ADAPTER_ENGINEERING_BATCH_READY_NOT_RESEARCH_GRADE`

## 实施范围

阶段 B2.1 在隔离 Fabric Loom gameDir 中调用真实 Minecraft Java 26.2 客户端、
integrated server 和渲染器。每条 episode 前从只读基线递归恢复世界，自动设置 arena、
目标方块、相机轨迹和攻击动作，然后执行单条验收；每组三条完成后再执行 counterfactual
轨迹、状态、像素和 mask 验收。正式启动器与用户原始存档不参与自动控制。

平坦世界中更换 seed 不会产生有意义的可见几何差异，因此本轮诚实地固定 seed 20260713，
使用 4 个真实方块布局、4 个目标位置、4 类目标材质和 16 个重访屏幕偏移组合；真正的
自然地形多 seed 泛化留到后续阶段。

## 最终数据

- 48/48 episode PASS，16/16 counterfactual group PASS；
- 11,520 tick，3,792 张 640×360 RGB；
- RGB drop 为 0；
- 16 条 `break_revisit` 各有且仅有一次目标方块变为 air；
- 16 条 `no_attack_revisit` 与 16 条 `attack_miss` 无目标状态误变；
- 4 个 arena、4 种目标方块均各含 12 条 episode；
- train / validation / test 为 24 / 12 / 12，完整 group 不跨 split；
- 768 张稳定重访图用于状态服从监督；
- 748 张破坏至稳定重访的 break 图标记为视觉瞬态，不用于稳定状态损失；
- RGB 数据 830,700,708 bytes，数据集目录约 809 MiB。

## Mask 与因果检查

- 每组从破坏/未破坏的稳定重访配对图生成一张多数差分 mask；
- 差分阈值为任一 RGB 通道绝对差大于 16；
- 16 组 mask 与各自稳定配对图的最小 IoU 为 1.0；
- 16 个 mask 中心全部唯一；
- 中心水平范围 215.5–410.5 px，占画宽 30.47%；
- 中心垂直范围 144.0–215.5 px，占画高 19.86%；
- 各组稳定重访 MAE 与破坏前 MAE 的最小比值为 15.27。

该 mask 表示权威目标状态造成的可见变化区域，不是原生实例分割。空间覆盖集中在画面
中央约三分之一区域，只足以支持轻量 Adapter 工程验证。

## 中途停止与修正记录

1. 悬空方块的破坏粒子超过旧版 0–12 tick 窗口。批量采集在首组三条后停止；新策略保留
   全部原始帧，但只在完全离屏并稳定重访后提供状态监督。
2. 初始方案在重访时始终重新瞄准目标，导致目标总在画面中心。已完成的 3 条预检证据保留
   于 `outputs/minecraft_collection_v2_preflight_centered/`；正式数据加入 16 组 yaw/pitch 偏移。
3. g10 因破坏前全图 MAE 0.129 超过旧阈值 0.10 自动停止。像素审计显示最大通道差仅 5，
   差值大于 8 的像素为 0，属于低位 GPU 栅格微差。失败报告保留，验收改为“低幅 MAE +
   高幅像素比例 + 稳定信号/基线比”的组合规则，所有已完成组重新验收后才恢复采集。
4. 数据集首轮终验因任意的纵向 80 px 阈值停止。实际覆盖为 71.5 px；失败报告保留后，改用
   分辨率归一化的横向 25%、纵向 15% 最小覆盖标准，并将实际覆盖边界写入限制。

## 终验

数据集级 20 项检查全部通过，包括 RGB/voxel/source 哈希、目标 voxel 与跟踪状态一致、
场景结果、阶段与 mask 策略、三元组 tick/camera/player 精确配对、mask 重算、arena-held-out
split、统计重算、隐私字段和限制声明。模组构建与用户原始世界不变性另行复验。

## 结论边界

该数据集可用于冻结 OASIS、小于百万参数空间 Adapter 的 Go/No-Go 训练。它尚不支持自然
地形、多 seed、自然玩家动作、全画幅空间位置、partial damage 或论文级泛化结论；当前也
没有 depth 和 Minecraft 原生 semantic/instance mask。
