# minecraft_controlled_v1

这是用于轻量 OASIS State Adapter 工程验证的真实 Minecraft 受控小样本数据集。

- 12 个 episode，4 组 counterfactual camera variant；
- 每组包含 `break_revisit`、`no_attack_revisit`、`attack_miss`；
- 2,880 个 client tick，948 张 640×360 clean world RGB；
- 0 个 RGB drop，4 个且仅 4 个 `grass_block -> air` 事件；
- 每个 tick 含派生 25 维动作、5×7×7 local voxel 和版本化目标状态；
- 事件后 0–12 tick 保留但标记为 `visual_transient`，不用于稳定状态服从损失；
- 视角 ≤50° 视为目标在视野内，≥70° 视为明确离屏，中间区域不参加因果边界检查。

`train/validation/test` 按完整 variant 分组为 6/3/3 个 episode，counterfactual 三元组不会跨 split。
但所有数据来自同一平坦世界与同一目标坐标，因此只适合轨迹 held-out 的工程验证，不能声称环境泛化。

关键文件：

- `dataset.json`：语义、来源、限制与版本；
- `splits.json`：按 variant 分组的工程 split；
- `statistics.json`：计数和体量；
- `validation.json`：完整性、配对一致性和因果像素对照结果；
- `episodes/*/manifest.json` 与 `transitions.jsonl`：episode 元数据和同步样本。

RGB 文件为本地研究产物，不授予再分发许可。
