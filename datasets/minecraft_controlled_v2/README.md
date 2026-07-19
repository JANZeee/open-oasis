# minecraft_controlled_v2

这是面向冻结 OASIS 轻量空间 Adapter 的真实 Minecraft 受控工程数据集。

## 内容

- 48 个 episode、16 组完整 counterfactual triplet；
- 每组包含 `break_revisit`、`no_attack_revisit`、`attack_miss`；
- Minecraft Java 26.2 integrated server 和真实游戏渲染；
- 4 种 arena 布局、4 个目标位置、4 类目标方块；
- 11,520 个 client tick、3,792 张 640×360 RGB；
- 0 个 RGB drop、16 个且仅 16 个正确破坏事件；
- 16 张从稳定重访配对图生成的 counterfactual target-change mask；
- 768 张稳定重访图可用于状态服从监督。

Mask 是“同一相机下，破坏与未破坏画面的高幅差分多数区域”，不是 Minecraft
原生 semantic/instance mask。破坏粒子从事件发生持续到离屏，因此稳定状态训练只使用
完全离屏后再次返回的干净画面；原始过渡帧全部保留。

## Split

- train：arena 0、1，共 24 个 episode；
- validation：arena 2，共 12 个 episode；
- test：arena 3，共 12 个 episode。

完整 counterfactual group 不跨 split。该划分只验证布局、位置和相机偏移 held-out；
所有数据仍共享一个平坦世界 seed 和脚本化动作，不能声称自然环境泛化。

## 空间覆盖边界

16 个 mask 中心全部唯一，横向覆盖画宽 30.5%，纵向覆盖画高 19.9%。这足以做中央区域
轻量空间控制的 Go/No-Go 实验，但不是全画幅位置泛化数据。

## 关键文件

- `dataset.json`：语义、来源、策略和已知限制；
- `statistics.json`：计数和体量；
- `splits.json`：按 arena 隔离的 split；
- `validation.json`：20 项全量终验；
- `groups/*/manifest.json`：mask 来源、阈值、bbox 和哈希；
- `episodes/*/manifest.json` 与 `transitions.jsonl`：逐 episode 同步样本。

RGB 为用户本地研究产物，不授予再分发许可。
