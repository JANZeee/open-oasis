# 冻结 OASIS 空间 Adapter：阶段 C 训练报告

日期：2026-07-13  
硬件：Apple M2 Pro，16GB 统一内存  
结论：**训练链路与受控 held-out 测试通过；尚未证明生成 rollout 中的视觉服从。**

## 1. 目标与边界

本阶段只回答一个收窄问题：在完全冻结 OASIS DiT 的前提下，一个小于百万参数的空间
Adapter 能否从 `BridgeStateV1` 中读出中心方块的完整/消失状态，并主要在目标区域改变
OASIS 的去噪预测。

本阶段不能回答：10 秒生成视频是否已经稳定、方块是否会在最终解码画面中可靠消失、
转头重访是否已在生成 rollout 中保持记忆。这些必须在下一阶段的同噪声生成 A/B 与闭环
rollout 中实测。

## 2. 数据处理

- 来源：`minecraft_controlled_v2`，48 个 episode、16 个完整 counterfactual triplet；
- 每个 episode 只取 clean `stable_revisit` 的最后一帧，不把连续重复帧冒充独立数据；
- 32 条完整/消失监督，16 条 `attack_miss` intact 样本；
- split 按完整 group 隔离：train 8 组、validation 4 组、test 4 组；
- 48 个规范样本只有 34 张唯一 RGB；随机噪声与 timestep 重采样不计作新增语义数据；
- 原始 PNG 是 640×360 的不透明 RGBA，VAE 输入明确丢弃恒为 255 的 alpha 通道；
- Minecraft 绝对坐标按每条样本的 `local_voxels.origin_world_xyz` 平移到 WorldBridge
  局部权威坐标系；
- RGB 差分 mask 下采样到 DiT patch 网格 9×16，并另存 18×32 latent loss mask；
- 冻结 VAE 预编码 48 个 latent，训练时不同时驻留 VAE 和 DiT。

对应证据：

- `outputs/spatial_state_adapter/canonical_preparation.json`
- `outputs/spatial_state_adapter/latent_encoding.json`
- `outputs/spatial_state_adapter/canonical_manifest.jsonl`

## 3. Adapter 与冻结策略

结构为：

`BridgeStateV1(64) → LayerNorm → Linear(128) → SiLU → Linear(1024)`

输出向量乘以 `tanh(零初始化标量门控)` 和目标 patch mask，再加到 OASIS DiT 的输入
patch token。总参数 140,545；OASIS DiT 的 607,943,792 个参数全部冻结。

零门控时，带 Adapter 与不带 Adapter 的预训练 OASIS 输出逐位相同，最大绝对差为 0。
真实 500M 模型的两步反向探针中，冻结 DiT 梯度始终为 0；驱动内存约 3.50GB，低于
本机约 12.71GB 的 MPS 建议上限。

PyTorch 2.12.1 MPS 存在一个可复现问题：即使标量门控严格为零，LayerNorm scale 仍会
收到伪梯度；CPU 不会。训练采用明确的第一步 gate-only warmup，第一步冻结 state network，
门控离开零后再解冻，避免污染权重。

对应证据：

- `outputs/spatial_state_adapter/unit_test.json`
- `outputs/spatial_state_adapter/training_probe.json`

## 4. Go/No-Go 实验

### 4.1 单对过拟合

在 g00 的完整/消失两张图上训练 120 步：

- 固定评估目标区 v-loss 降低 40.1%；
- 正确状态对交换状态的检索为 10/10；
- 状态影响的 mask 内/外 MSE 比为 42.6。

这证明链路和容量成立，但不证明泛化。

### 4.2 正式训练 v1：NO_GO

v1 只用 16 条完整/消失训练样本。按验证 masked loss 选出的第 200 步候选：

- validation/test loss 分别降低 13.1%/14.6%；
- validation/test 主状态检索只有 67.5%/65.0%，低于预设 70%；
- validation/test 负对照为 70%/80%；
- 因此严格标记 `NO_GO`，候选未晋级。

后期 checkpoint 的状态区分增强，但正确重建与负对照恶化，说明小数据下存在“控制强度
—重建正确性”权衡。

证据：`outputs/spatial_state_adapter/full_training.json`。

### 4.3 正式训练 v2：PASS

v2 的改动有明确针对性：

- 将 train split 的 `attack_miss` 作为同一 intact 状态增强，权重 0.5；
- validation/test 的 `attack_miss` 仍完全隔离；
- 每 4 步施加一次权重 0.25、margin 0.005 的状态交换排序约束；
- checkpoint 必须同时满足 loss、主检索、负对照、正 margin 和局部性门槛才有资格；
- 在合格 checkpoint 中按最低 validation masked loss 选择第 200 步；test 仅评估一次。

| 指标 | Train | Validation | Test |
|---|---:|---:|---:|
| 目标区 v-loss 相对降低 | 33.7% | 14.6% | 17.5% |
| 主状态正确/交换检索 | 95.0% | 72.5% | 77.5% |
| `attack_miss` 负对照检索 | 97.5% | 70.0% | 75.0% |
| 主状态正确 margin | 0.0784 | 0.0377 | 0.0475 |
| 状态影响 mask 内/外比 | 48.5× | 36.9× | 17.0× |

全部预注册的最终门槛通过。训练用时 209.6 秒，约 1.145 step/s。

证据：`outputs/spatial_state_adapter/full_training_v2.json`。

## 5. 交付物

- 最佳 Adapter：`outputs/spatial_state_adapter/spatial_adapter_best.pt`
- SHA-256：`92bc6bb89bd65c7faea791df98440e34ebd377f1a4c0eccb3f0f86c23bdee1db`
- 参数量：140,545
- 选中步数：200
- 复载检查：结构匹配、参数有限、checkpoint metadata 与训练报告一致

## 6. 准确结论

已证明：冻结 OASIS 的去噪器能够通过一个 14.1 万参数的局部 Adapter，在受控且按 arena
隔离的少量 Minecraft 数据上学习 voxel 完整/消失状态；状态条件在 held-out 测试中优于
交换状态，且影响主要集中于目标 mask。

尚未证明：最终 RGB 中方块会像真实 Minecraft 一样完整、损坏或消失，也未证明生成视频
能在转头离屏后正确重访。当前指标是单帧 diffusion v-prediction 指标，不等于人眼可见的
视频成功率。

数据仍只有 16 个脚本化 group、4 类方块、固定平坦世界 seed；mask 来自 RGB 反事实差分，
不是原生 instance mask；没有深度，也没有持续 partial-damage 监督。因此结果应描述为
“小型工程 Go/No-Go 通过”，不能描述为自然 Minecraft 泛化或完整可玩世界模型。

## 7. 下一阶段

1. 在 `OasisEngine` 中接入版本化 spatial state + mask 序列，同时保留未启用时的逐位中性；
2. 固定相同 prompt、动作、噪声和采样步，对完整/消失/错误状态做解码 RGB A/B；
3. 记录目标区域成功率、区域外泄漏、LPIPS/像素差和人工盲评；
4. A/B 通过后，再做 10 秒“完整 → 破坏 → 转头离屏 → 重访”的闭环 rollout；
5. 若解码视觉未服从，优先补充更多位置/尺度/相机视角数据，而不是继续增加 Adapter 参数。
