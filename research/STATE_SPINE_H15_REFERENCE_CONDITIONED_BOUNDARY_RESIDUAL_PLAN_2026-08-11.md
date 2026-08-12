# State Spine–Visual Coupler H15：参考条件边界残差修复计划

**日期：** 2026-08-11
**状态：** `PREREGISTERED_BEFORE_IMPLEMENTATION`
**目的：** 以一条新的、有限且可证伪的训练线，检验小型 Visual Coupler 能否在
正确版本的局部视觉参考已经提供内容后，修复冻结 OASIS 产生的局部边界接缝。

本计划不重开 H11 reference-free Coupler，也不对 H12/H13 的 sampler、mask、
epsilon、强度或旧 checkpoint 做后验扫描。

---

## 1. 从现有结果出发的机制假设

H11 的 reference-free Coupler 没有获得可测的 Dev 收益；这只能否定“仅依靠
72-D State Spine 与局部 mask 从冻结 OASIS 中凭空补全背景”的窄假设。它没有给
Coupler 提供同版本、姿态对齐的后景内容。

相反，H12/H13 已确认三个事实：

1. 正确 lifecycle 的只读局部 reference 在 H12 endpoint 诊断中提供过 ROI 信号；
2. 错 lifecycle reference 会明显变坏，因而 State Spine 的版本选择具有因果作用；
3. H13 两流 DDIM 能将远离 map 支持区的 latent 锁回 Frozen OASIS，但 placed
   状态的内边界仍有 VAE/DiT 融合痕迹，且未通过严格 locality gate。

因此 H15 的唯一算法假设是：

> **参考负责提供已知局部内容；Visual Coupler 只在 authoritative target mask
> 及其一 token 边界带中，学习将当前 OASIS token、对齐 reference token、可见
> scene context、相对 pose 与 State Spine 生命周期语义融合为一个小的残差。**

它不负责凭空生成遮挡后的世界、不写外部记忆、不替换整块 clean `x0`，也不负责
大角度离屏回望。

---

## 2. 固定系统边界

- OASIS 与 VAE 全程冻结；不得使用 LoRA、全模型微调或 OASIS loss。
- State Spine 是唯一状态权威：中心射线、工具、对象版本、破坏/放置、库存与
  scene/object/version reference selector 都来自它。
- Visual Coupler 总参数必须 `< 1,000,000`；目标为复用 v7
  `GeometryBoundedSceneConditionedVisualCoupler`，state schema V2 / 72-D。
- 传统手、工具、十字准星与 HUD 仅用于最终展示；不得进入 OASIS、VAE、reference
  bank、损失或 Coupler 输入；不得以传统方块覆盖世界层。
- reference 是只读、真实 Minecraft RGB 经冻结 VAE 编码后的局部 condition；
  不写入生成上下文、不从生成帧更新 bank、不使用 future query RGB。
- 训练/开发/测试会话严格分离：训练 RGB 可用于 loss；Dev 的 `E` RGB 只在所有
  推理输出写盘后读取；Test 保持封存。

---

## 3. H15 数据：小而针对性的新采集

### 3.1 为什么不直接重复 H11/H12

- H11 的 destroyed 首锚点带有粒子，且其旧 cache/旧 checkpoint 已被正式标为
  reference-free NO-GO；不可作为 H15 主训练证据。
- H12 `p4_t00` 的 E 已被 H12/H13 用作开发集；不可再拿来选择 H15 checkpoint。
- H13 已预注册停止原 sampler 的后验调参；H15 必须使用新的、清晰的训练数据及
  新的 Dev R/E 场景对。

### 3.2 最小数据集

采集 5 个新的真实 Minecraft session，均使用同一真实 State Spine 合同：

| split | session 数 | 内容 | 允许用途 |
| --- | ---: | --- | --- |
| Train-RQ | 3 | 三个新 scene contract；每个含 v0/v1/v2 的 source 与 supervised-query 小 yaw 持帧 | VAE encode、reference source、监督 RGB、训练 |
| Dev-R | 1 | 一个未被历史视觉实验使用的新 scene contract；版本化 reference anchors | reference bank、prompt、state/pose |
| Dev-E | 1 | 与 Dev-R world-identical 的独立 world-reset 会话；交错 query yaw | 只在所有 Dev 输出落盘后评分 |

目标材质为 dirt / oak_log / stone 各一个 Train scene；Dev 使用不同 scene seed 与
layout variant。所有 target 都在草地支撑上完成真实 break -> place。

### 3.3 采样时序与质量门

每个 lifecycle 状态都需要：

- source yaw：`[-12, -6, 0, +6, +12]`；
- supervised/query yaw：`[-9, -3, +3, +9]`；
- 每个 hold 至少 10 ticks；RGB 每 2 ticks；
- break/place 后至少静置 48 ticks，且同 pose 连续帧的 authoritative aperture
  RGB MAE `<= 0.02`，才可作为 v1/v2 source/query；
- 记录精确 camera pose、controller action、pre-action receipt、scene voxel sidecar
  与 CPU surface-ROI ray labels；不要求脆弱的 macOS GPU full-depth readback；
- 单格 contract 必须是 `target -> air -> same target`，无邻格双放置、无 paused tick、
  无 RGB drop。

Train-RQ 中 source 与 supervision/query 帧可来自同一 session；这是训练数据而不是
独立评估，不能称为 Train-R-only。Dev-R 与 Dev-E 必须是独立 session，Dev-E RGB
不得编码或进入 bank。

### 3.4 数据 preflight 的硬门

任一 session 若出现 pause、粒子未稳定、错误工具/slot、错误 support face、非单格
voxel delta、缺帧、mask 不可见或 R/E calibration 对齐失败，则标 `INVALID_CAPTURE`
并重采该 session；不得降级到旧 session，也不得静默删除失败帧。

---

## 4. H15 Coupler：最小实现

### 4.1 输入与可写范围

每个训练/推理 endpoint 的 Coupler 输入：

1. 当前 DDIM noisy patch tokens；
2. 正确 `(scene, object_id, lifecycle_version, yaw)` 选择、纯 yaw 对齐后的
   reference latent tokens；
3. State Spine V2 中的目标材质、present、break progress、destroy/place event、
   visual phase、placement legality等 20 个非相机语义字段；
4. 相对 pose feature（yaw/pitch/位置残差等）；
5. authoritative projected target patch mask `M_target`；
6. `M_support = dilate_1_token(M_target)`，作为 Coupler 唯一可写区域。

两流 DDIM 的可变支持固定为
`S_H15 = S_map ∪ upsample(M_support)`：`S_map` 是 noisy-map 实际触及的 latent
support。其余 latent 每一步均逐位锁回同 seed Frozen-OASIS baseline。这样 Coupler
的一个-token 边界残差不会被 outside-lock 在下一步擦掉；这也意味着必须加入
**expanded-support map-only** 对照，不能把 support 放宽本身误归因给 Coupler。

模块复用 `GeometryBoundedSceneConditionedVisualCoupler`：reference、scene 与
visible context 融合后产生 token residual，最后乘 `M_support`。不扩大到全图。

### 4.2 中性与初始化

- `M_target=0` 或 `M_support=0` 时 RGB 与 latent 必须逐位中性；
- gate=0 时必须逐位中性；
- 为避免“随机激活 Adapter”混淆，训练活动分支采用**非零 gate + `token_up=0`**
  的零输出初始化：训练前 active output 也必须与 map-only 逐位相同；初始 hash 在
  gate/zero-output 初始化之后记录；
- 输出 checkpoint、参数数、schema、训练前/后 hash、OASIS/VAE gradient audit。

### 4.3 训练目标与预算

对每个 Train pair，先用冻结 map-only + two-stream outside-lock 产生一个不读 target
RGB 的 DDIM snapshot；随后只对一个冻结 OASIS forward 回放梯度。每一个 pair 同时
覆盖 `t=299` 与 `t=99`，避免旧 H11 的 timestep/task 混淆。H15 推理时 Coupler
也只在这两个 DDIM timestep 激活；noisy map 与 two-stream lock 仍运行完整 DDIM10，
不在其余 timestep 让未训练的 Coupler 写入。

损失（全为 frozen VAE 解码后的 RGB 或 Coupler residual）：

```text
L = 1.00 L_inner_boundary
  + 0.35 L_target_roi
  + 0.25 L_outer_preserve_to_map
  + 0.02 L_residual_norm
```

- `L_inner_boundary`：target aperture 内侧 5px ring，对真实 Train query RGB；主目标。
- `L_target_roi`：完整 authoritative aperture，对真实 Train query RGB。
- `L_outer_preserve_to_map`：aperture 外 0--16px 的 ring，限制 Coupler 相对同 seed
  map-only 的额外变化；不是用 target 强迫 Coupler 修复全局 OASIS drift。
- `L_residual_norm`：小 residual 正则。

固定预算：24-update import/smoke（只验证链路），随后 **96 updates** 主训练；每个
source/query record 必须在两个 timestep 各出现一次。batch=1、OASIS/VAE frozen、
no-grad snapshot + 单步 gradient replay，适配 16GB M2 Pro。不得按 Dev 结果选
epoch；使用固定的第 96 update checkpoint。

---

## 5. 逐阶段执行与停止条件

### H15-0：静态审计与最小实现

1. 新建独立 H15 capture namespace，不能复用/覆写 H11/H12。
2. 为 `OasisEngine.step()` 增加一次性 reference/pose/support queue；历史 context
   保持零 condition。H15-A 是 pose-indexed endpoint 训练/评估，不误称连续 rollout。
3. 添加 CPU unit tests：queue shape、zero support、zero gate、active-zero-output、
   reference/schema mismatch fail-closed。
4. 编译 Minecraft mod；不启动采集前先验证 Java schedule 和 Python plan。

**停止：** import/compile/中性任何一项失败先修实现；不开始采集和训练。

### H15-1：数据采集与验收

按第 3 节采集 3 Train-RQ + Dev-R/Dev-E。只在所有 raw QA 通过后构建 Train cache；
Dev-E 保持仅路径登记、拒绝 VAE encode。评分 mask 只在输出写盘后读取：优先使用
引擎 render-ID；若当前采集只提供 State-Spine/sidecar 解析投影，则明确记为
`projection-defined` score mask，而不冒充独立语义分割。

**停止：** 任何训练输入来自 Dev-E 或历史 H12 E，实验无效，清空新 H15 cache 后修复。

### H15-2：固定预算训练 smoke 与 Train 质量检查

运行 24 update smoke，检查 OASIS/VAE 无梯度、finite、参数限制、双 timestep
coverage、active-zero 输出中性、loss 可下降但不据此宣称成功。通过后运行一次
96 update 主训练，并保存固定 checkpoint/curve/Train contact。

**停止：** 若 smoke 的 active-zero control不等于 map-only、输出越过 support，或
OASIS/VAE 有梯度，修实现；若主训练数值稳定但 Train 无任何 boundary signal，记录
`NO_GO_TRAIN_SIGNAL`，不加大模型或扫 loss。

### H15-3：一次独立 Dev R/E A/B

固定第 96 update checkpoint、DDIM10、map selector、loss、seed 和 mask。先生成
所有输出，再开启 Dev-E RGB 做评分。

比较：

1. Frozen OASIS；
2. correct-version map + 原始 `S_map` outside lock；
3. correct-version map + **expanded `S_H15`** outside lock（expanded-support map-only）；
4. **correct-version map + expanded `S_H15` outside lock + H15 Coupler**；
5. active-zero-output、zero gate、zero-support Coupler controls；
6. direct-reference-zero：保持 correct map/state/support/seed 不变，只将 Coupler
   的 direct reference-token 输入置零；
7. stale-version map：固定 support、yaw warp、epsilon 与 State-Spine mask，只替换
   reference 内容/lifecycle，检查版本选择的因果性。

所有条件在三个预先固定 DDIM seed 下运行；先对 seed 求均值，再按四个 yaw query
计算方向一致性。另增 v0 intact 的四 query 安全对照，防止只靠损坏完整物体改善
destroyed/placed 指标。

主门（v1 destroyed 与 v2 placed 各四个 Dev-E query）：

- map+Coupler 相对 **expanded-support map-only**：v2 inner-boundary MAE 至少改善 **5%**，至少 3/4
  query 方向正确；v1 inner-boundary 不恶化超过 2%；
- v0/v1/v2 的 ROI MAE 均不比 expanded-support map-only 恶化超过 2%；
- map+Coupler 的 far-outside paired RGB change `<= 1/255`；outer ring 不恶化超过 2%；
- 同时报 inner / outer / far-outside 的 target MAE、paired change、p95 与 affected-pixel
  fraction；direct-reference-zero 不得优于 full 而被隐瞒；
- correct version 的 correct-state A/B 优于 stale version；
- zero gate / active-zero-output（保持同一个非零 support）与 expanded-support map-only
  RGB + latent 逐位一致；zero support 则与原始 `S_map` map-only 逐位一致，因为其
  two-stream support 会收缩。active full 输出在 support 内必须确有非零差异、权重
  hash 必须发生学习变化；
- 不出现全图条纹、双影或传统方块覆盖。

**PASS：** 仅可称“在新固定 Dev scene 的 reference-conditioned endpoint 上，
H15 Coupler 改善了放置状态边界，同时保留局部性”。
**NO_GO：** 不扫描 gate、loss 或 support 宽度；将 H15 作为 reference-condition
boundary-residual 的负消融，论文保留 State Spine 合同与 map-only/H13 trade-off。

### H15-4：仅在 H15-3 PASS 后

采集/打开预留 H15 Test R/E scene pair，并以冻结 checkpoint 运行一次；然后才讨论
2--4 frame causal rollout。若 H15-3 不通过，停止视觉训练扩展。

---

## 6. 论文定位（提前锁定）

即使 H15 通过，论文也只能主张：

> 在固定、可控的 Minecraft micro-scenes 中，State Spine 可选择版本正确的局部
> 参考，而小型 Visual Coupler 可在冻结 OASIS 的局部边界处改善 reference-conditioned
> 状态融合。

它不证明通用 3D memory、无参考 completion、离屏持久性、跨世界泛化或实时完整
Minecraft。

---

## 7. 预期产物

- `H15` raw plan / session QA report / source manifests；
- Train-only causal pair cache（没有 Dev-E RGB/latent）；
- <1M checkpoint、训练曲线、参数与冻结边界；
- Dev A/B JSON、contact sheet 与短视频；
- 一份 PASS/NO_GO 工作日志，包含本计划全部硬门的结果。
