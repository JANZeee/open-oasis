# State Spine–Visual Coupler：科研成熟化计划

**记录日期：** 2026-07-22
**依据论文：** `/Users/jiangziyue/Downloads/wm (5).pdf`
**用途：** 记录当前论文判断、最新 world model 研究定位、下一阶段算法假设、实验设计与停止条件。后续开始新实验前，应先核对本文件和 `STATE_SPINE_VISUAL_COUPLER_HANDOFF.md`。

## 1. 当前结论

当前工作是一份边界清楚、结果可复现的固定场景技术报告，但还不是成熟的通用方法论文。

已经成立的核心结果：

- State Spine 能确定性维护命中、工具、破坏、库存、事件和对象版本；
- OASIS DiT 与 VAE 始终冻结；
- Visual Coupler、reference corrector 和 adaptive scope 共 161,251 个新增参数，占 837,189,952 参数冻结生成栈的 0.0193%；
- 在固定 `f02` 场景、单方块、单工具、单物品栏格和 83 帧闭环轨迹中，三个随机种子的逻辑状态均正确；
- 已保留 Coupler-only、transport-only、去 corrector、去 adaptive scope 和边界视角失败等消融或负结果；
- 现有结果可以证明“完整系统闭环有效”，不能证明 Visual Coupler 单独学会了通用对象记忆。

当前阻碍论文成熟的核心问题：

1. 主结果只有一个 `f02` 场景、一种对象和一条主要轨迹；三个 seed 只验证生成随机性，不验证场景或轨迹泛化。
2. 注入 latent reference 和评分 RGB 不是同一张量，但来源于同一对 `f02` intact/destroyed 图像，现有 ROI MAE 属于 **reference-conditioned fidelity**，不是完全独立的视觉证据。
3. 当前推理使用与测试轨迹时间对齐的 reference bank，具有“预先知道测试视角应补什么”的 oracle 性质。
4. 现有消融显示，视觉收益主要来自 local latent transport；Coupler-only 为 NO-GO，transport-only 的部分数值甚至接近或优于完整系统。
5. 75.2° 边界扰动仍出现残留，说明当前机制是固定场景局部 latent transport，不是连续、通用的 3D 对象记忆。

因此，后续不能再将主要贡献表述为“161K 参数让 OASIS 学会世界一致性”。

## 2. 最新研究定位

截至 2026 年 7 月，以下宽泛方向已经有明确先例：

- 轻量条件模块改造预训练视频模型：[DWS](https://arxiv.org/abs/2502.07825)；
- 模拟器与生成模型的混合控制：[Dreamland](https://arxiv.org/abs/2506.08006)；
- 独立于上下文窗口的外部持久状态：[MultiGen](https://arxiv.org/abs/2603.06679)；
- 几何或持续 3D 世界记忆：[Video World Models with Long-term Spatial Memory](https://arxiv.org/abs/2506.05284)、[PERSIST](https://arxiv.org/abs/2603.03482)；
- 对象交互与 action-aware memory：[ActWorld](https://arxiv.org/abs/2606.17730)；
- 离开—回访、转角变化与动作控制评测：[MIND](https://arxiv.org/abs/2602.08025)；
- 以 action–state–observation 循环重新定义生成式游戏引擎：[From Pixels to States](https://arxiv.org/abs/2607.14076)。

不得主张：

- 首次连接状态机/模拟器与生成模型；
- 首次引入外部记忆；
- 首次使用小 Adapter 增加可玩性；
- 首次实现对象回访或局部 latent transport。

仍然有价值的研究空隙是：

> 用可执行、可审计的权威对象状态控制冻结生成世界中的不可逆视觉变化，并用对象版本与 tombstone 使已经过时的视觉记忆失效，避免旧对象错误复活。

建议核心研究问题：

> Can executable authoritative state enforce persistent, rule-correct object interventions in a frozen generative world model through a sub-million-parameter visual interface, without access to test-trajectory target references?

中文解释：

> 在不访问测试轨迹目标图像的情况下，可执行的权威状态能否通过小于 100 万参数的视觉接口，使冻结世界模型持续、正确地表现对象状态干预？

## 3. 推荐的单一主算法方向

### 3.1 名称与目标

暂定为 **Lifecycle-Versioned Counterfactual Spatial Memory**，中文可称“生命周期版本化反事实空间记忆”。正式命名前仍需做一次更窄的 novelty 检索。

目标是将当前“按测试帧编号读取 time-aligned latent”改为“按对象状态和空间关系读取稀疏记忆”。

记忆索引应至少包含：

```text
object_id + state_version + camera_pose + visibility/confidence
```

### 3.2 最小可行机制

1. State Spine 继续作为唯一权威事实来源，维护对象 ID、presence、damage、event、version、tombstone、相机和投影。
2. 仅在 Train 或 Calibration Memory 轨迹中建立少量离散相机 anchor，不为测试轨迹逐帧预生成 reference。
3. 每个 anchor 保存对象局部的 intact/destroyed 状态信息或状态残差，而不是测试帧整图。
4. 推理时，State Spine 根据相机姿态、深度、投影和可见性选择并重投影相邻 anchor。
5. Visual Coupler 同时读取：
   - 当前 OASIS scene token；
   - 目标投影 mask 与窄边界环；
   - 对象状态、版本和 tombstone；
   - 稀疏空间记忆；
   - 相机位姿差、深度和可见性置信度。
6. Visual Coupler 只负责局部条件融合和去遮挡补全，保持零 gate/零 mask 时逐位中性。
7. 对象 destroyed 后，所有旧 intact-version memory 立即失效；新生成的 destroyed 状态可以写入新版本记忆，供后续回望使用。
8. 测试时禁止读取对应测试视角的 destroyed RGB、VAE latent 或 time-aligned reference。

### 3.3 强度分级

推荐先完成较稳妥的 **per-scene calibrated** 版本：允许从独立校准轨迹建立稀疏 anchor，但测试轨迹必须未知。

若该版本成立，再尝试更强的 **reference-free destroyed de-occlusion**：首次破坏时只根据当前 scene token、周围未遮挡背景和 State Spine 几何补全背景，不使用 destroyed anchor；生成结果再写入 destroyed-version memory。

后一版本科研价值更高，但风险也更高，不应作为第一阶段唯一押注。

## 4. 数据与证据独立性

必须建立四个严格隔离的集合：

| 集合 | 允许用途 |
|---|---|
| Train | 训练 Visual Coupler |
| Calibration Memory | 构建推理时允许访问的稀疏 anchor |
| Dev | checkpoint、阈值和超参数选择 |
| Test GT | 仅作最终评分；禁止编码、注入、建 reference bank 或选 checkpoint |

每条采集轨迹同步保存：

- `RGB_intact` / `RGB_destroyed`；
- depth；
- instance/object mask；
- camera intrinsics/extrinsics；
- 动作、射线命中和工具；
- State Spine 全状态、对象 ID、event、version 和 inventory。

建议按整条轨迹或整个场景划分，禁止随机拆帧。

### 4.1 本机可行的最小规模

第一轮：

- 保留 `f02`；
- 12–20 条训练/校准轨迹；
- 4 条开发轨迹；
- 至少 6–10 条未见测试轨迹；
- 覆盖中心、边界、不同转角、距离和 mask 面积；
- 包含正确工具攻击、错误工具、不攻击三种分支。

第二轮只增加一个泛化轴：

1. 优先增加第二个微场景；
2. 若成本过高，先增加未见对象位置和距离；
3. 之后才考虑第二种材质。

这批数据可以缓存为 OASIS/VAE latent，在 M2 Pro 上只训练小模块，不重训主模型。

## 5. 主实验矩阵

采用清晰的 2×2 因子实验：

| 条件 | 状态视觉记忆 | Visual Coupler | 回答的问题 |
|---|---:|---:|---|
| Frozen OASIS / State Spine only | 否 | 否 | 原始视觉与纯状态基线 |
| Coupler only | 否 | 是 | Coupler 能否独立产生状态服从 |
| Memory only | 是 | 否 | 外部版本化记忆的贡献 |
| Complete system | 是 | 是 | Coupler 是否改善融合、边界与去遮挡 |

必要附加对照：

- 当前 time-aligned full transport：只作为 **oracle upper bound**；
- absolute anchor transport：区分普通复制与反事实状态残差；
- no version/tombstone：验证旧 intact 记忆是否导致复活；
- no depth/visibility gate：验证几何投影与遮挡判断；
- no scene-token conditioning：验证背景补全是否真正读取当前环境。

已有 corrector/scope 消融可以保留，但不再作为主要科研问题，也不继续扩展大量小变体。

解释规则：

- 若 `Memory only ≈ Complete system`，论文主贡献应改为 State Spine-guided versioned memory；Visual Coupler 仅作为可选伪影修正器。
- 若 `Complete system` 在独立指标上稳定优于 `Memory only`，才可保留 Visual Coupler 的参数高杠杆叙事。
- 若 oracle 很好而非 oracle 方法很差，瓶颈是去遮挡数据或 Coupler 能力，不是 State Spine 逻辑。
- 若提供准确投影、depth 和 mask 后仍无法处理未见轨迹，应承认冻结 OASIS 表征或生成先验的上限。

## 6. 评价指标

### 6.1 State Spine 逻辑指标

- 合法命中且正确工具时的破坏成功率；
- 未命中、错误工具或不攻击时的误破坏率；
- inventory 是否恰好 `+1` 一次；
- 重复攻击是否幂等；
- state version、event 次数与 tombstone 是否正确；
- 确定性 replay 是否逐步一致。

### 6.2 独立视觉指标

主指标必须来自从未参与输入或 memory 构建的 Test GT：

- Counterfactual State Accuracy：生成结果是否更接近正确状态 GT；
- 独立 instance mask 上的 presence/absence F1；
- intact 意外消失率；
- destroyed 后复活率；
- ROI MAE、LPIPS，必要时补 DISTS；
- mask 外 MAE/LPIPS；
- 2–4 token 宽边界环误差与残影面积；
- 回访目标中心位置误差；
- 状态更新到视觉服从的延迟帧数；
- 全路径均值、95% 分位数和最差帧，而非只报终点。

当前 projected color detector 降级为辅助诊断，不再作为主要视觉真值。

### 6.3 因果对照

对相同初始帧、seed 和相机轨迹，成对执行：

- 正确工具攻击；
- 错误工具攻击；
- 不攻击或准星未命中。

攻击前输出应接近一致；合法状态改变后，差异应主要出现在 State Spine 规定的对象区域，目标区域外保持稳定。该实验用于证明结果来自权威状态干预，而不是随机生成、传统叠图或 prompt 差异。

### 6.4 统计与性能

- 以完整 episode/轨迹为统计单位，不能把相邻帧视为独立样本；
- 报告 paired bootstrap 95% confidence interval；
- 性能报告统一说明 M2 Pro 型号、16GB 内存、macOS、PyTorch、dtype、warm-up、计时回合数、同步方式、是否包含 VAE decode；
- 同时报 mean、standard deviation、p50/p95 和峰值内存；
- 不将当前速度结果描述为官方 OASIS 部署比较。

## 7. 执行路线图

### Phase 0：证据独立性修复（约 1 周）

- 建立独立 Test GT；
- 将现有 ROI/A-B 指标明确改名为 `reference-fidelity diagnostic`；
- 用独立 GT 重新评价现有完整系统和主要消融；
- 统一计时边界；
- 不改算法，先确认现有视觉收益在独立评价下是否存在。

**Gate 0：** 若现有收益在独立评价下完全消失，先停止论文扩张，优先解决视觉补全机制。

### Phase 1：去除测试轨迹 oracle（约 1–2 周）

- 将逐帧 time-aligned bank 改成稀疏相机 anchor；
- 按对象 ID、version、pose 和 visibility 检索；
- 在 `f02` 的未见轨迹上验证；
- 旧 time-aligned 方法仅保留为 oracle upper bound。

**Gate 1：** 新方法必须在至少两条未见轨迹上优于 strongest non-oracle baseline；否则不进入场景扩展。

### Phase 2：Visual Coupler 重新归因（约 2–3 周）

- 加入 current scene-token conditioning；
- 加入 depth/visibility 和局部边界环；
- 训练局部融合与去遮挡；
- 保持 OASIS/VAE 冻结、总参数小于 100 万、零门控中性；
- 完成 2×2 memory/Coupler 因子实验。

**Gate 2：** 若 Complete 不优于 Memory only，立即降低 Coupler 的贡献定位，不继续通过 loss 权重或 gate 小修小补制造变体。

### Phase 3：最小外延验证（约 1–2 周）

按顺序增加：

1. 未见相机轨迹；
2. 图像边界、不同转角和距离；
3. 第二个独立微场景；
4. 可选的第二类交互。

第二类交互优先选择 **放置方块**，因为它仍是 absent/present 生命周期，却可以证明方法不是单向删除器。开门涉及更复杂的连续几何和遮挡，暂不优先。

### Phase 4：论文重构（约 1 周）

将贡献收敛为：

1. 可执行、可验证的权威对象状态；
2. 生命周期版本化视觉记忆与失效机制；
3. 冻结生成器上的低资源局部视觉耦合；
4. 独立、反事实的状态服从评价协议。

## 8. 预注册的 GO / NO-GO 条件

具体阈值应先在 Dev 小规模 pilot 后冻结；建议初始标准为：

- 独立 Test GT 上，Complete 相对 strongest non-oracle baseline 的主要状态视觉指标有稳定正增益；
- paired bootstrap 95% CI 不跨零；
- destroyed resurrection 不高于 10%；
- mask 外误差相对基线的恶化不超过 5%；
- 边界残影面积相对当前方法下降约 50%；
- 至少两条未见轨迹方向一致；
- 理想结果应在两个微场景中均成立。

若连续两个预先定义的算法版本均不能通过，不再继续无边界调参，应记录：

> 当前冻结 OASIS 的局部生成先验或现有校准数据不足；项目保留为固定场景系统报告，不作成熟通用方法主张。

若第二场景失败但多个未见轨迹成功，可将结论限定为 **per-scene calibrated state-authoritative system**。

## 9. ICLR 与投稿定位

当前版本适合作为 arXiv 技术报告、demo、workshop 或较窄的游戏/系统论文，不足以支撑 ICLR 主会。

达到以下条件后，才具备认真尝试 ICLR 的基础：

1. 不使用测试轨迹的 time-aligned target reference；
2. 有严格独立的 Test GT；
3. 在未见轨迹、最好至少两个微场景上成立；
4. 完整系统显著优于 Memory only、Coupler only 和 strongest non-oracle baseline；
5. 版本失效/tombstone 消融证明不可逆状态不会被旧视觉记忆复活；
6. 论文提出可证伪的学习或记忆机制，而不仅是系统工程集成。

完成独立 GT、未见轨迹和因子消融后，可优先考虑 AIIDE、IEEE CoG、FDG 或相关 world-model/game-generation workshop。若再完成多场景、双向对象生命周期和更强基线，才考虑更强的 CV/ML 主会。

## 10. 当前明确不做

- 不以增加 `f02` 随机 seed 代替泛化验证；
- 不优先全量微调或 LoRA OASIS；
- 不在单对象非 oracle 结果成立前扩展多物体、门、复杂物理或多人系统；
- 不继续大量增加 corrector、scope、loss 权重和 workflow 包装；
- 不把推理加速作为当前论文的主要贡献；
- 不声称通用三维记忆、完整 Minecraft 交互或实时部署。

## 11. 一句话行动目标

> 把“同源 reference 支持的固定轨迹成功”，升级为“稀疏逐场景校准、测试轨迹未知、独立 GT 可验证的权威状态对象记忆系统”。

## 12. 暂定论文主张

若全部关键实验通过，可使用以下受限表述：

> In held-out Minecraft micro-scenes and unseen camera trajectories, lifecycle-versioned spatial memory and a sub-million-parameter visual coupler enable a frozen OASIS generator to follow executable object-state interventions without time-aligned test-target references.

在实验通过前，这句话只是目标，不是当前已经成立的结论。
