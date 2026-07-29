# Stage 9：对象坐标 Canonical Memory 与真实连续 Rollout 实验计划

制定日期：2026-07-29

## 1. 当前证据与问题定位

### 已经有充分证据支持的结论

1. **权威状态闭环成立。** State Spine 的命中、破坏、库存 +1、版本更新和 tombstone 逻辑已通过确定性回放与闭环测试。
2. **局部动态目标存在。** Stage 7A2 在 48 个 Train-only 动态位置上达到 47/48 逐帧通过、16/16 wall 通过和 36/36 相邻变化改善。
3. **State Spine 投影是准确的。** Stage 8A 中，对齐 oracle residual 后 delta MSE 改善 52.72%，RGB boundary 改善 32.47%；纯几何投影与 RGB-bbox 上限的中心误差低于 0.5 px。
4. **当前 learned temporal head 不可用。** Stage 8B 即使 Train MSE 下降 86.46%，held tick274 仍为 0/12，boundary 为 -41.84%，递归预测产生材质错置、竖向残影和空洞。
5. **现有可靠结果仍是 fixed-scene keyframe/object transport。** 它可以支撑受限 demo 和系统论文，但不能表述为 learned、scene-general 3D memory。

### 当前最可能的瓶颈

当前失败不再是空间定位错误，而是两个问题叠加：

- 每帧预测完整 16 通道 residual 的质量不够，尤其与 frozen VAE 的 RGB 边界不一致；
- 将上一帧预测反复递归搬运，会把预测误差和双线性插值误差持续传递。

因此下一阶段不能继续调整 Stage 8B 的 width、kernel、latent-loss 权重或阈值。需要改变的是**记忆表示和训练数据分布**。

## 2. 下一阶段总目标

在不扩大到多物体、跨材质或完整 Minecraft 的前提下，回答：

> 能否为每个 `object_id × state_version` 保存一个固定的对象坐标 canonical visual memory，并在每个视角中直接从同一锚点重新投影，从而避免逐帧递归漂移；随后用真实连续 OASIS rollout 和 decoder-aware 监督，使该 memory 在固定场景中产生稳定自然的 destroyed background？

最终仍严格限定为：固定场景、单对象、单工具、有限视角轨迹。

## 3. 固定系统边界

- State Spine 仍是唯一权威事实来源；
- OASIS 和 VAE 始终冻结；
- Visual Coupler 与新增 canonical memory 总参数小于 100 万；
- 零 gate / 零 mask 必须保持 RGB 与 latent 中性；
- HUD、手部、工具和物品栏继续由传统渲染负责，且不反馈到世界生成；
- Train-only 阶段不访问现有 Dev/Test；
- 每个阶段只改变一个主要变量；
- 不以降低阈值挽救视觉上明显失败的候选。

## 4. 核心机制假设

### 旧机制：逐帧递归 residual

```text
prediction_(t-1)
  -> warp to t
  -> ordinary history channels
  -> predict correction_t
  -> repeat
```

它会累计预测误差、边界误差与重采样误差。

### 新机制：版本化 canonical object memory

```text
State Spine key = object_id + state_version
  -> one fixed canonical memory M_version
  -> project M_version directly to every current camera
  -> small local Visual Coupler / decoder-aware correction
```

每帧都从同一个对象坐标锚点重新投影，不把上一帧的错误写回 memory。destroyed 后生成新版本 memory；转头返回时由 tombstone version 检索 destroyed memory。

## 5. 实验顺序总览

| 阶段 | 核心问题 | 是否训练 | 预计耗时 | 决策 |
|---|---|---:|---:|---|
| 9A | canonical anchor 是否比逐帧递归搬运稳定？ | 否 | 1–3 分钟 | 表示可行性 |
| 9B0 | OASIS 连续动作 rollout 能否稳定执行转头返回？ | 否 | 5–15 分钟 | 动作/上下文可行性 |
| 9B | paired continuous rollout 能否作为局部 teacher 数据？ | 否 | 15–40 分钟 | 数据可用性 |
| 9C | 是否值得扩展连续 Train 数据？ | 否 | 30–90 分钟 | 构建最小新数据集 |
| 9D | decoder-aware canonical memory 能否跨 held 轨迹工作？ | 是 | 5–20 分钟 | 核心学习实验 |
| 9E | 能否接回完整 State Spine 闭环？ | 否 | 20–90 分钟 | 最终 demo 验收 |
| 9F | 是否值得打开独立 Dev/Test？ | 否 | 仅在前面全 PASS 后 | 论文证据扩展 |

耗时为 M2 Pro 16GB 的粗略预算，以实际单帧速度为准。

---

## 6. Stage 9A：Canonical Anchor 无训练审计

### 6.1 目的

只使用现有 Stage 7A2 cache，验证“每帧从固定对象坐标 memory 重新投影”能否减少多次递归 warp 的误差。

### 6.2 固定设计

- 12 条 Train-only 序列；
- 以 tick268 bounded local oracle residual 建立一个 `16 × 12 × 12` canonical memory；
- memory key：`scene_id × object_id × destroyed_version`，左右方向共享；
- 当前视角由 State Spine 目标 cube 投影决定；
- 每个 tick 都从 tick268 canonical anchor 直接重采样，不使用上一帧输出；
- 不训练、不选择 canonical 分辨率、不访问 RGB target 作为输入。

### 6.3 对照

1. raw tick268 residual 留在旧坐标；
2. stepwise recursive warp：268→270→272→274；
3. direct anchor warp：268 直接投影到每个 tick；
4. canonical 12×12 memory：先规范化，再投影到每个 tick。

`direct anchor warp` 是几何上限；canonical 是真正候选。

### 6.4 指标

- current teacher delta MSE 与 cosine；
- decoded RGB ROI、boundary 和 mask 外影响；
- 随 horizon 增长的误差曲线；
- tick274 pairwise wins；
- 四条 wall 序列；
- memory round-trip error 与精确局部性。

### 6.5 预注册建议阈值

- tick274 canonical boundary MAE 相对 stepwise 至少改善 10%；
- tick274 ROI MAE 相对 stepwise 至少改善 5%；
- boundary 至少 9/12 pair 获胜；
- 四个 wall pair 均不劣于 stepwise，且平均改善为正；
- canonical 相对 direct-anchor boundary 不劣于 5%；
- support 外 latent 严格为零，幅度不超过 2.5。

### 6.6 决策

- **PASS：** canonical 表示成立，进入 9B0；
- **NO_GO：** canonical 重采样本身不能改善递归误差，停止该路线，保留现有 keyframe transport，不训练新模型。

### 6.7 预计产物

- `research/VISUAL_COUPLER_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT_*.md`
- `audit_visual_coupler_v9_stage9a_canonical_anchor.py`
- `outputs/.../report.json`
- horizon 曲线、wall contact、对比视频。

---

## 7. Stage 9B0：真实连续 OASIS 动作与上下文 Pilot

### 7.1 目的

当前 Stage 7A2 每个 tick 是共享噪声下分别重置 prompt，并不是真正连续 OASIS 上下文。9B0 首先只确认 OASIS 能否在当前引擎中完成连续“转离—返回”动作，而不生成训练数据。

### 7.2 最小范围

- 场景：`v7_t00` open 与 `v7_t03` stripe；
- 每场景左右各一条轨迹；
- 一个固定 seed；
- 每条 20–24 帧，至少跨越两个 8-frame context window；
- 起始 RGB、DDIM10、分辨率、dtype 与当前基线一致；
- State Spine 同步积分相机 yaw/pitch，并记录每帧投影 bbox；
- 逐帧保存 world RGB、latent context、action、seed、state version 和 timing。

### 7.3 只允许标定的变量

先用最多三档固定 yaw action 幅度进行短 smoke，选择能够让目标完全离开画面并返回的最小幅度。选择规则必须在正式 9B0 前写入协议；不能看 destroyed 视觉质量后再挑动作。

### 7.4 验收

- 4/4 轨迹生成完整，无绿色帧、NaN 或上下文长度错误；
- 对象在预定区间完全离开投影视野，返回时重新进入；
- State Spine 投影轨迹单调、连续，无单帧跳变；
- 返回终点投影中心误差不超过 8 px，尺度误差不超过 10%；
- 至少 80% 相邻帧不出现全局崩坏或条纹退化；
- 单帧耗时和峰值内存被记录。

这里的对象视觉检测只作诊断，几何验收以 State Spine 投影为主。

### 7.5 决策

- **PASS：** 执行 paired continuous rollout；
- **NO_GO：** 当前 OASIS 动作语义/连续上下文无法支持该轨迹，停止新数据采集，不训练 canonical memory。

---

## 8. Stage 9B：Paired Continuous Rollout 数据可用性审计

### 8.1 目的

验证连续上下文下的 intact 与 destroyed paired rollout 是否足够局部、同步，能否作为 canonical memory 的训练 teacher。

### 8.2 最小 Pilot

- 使用通过 9B0 的两个场景、左右轨迹；
- intact/destroyed 两个生命周期版本；
- 两个独立 OASIS seed；
- 每条 20–24 帧；
- paired rollout 使用完全相同的动作序列、DDIM schedule 和每帧噪声；
- 两路都连续推进自身上下文，禁止逐帧 reset prompt；
- 不启用 Visual Coupler、reference transport 或传统代理方块。

约为 16 条 rollout、320–384 帧。

### 8.3 数据记录

每帧必须保存：

- world RGB 与当前 OASIS latent；
-最近 8 帧 latent context 的序列索引，而非重复存储整份张量；
- 25D action、随机种子与 DDIM noise identity；
- State Spine camera、object id、state version、presence、projected bbox/support；
- intact/destroyed 配对 id；
-生成耗时、异常标记。

### 8.4 数据质量指标

- paired 状态在 mask 外的 RGB/latent divergence；
- ROI 内 destroyed 是否比 intact 更接近预期状态；
-相邻帧变化匹配；
-投影 bbox 与视觉差异质心误差；
-目标离开画面时的假差异面积；
-返回后的对象复活/缺失诊断；
-全局 collapse、条纹、绿色帧比例。

### 8.5 预注册建议门槛

- 至少 14/16 rollout 可完整使用；
- 至少 85% 有效帧的主要 paired 差异集中在 State Spine support 或其一圈边界内；
- mask 外 RGB MAE 的中位数不超过 2.5，p95 不超过 5.0；
- 投影中心与 paired 差异质心的中位误差不超过 12 px；
- 离开视野区间的局部差异面积接近零；
- wall 场景不能全部失败。

门槛应在运行前根据 9B0 的纯连续 baseline 噪声分布最终锁定，但不得根据 intact/destroyed 结果放宽。

### 8.6 决策

- **PASS：** paired rollout 可作为 teacher，进入 9C；
- **PARTIAL：** 几何与连续性通过但 paired mask 外差异过大；只允许训练单路 self-memory，不允许把 paired delta 当监督；
- **NO_GO：** 连续 rollout 自身不稳定，停止数据扩展。

---

## 9. Stage 9C：最小连续 Train 数据扩展

只有 9B PASS 才执行。

### 9.1 规模

- 6 个 Train 场景；
- 左右两个方向；
- intact/destroyed 两个版本；
- 两个 OASIS seed；
- 20–24 帧；
- 预计 48 条 rollout、960–1,152 帧。

这已经足够本地验证，不继续扩大到上万帧。

### 9.2 划分

- Train：每场景第一条 seed/动作轨迹；
- intra-scene held trajectory：第二 seed 或轻微不同但预注册的动作速度；
- 不使用现有 Dev/Test；
- checkpoint 选择仅使用 Train 内固定 held trajectory，不按最终视频人工挑选。

### 9.3 自动 QA

- frame、action、state、projection 数量逐帧对应；
- paired noise identity 相同；
- 无重复或缺失 frame id；
- 无 NaN、绿色帧、空 latent；
- context window 索引连续；
- Train/held trajectory 不混用；
- 输出一份机器可读 manifest 和简短 contact，不新增复杂审计框架。

---

## 10. Stage 9D：Decoder-aware Canonical Memory

### 10.1 单一新机制

每个 Train scene 学习一个左右方向共享的 destroyed-version canonical memory：

```text
6 scenes × 16 channels × 12 × 12 = 13,824 parameters
```

它不是通用网络权重，而是明确披露的 per-scene calibrated neural memory。每帧由 State Spine 投影到当前 support，再经一个零门控小型 local corrector；总参数仍远低于 100 万。

### 10.2 三路同表示消融

1. **no memory / Sparse**；
2. **latent-only canonical memory**：只优化 teacher-delta latent MSE；
3. **decoder-aware canonical memory**：同参数、同初始化，加入 frozen-VAE RGB ROI/boundary 监督。

这能直接回答 Stage 8B 暴露的“latent MSE 好但 RGB boundary 差”。不能只展示第三路。

### 10.3 固定训练目标

建议在协议中一次性锁定：

- support-normalized latent delta MSE；
- frozen-VAE ROI L1；
- frozen-VAE boundary L1；
- mask 外对 Sparse 的保持项；
- canonical memory L2 与 ±2.5 bound。

权重必须在 formal run 前通过量纲归一化确定，而不是根据最终图逐次调节。建议先记录各项初始梯度尺度，再固定使四项梯度处于同一数量级；该过程只可使用 Train 的一个 smoke batch。

### 10.4 训练/评价

- 训练：Stage 9C Train trajectories；
- 评价：intra-scene held trajectories；
- 不递归写回 memory；
- 每帧始终从同一 `object_id × version` canonical memory 投影；
- memory 只在 State Spine 版本变化时切换，不由 RGB 反向修改状态。

### 10.5 候选门槛

Held trajectory：

- 至少 80% 帧通过完整视觉 gate；
- wall 帧至少 75% 通过；
- decoder-aware 相对 latent-only：
  - boundary 至少改善 15%；
  - ROI 不得恶化超过 2%；
  - mask 外影响不得增加超过 0.5 MAE；
- canonical 相对 recursive Stage 8B：
  - long-horizon boundary 至少改善 20%；
  -复活样式检测至少降低 50%；
- trajectory 后半段不能系统性劣于前半段；
- 零 gate / 零 mask 中性，全部冻结边界和参数约束通过。

### 10.6 决策

- **PASS：** 保存一个 canonical-memory checkpoint，进入 9E；
- **NO_GO：** 不调小头宽度或损失权重；结论转为“固定 keyframe transport 可用，learned canonical memory 在当前数据预算下失败”。

---

## 11. Stage 9E：接回完整固定场景闭环

### 11.1 Demo 轨迹

```text
intact
→ 大角度转头使方块完全离开视野
→ 返回，方块仍存在
→ 准星命中 + 正确工具攻击
→ State Spine destroyed / inventory +1 / version +1
→ 再次完全离开
→ 返回，方块不复活
```

世界方块与 destroyed background 必须由 OASIS + Visual Coupler + canonical memory 生成；传统层只负责手部、工具、准星和 HUD。

### 11.2 分两步执行

1. 5-seed pilot：只检查运行错误、相机覆盖和明显伪影；
2. pilot 通过后运行 20-seed final，不再修改参数。

### 11.3 对照

- Original OASIS；
- State Spine active、Visual Coupler/canonical memory 关闭；
-现有 keyframe/object transport；
-新 canonical memory 完整系统。

### 11.4 最终指标

-命中、错误工具、不攻击、库存 +1 和 version 正确性；
- intact 回望可见率；
- destroyed 回望缺失率与复活率；
-全路径 ROI、boundary、mask 外影响；
- source-independent 人工盲评或独立 instance mask 评价；
-全路径 artifact frame rate，而不只评价终点；
- State Spine 单步、OASIS 单帧和 memory 投影耗时；
-传统 HUD 合成隔离与零 gate 中性。

## 12. Stage 9F：Dev/Test 使用规则

只有以下全部满足后才允许一次 Dev：

- 9A、9B0、9B、9C、9D、9E 全部通过；
-算法、参数、memory 分辨率、损失和阈值全部冻结；
- 20-seed fixed-scene final 完成；
-没有根据人工视频挑选 checkpoint。

Dev 只用于一次模型选择确认；独立 Test 仅在 Dev 通过后运行一次。若 Dev 失败，不在 Dev 上继续调参。

## 13. 决策树

```text
Stage 9A canonical audit
├─ NO_GO → 停止新 memory 路线，保留现有 fixed-scene keyframe demo
└─ PASS
   └─ Stage 9B0 continuous action pilot
      ├─ NO_GO → 不采集连续数据，不训练
      └─ PASS
         └─ Stage 9B paired rollout audit
            ├─ NO_GO → 停止数据扩展
            ├─ PARTIAL → 只研究单路 self-memory
            └─ PASS
               └─ Stage 9C minimal continuous dataset
                  └─ Stage 9D decoder-aware canonical memory
                     ├─ NO_GO → 保留失败结果，停止算法调参
                     └─ PASS
                        └─ Stage 9E 5-seed → 20-seed fixed-scene closed loop
                           └─ 全部通过后才允许 Stage 9F Dev/Test
```

## 14. 最重要的停止规则

出现以下任一情况立即停止对应分支：

1. Stage 9A canonical 不优于 stepwise recursive；
2. 连续 OASIS rollout 无法稳定完成离开—返回动作；
3. paired intact/destroyed rollout 在 mask 外大面积分叉；
4. decoder-aware memory 只降低 latent MSE，却不改善 RGB boundary；
5. held trajectory 视觉改善来自扩大 support 或污染 mask 外区域；
6.需要打开 Dev/Test 才能决定结构或权重；
7.需要依赖当前/未来 teacher latent 才能运行；
8.需要用传统代理方块覆盖目标区域才能形成成功视频。

## 15. 当前推荐的立即执行项

只执行 **Stage 9A Canonical Anchor 无训练审计**。

理由：

-完全复用已有数据，不产生采集成本；
-直接检验 Stage 8B 的“递归误差累积”假设；
-预计几分钟内得到可否证结果；
-只有通过后，连续 rollout 数据采集和 decoder-aware memory 才有机制依据。

当前不应立即进行：大规模 Minecraft 数据采集、扩大 Adapter、开启 Dev/Test、多对象或多交互扩展。
