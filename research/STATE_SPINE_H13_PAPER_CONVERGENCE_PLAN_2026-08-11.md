# State Spine–Visual Coupler：H13 论文证据收束计划

**日期：** 2026-08-11
**目标：** 用一条有限、可证伪的实验线，决定本项目能否形成一篇严谨的
*per-scene calibrated state-authoritative visual routing* 论文；不再把
Visual Coupler 的微小改动误写成世界模型一致性突破。

**执行更新（2026-08-11）：** H13-A 已完成，结论为
`NO_GO_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE`：局部 ROI 与 mask 外变化均
通过，但 placed 的 5px 内边界质量超过预注册退化阈值。详细结果见
`STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md`；因此不进入
H13-B/H14，也不继续做该 sampler 的后验调参。

---

## 0. 当前证据与已冻结的结论

### 已经成立

- State Spine 的真实 Minecraft 地面交互合同成立：中心射线、正确工具、
  destroy、place、库存 `0 -> 1 -> 0`、对象生命周期 `0 -> 1 -> 2`、
  单格 voxel 变化以及确定性重放均已通过。
- OASIS / VAE 始终冻结；视觉条件关闭时，zero-gate / zero-mask / zero-map
  可保持 RGB 与 latent 逐位中性。
- H12 的独立会话 R/E 设计没有读取 E RGB 作为推理输入。版本匹配的局部
  noisy-map 在一个固定真实 Minecraft 场景中提高了端点 ROI 保真度：

| 生命周期 | Frozen OASIS ROI MAE | H12 map ROI MAE | 改善 |
| --- | ---: | ---: | ---: |
| destroyed | 0.05025 | 0.04460 | 11.24% |
| placed | 0.08024 | 0.05469 | 31.84% |

### 已经明确的负结果

- H11 的 162,153 参数 Visual Coupler 在修正后的短 rollout Dev 上仅有
  `0.099% / 0.150%` 的 destroy/place 改善；H12 兼容 A/B 中 destroyed
  还微弱变差、placed 仅改善 `0.246%`。因此不再训练、调大或调 gate。
- H12 placed 的 mask 外变化为 `0.004659`，超过事先锁定的
  `1/255 = 0.003922`。H12 map-only 是局部保真度的正面证据，但**不是**
  严格局部视觉控制的 PASS。
- H12 每一个 yaw 查询都从同一 prompt 重置并生成一帧；它不是连续
  autoregressive rollout，也不是离屏回望记忆。

### 必须停止的路线

1. 当前 Coupler 的 loss、卷积核、参数规模、gate、训练步数扫描；
2. H11/H12 noisy-map 的强度、mask、噪声种子和 anchor 启发式扫描；
3. 将 `-12..+12` 的关键帧展示称为离屏回望；
4. 在单对象局部状态视觉控制未通过前扩展多物体、门、复杂物理或 LoRA。

---

## 1. 唯一允许的新视觉假设：H13-A 两流 DDIM 外部锁定

### 假设

H12 的主要问题不是状态/参考缺失，而是 noisy map 经冻结 DiT 后会向
authoritative mask 外传播。若用同一随机噪声维护一个无条件基线 DDIM
分支，并在**每个 DDIM step 后**锁住候选分支的 mask 外 latent，或许能保留
ROI 内的正确状态信号，同时将远离目标的视觉轨迹固定为原始 OASIS。

令 `M` 为 State Spine 的解析投影 latent mask，`z_b` 为原始 OASIS 分支，
`z_c` 为 lifecycle-matched noisy-map 分支。每一步更新后：

```text
z_next = M * z_c,next + (1 - M) * z_b,next
```

约束：

- 不增加可训练参数；
- 不训练 OASIS、VAE 或 Coupler；
- 不做 RGB 像素贴图、传统代理方块或最终帧外部合成；
- 只锁 latent，承认 VAE receptive field 仍可能造成边界 halo；
- 锁定前后的两个分支均使用同一 State Spine action、DDIM10 和 seed；
- 使用现有 H12 `p4_t00` R/E 数据，且只作为**开发集**。

### 实现边界

- 新机制必须独立于历史 clean-`x0` replacement 和 P13-G recursive transport；
- map 仍仅用 R 会话、正确 `(scene contract, object ID, lifecycle, yaw bin)`
  选择；E RGB 只在所有输出写盘后打开；
- 每个 DDIM step 记录远离 mask 的 baseline/candidate latent 相等性；
- 参考缺失、场景不匹配或版本不匹配必须 fail-closed 为原始 OASIS；
- zero-map/zero-mask 的 RGB 与 latent 必须逐位等于原始 OASIS。

### 固定对照

1. Frozen OASIS（无 map）；
2. H12 当前 noisy-map（历史开发基线）；
3. H13 两流 outside-lock（唯一候选）；
4. zero-map / zero-mask；
5. stale-version map（同 pose、错误 lifecycle reference；只作为因果消融）。

Visual Coupler 保留为已有负消融，不进入 H13 正面主方法。

### H13-A 预注册通过门

在 H12 destroyed 和 placed 各四个 E query 上，一次固定运行，不做任何
后验扫参。必须同时满足：

1. zero-map/zero-mask 中性 100%；
2. 每一 DDIM step 的远离 mask latent 与对应 Frozen OASIS 分支逐位一致；
3. 相对 Frozen OASIS，destroyed 和 placed 的平均 ROI MAE 均改善至少 5%，
   且各至少 3/4 query 方向正确；
4. 候选保留当前 noisy-map ROI 改善的至少 50%；
5. 平均 mask 外 paired RGB change `<= 1/255`；
6. 5 px 内/外 boundary ring MAE 不比当前 noisy-map 恶化超过 2%；
7. 没有新的全局条纹、双影或显著边界 seam（固定联系图人工审计）。

**失败处理：** 不新采大规模视觉数据、不继续改 mask 或 sampler；视觉路线
收束为严格负结果。此时论文只主张 State Spine 的可验证交互合同，并报告
冻结 OASIS 的局部视觉服从局限。

---

## 2. H13-B：一次独立复验（只在 H13-A 通过后）

目的不是再选择算法，而是确认 H13-A 不是 `p4_t00` 特例。

### 数据

采集一套新的、未用于 H11/H12 视觉开发的 scene contract：

- 1 个 `R` calibration session；
- 1 个 `E` scoring-only session；
- 一个 material/layout 与 H12 不同的 grounded single-block 场景；
- 生命周期：`v0 intact -> v1 destroyed -> v2 placed`；
- R anchors 与 E queries 延续 H12 的固定网格，不在此阶段更换视角难度。

```text
R anchors: [-12, -6, 0, +6, +12] degrees
E queries: [-9, -3, +3, +9] degrees
```

每个破坏/放置事件后至少静置 48 ticks；每个 anchor 都有 RGB、精确
camera/action、版本化 voxel sidecar 和仅供评分的 engine render-ID /
target-instance mask。E RGB、depth、render-ID mask 从不编码到 VAE 或
reference bank。

### 通过门

H13-A 的代码、阈值、mask、参考选择和 DDIM 参数全部冻结。H13-B 只比较：

```text
Frozen OASIS  vs.  H13 outside-lock correct-version map
```

正确版本条件在 v1/v2 均至少 3/4 view 改善，ROI 改善 >=5%，且 mask 外
变化 `<= 1/255`。失败时不打开最终 Test。

---

## 3. H14：预注册的最终 R/E Test（只在 H13-B 通过后）

### 推荐最小规模

三种固定但不同的 Minecraft micro-scene contract，每个都使用一份
calibration R 和两份独立 evaluation E（左右相反的短视角轨迹）：

| 角色 | 每个 scene | 3 scenes 总数 | 用途 |
| --- | ---: | ---: | --- |
| R | 1 | 3 | 只读 versioned reference bank |
| E-right | 1 | 3 | 仅评分的短轨迹 |
| E-left | 1 | 3 | 仅评分的反向短轨迹 |

共 9 个 Test 会话；连同 H13-B 的 2 个会话，共 11 个新增、受控的
Minecraft session。对本机比重新训练大模型更可控。

场景应覆盖 dirt、oak log、stone 三种 target material，至少两种背景布局，
但保持 H12 已验证的地面支撑、距离、FOV 和小重叠视角范围。只有
surface-backed、destroyed aperture 可解释的场景才可入集；不能用 open-sky
缺乏真实后景的样本制造假成功。

### 信息隔离

| 数据 | 允许用途 | 禁止用途 |
| --- | --- | --- |
| R | bank、R pose/sidecar、VAE encode | E target、checkpoint 选择 |
| E RGB / render-ID / depth | 所有生成写盘后的最终评分 | VAE encode、bank、route 选择、调参 |
| Test 结果 | 一次性生成论文主表 | 修改代码、阈值或选择器 |

每一个 `scene × lifecycle × yaw × DDIM seed` 使用相同的初始图、动作和
seed 成对比较。每个 query 运行 3 个 DDIM seeds；统计时先对 seed 聚合，
以 `scene × trajectory` 为独立单位，不能把相邻帧或 seed 当成独立场景。

### 最终测试矩阵

主表：

1. Frozen OASIS；
2. H13 correct-version outside-lock map；
3. wrong-version map（相同 pose、错误 lifecycle reference）。

zero-map 只需在每个 scene/state/seed 首次运行时检验逐位中性；H11/H12
Visual Coupler 的 NO-GO 作为附表，不继续在 Test 上运行。

每个状态 `v0/v1/v2`、四个 yaw query、三种 seed、三场景、两个 E trajectory
构成 `3 × 2 × 3 × 4 × 3 = 216` 个 query-seed 输出/条件。主视觉结论聚焦
v1 destroyed 和 v2 placed；v0 作为“未交互时不应错误消失”的保护指标。

### 指标

所有 mask/GT 来自 E 的 engine render-ID / target-instance 输出，并且只在
生成结束后读取。固定颜色组件检测器不再作为主指标。

| 指标 | 目的 |
| --- | --- |
| ROI MAE（及可用时 LPIPS） | 正确状态的局部保真度 |
| correct-state A/B preference | 输出是否比错误 lifecycle GT 更接近正确状态 |
| v1 resurrection rate | destroyed 是否反而更接近 intact/placed |
| v0/v2 presence preservation | 完整/放置状态是否出现意外消失 |
| inner/outer boundary ring MAE | 去遮挡和接缝质量 |
| mask 外 paired change | 相比同 seed Frozen OASIS 的非局部干扰 |
| full-path short-turn consistency | `0 -> +/-9 -> 0` 的小重叠回看一致性（补充，不称离屏 memory） |
| reference-contract rejection | 错 scene/object/version 时是否 fail-closed |

再对一小组随机、匿名的成对 crop 做盲评（建议至少 3 位不知条件的评估者），
只问“状态是否正确”和“是否有明显背景伪影”。盲评是解析 mask 指标的补充，
不是替代主指标。

### 最终通过门

对 v1/v2 分别：

1. 相对 Frozen OASIS，scene/trajectory 聚合后的 ROI MAE 改善 >=5%；
2. 至少 75% 的 `scene × trajectory × yaw` 配对方向正确；
3. correct-version 显著优于 wrong-version map 的 correct-state A/B；
4. mask 外 paired change `<=1/255`，boundary ring 不恶化；
5. State Spine、zero-map、reference-contract 失败处理全部 100% 正确；
6. 报告 scene-level paired bootstrap 95% CI，而不是把 diffusion seed 当作
   新场景而夸大显著性。

若 ROI 改善可复现但仍不满足 locality 门，论文可报告“reference-conditioned
local fidelity / nonlocal perturbation trade-off”，但不能称为 strict local
control。若 ROI 也无法复现，则停止视觉机制线。

---

## 4. H14-S：独立的 State Spine 真机合同评估

视觉质量与状态正确性分开统计。用同一 Test scene pool 的真实 engine action
试验组成 48 个预注册 trial：

| 类别 | trials | 期望 |
| --- | ---: | --- |
| 正确工具 + 中心命中，break -> place 闭环 | 18 | 成功、库存 `0->1->0`、lifecycle `0->1->2` |
| 准星未命中 attack | 9 | 不破坏、库存不变 |
| 错误工具 attack | 9 | 不破坏、库存不变 |
| 不攻击 | 6 | 不破坏、库存不变 |
| 非法放置面 / 无支撑 | 3 | 不放置、库存不变 |
| 无库存放置 | 3 | 不放置、库存不变 |

每个 trial 保存 pre-action receipt、post-action voxel delta、event list、库存、
object lifecycle 和 replay hash。State Spine 的通过标准是**零错误**；它不是
一个可以接受平均成功率的统计模型。

---

## 5. 明确的论文结论分支

### PASS：H13-A、H13-B、H14 都通过

可使用以下受限结论：

> In three pre-registered, per-scene calibrated Minecraft micro-scenes,
> State Spine deterministically enforces a ray- and tool-gated
> break-place-inventory lifecycle.  A lifecycle-matched, pose-indexed,
> read-only local visual route improves frozen OASIS state-conditioned
> endpoint fidelity under small-overlap camera motion while preserving a
> measured locality boundary.  The method relies on scene calibration and is
> not a general 3D memory or an open-world claim.

论文定位：小型 game-AI / systems / world-model workshop 或技术系统论文；
而不是依靠当前证据冲击 ICLR 主会。

### PARTIAL PASS：ROI 复现，但 locality 仍失败

结论应收窄为：

> Version-matched reference routing improves fixed-scene state fidelity, but
> frozen OASIS exhibits a measurable locality trade-off.

可作为案例研究与负面机制论文的一部分，但不声称严格局部视觉控制。

### NO-GO：H13-A 或 H13-B 失败

停止新 sampler、Coupler 和大规模视觉采集。保留以下可验证结论：

> State Spine provides an exact interaction contract for a frozen generative
> world stream, while the tested sub-million-parameter Coupler and local
> reference routes cannot yet guarantee natural, local visual compliance.

此时适合收束为技术报告、系统 demo 或 workshop negative-result case study，
而非继续为“看起来更好”制造变体。

---

## 6. 不纳入本轮论文主线的目标

- 目标彻底离开视野后的连续回望；
- 大于 24° 的动作/视角泛化；
- 多对象、开门、复杂放置或背包系统；
- 通用 3D memory、跨开放世界泛化、实时帧率；
- “Visual Coupler 以极少参数独立解决一致性”的叙事。

这些应在 H14 PASS 后作为新的研究线重新建立 Dev/Test，而不是混入当前的
论文收束实验。
