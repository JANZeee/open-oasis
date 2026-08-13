# State Spine–Visual Coupler 项目现状与收束计划

**日期：** 2026-08-13
**用途：** 统一当前目标、证据、局限与后续执行顺序，停止不再回答核心问题的探索。

## 1. 项目现在是什么

本项目是一个面向冻结生成式世界模型的、权威状态驱动的混合交互原型。

- **State Spine** 是唯一权威事实来源，维护中心射线命中、工具、对象存在性、
  破坏/放置事件、库存和对象生命周期版本。
- **OASIS + VAE** 始终冻结，负责世界画面生成。
- **Visual Coupler / local visual routing** 尝试让冻结 OASIS 的局部画面服从
  State Spine 选择的对象状态。
- 手部、工具、准星、HUD 和精确数字只在展示层传统渲染，不反馈生成过程，也不
  允许传统代理方块伪造世界状态。

当前系统不是完整 Minecraft、通用世界记忆或实时游戏。它是一个固定场景、单目标
方块、有限视角下的可审计研究原型。

## 2. 最终目标应如何收窄

### 近期可完成目标

形成一篇严谨的系统/案例研究论文，回答两个问题：

1. 外部确定性状态系统能否为冻结生成世界模型提供可验证的
   `present -> destroyed -> placed` 交互生命周期？
2. 在固定、按场景校准的条件下，版本匹配局部视觉参考能在多大程度上使 OASIS
   endpoint 服从该状态；它又在哪里失败？

建议最终结论：

> 在固定场景和单目标方块条件下，State Spine 能确定性地执行准星/工具门控的
> 破坏—放置—库存生命周期。版本匹配的局部视觉路由可改善冻结 OASIS 的状态
> endpoint 保真度，但当前小型 Visual Coupler 未学得有实际意义的通用边界补全，
> 连续大角度回望与跨场景视觉泛化仍未解决。

### 长期愿景，但不再作为当前论文验收条件

- 对象完全离开视野后的自然连续回望；
- 多对象、开关门、复杂放置与物理；
- 跨场景、跨材质的视觉泛化；
- 实时运行；
- 不依赖场景参考库的通用三维记忆。

## 3. 已完成的进展

### 3.1 逻辑与真实交互：成立

| 证据 | 结果 | 结论 |
| --- | --- | --- |
| 旧 fixed-f02 状态重放 | 36 episodes，1,116 次逐帧重放无状态不匹配 | State Spine 基础确定性成立 |
| H9-A 真机控制 | 4/4 预注册分支通过，包含合法破坏/放置、错误工具与非法放置 | 因果门控成立 |
| H10-B 地面数据 | 6/6 场景通过，覆盖 dirt/oak log/stone | 地面破坏—放置数据与 voxel 版本对齐 |
| **H16 真机合同基准（2026-08-13）** | **48/48 通过：dirt/oak log/stone；含 30 条受控反事实** | **准星、工具、库存与放置前提均被 State Spine 审计并 fail-closed** |
| 生命周期 | `0 -> 1 -> 2` | present、destroyed、re-placed 可审计 |
| 库存账本 | `0 -> 1 -> 0` | 破坏恰好增加一次，放置恰好消耗一次 |
| 冻结与中性 | 多轮 zero gate/mask/map RGB 与 latent 逐位中性 | 插件关闭时不污染 OASIS |

### 3.2 旧 fixed-f02 大角度闭环：演示成立，机制受限

旧结果展示了完整方块回望、破坏、库存增加和 destroyed 回望不复活。它证明
固定场景中的状态闭环可以被工程实现，但视觉成功主要依赖版本匹配 keyframe/local
latent transport。中间转头帧仍有变形、漂移和纹理残留，不能表述成 Coupler 独立
学得连续三维记忆。

### 3.3 H12 版本匹配视觉路由：固定场景视觉信号成立

H12 使用分离的 R reference 与 E scoring 会话，E RGB 不进入参考库或 VAE 输入。

| 状态 | Frozen OASIS ROI MAE | H12 map ROI MAE | 改善 | 局部性 |
| --- | ---: | ---: | ---: | --- |
| destroyed | 0.05025 | 0.04460 | 11.24% | 通过 `1/255` |
| placed | 0.08024 | 0.05469 | 31.84% | 失败：0.00466 > `1/255` |

因此，正确生命周期参考确实包含有用视觉信号，但 H12 不是严格局部控制，也不是
连续 rollout 或通用记忆。

### 3.4 H13 双流锁定：局部性基本解决，边界仍失败

H13 在每个 DDIM step 后把允许区域外 latent 逐位恢复为成对 Frozen OASIS 分支。
destroyed/placed ROI 相对 Frozen 分别改善 12.36%/32.29%，mask 外变化通过阈值；
但 placed 的 5px 内边界相对 H12 恶化 3.00%，超过预注册的 2% 上限。

这是“ROI 保真度—严格局部性—边界自然度”之间存在真实权衡的部分正结果，正式
状态仍为 NO-GO。

### 3.5 H15 learned boundary Coupler：清晰负结果

H15 新采 3 个 Train-RQ 场景和 1 个独立 Dev-R/E 对，训练 238,914 参数的
reference-conditioned boundary residual Visual Coupler。OASIS/VAE 冻结，所有实现、
信息隔离和局部性控制通过。

| 状态 | ROI 改善 | 0–5px 内边界改善 |
| --- | ---: | ---: |
| intact | 2.34% | 0.80% |
| destroyed | 1.59% | 1.24% |
| placed | 2.11% | **0.71%** |

placed 内边界预注册门槛为 5%，实际仅 0.71%。关闭 direct-reference token 输入后
结果几乎不变，说明 Coupler 没有独立学会有意义的 reference fusion。H15 应保留为
负消融，不再继续扫 loss、gate、卷积核、参数量或训练步数。

### 3.6 当前演示

当前最清楚的 demo 展示：

```text
目标存在 -> 破坏 -> 库存 +1 -> 小幅转向
         -> 放置 -> 库存 -1 -> 再次小幅转向
```

它使用 Frozen OASIS + H12 version-matched routing，HUD 为传统展示层。它可说明
交互状态和画面 endpoint 的最小闭环，但由离散关键帧组成，不是自然连续视频，也
没有使用 H15 作为成功模块。

## 4. 当前局限与根本瓶颈

### 4.1 基础模型瓶颈

OASIS 对真实 Java Minecraft 相机动作的跟随能力有限，大角度 rollout 会发生几何
变形、纹理漂移和上下文自污染。一个只允许写入约 2–4% latent 区域的小模块无法
同时修复全局相机运动和局部去遮挡。

### 4.2 视觉机制依赖离线参考

当前最好视觉效果来自按 scene/object/version/yaw 检索的只读参考，而非模型自己
学习出的通用对象记忆。该机制需要 per-scene calibration，不能推广成开放世界能力。

### 4.3 Coupler 的独立贡献没有成立

H11、H15 和此前多轮 residual/completion 结果共同表明，当前轻量 Coupler 的主要
问题不是简单的参数不足，而是输入信号、冻结主干和生成边界之间的机制不匹配。
继续扩大同类数据或延长相同训练，预期收益很低。

### 4.4 视觉评价范围有限

H12/H13 是单固定场景、小角度 pose-indexed endpoint；H15 虽有独立 Dev-R/E，仍
只有一个 Dev scene。解析投影 ROI 适合诊断，但不是跨场景实例分割或通用视觉评估。

### 4.5 演示不是连续 rollout

当前破坏—放置视频把多个独立生成 endpoint 持帧拼接。交互逻辑是真实的，world
frame 也是 OASIS 输出，但不能据此声称自然实时交互或连续视角记忆。

### 4.6 性能与设备

M2 Pro 16GB 上 canonical OASIS 约 1.68 秒/帧；两流 DDIM 还会接近双倍主干前向。
当前结果是本地可运行研究原型，不是实时系统。

## 5. 现在应停止的工作

1. 不再调 H15 的 loss、gate、kernel、hidden width、参数量或 update 数；
2. 不再扫描 noisy-map strength、mask 膨胀、epsilon 或 anchor 选择；
3. 不再用现有 OASIS 强行追求大角度离屏回望；
4. 不扩展多方块、门、复杂物理、LoRA 或完整游戏循环；
5. 不再为同一固定 demo 反复制作包装版本；
6. 不打开或重用已封存 Test 做算法选择；
7. 不因为某个指标接近门槛而事后降低阈值。

## 6. 唯一建议的下一步主线：论文证据收束

不再提出新视觉算法。接下来只完成三个有限阶段。

### 阶段 A：State Spine 合同扩展评估

目的：把已经成立的系统主贡献从少量 pilot 提升为论文主表。

固定 48 个真实 Minecraft trial，覆盖 dirt/oak log/stone 与三种已受控的 grounded P4 几何：

| 类别 | 数量 | 预期 |
| --- | ---: | --- |
| 正确工具 + 中心命中 + break/place | 18 | 成功，库存 `0->1->0`，version `0->1->2` |
| 准星未命中 | 9 | 不破坏 |
| 错误工具 | 9 | 不破坏 |
| 不攻击 | 6 | 不破坏 |
| 非法放置面/无支撑 | 3 | 不放置 |
| 无库存放置 | 3 | 不放置 |

每个 trial 只记录 receipt、voxel delta、event、inventory、version 和 replay hash。
不运行 OASIS、不训练模型、不新增视觉机制。通过标准为零逻辑错误。

**执行结果（2026-08-13）：** 全部 48/48 通过。18 条正确工具+中心命中回合均完成
`present -> destroyed -> placed`、库存 `0->1->0` 和生命周期 `0->1->2`；30 条反事实
（未命中、错误工具、未攻击、非法放置、无库存）全部保持预期的零误破坏或零误放置。
每条回合还通过了 20 次确定性 State Spine 重放一致性检查。机器可读结果位于
`outputs/state_spine_h16_contract_benchmark/report.json`。

### 阶段 B：统一现有视觉证据

不再生成新模型结果，只统一整理 Frozen OASIS、H12、H13、H15：

- 一张主结果表：ROI、inner/outer boundary、mask 外变化、状态版本对照；
- 一张统一联系图：相同状态和 yaw 下的 Frozen/map/lock/Coupler/stale；
- 一张机制消融图：correct version 与 stale version；
- 明确标注 H12/H13/H15 的不同数据 split，禁止横向伪统计；
- 对现有匿名 crop 做一次小规模盲评，仅作为补充证据。

这一步不选择新 checkpoint，不重新运行 Test，不改变阈值。

**B1 执行结果（2026-08-13）：** 已完成只读统一登记。产出 7 行不可 pooled 的
机器可读 H12/H13/H15 指标、CSV 与联系图；明确保留 H12 placed locality、H13 placed
boundary、H15 Coupler 三个 NO-GO。见
`research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md`。不再需要新的视觉训练。

### 阶段 C：论文与发布收束

论文定位为：

> A state-authoritative hybrid interaction system for a frozen generative world
> model, with fixed-scene reference-conditioned visual routing and an explicit
> analysis of where lightweight learned coupling fails.

最终交付：

1. 论文新版：主张、方法、合同实验、视觉正结果、H13/H15 负结果与局限；
2. 一个 canonical 破坏—放置 demo；
3. 一份机器可读结果总表；
4. State Spine 48-trial contract benchmark；
5. GitHub 默认分支与 research branch 的一致更新。

## 7. 执行顺序与停止条件

```text
A1 冻结现有 H9–H15 evidence register
  -> A2 运行 48-trial State Spine 合同评估
  -> B1 汇总已有视觉指标/图，不训练
  -> B2 可选小规模匿名盲评
  -> C1 修改论文
  -> C2 发布 canonical artifact
  -> 项目当前阶段结束
```

停止条件：

- 若 48-trial 出现逻辑错误，只修 State Spine 合同并重跑对应预注册 trial；不进入
  视觉算法修改。
- 若视觉汇总不能支持 learned Coupler 正贡献，保留 NO-GO，不重训。
- 完成论文、benchmark、demo 和 release 后，当前 OASIS 主干路线正式封存。
- 只有在未来更换具备更强动作跟随/空间记忆的 backbone，或获得可运行的显式 3D
  memory 机制时，才另立新项目重新开启大角度回望研究。

## 8. 对当前成果的准确评价

本项目已经完成了一个有价值的最小系统原型，并产生了可复现的正负证据。最强的
科研价值不是“用 20 万参数解决了世界模型记忆”，而是：

1. 把生成画面与权威交互状态明确解耦；
2. 在真实 Minecraft 事件上完成可审计的破坏—放置—库存闭环；
3. 证明版本匹配视觉参考对冻结 OASIS 的固定场景 endpoint 有效；
4. 通过独立 R/E、严格中性和多轮 NO-GO，明确指出轻量 Coupler、局部 transport
   与冻结 OASIS 在边界补全和连续记忆上的能力上限。

这足以形成一篇诚实的 workshop / system case-study / technical paper。以当前视觉
泛化和连续 rollout 证据，不足以支撑通用世界模型记忆或顶级主会级算法主张。
