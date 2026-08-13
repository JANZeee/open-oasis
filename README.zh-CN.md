# StateSpine-OASIS

**面向冻结生成式世界模型的权威状态交互系统。**

<a href="./README.md"><kbd>English</kbd></a>
<a href="./README.zh-CN.md"><kbd><strong>简体中文</strong></kbd></a>

> 在虚幻的生成世界里，尝试掌握一丝确定性。

[观看 Demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
· [复现结果](#复现)
· [阅读结果边界](docs/RESULTS_AND_LIMITATIONS.md)
· [2026 年 7 月研究更新](reproduction/research_2026_07/README.md)
· [2026 年 8 月研究更新](#2026-年-8-月研究更新)

![Fixed-f02 闭环阶段](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)

## 2026 年 8 月研究更新

**更新日期：2026-08-13。** 上面的 fixed-f02 紧凑可复现版本保持不变。
最新研究分支将交互契约从单次破坏扩展到落地的**破坏—放置**闭环，并进一步
检验新的 reference-conditioned Visual Coupler 能否修复局部生成边界。

| 更新内容 | 结果 | 证据边界 |
|---|---:|---|
| State Spine V2 落地交互 | 对象生命周期 `0 → 1 → 2`；物品栏 `0 → 1 → 0`；6 个地面 Train 场景通过 | 真实 Minecraft 采集与确定性重放 |
| H16 State Spine 合同基准 | 覆盖合法破坏—放置，以及未命中、错误工具、未攻击、非法放置、无库存放置；材料为 dirt/oak log/stone | **48/48** 预注册真实 Minecraft 回合通过 |
| H12 版本匹配视觉路由 | destroyed ROI MAE 改善 **11.24%**；placed ROI MAE 改善 **31.84%** | 固定场景存在有效视觉信号，但未通过严格局部性门槛 |
| H13 双流 DDIM 局部锁定 | 允许区域外的 latent 恢复为成对冻结 OASIS 分支 | 部分成立；placed 边界门槛未通过 |
| H15 边界残差 Visual Coupler | **238,914** 个可训练参数；placed 内边界 MAE 仅改善 **0.71%**，预注册目标为 **5%** | **NO-GO**；安全且局部，但视觉作用不足 |

### 新的破坏—放置演示

![破坏、物品栏增加、转向、放置、物品栏减少及再次转向](reproduction/research_2026_08/evidence/break_place_hud_contact.png)

**[▶ 观看 6.7 秒破坏—放置 Demo](reproduction/research_2026_08/evidence/break_place_hud_demo.mp4)**

演示过程为：
`目标存在 → 破坏 → 物品栏 +1 → 小幅转向 → 放置 → 物品栏 -1 → 再次转向`。
世界画面来自冻结 OASIS 与版本匹配的局部视觉参考条件；HUD、手部、工具、
十字准星和精确数量只属于最终展示层，目标方块没有使用传统代理渲染。
它仍是固定场景下的 endpoint 展示，不是自然连续 rollout，也不代表 H15
已经成为有效的视觉模型。

### 最新学习模块结果

![H15 独立 Dev 定量结果](reproduction/research_2026_08/evidence/h15_boundary_result_summary.svg)

H15 保持了局部性，也没有引入新的全局漂移，但学到的边界修复幅度太小，
不足以支持视觉成功结论。完整代码、实验协议、正结果与保留的负结果均位于
[`release/state-spine-visual-coupler`](https://github.com/JANZeee/statespine-oasis/tree/release/state-spine-visual-coupler)
研究分支。

### 8 月 13 日结论

新增证据支持一个刻意收窄的结论：**在受控的单目标 Minecraft 场景中，State Spine
能确定性地执行由准星和工具门控的破坏—放置—库存状态转换。** 视觉路径仍是固定
场景、参考条件化的机制；H12/H13/H15 不足以证明通用的学习型 Visual Coupler、
连续 rollout 一致性、离屏记忆或跨场景视觉泛化。

- [H16 48 回合真机合同报告](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md)
- [H12/H13/H15 视觉证据统一登记](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md)
- [当前范围与收束计划](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_PROJECT_STATUS_AND_CONVERGENCE_PLAN_2026-08-13.md)

## 项目缘起

生成式世界模型正受到游戏行业的广泛关注。但在长时序、动作条件生成等交互场景中，现有方法仍可能出现视觉漂移、状态不一致或交互逻辑失配等问题，会影响游玩体验。另一方面，若模型仅进行视觉内容生成而缺乏动作—状态—反馈闭环，那就是纯粹的不好玩了。

我对世界模型的了解其实并不多也不久，因为虽然概念提出的很早，但它真正落地和引起人们兴趣也只是近两年的事情。挺早之前，当我第一次看到生成世界模型的演示画面，当时那个demo还没有交互能力，我就在想，让传统游戏引擎和逻辑与生成式模型的融合。它既能让玩家体验生成式世界带来的动态性与新鲜感，也能借助传统游戏引擎在规则、状态管理和交互反馈上的确定性，保留稳定、可控的游戏体验。

我想到：能否引入一个传统的状态机，为生成式世界模型提供明确的状态约束与规则校验，使其在物体存在性、交互条件、事件顺序和因果关系等方面保持一致；再通过一个“桥接层”，将这些结构化状态与模型的生成过程连接起来，为原本缺乏交互能力的世界模型赋予新的交互方式。 这种桥接层并不取代生成模型，而更像是一种增强义体：它保留模型生成世界时的开放性与新鲜感，同时为其补充可验证的规则、记忆和反馈机制。就像《赛博朋克 2077》中的‘斯安威斯坦’和‘克伦齐科夫’，它们并非重塑人的全部能力，而是在原有身体基础上扩展行动与反应的边界。

有趣的是，这个想法算是我的‘灵光一现’，尽管在其他方面，已经有类似的工作存在，可我还是想试着去做一下，一是给自己一个答案：这种想法真的能实现吗，二是：现在的ai这么厉害，能理解和帮到我的idea吗。三是：做很多生成模型的研究都需要大量数据和算力，我这种想法，能不能减少对这些的依赖呢？于是我把所有的研究内容和过程，包括数据采集、训练、推理，都限定在了我买的macbook pro m2pro里——它是我实习第一个月工资买的。听起来像是‘努力让四两拨千斤’，很荒谬吧！

## 项目框架

在本项目的框架中，传统状态机负责维护物体状态、交互前提、事件结果与物品栏等可验证信息；生成式世界模型则根据玩家动作和当前视觉上下文生成后续画面。我们设计的桥接层将状态机中的结构化状态映射为对生成过程的条件约束，使对象的出现、消失、交互结果及后续回访能够与逻辑状态保持一致。

为验证这一思路，我们以一个固定场景中的“观察—离开视野—返回—破坏—再次返回”任务为例，考察系统能否同时保持视觉连续性、交互逻辑一致性和状态可追踪性。

我构建了一个 State Spine，用于维护世界中对象的存在状态、交互事件和物品栏变化；同时设计 Visual Coupler，将这些状态信息注入生成式世界模型的推理过程。这样，模型不仅能够生成连续的游戏画面，也能够在玩家交互后，对应地呈现对象被保留、破坏或再次访问后的视觉结果。

对象一致性也是交互式生成世界模型中的关键问题。玩家离开某个物体的视野后再返回时，模型不仅需要快速生成画面，还应保持该物体的位置、外观和交互结果与先前状态一致。为此，我通过 State Spine 记录对象状态，并利用桥接层将这些状态信息反馈到生成过程中，使对象能够在后续视角中以更一致的方式被重新呈现；当对象被破坏后，系统也应避免其在后续画面中错误重现。

![State Spine–Visual Coupler 架构](reproduction/fixed_f02/evidence/system_overview.png)

### 当前实现的技术边界

- **State Spine** 是唯一的权威事实来源，维护相机、中心射线命中、对象身份与存在性、破坏进度、工具、事件、物品栏和状态版本。
- **Visual Coupler** 把结构化状态映射为 OASIS token 上的局部条件更新。
- 完整系统还使用版本匹配的局部 latent transport，将完整对象或已破坏背景的局部视觉参考投影到当前视角。
- OASIS 与 VAE 全程冻结。
- 手部、工具、十字准星和物品栏只在最终展示阶段由传统渲染合成，不反馈给 OASIS，也不绘制或遮盖目标方块。

## 推理优化

此外，我还尝试对生成式世界模型的推理过程进行加速。由于世界模型需要持续根据玩家动作生成后续画面，推理速度会直接影响交互体验。为此，我复用连续生成过程中不随时间步变化的上下文计算结果，并结合滚动上下文与缓存机制，减少重复的模型前向计算。在尽量保持生成结果一致性的前提下，这一优化降低了单帧生成的计算开销，使系统更接近实时交互所需的响应速度。

报告配置使用 8 帧上下文、DDIM 10 步和 exact window。在 Apple Silicon/MPS 的 canonical run 中，记录到的 OASIS 平均耗时约为 **1.68 秒/帧**。这只是本地研究实现的运行记录，不是官方 OASIS 部署基准，也尚未达到实时游戏帧率。

## 闭环实验

在实验中，我通过一个固定场景的闭环交互任务，验证系统能否在视角离开并返回后维持对象状态的一致性，并在对象被破坏后避免其在后续画面中错误重现。

本次可复现轨迹共有 83 帧：

```text
观察完整方块
→ 转头让方块离开视野
→ 返回并确认方块仍然存在
→ 十字准星命中并使用正确工具攻击
→ State Spine 将方块标记为 destroyed，物品栏恰好 +1
→ 再次转头离开
→ 返回并确认方块没有错误复活
```

中心射线未命中、工具错误或没有攻击时，State Spine 不允许破坏事件发生。因此，视觉结果并不是单纯把某块像素抹掉，而是由权威状态决定“应该发生什么”，再由视觉路径尝试生成与该事实一致的画面。

### 演示与对照

**带完整 HUD 的交互闭环**

![带完整 HUD 的固定场景交互闭环](reproduction/fixed_f02/evidence/closed_loop_hud.gif)

目标方块先被观察，随后离开视野，第一次回望时仍然存在；State Spine
确认攻击有效后，方块被破坏，并在第二次回望时保持消失。手部、工具、十字准星和
物品栏属于传统渲染的展示层；目标方块与破坏后的背景由冻结 OASIS 配合 Visual
Coupler 和局部视觉记忆生成。

**五路组件归因**

![五路组件归因实验](reproduction/fixed_f02/evidence/attribution_5way.gif)

`A` = 仅 Coupler，`B` = 完整系统但关闭 reference corrector，
`C` = 完整系统，`D` = 完整系统但关闭 adaptive scope，
`E` = 仅 transport。五路实验使用相同的固定 `f02` 场景、seed 和轨迹，
只用于区分当前原型内部各组件的贡献，不代表跨场景泛化。

- [闭环原始 MP4](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
- [五路消融原始 MP4](reproduction/fixed_f02/evidence/attribution_5way_blinded.mp4)
- [未引入本项目模块的 OASIS 对照](reproduction/fixed_f02/evidence/official_oasis_full_window.mp4)
- [完整阶段图](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)
- [机器可读的三 seed 结果](reproduction/fixed_f02/evidence/multiseed_report.json)
- [组件归因与消融结果](reproduction/fixed_f02/evidence/attribution_report.json)

**最新完整 HUD 演示（2026 年 7 月）**

![最新完整 HUD 演示](reproduction/research_2026_07/evidence/complete_hud_demo_contact.png)

这一版汇总了固定场景的完整交互闭环，包括生成世界画面和隔离的传统 HUD 展示层。它仍是对同一受控任务的展示，不代表新的跨场景结果。

- [最新完整 HUD Demo（MP4）](reproduction/research_2026_07/evidence/complete_hud_demo.mp4)
- [封面帧](reproduction/research_2026_07/evidence/complete_hud_demo_cover.png)

### 系统规模

| 组件 | 职责 | 参数量 | 状态 |
|---|---|---:|---|
| State Spine | 命中、对象状态、工具、物品栏、版本 | 0 | 确定性 |
| Visual Coupler V5 | 状态条件下的局部 OASIS token 更新 | 160,593 | 训练后冻结 |
| Reference corrector + adaptive scope | 固定场景局部参考修正 | 658 | 训练后冻结 |
| **全部新增学习参数** | 轻量视觉接口 | **161,251** | **主干的 0.0193%** |
| OASIS + VAE | 视觉生成主干 | 837,189,952 | 始终冻结 |

参数量小并不意味着 Visual Coupler 单独解决了视觉一致性。现有消融显示，版本匹配的局部 latent transport 对最终效果同样关键。因此，本项目更准确的定位是：**确定性状态系统、局部视觉记忆、轻量可学习接口和冻结生成器组成的固定场景混合系统**。

## 当前结果

实验结果看起来还不错，该方法能够在固定场景的2次视角离开与返回过程中，较稳定地维持对象的视觉状态与逻辑状态一致；在破坏交互发生后，系统能够正确更新物品栏，并在后续回访中保持对象消失的结果。  这个结果或许至少能表明，传统状态机与生成式世界模型的结合是一条可行的探索和优化路径：生成模型负责创造开放、动态的视觉世界，状态系统则为交互提供稳定、可验证的逻辑基础。

固定 `f02` 场景的三个扩散随机种子 `2026071502 / 2026071503 / 2026071504` 得到：

| 指标 | 结果 |
|---|---:|
| 可见 intact 帧中的目标检测率 | **100%** |
| destroyed 状态下检测到的复活率 | **0%** |
| intact / destroyed A/B 状态判断 | **100% / 100%** |
| 破坏事件、物品栏和状态版本正确 | **3 / 3 rollouts** |
| intact 路径 ROI MAE 相对下降 | **49.57%** |
| destroyed 路径 ROI MAE 相对下降 | **28.69%** |
| State Spine 平均单步耗时 | **0.032 ms**（canonical seed） |

### 2026 年 7 月研究更新

最早的 fixed-f02 release 使用同源、reference-conditioned 的视觉诊断。后续工作没有扩大最终主张，但明显补强了证据链，并更准确地定位了失败原因：

| 研究 | 结果 | 正确解释 |
|---|---|---|
| 独立 Minecraft GT | 一个新相机轨迹上，intact/destroyed ROI MAE 分别降低 **41.38% / 21.58%** | 评分不再依赖注入 latent，但仍是同一 f02 arena |
| 单锚点记忆 | 禁用逐帧测试轨迹 reference bank 后，左右 destroyed ROI/boundary 分别改善 **48.98% / 31.20%** 与 **43.92% / 28.29%** | 一个场景级稀疏校准锚点可支持这两条轨迹 |
| 独立 GT 下的 2×2 归因 | State only `37.23`、Coupler only `37.95`、sparse memory `17.10`、complete `14.92` destroyed ROI MAE | memory/transport 是主机制；学习栈提供较小但一致的局部清理增益 |
| 第二场景与六场景 v7 | f05 transfer 与四个 v7 Dev checkpoint 均为 **NO-GO** | 当前学习到的 cleanup 不是跨场景、跨材质泛化能力 |

![独立 GT 下的因子归因](reproduction/research_2026_07/evidence/phase2_factorial_right_contact.png)

后续机制实验还表明：State Spine 的空间 blueprint 确实比抹去空间排列的对照更有帮助；对象坐标对齐的 *oracle* residual transport 也能明显改善边界。但当历史只能来自模型自己预测的 residual，或使用共享 canonical anchor 时，严格门槛仍未通过。这说明当前瓶颈主要是局部去遮挡与连续 rollout 记忆，而不是简单的二维投影误差。

- [研究更新的图、视频与机器可读报告](reproduction/research_2026_07/README.md)
- [完整结果与局限](docs/RESULTS_AND_LIMITATIONS.md)

## 局限

当然这一方法仍存在明显局限。当前实验仅在固定场景、固定对象和有限交互轨迹下验证，尚不能说明系统具备跨场景、跨对象或通用三维记忆能力。桥接层依赖预先定义的状态和局部参考信息；当场景结构、视角变化或交互类型显著超出设定范围时，生成画面仍可能出现漂移、局部形变或不符合预期的视觉残留。  再简单讲一下做得不好的地方，在某些预定义范围下，状态机能够保证逻辑结果正确，但不能完全消除生成模型自身的视觉不稳定性。例如在大角度视角变化或对象被破坏后的回访过程中，仍可能出现短暂的纹理残留、边缘伪影，甚至类似被破坏对象的局部结构。如何进一步提升系统在复杂视角变化下的视觉稳定性，以及如何将其推广到更多场景、对象和交互类型，是我今后在这类项目中需要重点思考的优化方向。

### 关于指标的补充说明

三个 seed 只检验扩散采样随机性，不代表跨场景泛化。最早的评估是 reference-conditioned diagnostic：注入使用的 latent reference 与评分使用的 RGB target 虽然不是同一个张量，但都来自同一对 `f02` intact/destroyed 图像。后续增加了同一 f02 arena 的独立 Minecraft GT 评分，解决了那条轨迹的评分同源问题，但没有把系统变成跨场景结果。第二微场景和六 Train / 三 Dev 的实验均未通过视觉迁移门槛。当前成果仍是工程化、对象中心的局部视觉记忆原型，不是已经学得的通用世界一致性。

## 最后

最后，感谢能倾听我想法，并和我交流，给予我帮助的人。感谢ai让一个普通小孩的异想天开的实现成为可能。我只是偶然对这条路径产生了兴趣，并尝试实现了一个非常简单的原型。但我相信，有一天，如果生成式世界模型与传统游戏系统的融合能够真正成熟，它或许会带来一种很有趣的游戏体验。《头号玩家》中“绿洲”式的虚拟世界有一天能够在现实中落地，我想我会成为它的忠实玩家。

## 复现

报告使用 Python 3.12 与 Apple Silicon/MPS。基础权重体积较大，因此没有包含在仓库中。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"

# 不下载 OASIS 权重也能执行
python scripts/run_demo.py --check-only
python scripts/run_tests.py

# 下载官方基础权重并运行 canonical demo
python scripts/download_weights.py
python scripts/run_demo.py --config configs/fixed_f02.yaml
```

三 seed 聚合与组件消融：

```bash
python scripts/evaluate_multiseed.py
python scripts/evaluate_ablation.py
```

## 仓库结构

```text
configs/          固定 f02 配置
docs/             方法、复现、数据、结果与局限
reproduction/     Checkpoint、固定 f02 输入、报告和 Demo
  research_2026_07/  后续研究的精选证据与机器可读报告
  research_2026_08/  破坏—放置演示与 H15 结果图
scripts/          用户入口命令
tests/            轻量契约测试与小型 fixture
src/open_oasis/   可安装源码包
  oasis/          冻结 OASIS 模型与推理
  state_spine/    确定性交互状态
  visual_coupler/ 状态到视觉的轻量耦合
  presentation/   HUD 与视频工具
  evaluation/     闭环、多 seed 和归因评估
  training/       保留的辅助训练组件
```

默认分支保留紧凑、可复现的 fixed-f02 release。更完整的研究代码与工作日志（包括多场景与连续记忆探索）保存在
[`release/state-spine-visual-coupler`](https://github.com/JANZeee/statespine-oasis/tree/release/state-spine-visual-coupler)
分支；更早的完整历史保留在
[`archive/full-experiment-history`](https://github.com/JANZeee/statespine-oasis/tree/archive/full-experiment-history)。

## 技术文档

- [方法](docs/METHOD.md)
- [复现细节](docs/REPRODUCIBILITY.md)
- [结果与局限](docs/RESULTS_AND_LIMITATIONS.md)
- [数据、权重与许可](docs/DATA_AND_LICENSE.md)

为兼容既有 checkpoint，部分 Python 类名仍保留历史命名。当前术语中，WorldBridge 对应 **State Spine**，Spatial/State Adapter 对应 **Visual Coupler**。
