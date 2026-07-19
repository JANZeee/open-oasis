# Open OASIS: State Spine–Visual Coupler

> 在虚幻的生成世界里，尝试掌握一丝确定性。

一个在消费级本地硬件上完成的研究原型：用确定性的 **State Spine**
维护交互事实，通过轻量 **Visual Coupler**、局部 latent transport
与冻结的 **OASIS** 连接。

[中文](#中文) · [English](#english) ·
[观看 Demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4) ·
[复现方法](#复现) · [结果边界](docs/RESULTS_AND_LIMITATIONS.md)

![Fixed-f02 closed-loop stages](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)

## 中文

### 为什么做这个项目

生成式世界模型正受到游戏行业的广泛关注。但在长时序、动作条件生成等
交互场景中，现有方法仍可能出现视觉漂移、状态不一致或交互逻辑失配，
从而影响游玩体验。另一方面，如果模型只生成视觉内容，却没有
“动作—状态—反馈”的闭环，那就纯粹地不好玩了。

我接触世界模型的时间其实并不长。这个概念虽然很早就被提出，但真正以
可游玩生成世界的形式落地并引起广泛兴趣，主要还是近几年的事情。很早
之前，当我第一次看到一个尚不具备交互能力的生成世界 demo 时，我就在想：
能否把传统游戏引擎的逻辑与生成模型结合起来？这样既能让玩家体验生成式
世界带来的动态性与新鲜感，也能借助传统游戏系统在规则、状态管理和交互
反馈上的确定性，保留稳定、可控的游戏体验。

我的具体想法是：引入一个传统状态系统，为生成式世界模型提供明确的状态
约束与规则校验，使物体存在性、交互条件、事件顺序和因果关系保持一致；
再通过一个“桥接层”，把结构化状态连接到模型的生成过程，为原本缺少可靠
交互能力的视觉世界增加新的交互方式。

这个桥接层并不取代生成模型，更像是一种增强义体：它保留模型生成世界时
的开放性与新鲜感，同时补充可验证的规则、记忆和反馈机制。就像
《赛博朋克 2077》中的“斯安威斯坦”和“克伦齐科夫”，它们并非重塑人的
全部能力，而是在原有身体基础上扩展行动与反应的边界。

这个想法算是我的一次“灵光一现”。尽管其他方向已经存在相近工作，我仍然
想亲自试一试，给自己三个答案：

1. 这种想法真的能实现吗？
2. 今天的 AI 能否理解并帮助实现我的 idea？
3. 许多生成模型研究都需要大量数据和算力，这种混合方案能否减少对它们的
   依赖？

于是，我把数据采集、训练和推理都限制在自己的 **16 GB MacBook Pro
M2 Pro** 上——这是我用第一份实习第一个月的工资买下的电脑。听起来有点像
努力让“四两拨千斤”，甚至有些荒谬，但这也正是这个项目的实验条件。

### 核心构想

在这个项目中，**State Spine** 是唯一的权威事实来源。它负责维护相机状态、
中心射线命中、对象身份与存在性、破坏进度、工具、事件、物品栏和状态版本。
生成式世界模型则根据玩家动作和当前视觉上下文继续生成画面。

**Visual Coupler** 将 State Spine 的结构化状态映射为 OASIS token 上的局部
条件更新。完整系统还使用版本匹配的局部 latent transport，把完整对象或
已破坏背景的局部视觉记忆投影到当前视角。OASIS 与 VAE 全程冻结，不重新
训练 8.37 亿参数的生成主干。

手部、工具、十字准星和底部物品栏由传统渲染层稳定绘制，但它们只在最终
展示阶段合成：不会反馈给 OASIS、不会修改 world latent，也不会绘制或遮盖
目标方块。目标方块的保留、破坏、消失和回访结果仍来自 OASIS 视觉路径。

![State Spine–Visual Coupler architecture](reproduction/fixed_f02/evidence/system_overview.png)

### 最小闭环

为了验证这个想法，我没有试图构建完整 Minecraft，而是选择了一个固定场景、
一个目标方块、一种正确工具和一个物品栏格，运行一条 83 帧的闭环轨迹：

```text
观察完整方块
→ 转头让方块离开视野
→ 返回并确认方块仍然存在
→ 十字准星命中并使用正确工具攻击
→ State Spine 将方块标记为 destroyed，物品栏恰好 +1
→ 再次转头离开
→ 返回并确认方块没有错误复活
```

中心射线未命中、工具错误或没有攻击时，State Spine 不允许破坏事件发生。
因此，视觉结果并不是单纯把某块像素抹掉，而是由权威状态决定“应该发生
什么”，再由视觉路径尝试生成与该事实一致的画面。

**演示与对照**

- [最终闭环 Demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
- [未引入本项目模块的 OASIS 对照](reproduction/fixed_f02/evidence/official_oasis_full_window.mp4)
- [完整阶段图](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)
- [机器可读的三 seed 结果](reproduction/fixed_f02/evidence/multiseed_report.json)
- [组件归因与消融结果](reproduction/fixed_f02/evidence/attribution_report.json)

### 系统规模

| 组件 | 职责 | 参数量 | 状态 |
|---|---|---:|---|
| State Spine | 命中、对象状态、工具、物品栏、版本 | 0 | 确定性 |
| Visual Coupler V5 | 状态条件下的局部 OASIS token 更新 | 160,593 | 训练后冻结 |
| Reference corrector + adaptive scope | 固定场景局部参考修正 | 658 | 训练后冻结 |
| **全部新增学习参数** | 轻量视觉接口 | **161,251** | **主干的 0.0193%** |
| OASIS + VAE | 视觉生成主干 | 837,189,952 | 始终冻结 |

参数量小并不意味着 Visual Coupler 单独解决了视觉一致性。现有消融显示，
版本匹配的局部 latent transport 对最终效果同样关键。因此，本项目更准确的
定位是：**确定性状态系统、局部视觉记忆、轻量可学习接口和冻结生成器组成的
固定场景混合系统**。

### 推理优化

世界模型需要持续根据玩家动作生成后续画面，推理速度会直接影响交互体验。
我复用了连续生成中不随当前 DDIM 去噪步变化的上下文计算结果，并结合滚动
上下文与时序注意力 KV cache，减少重复的全窗口前向计算。

报告配置使用 8 帧上下文、DDIM 10 步和 exact window。在 Apple
Silicon/MPS 的 canonical run 中，记录到的 OASIS 平均耗时约为
**1.68 秒/帧**。这只是本地研究实现的运行记录，不是官方 OASIS 部署基准，
也尚未达到实时游戏帧率。

### 当前结果

固定 `f02` 场景的三个扩散随机种子
`2026071502 / 2026071503 / 2026071504` 得到：

| 指标 | 结果 |
|---|---:|
| 可见 intact 帧中的目标检测率 | **100%** |
| destroyed 状态下检测到的复活率 | **0%** |
| intact / destroyed A/B 状态判断 | **100% / 100%** |
| 破坏事件、物品栏和状态版本正确 | **3 / 3 rollouts** |
| intact 路径 ROI MAE 相对下降 | **49.57%** |
| destroyed 路径 ROI MAE 相对下降 | **28.69%** |
| State Spine 平均单步耗时 | **0.032 ms**（canonical seed） |

这些结果说明：在这个受控实验中，系统能够在两次“离开视野—返回”的过程
中较稳定地维持对象的逻辑状态；破坏发生后，物品栏被正确更新，后续回访
没有检测到目标方块复活。这至少表明，传统状态系统与生成式世界模型的结合，
是一条值得继续探索的路径：生成模型负责开放、动态的视觉世界，状态系统则
为交互提供稳定、可验证的逻辑基础。

### 必须诚实说明的局限

这个结果只适用于**固定场景、固定对象、固定材质、单工具、单物品栏格和
有限视角轨迹**。三个 seed 只检验扩散采样随机性，不代表跨场景泛化。它
不能证明系统已经拥有通用三维记忆，也不能证明 Visual Coupler 独立学会了
对象持久性。

当前评估也是 reference-conditioned diagnostic：注入使用的 latent reference
与评分使用的 RGB target 虽然不是同一个张量，但都来自同一对 `f02`
intact/destroyed 图像。因此，ROI MAE 和 A/B 指标可用于描述这个固定任务，
不能作为独立视觉泛化证据。

State Spine 可以保证逻辑结果正确，却不能完全消除生成模型本身的视觉不
稳定性。在较大的视角变化或对象被破坏后的回访过程中，中间帧仍可能出现
纹理漂移、局部形变、半透明边缘、背景补全残留，甚至短暂出现类似被破坏
对象的局部结构。当前成果是一个**工程化、对象中心的局部视觉记忆原型**，
不是已经学得的通用世界一致性。

未来真正值得解决的问题，是如何使用与注入 reference 独立的评估数据验证
视觉质量，如何让 Coupler 从数据中学到更连续的去遮挡与重投影能力，以及
如何将这一闭环推广到新的场景、对象和交互类型。

### 最后

感谢每一位愿意倾听这个想法、与我交流并给予帮助的人。也感谢 AI，让一个
普通小孩的异想天开有机会变成一个可以运行、可以被检验的原型。

我只是偶然对这条路径产生了兴趣，并尝试实现了一个很简单的系统。但我
相信，如果有一天，生成式世界模型与传统游戏系统的融合真正成熟，它或许
会带来一种非常有趣的游戏体验。如果《头号玩家》中“绿洲”式的虚拟世界
能够在现实中落地，我想我会成为它的忠实玩家。

---

## English

### Why I built this

Generative world models are attracting growing attention from the game
industry. Yet in interactive settings involving long rollouts and
action-conditioned generation, current methods can still suffer from visual
drift, inconsistent state, and mismatches between interaction logic and visual
feedback. These failures hurt the play experience. More fundamentally, if a
model only generates visual content without closing the
action–state–feedback loop, it simply is not much fun to play.

I have not studied world models for very long. Although the concept was
proposed much earlier, playable generative worlds have only begun to receive
broad interest in recent years. When I first saw a generative-world demo that
did not yet support interaction, I wondered whether traditional game logic
could be combined with a generative model. Players might then keep the
dynamism and novelty of a generated world while retaining the stable,
controllable rules, state management, and interaction feedback of a
traditional game system.

My idea was to introduce a conventional state system that gives a generative
world explicit state constraints and rule validation. It would keep object
existence, interaction preconditions, event order, and causal outcomes
consistent. A bridging layer could then connect this structured state to the
generation process and give an otherwise visually driven world a more reliable
form of interaction.

This bridge is not intended to replace the generative model. I think of it more
like a cybernetic augmentation: it preserves the openness and novelty of the
generated world while adding verifiable rules, memory, and feedback. Like
Sandevistan and Kerenzikov in *Cyberpunk 2077*, it does not rebuild the entire
body; it extends the limits of action and response on top of what is already
there.

The idea felt like a small flash of inspiration. Similar directions already
exist elsewhere, but I still wanted to try it myself and answer three
questions:

1. Can this idea actually work?
2. Can today's AI understand the idea and help me build it?
3. Since most generative-model research demands large datasets and substantial
   compute, can a hybrid approach reduce that dependence?

I therefore limited the entire project—data collection, training, and
inference—to my **16 GB MacBook Pro M2 Pro**, which I bought with the first
month's salary from my first internship. It sounds like an attempt to move a
great weight with very little force, perhaps even an absurd one. But that is
also the experimental setting of this project.

### The idea

In this project, the **State Spine** is the sole authoritative source of truth.
It maintains camera state, center-ray hits, object identity and presence,
damage progress, tools, events, inventory, and state versions. The generative
world model continues to synthesize frames from player actions and visual
context.

The **Visual Coupler** maps structured State Spine information to local
conditions on OASIS tokens. The complete system also uses version-matched local
latent transport to project a local visual memory of the intact object or the
destroyed background into the current view. OASIS and the VAE remain frozen;
the 837M-parameter visual backbone is never retrained.

The hand, tool, crosshair, and bottom inventory bar are drawn by a stable
traditional presentation layer. They are composited only at the end: they
never feed back into OASIS, never modify the world latent, and never draw or
cover the target block. The target's persistence, destruction, disappearance,
and revisit state still come from the OASIS visual path.

### The minimal closed loop

Rather than attempting to build a complete Minecraft system, I evaluated one
fixed scene, one target block, one correct tool, and one inventory slot through
an 83-frame trajectory:

```text
observe an intact block
→ turn until the block leaves the view
→ return and verify that it is still present
→ hit it at the crosshair with the correct tool
→ let State Spine mark it destroyed and increment inventory exactly once
→ turn away again
→ return and verify that the block does not resurrect
```

If the center ray misses, the tool is wrong, or no attack occurs, State Spine
does not permit a destruction event. The result is therefore not merely a
patch of pixels being erased. An authoritative state first decides what should
happen, and the visual path then tries to produce a frame consistent with that
fact.

The demo, architecture diagram, parameter table, metrics, and ablation reports
in the Chinese section above are shared by both versions of this README.

### Inference optimization

Interactive world models must continuously generate new frames from player
actions, so inference latency directly affects the play experience. I reuse
context computations that do not change across the current DDIM denoising
steps, and combine a rolling context window with a temporal-attention KV cache
to avoid repeatedly forwarding the entire window.

The reported configuration uses an eight-frame context, ten DDIM steps, and an
exact window. The canonical Apple Silicon/MPS run records a mean OASIS time of
approximately **1.68 seconds per frame**. This is a measurement of this local
research implementation, not an official OASIS deployment benchmark, and it is
still far from real-time game frame rates.

### What the result means

Across three diffusion seeds in the same fixed `f02` scene, the system retained
the intact target through the first leave-and-return sequence, recorded exactly
one valid destruction and inventory increment, and did not detect a target
resurrection after the second revisit. These results suggest that combining a
traditional authoritative state system with a generative world is a viable
direction to explore: the generative model creates an open and dynamic visual
world, while the state system provides a stable and verifiable basis for
interaction.

This result has strict limits. It covers one scene, object, material, tool,
inventory slot, and bounded camera trajectory. The three seeds test sampling
randomness only; they do not test new scenes or geometry. The system does not
demonstrate general 3D memory, and the Visual Coupler alone did not learn
general object persistence. Local latent transport is a critical part of the
result.

The evaluation is also reference-conditioned: the injected latent references
and RGB scoring targets are different tensors, but they derive from the same
paired `f02` intact/destroyed images. The current metrics therefore describe
fidelity within this controlled task, not independent visual generalization.
During large camera changes and destroyed-state revisits, intermediate frames
can still contain texture drift, deformation, translucent edges, background
completion artifacts, or temporary block-like structures.

In short, this is an engineered, object-centric local visual-memory prototype,
not a learned universal world-consistency solution. The next meaningful
challenges are independent visual evaluation, smoother learned de-occlusion
and reprojection, and extension to new scenes, objects, and interactions.

### A final note

Thank you to everyone who listened to the idea, discussed it with me, and
offered help. And thank you to AI for making it possible for an ordinary kid's
wild idea to become a running, testable prototype.

I happened to become interested in this path and built only a very small
system. Still, I believe that if generative world models and traditional game
systems truly mature together, they may create a fascinating kind of game
experience. If a virtual world like the OASIS in *Ready Player One* ever becomes
real, I know I will be one of its devoted players.

---

## 复现

报告使用 Python 3.12 与 Apple Silicon/MPS。基础权重体积较大，因此没有
包含在仓库中。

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

## Repository map / 仓库结构

```text
configs/          Canonical fixed-f02 configuration
docs/             Method, reproducibility, data, results, and limitations
reproduction/     Checkpoints, fixed-f02 inputs, reports, and demo
scripts/          User-facing commands
tests/            Lightweight contracts and tiny fixtures
src/open_oasis/   Installable source package
  oasis/          Frozen OASIS model and inference
  state_spine/    Deterministic interaction state
  visual_coupler/ Lightweight state-to-visual coupling
  presentation/   HUD and video utilities
  evaluation/     Closed-loop, multiseed, and attribution evaluation
  training/       Retained auxiliary training components
```

完整实验历史保存在
[`archive/full-experiment-history`](https://github.com/JANZeee/open-oasis/tree/archive/full-experiment-history)
分支；默认分支只保留可复现的 fixed-f02 release。

## Documentation / 技术文档

- [Method / 方法](docs/METHOD.md)
- [Reproducibility / 复现细节](docs/REPRODUCIBILITY.md)
- [Results and limitations / 结果与局限](docs/RESULTS_AND_LIMITATIONS.md)
- [Data, weights, and licensing / 数据、权重与许可](docs/DATA_AND_LICENSE.md)

为兼容既有 checkpoint，部分 Python 类名仍保留历史命名。当前术语中，
WorldBridge 对应 **State Spine**，Spatial/State Adapter 对应
**Visual Coupler**。
