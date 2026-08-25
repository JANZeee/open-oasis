# State Spine–Visual Coupler：实验审计、结论与论文素材

**整理日期：** 2026-08-25
**证据截止：** 2026-08-13 的 canonical H11–H16 报告。
**分析原则：** 本文只引用仓库已有的协议、机器可读报告和图像资产；没有补造独立 Test、跨场景统计、显著性检验或性能数字。所有路径见 [来源清单](SOURCE_MANIFEST_2026-08-25.md)。

> **先说明材料边界：** 工作区原先没有用户所说的 `conclusion/` 文件夹。本报告据 `research/` 与 `outputs/` 中的 canonical 结果重建。若有未放入工作区的新表格、人工盲评或 Test 记录，它们不在本报告的证据范围内。

---

## 1. 实验摘要

### 研究问题

冻结的 OASIS 是否能在不把像素回写为世界真相的前提下，与一个可审计的外部状态系统结合，完成单个 Minecraft 方块的**命中—破坏—库存变化—放置**逻辑闭环；并且，版本匹配的局部视觉参考是否能使冻结生成器在固定场景的小视角变化下更符合 `intact / destroyed / placed` 状态？

### 方法与系统边界

- **State Spine**：唯一权威事实来源，维护中心射线命中、工具、对象存在性、破坏/放置事件、库存账本和对象生命周期版本。
- **OASIS + VAE**：在 H11–H15 中保持冻结。
- **Visual Coupler**：只在 H15 训练；为 72-D State Spine V2、20 个显式语义字段条件化的局部模块，238,914 参数，低于 100 万。
- **版本匹配局部 map**：H12/H13/H15 中，来自参考会话的 RGB 被几何 yaw warp、冻结 VAE 编码并以 noise-matched DDIM 条件进入局部区域。它是参考条件化路由，不是模型自发学出的通用三维记忆。
- **传统 HUD 层**：手、工具、准星、物品栏和精确数字只在最后呈现层绘制，不输入 OASIS，也不能传统渲染或覆盖目标方块。

### 当前最准确的一句话

**在受控单目标场景中，State Spine 能稳定、可重放地执行真实 Minecraft 的合法破坏/放置状态合同；版本匹配局部参考能改善冻结 OASIS 的固定场景 endpoint 状态保真度，但当前轻量 Visual Coupler 未证明具有实质边界修复能力。**

---

## 2. 最新结果总表

不同实验的场景、reference policy、指标和比较对象不同，以下数值**禁止 pooled 成一个“总体平均”**。

| 证据线 | 数据与划分 | 合法比较 / 核心变量 | 关键结果 | 严格判定 | 来源 |
| --- | --- | --- | --- | --- | --- |
| H9-A / H10-B（历史正向 pilot） | H9 Dev 4 回合；H10 六个 Train-only grounded 场景，dirt/oak log/stone | 真实 Minecraft center-ray break/place、State Spine replay | H9 4/4；H10 6/6 完成 `present→destroyed→placed`、账本 `0→1→0`、lifecycle `0→1→2` | 逻辑与采集合同通过；不是视觉泛化 | [`H10`](../research/STATE_SPINE_H10_GROUND_PLACEMENT_TRAIN_RESULT_2026-08-09.md) |
| H10-F reference-free Coupler | H10 六个 Train scene；1 个 Dev pilot、3 个固定 diffusion seed | 160,593-parameter reference-free Coupler vs Frozen OASIS | Dev ROI x0 MSE 仅 `-0.164%`；RGB MAE **+0.006%**（更差） | **NO-GO**：两项均未达 ≥1% improvement gate | [`H10-F`](../research/STATE_SPINE_H10F_GROUND_COMPLETION_RESULT_2026-08-09.md) |
| H11 noisy-map | 6 Train-only 场景、18 destroyed 查询；Dev/Test 未读 | Frozen OASIS vs 同轨迹、粒子污染的 v1 map | ROI MAE `0.0508402→0.0498620`，**1.924%**；14/18 改善；mask 外 change `0.001481` | **NO-GO**：低于预注册 5% Train gate | [`H11`](../research/STATE_SPINE_H11_NOISY_MAP_RESULT_2026-08-10.md) |
| H12 multi-anchor routing | 一个固定真实 Minecraft 场景；world-reset R/E；v1/v2 各 4 个交错 yaw endpoint | Frozen OASIS vs 正确 lifecycle 的 noisy-map | destroyed `0.05025→0.04460`，**11.24%**，4/4；placed `0.08024→0.05469`，**31.84%**，4/4 | **整体 NO-GO**：placed mask 外 change `0.00466 > 1/255` | [`H12`](../research/STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md) |
| H13-A outside lock | H12 同一 R/E 开发场景；8 endpoint | map-only vs 双流 DDIM、support 外逐步锁回 paired Frozen OASIS | destroyed ROI `0.050449→0.044213`，**12.36%**；placed `0.080580→0.054561`，**32.29%**；80/80 DDIM step 在锁域外 latent 逐位相同 | **NO-GO**：placed 0–5px 内边界相对 map-only **恶化 3.00%** | [`H13`](../research/STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md) |
| H15 boundary-residual Coupler | 3 个新 Train-RQ 场景（dirt/oak log/stone，36 pairs）；1 个新 Dev-R/Dev-E 场景；每状态 4 yaw × 3 fixed diffusion seeds | expanded-support map-only vs H15 full Coupler；同噪声、同 reference、同 DDIM10 | v0/v1/v2 ROI 分别改善 **2.34% / 1.59% / 2.11%**；placed 内边界仅 **0.71%**；far-outside change 均 < `1/255` | **NO-GO**：placed 内边界未达预注册 ≥5% | [`H15`](../research/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md) |
| H16 State Spine 合同基准 | 48 个预注册受控真机回合；三个绑定的 P4 scene/material 配置 | 18 个合法 break/place；30 个 State-Spine 拒绝路径 | 合法 `18/18`；miss `9/9`、wrong tool `9/9`、no attack `6/6`、invalid place `3/3`、no inventory `3/3` 均符合预期账本/voxel/事件 | **PASS**，但负例主要验证控制器 fail-closed，不是引擎自行拒绝 | [`H16`](../research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md) |

### 当前“最优”与“最差”应怎样理解

- **最强逻辑证据：** H16 的 `48/48` 受控合同通过；但它不说明 OASIS 在视觉上服从状态。
- **最强 visual endpoint 数字：** H13 placed ROI 相对 Frozen OASIS 改善 `32.29%`，但同一协议的 placed 内边界失败，不能把它称为“最佳视觉方法”或严格局部控制成功。
- **最干净的 Coupler 消融：** H15。它在独立新 Dev-R/E 中安全、局部，但主要指标只改善 `0.71%`，所以最可靠的结论是负结果。
- **最差正确对照：** H15 stale-version placed map 的 ROI MAE `0.121090`，远差于正确 version expanded map-only 的 `0.037186`。这支持“版本选择有用”，但不证明 Coupler 学到 reference fusion。

---

## 3. 数据、设置、基线与评价指标

### 3.1 数据与划分

| 协议 | 训练数据 | 开发 / 评价数据 | 是否隔离 | 关键限制 |
| --- | --- | --- | --- | --- |
| H11 | 6 个 Train-only H11 场景 | 未读取 Dev/Test | 是 | 仅 destroyed、同轨迹 source，源帧仍有破坏粒子 |
| H12 | 无训练 | 同一固定场景的 world-reset R（reference）和 E（evaluation），各 v1/v2 4 yaw | R 可入 bank；E 不入 VAE/reference/训练 | 单场景；R/E 中央校准帧是确定性对齐，不是跨场景独立性 |
| H13 | 无训练 | 复用 H12 开发 R/E | 无新的 visual split | 只能作为 H12 开发机制消融 |
| H15 | 3 个新 Train-RQ：36 source/query pairs | 1 个新 Dev-R/Dev-E，12 endpoint × 3 seeds | Train 与 Dev scene 及会话隔离；Dev-E 不进模型 | Dev 只有一个场景；sampling seed 不是独立场景样本 |
| H16 | 无视觉训练 | 48 个受控真机合同 trial | Test 未访问 | 场景与材料为受控、脚本化配置，非自然游戏分布 |

H15 的 accepted raw sessions都要求：无暂停、无 RGB drop、单目标格 `present→air→present`、正确的中心射线 receipt、账本 `0→1→0`、对象 lifecycle `0→1→2`。其 revision-1 表面 ROI cadence 错位采集被保留为 superseded attempt 并排除。H16 的三个配置分别是 `p4_t00/dirt`、`p4_t01/oak_log`、`p4_t02/stone`，各 16 回合，且都使用 right trajectory；材料与场景几何并非独立交叉因素。

### 3.2 公平的内部基线与消融

1. **Frozen OASIS：** 相同 prompt、action、DDIM seed；在 H12/H13/H15 的校准协议中可使用允许的 R 中央 prompt，因此应写为“Frozen OASIS with permitted calibration prompt”，而非完全无条件 OASIS。
2. **zero-map / zero mask：** 验证 queued map 关闭时 RGB 与 latent 逐位中性。
3. **version-matched map-only：** 检验局部 reference routing 是否比 Frozen OASIS 更符合状态。
4. **H13 outside lock：** 在每一 DDIM transition 后，将锁域外 candidate latent 逐位复制为 paired Frozen OASIS。
5. **H15 expanded-support map-only vs full Coupler：** 防止把支持区扩大本身产生的变化错归因给 Coupler。
6. **H15 zero gate / active-zero output / zero support：** 分别检验 Coupler 中性、零输出中性和原 map-lock 对照。
7. **wrong lifecycle / stale map：** 只替换错误版本参考内容，保留 pose、mask、surface gate 与 epsilon，检验 lifecycle 选择是否真的影响输出。
8. **H15 direct-reference-zero：** 置零 Coupler 的 direct reference-token 输入；几乎不改变 full H15，构成 Coupler 未学到可观 direct reference fusion 的关键反证。

**缺失的外部基线：** 目前没有在公平同数据条件下比较 LoRA/PEFT、ControlNet 式条件、标准 diffusion inpainting/data-consistency、MineWorld/Matrix-Game 或其他世界模型。因此论文不能声称优于这些方法。

### 3.3 指标的正确含义

- **逻辑合同：** 事件数量、破坏/放置状态、库存账本、对象生命周期、voxel delta、receipt 与 deterministic replay hash。
- **ROI MAE：** 归一化 RGB MAE；ROI 由 State Spine 相机—voxel 解析投影定义。destroyed 使用反事实 aperture。这适合内部诊断，但不是独立实例分割或人工感知质量。
- **0–5px inner boundary MAE：** 目标周围内边界的 decoded RGB 误差，用于检测接缝。
- **mask 外 paired RGB change：** 候选相对同 seed 对照的输出变化，衡量局部性而不是 ground-truth 质量。
- **bitwise neutrality：** 关闭 gate/mask 时 RGB 与 latent 是否逐位一致；这是实现正确性，不是视觉效果指标。

---

## 4. 结果分析与可归因性

### 4.1 数据明确支持的结论

1. **State Spine 能把合法交互写成确定性状态合同。** H16 的 18 个合法回合通过真实 Minecraft 的 `startDestroyBlock` / `useItemOn` 路径，且记录了 object presence、lifecycle、voxel delta 与库存账本的一致变化。它支持“状态层可验证、可重放”的系统主张。
2. **版本匹配的局部参考携带有用状态信息。** H12/H13 中正确 lifecycle map 一致降低 destroyed 和 placed 的固定场景 endpoint ROI MAE；错误 lifecycle map 大幅恶化。这支持 reference selection 的状态相关性。
3. **H13 的两流锁定确实实现了 latent 层面的严格局部性。** 对 8 个 query、10 步 DDIM，共 `80/80` 个检查，锁定 support 外 latent 与 paired frozen branch 逐位一致；far-outside decoded RGB change 也低于 `1/255`。
4. **当前 H15 Coupler 没有形成有说服力的视觉边界修复。** placed inner-boundary 仅改善 `0.71%`，远低于 `5%` 预注册门槛；direct-reference-zero 几乎等价于 full H15，不能把固定场景 map 的收益归因给这个训练模块。

### 4.2 合理但仍属推测的解释

- H12 的 ROI 收益与 H13 的 boundary 失败共同**提示**：冻结 OASIS 可能把局部 noisy-map 的信息向全局 denoising 轨迹传播；两流锁定抑制了非局部泄漏，但不能让冻结 VAE/DiT 自然补齐边界。这个解释与观察一致，尚不是因果机制证明。
- H15 的小幅、方向一致的 ROI 改善可能表示 Coupler 接收到弱有用信号；但当前数据无法区分它与很小的输出扰动、固定场景巧合或 map-only 已覆盖主要可修正信息。
- 早期 keyframe/latent recall demo 视觉上更强，最可能是参考注入范围和同源度更强，而非小 Coupler 已经学会通用记忆；它们不能替代 H12–H15 的隔离评价。

### 4.3 H15 的描述性重复结果（不是显著性检验）

H12 只有每状态 4 个 yaw endpoint。其逐 query 相对 ROI 改善的描述性均值 ± 样本标准差分别为 destroyed `10.59% ± 7.87 pp`、placed `31.66% ± 6.28 pp`；正式 H12 的 `11.24%/31.84%` 是“先聚合 MAE，再计算比值”，两种聚合不可混用。

H15 有每状态 12 个 endpoint 样本（4 yaw × 3 diffusion seeds）。下表使用原始 report 的 per-endpoint 数值重新计算“相对 expanded-support map-only 的逐样本百分比改善”的**均值 ± 样本标准差**；主报告中的百分比是 ratio-of-means，因此会有轻微差异。

| 状态 | ROI 相对改善（逐 endpoint） | 0–5px 内边界相对改善（逐 endpoint） | 如何解读 |
| --- | ---: | ---: | --- |
| v0 intact | `2.40% ± 1.13` | `0.86% ± 0.80` | 小幅、局部变化 |
| v1 destroyed | `1.60% ± 0.43` | `1.25% ± 0.42` | 小幅、方向一致 |
| v2 placed | `2.15% ± 1.03` | `0.75% ± 0.71` | 远低于 5% 主门槛 |

这些 12 个项目共享**同一个 Dev 场景**；三个 diffusion seed 只反映采样噪声，不是独立场景或独立游戏 session。因此不报告 p 值、置信区间或“统计显著”；不能把上表写成跨场景统计结论。

### 4.4 反常与失败案例

| 现象 | 真实证据 | 最稳妥解释 | 不应写成 |
| --- | --- | --- | --- |
| H12 placed ROI 好但 mask 外泄漏 | `31.84%` ROI 改善，mask 外 `0.00466 > 1/255` | 局部条件有状态信号，但该 sampler 不具备 strict locality | “局部控制成功” |
| H13 外部锁定成功但 placed inner ring 更差 | `+3.00%` inner MAE 恶化 | latent 约束与 decoded RGB 边界存在 trade-off | “锁定解决了 seam” |
| H15 安全却几乎无肉眼差别 | placed inner `0.71%` | 该小型两 timestep 残差机制效应不足 | “更多训练即可解决” |
| stale map 造成明显错误 | H15 v2 `0.121090` vs correct map `0.037186` | lifecycle-matched map 内容对 endpoint 有因果影响 | “Coupler 学会了对象身份” |
| early H11 低提升 | `1.924%` Train-only，source 含粒子 | 参考源质量和同轨迹污染是可见混杂 | “map condition 无效” |

---

## 5. 结果可信度与实验设计审计

### 已做得好的部分

- OASIS/VAE 是否冻结、Dev-E 是否 VAE encode、reference/writeback 是否启用，均在 H12–H15 报告中显式记录。
- H12/H13 的 reference/evaluation 分离优于早期同源 latent scoring：E RGB 不被编码为 reference 或用于 checkpoint 选择；H13 在输出落盘后由独立 CPU scorer 打开 E RGB。
- H15 进一步使用新 Train-RQ 和新的 Dev-R/Dev-E；旧 H11/H12 数据不参与 H15 训练或模型选择。
- H13/H15 有强实现消融：paired frozen parity、zero gate、zero mask、active-zero output、wrong lifecycle、lock 域外 bitwise equality。
- H15 预注册阈值失败后保留 NO-GO，而不是挑更好截图或继续无界调参。

### 需要如实披露的风险

| 问题 | 影响 | 优先级 | 当前状态 / 处理建议 |
| --- | --- | --- | --- |
| H16 的 30 个反事实条件主要由 ScenarioRunner/State Spine fail-closed，不把对应错误输入提交给 Minecraft mutation API | 不能宣称“Minecraft 引擎本身已验证拒绝错误工具、miss、无库存或非法放置” | 高 | 论文写成“State Spine controller rejects unauthorized requests”；若要引擎级主张，新增真实错误 API 调用负例 |
| H16 的 20 次重放是同一 `ticks.jsonl` 的轻量 event-ledger 纯函数重放 hash | 不是 20 个独立重复实验，也不是对 `StateSpineV2.step` 的独立 oracle | 高 | 写作中称 deterministic replay sanity check，不称 20 independent trials |
| H16 48 回合来自 3 个受控 P4 scene/material configuration，材料与场景绑定 | 不能把 48 看成 48 个独立自然场景 | 高 | 报每种材料/条件的计数，不报告跨场景显著性 |
| H12/H13 是固定场景开发证据；H15 有新 Dev 但仅一个 Dev scene | 没有跨场景视觉泛化或 holdout Test | 高 | 限定为 fixed-scene endpoint protocol；需要新 Test-R/E 才能升级视觉主张 |
| E RGB 在 raw R/E 对齐审计中会被读取 | “E RGB 从未打开”是不准确表述 | 高 | 正确写法：E RGB 不被 VAE encode、reference selection、训练、inference 或 checkpoint selection 使用；raw alignment audit 读取它仅用于 QA |
| ROI/mask 由 State Spine 投影定义 | 指标与任务几何高度耦合，不是独立视觉存在/消失检测 | 中 | 增加 engine render-ID / instance mask、人工盲评或独立分割评价 |
| 只有 internal baselines | 无法声称优于 LoRA、inpainting、其他世界模型 | 中 | 加入公平外部基线，或把论文定位为系统案例研究 |
| demo 用独立生成 endpoint 和 held frames | 不是连续 autoregressive rollout 或实时游戏视频 | 高 | 图注明确为 endpoint demonstration；不要用它证明连续转头、离屏记忆 |
| 性能报告不完整 | 不能严肃声称实时部署 | 中 | 报硬件、macOS/PyTorch/dtype、warm-up、样本数、VAE decode 与均值/方差；现有资料仅有 M2 Pro 16GB canonical OASIS 约 1.68 s/frame 的非统一记录 |

---

## 6. 论文实验章节提纲与可直接使用草稿

### 6.1 推荐论文定位

**建议定位：** *A state-authoritative hybrid interaction system study for a frozen generative game world model.*

不要定位为“以 238K 参数解决生成世界长期一致性”或“通用世界记忆”。最强贡献是系统分界与可验证合同；最强视觉结论是版本匹配局部参考的有限 fixed-scene endpoint 信号及其失败边界。

### 6.2 实验设置（建议小节：`Experimental Setting and System Boundary`）

**结构：** 任务、模型冻结边界、State Spine、传统展示层、场景/材料、DDIM、数据拆分。

**草稿：**

> We study a controlled Minecraft interaction loop with one grounded target voxel. The State Spine is the sole authority for centre-ray hit testing, tool validity, object presence, inventory ledger, lifecycle version, and emitted interaction events. OASIS and the VAE remain frozen in all visual experiments. Traditional rendering is restricted to the hand, tool, crosshair, and inventory HUD after world-frame synthesis; it neither enters the generator nor renders the target voxel. Unless stated otherwise, visual results use pose-indexed DDIM10 endpoints under a bounded local reference condition rather than a long autoregressive rollout.

中文可用版：

> 我们在一个受控 Minecraft 单目标方块任务中研究状态—视觉分离。State Spine 是中心射线命中、工具合法性、对象存在性、库存账本、对象生命周期版本与交互事件的唯一权威来源。全部视觉实验中 OASIS 与 VAE 均冻结；传统渲染仅在世界帧生成后绘制手部、工具、准星和物品栏，不进入生成器，也不渲染目标方块。除非另行说明，视觉结果均为有界局部参考条件下的 DDIM10 pose-indexed endpoint，而不是长时自回归 rollout。

### 6.3 State Spine 合同（建议小节：`Real-Engine Interaction Contract`）

**关键论点：** 合法动作经真实 Minecraft mutation API；State Spine 是权威账本和请求门控器。

**草稿：**

> In H16, 18/18 authorised centre-hit, correct-tool break/place trials followed the expected `present → destroyed → placed` transition, inventory ledger `0 → 1 → 0`, and lifecycle version `0 → 1 → 2`. Across 48 controlled trials, all logged voxel states, ledger values, and event sequences matched deterministic State Spine replay. The negative conditions demonstrate fail-closed controller semantics: the State Spine rejects unauthorised requests before forwarding a world mutation. They do not by themselves establish that the unmodified Minecraft engine rejects each erroneous request.

### 6.4 版本匹配局部参考（建议小节：`Version-Selected Local Reference Routing`）

**关键论点：** H12/H13 是 fixed-scene、有 reference 的 endpoint 路由证据，不是 learned memory。

**草稿：**

> With a world-reset reference/evaluation split, lifecycle-matched local noisy-map routing reduced endpoint ROI MAE for destroyed and placed states by 11.24% and 31.84%, respectively, relative to the paired frozen generator. A stale lifecycle reference markedly degraded the output, showing that version selection is consequential. However, placed-state mask-outside change exceeded the preregistered locality limit in H12, and the subsequent two-stream lock worsened the placed inner boundary by 3.00%. We therefore report this only as fixed-scene, reference-conditioned routing evidence.

### 6.5 Coupler 消融（建议小节：`Does a Lightweight Visual Coupler Repair the Boundary?`）

**关键论点：** H15 的负结果具有价值，因为控制充分、数据分离更干净。

**草稿：**

> We trained a 238,914-parameter reference-conditioned Visual Coupler on three newly captured Train-RQ scenes and evaluated it on a separate Dev-R/Dev-E scene. Relative to an expanded-support map-only control, the Coupler improved placed-state inner-boundary MAE by only 0.71%, below the preregistered 5% gate, although far-outside change remained below 1/255. Zeroing the Coupler's direct reference-token input produced nearly identical outputs. Thus the evidence does not support an independent learned boundary-repair contribution from the current Coupler; the useful visual signal is dominated by version-matched reference routing.

### 6.6 局限与失败案例（建议小节：`Limitations and Negative Results`）

**草稿：**

> Our evidence is restricted to controlled single-object, small-overlap, pose-indexed endpoints. It does not demonstrate continuous video rollout, off-screen return, multi-object interaction, cross-scene generalisation, or a general 3D memory mechanism. Visual ROIs are analytic State Spine projections rather than independent instance masks. Moreover, the real-engine benchmark establishes controller-level rejection for unauthorised requests, not native-engine rejection of every negative action. These boundaries are central to the interpretation rather than minor implementation details.

---

## 7. 建议制作的表格与图

| 编号 | 图表标题 / 内容 | 应使用的数据 | 希望支持的观点 | 图注必须说明 |
| --- | --- | --- | --- | --- |
| Table 1 | **State Spine real-engine contract benchmark** | H16 六类、48 回合的分材料计数 | 合法合同与控制器拒绝逻辑可审计 | 负例为 controller fail-closed，非引擎错误动作 API 基准 |
| Table 2 | **Fixed-scene visual evidence, not pooled** | H11/H12/H13/H15 的 ROI、inner ring、outside change、状态 | map route 有 endpoint signal；H13/H15 均有明确边界失败 | 协议、scene 与对照不同，不做 pooled mean |
| Fig. 1 | **System boundary** | 新绘架构图：State Spine → visual condition → frozen OASIS；HUD 在输出之后 | 状态权威与传统 UI 隔离 | HUD 不反馈、目标方块不由传统层绘制 |
| Fig. 2 | **H16 contact sheet** | 现有 [`h16_contract_benchmark_contact.png`](../docs/figures/h16_contract_benchmark_contact.png) | 事件、receipt、账本状态可视化 | 不把 HUD / 原始 RGB 当视觉 Coupler 证据 |
| Fig. 3 | **Correct vs stale lifecycle reference** | H12/H13/H15 contact 中同 seed 同 pose正确/错误 version 条件 | 版本选择影响 visual endpoint | fixed scene、reference-conditioned、endpoint only |
| Fig. 4 | **H12 → H13 → H15 trade-off** | 现有 [`h15_boundary_result_summary.svg`](../docs/figures/h15_boundary_result_summary.svg) 或重绘柱图 | ROI、局部性、边界质量不可同时被当前机制满足 | H15 是 NO-GO，不能把小正数涂成成功 |
| Fig. 5 | **Failure cases** | H12 placed leakage、H13 placed seam、H15 residual artifact | 诚实展示当前视觉限制 | 不拿最好的 demo 单独替代失败案例 |

**不建议制作：** ROC/PR、混淆矩阵、t-SNE/UMAP、学习曲线。这些任务与现有实验数据不匹配；强行制作会制造虚假“机器学习标准评估”的外观。

---

## 8. 可写入论文的核心结论

### 一句话核心结论

> 在固定单目标 Minecraft 场景中，State Spine 将可验证的交互状态与冻结 OASIS 的视觉生成解耦；它可靠地维护破坏、放置与库存账本，而版本匹配局部参考可改善 endpoint 状态保真度，但当前 Visual Coupler 未解决自然边界补全。

### 适合摘要的结论

> We present a state-authoritative hybrid prototype for a frozen generative game world model. In a controlled real-Minecraft benchmark, the State Spine reproduced all 48 prescribed interaction-contract trials. Version-selected local reference routing improved fixed-scene destroyed and placed endpoint ROI fidelity, while a 238,914-parameter reference-conditioned Visual Coupler failed its preregistered boundary-repair gate. The results support a verifiable state/visual separation and characterize the current boundary of reference-conditioned visual compliance, rather than general world memory or cross-scene interaction.

### 适合实验分析的结论

> H12 and H13 show that correct lifecycle references are informative: correct maps reduce fixed-scene endpoint ROI error and stale maps substantially degrade it. However, H12 violates placed-state locality and H13 trades it for a worse placed inner boundary. H15 removes the ambiguity that a support expansion causes the apparent benefit, yet its 0.71% placed-boundary gain is far below the 5% preregistered gate and vanishes under a direct-reference-zero ablation. The visual improvement should therefore be attributed to version-matched routing, not to an independently learned Coupler.

### 适合结论部分的总结性表述

> 本工作验证了一个受限但可复现的系统命题：权威状态可以在不修改冻结生成主干的前提下，为单目标交互提供可检查的因果合同。当前视觉模块仍是固定场景、参考条件化的 endpoint 路由，不具备连续、通用的对象记忆；负结果明确指出，局部 latent 条件与轻量边界残差模块尚不足以解决冻结生成器的去遮挡与边界一致性问题。

---

## 9. 当前实验不足与优先级明确的补充计划

### 9.1 必须先做的“写作/审计修正”（不需新模型训练）

| 优先级 | 问题 | 行动 | 预期产出 |
| --- | --- | --- | --- |
| P0 | 旧 `wm_5` / early f02 结果容易与 H12–H15 混写 | 将旧稿（含早期 161,251-parameter Coupler/83-frame 同源 recall）降为 historical prototype；替换为本报告 Table 1/2 与 H15 NO-GO | 一版边界准确的论文实验章节 |
| P0 | H16 负例容易被误写为原生 Minecraft 物理拒绝 | 改正文案为 State Spine controller rejection；20 次 replay 改称 deterministic sanity check | 消除最严重的归因错误 |
| P0 | E RGB “从未读取”表述不准 | 说明 raw alignment audit 会读取 E RGB，但 E 不被编码、入 bank、训练、inference 或 checkpoint selection 使用 | 可审计的信息边界声明 |
| P0 | 视觉数据没有统一性能条件 | 补 hardware/OS/PyTorch/dtype/DDIM/VAE decode/warm-up/样本数，或删去实时结论 | 可复现 efficiency appendix |

### 9.2 只有在要提升论文视觉主张时才值得做的最小新实验

1. **独立 Test-R/Test-E 复制（最高价值视觉实验）。**
   - 用一对新的、从未用于 H12/H13/H15 设计的 world-reset R/E session。
   - 固定已有 H13 或 H15 checkpoint/机制，不再调参数；R 仅可做 prompt/reference，E 仅在生成落盘后评分。
   - 报 v0/v1/v2 × 4 yaw × 3 fixed seeds，并将其称为一个 additional held-out scene，不称泛化。
   - 若 H13 / map-only 无法在 Test 复现同方向 ROI 信号，则将视觉路线收束为开发集诊断；若复现，仍只称 fixed-scene reference-conditioned evidence。

2. **真实错误请求的引擎级负例。**
   - 把 wrong tool、ray miss、invalid face、no inventory 作为真实 Minecraft API 请求发出，并并排记录 State Spine 允许/拒绝、引擎结果与 voxel delta。
   - 这将使 H16 的“controller contract”与“engine behavior”明确可分离。

3. **独立视觉评分。**
   - 最小方案：引擎 render-ID / instance mask；destroyed 用预注册 counterfactual aperture。
   - 可选：对正确/stale/frozen/full 的随机化 crop 做人工盲评。必须预注册评分规则、隐藏条件名、汇报一致性；不要用同一开发者的后验挑图。

### 9.3 当前不建议继续做的工作

- 不继续扫描 H15 的 gate、loss、kernel、学习率、更新次数或支持区宽度；现有 direct-reference-zero 结果已说明核心机制归因不成立。
- 不把 H12/H13 的单场景数值再包装为“连续回望记忆”或“多物体泛化”。
- 不为了增加图表而做无关的 ROC、t-SNE 或假显著性检验。
- 在没有新架构假设和新的隔离 Test 前，不再投入大量数据去复制同一局部 Coupler 训练。

---

## 10. 论文还需要的资料

以下资料目前没有在本报告所审计的 canonical 文档中形成完整、统一的论文级记录；请提供或补录后再进入投稿版：

1. OASIS checkpoint 的准确版本、commit、许可证、权重来源与 prompt；VAE 版本同理。
2. Minecraft Java 版本、mod/recorder 版本、世界 seed/blueprint、采集脚本版本、采集内容的许可说明。
3. 训练/推理机器配置：M2 Pro 具体 GPU core、16GB 统一内存、macOS、PyTorch、MPS、dtype、DDIM steps、warm-up、是否含 VAE decode、计时次数与方差。
4. H15 Train-RQ/Dev-R/Dev-E 的完整文件清单、hash 或可下载 release（不必把大文件提交进 Git）。
5. 目标投稿会议与匿名/篇幅规范；目前只能给通用论文结构，不能代替会议模板与双盲要求。
6. 若希望写视觉性能主张：新的 Test-R/E 复制、独立 mask 或盲评的原始记录。
7. 若希望写“引擎拒绝错误交互”：真实错误 API 请求实验，而不是只由 State Spine 不转发请求。

---

## 11. 最终判断

### 可以稳妥声称

- State Spine 在当前受控设置中提供可验证的单方块破坏/放置/库存/生命周期合同。
- 冻结 OASIS 的 fixed-scene endpoint 可受 lifecycle-matched local reference 的影响；错误版本参考会显著破坏状态保真度。
- H13/H15 的严格控制排除了若干“看似成功”的工程混杂：mask/gate 非中性、支持区扩大、全局 latent 泄漏和 direct-reference 输入被误归因。

### 必须谨慎声称

- “固定场景、reference-conditioned、pose-indexed endpoint 的视觉状态一致性”。
- “State Spine controller 的 fail-closed 行为”，而非所有错误动作下原生 Minecraft 的物理/引擎拒绝。

### 当前不能声称

- Visual Coupler 已经解决背景补全、去遮挡或方块破坏后的自然视觉恢复。
- 完整 Minecraft、实时交互、连续视频 rollout、离屏回望、通用 3D memory、多物体或跨场景视觉泛化。
- 优于 LoRA、ControlNet、inpainting、MineWorld、Matrix-Game 或任何未运行的外部基线。

**建议的项目收束：** 以 H16 为主正证据、H12/H13 为 reference-conditioned visual routing 诊断、H15 为高质量负消融；先完成准确论文叙事与一个最小独立 Test-R/E 复制（若视觉主张仍值得投入），而不是继续无目标地调 Coupler。
