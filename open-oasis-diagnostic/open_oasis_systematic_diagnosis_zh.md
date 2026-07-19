# Open-Oasis 轻量化生成世界模型项目系统诊断报告

**审计日期：** 2026-07-10  
**项目包：** `open-oasis-clean.zip`  
**项目包 SHA-256：** `60f2b5cf183ac8234e32183bea68a065117aa0f3d5110656b8b1430d6a7b7eb9`  
**非字节码项目内容聚合 SHA-256：** `7e9aac83556b5724175d0f8d9f9cc7c988ccd9665241f0c784ef6a13fcc89340`  
**结论分级：** **确定问题**＝可由代码、缺失文件或项目自身证据直接确认；**高概率问题**＝机制和代码证据充分，但尚缺严格运行消融；**待实验验证**＝需要补齐权重、数据或目标硬件后才能定量确认。

---

## 0. 执行摘要

### 0.1 项目实际性质

该项目不是一个包含数据构建、训练和部署全链路的“轻量世界模型训练项目”，而是官方 `etched-ai/open-oasis` 的一个**推理侧研究 fork**。项目 README 明确写明“不重训模型”，主要工作是在 Oasis 500M 的基础上加入：

1. 时序 K/V 缓存与滑动窗口；
2. 4 步 DPM-Solver++(2M) 推理；
3. 上下文 latent 加噪；
4. latent 低通、统计再校准、VAE decode–encode 回投；
5. 起始帧色彩统计锚定；
6. 基于动作积分和光流估计位姿的 WorldMem-lite 历史 K/V 注入；
7. pygame 交互入口以及若干诊断、扫参和评测脚本。

基础模型由 ViT-VAE 与 action-conditioned autoregressive DiT 构成。官方资料也说明 Oasis 是一个接受键盘动作、逐帧自回归生成的扩散 Transformer 世界模型，并使用 Diffusion Forcing 训练。[R1][R2][R3]

### 0.2 总体判断

当前版本已经完成了有价值的推理工程探索，但还不能被判定为“画面稳定、时序一致、低幻觉的小型世界模型”。更准确的状态是：

> **一个能在 Apple Silicon 上尝试交互推理的 Oasis 推理实验平台；它通过若干后处理抑制部分统计漂移，但关键记忆模块存在确定的误注入缺陷，评测协议又不足以证明真正的世界恒常性。**

### 0.3 首要根因排序

| 排名 | 根因 | 结论等级 | 直接后果 |
|---:|---|---|---|
| 1 | **未做空间对齐就把历史帧的逐位置 temporal K/V 注入当前视角** | 确定机制风险，高置信 | 物体混叠、身份错配、场景硬切、幻觉式补全 |
| 2 | **记忆位姿与生成帧关联顺序错误，且检索状态机不完整** | 确定 | 同一错误记忆连续注入；旋转帧被写入旧位姿；重访误判 |
| 3 | **本地部署默认开启已被项目自身诊断为有害的 memory** | 确定 | 用户默认体验直接暴露于已知严重问题 |
| 4 | **逐帧自回归 + 仅 32 帧训练上下文 + stream K/V 丢弃近似** | 高概率 | 长时程误差累积、动作衰减、静止吸引子、几何坍塌 |
| 5 | **训练使用真实历史，而推理持续消费自身生成历史，项目没有任何自生成历史训练** | 高概率 | exposure bias，局部错误不断放大 |
| 6 | **部署配置与评测配置不一致，且“360°闭环”协议并未真正转满 360°** | 确定 | 早期“闭环成功”“记忆有效”结论被高估或失真 |
| 7 | **VAE 回投与色彩锚定属于强后处理，部分改善指标却可能压制真实场景变化** | 确定机制风险 | 色彩锁死、周期性抖动、内容改变被误认为漂移并被强拉回 |
| 8 | **4 步采样质量没有在有效长时程基准上隔离验证** | 待实验 | 可能牺牲局部细节与控制服从，放大自回归误差 |

### 0.4 最优先行动

在做任何更复杂记忆机制前，应立即完成以下五件事：

1. **默认关闭 memory**，改为显式 `--memory` 才启用；
2. **统一交互、评测、扫参配置**，使用同一个强类型配置对象并完整落盘；
3. **拆分随机数流并预生成逐帧噪声**，保证 ON/OFF 是严格配对实验；
4. **废弃固定“动作值 × 常数角速度”的闭环标签**，使用真实游戏位姿或至少经验证的视觉位姿；
5. **建立可复现基线**：补齐权重哈希、依赖锁、原始视频、逐帧指标、配置和日志。

若目标只是一个短时可交互 demo，推理侧修复可以带来明显改善；若目标是稳定重访、长期身份保持和低幻觉，则**至少需要小规模训练**：冻结 Oasis 主干，仅训练带相对位姿的 memory cross-attention adapter，并采用 self-generated rollout / Self-Forcing 式训练。近期长视频工作普遍把训练—推理历史不匹配、缓存维护和显式长期记忆视为核心问题，而不是仅靠固定首帧或直接拼接旧 K/V。[R4][R5][R6][R7][R8][R9][R10]

---

## 1. 审计范围、方法与限制

### 1.1 文件覆盖范围

项目解压后共发现 **84 个文件**：

| 类别 | 数量 | 说明 |
|---|---:|---|
| Python 源代码 | 24 | 模型、推理引擎、交互、评测、诊断、扫参、视频 I/O |
| 文档与研究笔记 | 17 | README、交互/长时序报告、研究调研与问题诊断 |
| HTML 阶段报告 | 3 | 自包含技术报告 |
| 图像/GIF/媒体 | 11 | 上游样例、架构图、本地实验里程碑与对比图 |
| 配置 | 2 | VS Code launch/settings |
| 仓库元数据 | 3 | LICENSE、gitignore 等 |
| Python 字节码 | 24 | `__pycache__`，属于源码派生物，不作为独立逻辑重复审计 |

审计覆盖了全部可读文本、源码、配置和视觉文件；对 24 个 `.pyc` 仅确认其为同名源码派生物。

### 1.2 已执行检查

- 完整文件清单、大小、SHA-256 与类型分类；
- Python AST/import/文件引用静态检查；
- `python3 -m compileall` 语法编译检查：**通过**；
- 代码逐模块阅读及关键路径的行级追踪；
- 模型实例化级参数统计；
- README、研究笔记、HTML 报告之间的时间线和结论一致性核查；
- 所有本地结果图/GIF 的人工视觉审计；
- 官方 Oasis、Diffusion Forcing、WorldMem、Self Forcing、Rolling Forcing、Deep Forcing、Rolling Sink、WorldPack、Context Forcing、VBench、FVD 偏差、PyTorch MPS、MLX 量化与 safetensors 官方资料调研。

### 1.3 本次无法完成的验证

项目包中缺少：

- DiT 与 VAE 权重；
- 默认动作文件；
- 大部分原始 rollout 视频、逐帧 JSON、原始日志和配置；
- 可复现依赖锁；
- 训练数据和训练脚本。

当前审计环境是 Linux CPU，且缺少 `timm`、`av`、`pygame`、`diffusers`。因此本次无法执行新的 Oasis 端到端 rollout，也无法在 M2 Pro/MPS 上复测速度和显存。报告中的代码结论、文件完整性结论和视觉审计结论可直接确认；具体性能增益、每个模块的真实因果贡献和量化效果必须在补齐资产后重新实验。

---

## 2. 项目整体架构

### 2.1 逻辑架构

```text
初始 RGB 图像 / 视频帧
        │ 360×640, [0,1]
        ▼
ViT-VAE Encoder
        │ latent: [B,T,16,18,32]
        ▼
2×2 latent patch embedding
        │ 9×16 = 144 tokens / frame, hidden=1024
        ▼
16 个 Spatio-Temporal DiT Blocks
        ├─ 帧内 spatial attention
        ├─ MLP
        ├─ 同空间 patch 的 causal temporal attention
        ├─ MLP
        └─ 条件 c = timestep embedding + Linear(25D action)
        ▼
扩散 v-prediction
        ▼
DDIM 或自定义 DPM-Solver++(2M)
        │ 默认 4 步
        ▼
生成 latent x₀
        ├─ 可选 renorm
        ├─ 可选 low-pass
        ├─ 可选 VAE decode→encode 回投
        ├─ 可选 reset-frame RGB 均值/方差锚定
        └─ 写入历史 latent 与 temporal K/V cache
        ▼
ViT-VAE Decoder → RGB 帧
        │
        ├─ pygame 显示 / MP4 写盘
        └─ Farneback 光流估计 yaw/pitch → 下一帧 memory 检索
```

### 2.2 VAE

`vae.py` 定义 ViT-VAE：

- 输入分辨率：360×640；
- patch size：20；
- token 网格：18×32＝576；
- latent channel：16；
- encoder：宽度 1024、6 blocks、16 heads；
- decoder：宽度 1024、12 blocks、16 heads；
- 本地统计参数量约 **229,246,160**。

VAE 同时承担初始图像编码、最终帧解码和可选的每帧/周期性 latent 回投。后者意味着开启 smooth reproject 后，每一生成帧都会额外执行一次 VAE decode 与 encode，直接增加延迟，并把 VAE 的重建偏差加入自回归环路。

### 2.3 DiT 动力学模型

`dit.py:195-329`：

- latent 输入：16×18×32；
- patch size：2，因此每帧为 9×16＝144 tokens；
- hidden size：1024；
- depth：16；
- heads：16；
- action：25 维，经过一层 `Linear(25, 1024)` 后与 timestep embedding 相加；
- `max_frames=32`；
- 本地统计参数量约 **607,943,792**。

`attention.py:34-50` 显示 temporal attention 的关键结构：张量被重排为 `(B·H·W, heads, T, d)`。也就是说，时间注意力默认只在**相同 latent patch 坐标**上跨帧交互。这一点直接决定了历史记忆若发生视角变化，不能不经空间配准就按相同 patch 索引注入。

### 2.4 总参数与本地内存下限

| 组件 | 参数量 | fp32 权重 | fp16/bf16 权重 | int8 理论权重 | int4 理论权重 |
|---|---:|---:|---:|---:|---:|
| DiT | 607.94M | 2.26 GiB | 1.13 GiB | 0.57 GiB | 0.28 GiB |
| VAE | 229.25M | 0.85 GiB | 0.43 GiB | 0.21 GiB | 0.11 GiB |
| 合计 | 837.19M | **3.12 GiB** | **1.56 GiB** | **0.78 GiB** | **0.39 GiB** |

以上仅为权重，不含激活、采样器临时张量、Metal/PyTorch runtime、视频缓冲和操作系统占用。

按当前 16 个 temporal blocks、1024 hidden、fp32 估算，K/V cache 约为：

- 每帧全部 temporal blocks：约 **18 MiB**；
- ctx=8：约 **144 MiB**；
- ctx=16：约 **288 MiB**；
- ctx=32：约 **576 MiB**。

因此“把上下文从 8 直接加到 32”并非免费，同时也不能自动修复训练—推理时长不匹配。

---

## 3. 数据、训练与推理流程

### 3.1 数据流程现状

本仓库没有训练数据管线。可见输入仅包括：

- `sample_data/sample_image_0.png`：初始提示帧；
- 代码生成或外部加载的 25D action 序列；
- 官方预训练权重，但权重文件本身不在压缩包中。

缺失：数据集 manifest、世界 seed、帧—动作时间戳、相机真实位姿、深度、实例 ID、交互状态、训练/验证/测试划分、许可和数据版本。

这意味着当前项目无法验证“身份混淆究竟来自训练数据还是推理机制”，也无法训练任何新记忆模块。

### 3.2 本地训练流程

**不存在。** 仓库没有：

- trainer；
- optimizer / scheduler；
- loss 定义与权重；
- dataloader；
- checkpoint resume；
- mixed precision / distributed training；
- 训练日志。

官方 Oasis 使用 Diffusion Forcing：为序列中不同 token 采样独立噪声等级，并以因果方式生成未来 token。[R2][R3] 但当前 fork 只是加载预训练权重并修改推理，不包含官方训练实现。因此 README 中的“根治需要带记忆的重训”在方向上正确，但项目本身尚未具备执行条件。

### 3.3 推理流程

`oasis_engine.py` 的核心流程：

1. `reset()`：读取提示图，VAE 编码为初始 latent；初始化动作、缓存、参考统计和记忆库；
2. `step(action)`：先把动作附加到 action 序列；
3. 若 memory 开启，先积分位姿并检索历史帧；
4. 为新帧采样高斯噪声；
5. 以 4 或 N 个扩散步调用 `_forward_one()`，每步只前向当前新帧并读取历史 K/V；
6. 得到 x₀ 后执行可选 renorm、lowpass、reproject、color anchor；
7. 把 x₀ 写入 latent、K/V cache 和 memory；
8. 若超过上下文窗口，exact 模式重新 prefill，stream 模式只删除最旧 K/V；
9. VAE 解码成 RGB；
10. memory+flow_pose 开启时，用当前帧与前帧的 Farneback 光流更新 yaw/pitch。

### 3.4 exact 与 stream 的本质差别

- **exact**：滑窗后对保留下来的上下文重新前向，代价高但与当前窗口定义更一致；
- **stream**：直接删除最旧 K/V，不重算剩余帧。

stream 中保留下来的 K/V 已经在早期层和早期时间点吸收过后来被删除的历史。它因此不是严格的“仅看最近 8 帧”，而是一个带有不可见递归状态的近似系统。该近似可能保留有益长期信息，也可能累积已经退化的隐状态。近期 Rolling Sink、Deep Forcing 等工作都把缓存维护本身视为长时生成的关键问题；Deep Forcing 还指出，朴素注意力 sink 在视频中可能造成保真下降和运动停滞。[R7][R8]

---

## 4. 文件完整性与可复现性检查

### 4.1 确定缺失项

| 缺失项 | 影响 | 严重度 |
|---|---|---:|
| `oasis500m.pt` / `vit-l-20.pt` | 默认 `OasisEngine` 无法启动 | P0 |
| 官方 `.safetensors` 权重 | 无法按官方格式直接复现 | P0 |
| `sample_data/sample_actions_0.one_hot_actions.pt` | `generate.py`、`generate_mps.py`、`dream_nature.py` 默认入口失败 | P0 |
| `custom_actions/explore...` / `look_back...` | VS Code 两个 launch 配置失效 | P1 |
| `requirements.txt`、`pyproject.toml` 或 lockfile | 环境不可复现 | P0 |
| 训练脚本、配置、优化器状态 | 无法微调或重训 | P0（相对最终目标） |
| 数据 manifest、划分、来源、许可 | 无法追溯数据和验证泛化 | P0（相对最终目标） |
| checkpoint manifest、版本、SHA-256 | 权重兼容性和完整性未知 | P0 |
| tests / CI | 修改后易引入回归 | P1 |
| 原始 benchmark JSON、rollout metrics/config/video | 报告结论不可独立复核 | P0 |
| 误注入诊断输出与原始日志 | 最新诊断无法严格重算 | P1 |
| `.git` 历史或 commit ID | 版本来源不明确 | P1 |

### 4.2 权重格式风险

README 指示下载 `.safetensors`，随后称可“自行改名”为 `.pt`。这不成立：文件扩展名重命名不会把 safetensors 格式转换为 PyTorch pickle/zip checkpoint。`oasis_engine.py:181-187` 始终调用 `torch.load`，因此下载官方权重后直接改名会失败。官方 safetensors API要求用 `load_file` 或 `load_model` 读取。[R16]

同时 DiT 使用 `strict=False`，但没有打印或拒绝 missing/unexpected keys。若本地权重版本与代码不匹配，模型可能在部分随机初始化参数下继续运行，造成难以解释的画面异常。

### 4.3 代码入口风险

- `generate.py:9` 仍导入 `torchvision.io.read_video/write_video`，而项目自己已写了 `video_io.py` 兼容层；README 又承认新版 torchvision 删除了相关 API。入口和文档自相矛盾。
- `sweep_spin.py:60`、`exp_memory_revisit.py:74` 无条件调用 `torch.mps.empty_cache()`，非 Apple/MPS 环境会报错。
- `diag_onoff_grid.py` 直接写 `outputs/_grid_onoff.png`，不保证目录存在。
- 若干输出脚本有的创建目录、有的不创建，实验管理不一致。

---

## 5. 画面记忆错乱与幻觉的根因分析

## 5.1 根因 A：历史 K/V 未做空间对齐

**等级：确定机制风险；最可能是身份混淆、物体漂移和记忆硬切的第一原因。**

`attention.py:39-48` 表明 temporal attention 是同一 `(H,W)` patch 索引跨时间计算。WorldMem-lite 在 `oasis_engine.py:496-500` 把历史 K/V 直接放到当前 temporal keys 前面，却没有：

- 相机投影；
- 光流/深度 warp；
- 单应矩阵；
- 可见性/遮挡 mask；
- 3D 坐标；
- object token 对齐。

当前检索阈值允许 `mem_yaw_thresh=12°`、`mem_pos_thresh=2m`。即使仅采用项目假设的 70° 水平 FOV，12° 在 640 像素宽图像上对应理想化约 110 像素水平位移；再考虑近景视差和 2m 平移，错位会更大。此时把“历史左侧树”的 K/V 当作“当前左侧墙”的历史信息，注意力只能平均、复制或错误解释，结果正是物体身份混合、几何扭曲和幻觉。

WorldMem 的正式设计并不是简单注入旧 K/V：其 memory unit 同时保存 frame 与 pose/timestamp 等 state，并用 state-aware memory attention 提取相关信息。[R4] WorldPack 也强调检索具有显著视觉重叠的历史场景并进行压缩记忆，而不是把任意近位姿帧按相同 patch 坐标拼入。[R9]

**验证办法：**

- 使用真实 pose，在 0°、1°、2°、4°、8°、12° 相对 yaw 下做固定帧注入；
- 对比 unwarped K/V、光流 warped latent、depth/pose warped feature；
- 记录非重访退化、对象 ID 一致性和 attention mass；
- 预期 unwarped K/V 随角差增大快速恶化。

## 5.2 根因 B：记忆 K/V 的提取受到当前 live cache 污染

**等级：高概率代码缺陷。**

`_mem_kv_for()` 调用：

```python
self._run_stack(..., update_cache=False, records=records)
```

但 `_run_stack()` 仍把每个 block 的 `self.caches` 传入 `_block_forward()`；后者在 `oasis_engine.py:492-494` 无条件拼接当前 live cache。结果：

- 第 0 block 的历史帧表示已读取当前时间线缓存；
- 后续 block 记录的所谓“历史 K/V”不是独立历史状态，而是历史 latent 与当前生成历史混合后的结果；
- memory 并非稳定外部记忆，而是每次检索时被当前上下文重新解释。

此外，历史 action 被强制设为零（`oasis_engine.py:543`），会使动作条件与该帧真实生成条件不一致。

**修复：** memory 编码必须使用独立空 cache，或专用 memory encoder/cross-attention；至少要保存并复用历史 action，而不是零 action。

## 5.3 根因 C：记忆表示是随机的

**等级：确定。**

`_mem_kv_for()` 先调用 `_stab(mem_lat)`；`_stab()` 每次通过 `torch.randn_like()` 重新采样噪声（`oasis_engine.py:601-606`）。同一历史帧在不同当前帧被检索时，其 K/V 会变化。

这会产生：

- 记忆目标随帧抖动；
- attention 输入不稳定；
- ON/OFF 评测随机序列发生分叉；
- 即使 `_mem_lock_idx` 固定，也并未真正锁定记忆表示。

**修复：** memory representation 必须确定性。可在写入时保存干净、预对齐的 memory tokens；若必须加噪，应使用固定的 per-memory seed/noise，并与采样 RNG 完全隔离。

## 5.4 根因 D：位姿与帧关联顺序错误

**等级：确定。**

`step()` 中：

1. 在生成前 `_integrate_pose()` 和 `_retrieve_memory()`；
2. 生成、写入 latent；
3. 以此时 `_cam` 把新帧写入 memory；
4. 解码后才 `_update_pose_from_flow()`。

因此旋转动作生成的当前帧会先被记录到**更新前的视觉 yaw**，下一步才修正相机角度。memory pose 与图像内容至少存在一帧错配；动作积分和视觉更新还可能相互覆盖或重复解释。

**修复建议：**

- 明确区分 `pose_before_action`、`pose_command_pred`、`pose_after_observation`；
- 生成条件使用前两者，memory 存储必须绑定 `pose_after_observation`；
- 检索应基于预测目标视角，而非上一帧旧视角；
- 每个 memory unit 记录 pose 来源和置信度。

## 5.5 根因 E：检索锁定、连注和渐入逻辑未实现为文档所述

**等级：确定。**

- `mem_lock=8` 定义后没有被读取；
- `_mem_lock_kv` 被赋值/清空，但从不用于复用；
- 锁定持续时间不是 8 帧，而是只要仍落在 1.5× 阈值内就无限延续；
- `_mem_ramp=[1.0]`，时间渐入退化为常数；
- `mem_max_gain=1.0`，满强度注入仍可能支配当前生成。

项目最新的 `research/memory-misinjection-2026-07-07.md` 已明确承认 `mem_lock` 是死参数、时间渐入退化、同一历史帧连续误注入，且修复尚未落地。README 也在 2026-07-07 小节说明当前已暂停。因此任何早期“memory 默认有效”的报告都应被最新诊断覆盖。

## 5.6 根因 F：ON/OFF 诊断不是严格的同噪声因果对照

**等级：确定实验设计缺陷。**

`diag_onoff_grid.py` 虽然每次 run 开头 `torch.manual_seed(0)`，但 memory ON 在采样新帧噪声前会调用 `_mem_kv_for()`，后者通过 `_stab()` 消耗全局 RNG。第一次 memory trigger 后，ON 与 OFF 的后续 `chunk=torch.randn(...)` 不再相同。

所以“触发后 ON/OFF SSIM 突降”强烈支持 memory 有害，但不能严格排除后续采样噪声不同的影响。

**修复：**

- `sample_rng`、`context_rng`、`memory_rng` 三个独立 `torch.Generator`；
- 最严谨方案是预生成每帧初始噪声和所有 context-noise，逐项传入引擎；
- 保存噪声哈希，保证各配置逐帧完全一致。

## 5.7 根因 G：实际没有完成标称 72°、140°、360° 转动

**等级：确定。**

`eval_spin.py:54` 使用 `0.3×20°×60=360°`；`action_script.py:79-96` 和 `exp_memory_revisit.py` 同样用固定角速度常数标注 72°/140°。但项目后续 `diag_turnrate.py` 与 2026-07-07 诊断报告指出：视觉转速约 1.5°/帧，并在约 25° 后陷入静止吸引子。

因此：

- “完整转圈回到起点”并未发生；
- “away frame”可能并未离开原视野；
- 起点与终点高 SSIM 可能只是模型没有继续旋转；
- memory 看似恢复原场景，可能只是复制相近视角或把画面强行拉回。

**结论：** 当前所有以“标称动作角度”作为几何真值的 loop-closure 指标必须重做。

## 5.8 根因 H：光流位姿容易被生成错误反向污染

**等级：高概率。**

`_update_pose_from_flow()` 使用全帧 Farneback 光流中位数：

- 没有 HUD mask；
- 没有动态物体 mask；
- 没有 RANSAC/homography/essential matrix；
- 没有深度；
- FOV 固定为 70°；
- 没有置信度或异常检测。

更关键的是，位姿来自模型生成帧。若模型进入静止吸引子，光流会报告“没有旋转”，检索器便持续认为当前视角仍与旧帧接近，从而重复注入旧记忆。这是一个正反馈环：

```text
生成停滞 → 光流估计停滞 → 旧记忆继续命中 → 更强画面锁定 → 更难转动
```

在可控游戏环境中，应优先记录真实相机 pose；视觉里程计只作为回退，而非记忆的唯一索引。

## 5.9 根因 I：自回归 exposure bias 与训练时长外推

**等级：高概率，是即使关闭 memory 后仍会漂移的核心原因。**

模型训练时接触的是数据分布中的历史，推理时却持续读取自身生成的、有误差的历史。Self Forcing 将这一问题明确称为 autoregressive video diffusion 的 exposure bias，并在训练时直接对 self-generated rollout + KV cache 进行监督。[R5]

当前项目：

- 没有 self-generated history fine-tuning；
- 每次只独立去噪一个新帧；
- 最长训练位置参数为 32 帧，却尝试 200+ 帧；
- stream cache 长期携带旧误差；
- 4 步采样误差会进入下一帧上下文。

Rolling Forcing 通过多帧联合去噪、训练时自生成历史和长窗口蒸馏缓解误差传播；Context Forcing 通过长上下文 teacher 与 Slow-Fast Memory 处理长时历史。[R6][R10] 这些工作共同说明：仅靠推理后处理无法完全消除结构性 train–test gap。

## 5.10 根因 J：4 步 DPM-Solver++结论证据不足

**等级：待实验验证。**

DPM-Solver++确实是高阶快速扩散 ODE solver，但论文的通用高质量结果主要在 15–20 步范围，而不是对任意视频世界模型都能在 4 步无损。[R15] 本项目“4 步质量≈10 步”的结论缺少原始配对视频、多个 seed、长期指标和动作服从评测。

在单帧看似接近的情况下，微小采样误差仍可能在 200 帧自回归中指数式放大。因此应同时评估：

- 单帧质量；
- 10/50/200/1000 帧累计漂移；
- 动作响应；
- failure time；
- 4/6/10/15 步的速度—稳定性 Pareto。

## 5.11 根因 K：VAE 回投和色彩锚定掩盖而非解决世界状态漂移

**等级：确定机制风险。**

`play_oasis.py` 强制 `reproject_smooth=True`，使 `reproject_every>0` 时实际**每帧**回投；`reproject_beta` 固定为 0.5。于是 `--reproject-every 2/4/8` 在 smooth 模式下没有对应的周期语义。

`color_anchor=1.0` 每次回投都把当前 RGB 每通道均值/方差完全匹配到 reset 帧。这会：

- 抑制紫色/暗化统计漂移；
- 同时阻止合法的室内外、昼夜、火光和天气变化；
- 让以“当前 RGB histogram 到 reset 的距离”为主的漂移指标天然变好；
- 不能保证树、墙、箱子等几何和身份保持。

视觉结果也显示：色彩保持为白天并不等于世界稳定；优化版在 150–200 帧仍出现大面积白墙、地形扁平化和对象形态改变。

## 5.12 根因 L：动作条件表达过弱

**等级：高概率。**

25D action 仅经过线性层后加到 timestep condition，没有：

- 显式相机状态；
- 速度/角速度状态；
- 世界坐标；
- object/entity state；
- 交互结果状态；
- 独立动作 token 或 cross-attention。

当 action 经过 `action_scale>1` 放大时，模型还可能进入未训练范围。当前“转不动”“运动衰减”既可能是推理缓存问题，也可能反映基础模型动作控制容量不足。必须用动作—视觉响应曲线和逆动力学模型定量诊断，而不是只凭肉眼。

---

## 6. 代码与配置风险清单

| ID | 风险 | 证据 | 级别 | 建议 |
|---|---|---|---:|---|
| C01 | 已知有害 memory 默认开启 | `play_oasis.py:63,169-172`；最新诊断称修复未实现 | P0 | 默认关闭，显式 opt-in |
| C02 | 交互默认与 long-rollout 评测不一致 | play 强制 smooth+memory；`eval_rollout.py` 未开启二者 | P0 | 共用同一个配置文件和构建函数 |
| C03 | `reproject_every` 在 smooth 模式下失真 | `oasis_engine.py:389-405` | P0 | 拆分 period 与 strength |
| C04 | memory K/V 读取 live cache | `oasis_engine.py:492-545` | P0 | 独立 cache 或独立 memory encoder |
| C05 | memory 使用 zero action | `oasis_engine.py:543` | P1 | 保存真实历史 action |
| C06 | memory K/V 每次随机变化 | `_stab()` 使用全局 RNG | P0 | 固定/预计算表示，拆 RNG |
| C07 | pose 写入顺序错位 | `step()` 在 flow update 前写 memory | P0 | 绑定 observation pose |
| C08 | `mem_lock` 死参数 | 定义但未读取 | P1 | 实现 TTL 或删除 |
| C09 | `_mem_ramp=[1.0]` 无渐入 | `oasis_engine.py:161` | P1 | 明确 schedule 与单元测试 |
| C10 | `_mem_lock_kv` 死状态 | 只清空不消费 | P2 | 删除或正确缓存 pre-RoPE tokens |
| C11 | sweep 传入未被引擎消费的字段 | `mem_ramp/mem_soft/mem_topk/out_ema` | P1 | 配置 schema 拒绝未知字段 |
| C12 | 标称角度协议错误 | `eval_spin.py:54` 等 | P0 | 使用真实 pose/视觉验证角度 |
| C13 | checkpoint loader 不支持官方格式 | engine 只 `torch.load` | P0 | suffix-aware safetensors loader |
| C14 | DiT `strict=False` 静默兼容 | `oasis_engine.py:182-183` | P0 | missing/unexpected 非空即失败 |
| C15 | `generate.py` 使用旧 torchvision video API | `generate.py:9` | P1 | 统一使用 `video_io.py` / PyAV |
| C16 | MPS API 无平台 guard | sweep/revisit | P1 | `if torch.backends.mps.is_available()` |
| C17 | 部分输出目录不创建 | diag/sweep | P2 | 统一 artifact manager |
| C18 | selftest 范围被过度表述 | 只测基础 exact cached path | P1 | 为 stream/memory/noise/reproject 单独测试 |
| C19 | 无配置版本、权重 hash、git commit 落盘 | 全项目 | P0 | 每次 run 保存 manifest |
| C20 | 无失败检测和恢复策略 | 仅 NaN clamp | P1 | 加 latent/KV 健康度与回滚 |

### 6.1 selftest 的真实覆盖范围

`oasis_engine.py --selftest` 能验证基础 cached single-frame path 与 full-sequence path 在特定条件下的一致性，但没有覆盖：

- stream drop-oldest；
- context noise；
- memory；
- smooth reproject；
- color anchor；
- DPM2M 长序列；
- 滑窗多次发生后的累计误差。

因此“KV 缓存数学无损”只能限定为被测试的 exact 基础路径，不能扩展为默认交互系统整体数学无损。

---

## 7. 文档与实验结论审计

### 7.1 时间线冲突

项目 2026-07-06 的 README、LONGHORIZON 和 HTML 报告将 WorldMem-lite 描述为有效默认模块；2026-07-07 的 `memory-misinjection` 诊断则明确指出：

- 角速度估计高估约 4×；
- 模型在约 25° 后停转；
- 同一历史帧连续误注入；
- ON 触发后与 OFF 显著分叉；
- 修复候选尚未实现。

因此最终判断必须以 2026-07-07 的代码和诊断为准。早期“SSIM 0.42→0.68”“回望记住场景”只能视为待重新验证的历史结果。

### 7.2 视觉审计

![本地视觉证据总览](visual_audit_contact_sheet.png)

主要观察：

1. **baseline milestones：** 从早期白桦、木板、草地较清晰，逐步变成大面积白色结构、平坦地面和暗色抽象画面，属于严重几何与语义退化。
2. **winner/color-anchor milestones：** 白天色调保持更久，但树木、墙体和地形结构仍不断改变；200 帧并非稳定世界状态。
3. **user session strip：** 后期出现明显紫/暗主题漂移与几何变化。
4. **memory revisit 140deg：** memory-on 看似恢复白桦/木板，但角度协议无效，且可能是强制复制旧视觉而非正确视角重建。
5. **spin start/end：** 首尾相似不能证明 360°闭环，因为后续诊断已说明模型未转满一圈。
6. **`Oasis_Interactive.png`：** 近乎空白，只剩窄线，无法作为成功证据，可能是失败或过期截图。
7. `media/sample_*.gif` 与 `arch.png` 属于上游示例/说明，不是本地改进实验结果。

### 7.3 当前指标的偏差

- histogram drift 到 reset：把合法视角/场景改变也计为漂移；又被 color anchor 直接优化；
- sharpness、edge density：高度依赖场景内容；过锐化反而可能得高分；
- SSIM：只有在真实 pose 高度匹配时才有几何意义；
- arbitrary composite score：权重没有人类偏好校准；
- 单 prompt、单动作、单 seed：无法说明泛化；
- 没有 confidence interval 或 failure-rate；
- 没有 ground-truth simulator replay。

VBench 将身份一致性、运动平滑、闪烁和空间关系拆成独立维度，说明视频质量不应压成一个任意加权分数。[R11] FVD 也不应被当作唯一答案，因为已有研究显示它对严重时间破坏可能不够敏感、偏向单帧内容质量。[R12]

---

## 8. 可落地解决方案

## 8.1 P0：先恢复可靠基线（无需训练）

### 8.1.1 默认关闭记忆

修改 `play_oasis.py`：

- 删除 `--no-memory` 的“默认开”语义；
- 改为 `--memory` 显式启用；
- UI 中显示 `MEMORY=EXPERIMENTAL`；
- 所有 benchmark 默认 memory=False。

这是最重要且风险最低的修改。

### 8.1.2 统一配置

新建 `config.py`：

```python
@dataclass(frozen=True)
class EngineConfig:
    context_frames: int = 8
    ddim_steps: int = 6
    sampler: Literal["ddim", "dpm2m"] = "dpm2m"
    window_mode: Literal["exact", "stream", "periodic_recache"] = "stream"
    context_noise: bool = True
    stab_t: int = 50
    reproject_period: int = 0
    reproject_strength: float = 0.0
    color_anchor_strength: float = 0.0
    memory_mode: Literal["off", "legacy_kv", "aligned_latent"] = "off"
    seed: int = 0
```

要求：

- 未知字段立即报错，避免 sweep no-op；
- play/eval/sweep 使用同一 `build_engine(config)`；
- 每次 run 保存完整 JSON、代码 commit、权重 hash、依赖版本和设备信息；
- 报告只比较配置 manifest 完全可追溯的结果。

### 8.1.3 修复权重加载

新建 `checkpoint_io.py`：

- `.safetensors` 使用 `safetensors.torch.load_model(..., strict=True)`；
- `.pt/.pth` 使用 `torch.load(..., weights_only=True)`；
- 明确检查 missing/unexpected keys；
- 保存并校验 SHA-256；
- 禁止“改扩展名当转换”；
- 在 manifest 中记录官方模型版本。

### 8.1.4 拆分随机数流

引擎初始化：

- `sample_generator`：新帧初始噪声；
- `context_generator`：context noising；
- `memory_generator`：仅实验性 memory 随机量；
- paired benchmark 直接传入预生成 `frame_noise[t]` 和 `context_noise[t,k]`。

严格保证某项功能开关不会改变其他随机量。

### 8.1.5 修复 reproject 语义

把“周期”和“强度”分离：

```text
reproject_period = N        # N 帧触发一次，0=关闭
reproject_strength = beta   # 每次触发混合强度，0~1
```

若要平滑成每帧小步，可令：

```text
beta_each = 1 - (1 - beta_period)^(1/N)
```

而不是所有 N 都固定每帧 0.5。VAE encode 前先 clamp 到训练值域；记录 VAE round-trip error。默认先关闭 color anchor，之后只考虑带 scene-change gate 的低频亮度/白平衡校正。

### 8.1.6 工程修复

- 所有输出使用统一 `RunArtifactManager` 创建目录；
- MPS 调用做平台检查；
- `generate.py` 统一使用 PyAV/`video_io.py`；
- action 文件缺失时由 `action_script.py` 现场生成或给出明确错误；
- 添加 `requirements.lock` 或 `uv.lock`；
- 添加 smoke test 与 CI。

## 8.2 P1：推理侧稳定性改进（memory 仍默认关闭）

### 8.2.1 周期性精确 recache

比较三种策略：

1. exact 每次滑窗重算；
2. stream 只 drop-oldest；
3. periodic recache：平时 stream，每 8/16 帧用当前窗口重新 prefill。

第三种可在速度与漂移之间折中。不要直接假设永久保留首帧 K/V 一定有益；Deep Forcing 已观察到朴素 sink 可能导致运动停滞。[R7]

### 8.2.2 Latent/KV 健康监测与回滚

逐帧记录：

- latent mean/std/min/max/kurtosis；
- VAE round-trip error；
- 每层 K/V norm 和增长率；
- attention entropy；
- NaN/Inf/clamp 比例；
- 光流速度、动作响应和重复帧率。

定义 catastrophic failure detector：

- 连续低光流但转向动作持续；
- 大面积单色/边缘骤降；
- latent norm 超训练分位数；
- 帧间突变超过阈值。

触发后可回滚最近稳定 latent，临时切换 exact recache 或增大扩散步，而不是只 `nan_to_num()` 后继续污染历史。

### 8.2.3 少步采样自适应

- 默认 6 步作为保守基线；
- 静止/低风险可 4 步；
- 高动作、重访或健康度异常时升到 8–10 步；
- 以长时 failure rate 而非单帧观感选择采样器。

## 8.3 P1.5：无需训练的保守记忆原型

当前 raw K/V memory 不应继续作为产品路径。推理侧可尝试更保守的 `aligned_latent`：

1. 只有经历“明确离开”后才允许重访；
2. 使用真实 pose；没有真实 pose 时，要求高置信视觉重叠；
3. 相对 yaw 无 warp 时限制到 1–2°、平移小于 0.25m；
4. 使用 feature matching + RANSAC homography/flow 对齐历史图；
5. 构建遮挡和有效区域 mask；
6. 把历史 RGB/latent warp 到当前坐标；
7. 仅以较小 gain 混入 x₀/latent correction，不直接拼入每层 temporal self-attention K/V；
8. 最多连续注入 1–3 帧，随后 cooldown；
9. 检索不确定时**不注入**。

memory unit 至少保存：

```text
latent / compressed tokens
RGB thumbnail or semantic embedding
true pose + timestamp
historical action
world state/version
retrieval confidence
validity/occlusion mask
```

必须加入视觉相似但不同地点的 hard negative，测 false-trigger rate。

## 8.4 P2：小规模训练，解决结构性问题

### 8.4.1 Memory cross-attention adapter

推荐结构：

- 冻结原 DiT 和大部分 VAE；
- 在后 4 个时空 block，或每隔 4 个 block，加入 zero-initialized memory cross-attention；
- memory key/value 来自经过 pose/flow 对齐和压缩的历史 tokens；
- query 使用当前帧 hidden；
- 条件加入相对位置 `(Δx, Δz, sinΔyaw, cosΔyaw, Δt)` 和 confidence；
- 使用低秩投影或 bottleneck，目标新增可训练参数约 10–30M；
- gate 初始为 0，确保训练开始时等价于基础模型。

这样 memory 与当前时序 self-attention 解耦，不再污染原缓存，也能显式学习“何时忽略错误记忆”。

### 8.4.2 Self-generated rollout 训练

采用 Self Forcing 思路：训练时让模型消费自己生成的历史，通过 KV cache 展开 4–16 帧，再对整段视频施加损失。[R5]

建议：

- stochastic truncated BPTT；
- 真实历史和自生成历史混合 curriculum；
- 从 4 帧逐步扩到 16/32 帧；
- memory-on 与 memory-off 都训练；
- 在非重访负样本上惩罚 memory gate 打开。

### 8.4.3 多帧联合去噪

Rolling Forcing 指出逐帧独立采样会加速错误传播，并提出同时去噪多个未来帧。[R6] 可先做 2–4 帧小窗口联合去噪：

- 保持交互延迟可控；
- 使用 progressive noise level；
- 第一帧立即显示，后续帧作为短预测缓冲；
- 训练后再蒸馏到少步学生。

### 8.4.4 损失函数

总损失可为：

```text
L = L_diffusion
  + λwarp L_occlusion_aware_temporal_warp
  + λrevisit L_revisit_feature_cycle
  + λid L_object_identity
  + λaction L_inverse_dynamics/action_response
  + λgate L_memory_retrieval_contrastive
  + λneg L_nonrevisit_no_regression
  + λroll L_long_rollout_health
```

其中：

- `L_diffusion` 保持原 v-prediction；
- temporal warp 只在可见区域使用；
- revisit feature 用 DINO/LPIPS 类感知特征，且只在 pose 匹配时计算；
- identity 可利用游戏实体 ID/分割 mask；
- action consistency 可训练 inverse dynamics head；
- hard negative 保证相似纹理不同地点不触发 memory。

## 8.5 P3：真正的轻量化

当前完整模型约 837M 参数，主要推理路径仍不算“小模型”。建议分两步：

### 8.5.1 先量化再蒸馏

- Apple Silicon 可继续使用 PyTorch MPS；PyTorch 官方提供 MPS backend。[R13]
- 若追求更低内存，可将模型移植到 MLX；MLX 官方支持按模块选择的 weight-only 量化与 quantized linear。[R14]
- 先做 8-bit weight-only，验证 200/1000 帧稳定性；再尝试 4-bit；
- LayerNorm、AdaLN modulation、输出层、VAE bottleneck、关键 attention projection 保留 fp16/fp32；
- 初期不要量化 K/V cache；
- 量化评测必须看长期累积，而非单帧 PSNR。

### 8.5.2 模型蒸馏目标

建议目标：

- dynamics DiT：250–350M；
- VAE：80–120M；
- 总参数：330–470M；
- 4–6 步学生；
- 先用稳定 teacher rollout + ground-truth simulator 数据蒸馏，再压缩宽度/深度；
- 最终取消每帧 VAE reproject，让模型训练时学会 latent manifold 稳定性。

仅把当前 837M 权重量化到 4-bit 会降低内存，但不会解决结构漂移和幻觉；“轻量”与“稳定”必须联合优化。

---

## 9. 建议修改位置

| 文件 | 建议修改 |
|---|---|
| `play_oasis.py` | memory 默认关闭；不强制 smooth；从统一 config 构建；保存 run manifest；显示实验性功能状态 |
| `oasis_engine.py` | 分离 RNG；修复 reproject period/strength；严格 checkpoint loader；memory 默认 off；重构 pose 时序；增加 health telemetry；增加 periodic recache |
| `oasis_engine.py::_mem_kv_for` | 禁止读取 live cache；保存历史 action；移除随机 `_stab` 或固定 noise；最好废弃 raw K/V 路径 |
| `oasis_engine.py::_retrieve_memory` | 实现 departure/return state machine、TTL、streak cap、cooldown、置信度；无对齐不注入 |
| `eval_rollout.py` | 使用部署同配置；保存逐帧 latent/KV/pose；多 prompt/seed；移除 histogram 作为主指标 |
| `eval_spin.py` | 删除固定 360°标签；使用真实 pose；拒绝未知 config；去除任意综合 score 或先做校准 |
| `diag_onoff_grid.py` | 预生成配对噪声；保存 seed/noise hash；创建输出目录 |
| `generate.py` | 使用项目 PyAV I/O；统一 checkpoint loader |
| `sweep_spin.py` / `exp_memory_revisit.py` | MPS guard；输出目录；配置 schema；真实 pose protocol |
| 新建 `config.py` | 单一配置源、合法范围和序列化 |
| 新建 `checkpoint_io.py` | `.pt`/`.safetensors` 严格加载、hash 校验 |
| 新建 `telemetry.py` | latent/KV/flow/action/latency 逐帧记录 |
| 新建 `tests/` | cache equivalence、RNG isolation、schedule、checkpoint、platform、memory negative tests |
| 新建 `train_adapter.py` | memory adapter + self-generated rollout 微调 |
| 新建 `dataset/recorder.py` | RGB/action/pose/depth/entity/time 对齐采集 |

---

## 10. 分阶段实验与消融计划

### 阶段 A：可复现性与正确性

| 实验 | 目的 | 变体 | 主指标 | 预期/门槛 | 优先级 |
|---|---|---|---|---|---:|
| A0 | 重建无记忆基线 | exact/stream，6-step | 逐帧 hash、视频、failure time | 同配置可重复 | P0 |
| A1 | RNG 隔离 | memory off/on 但预生成同噪声 | 每帧 noise hash、ON/OFF SSIM | 开关不改变采样噪声 | P0 |
| A2 | 配置一致性 | play config = eval config | manifest diff | 必须为零差异 | P0 |
| A3 | 权重完整性 | 官方 safetensors / 转换 pt | missing/unexpected、输出 hash | 严格加载通过 | P0 |
| A4 | cache 正确性 | full/exact cached/stream | 层级 max error | exact 路径误差在容差内 | P0 |

### 阶段 B：稳定器隔离消融

最少 5 seeds、6 个初始世界/画面、6 类 action script，分别运行 200 帧和 1000 帧。

| 因子 | 水平 |
|---|---|
| sampler steps | 4 / 6 / 10 / 15 |
| sampler | DDIM / DPM2M |
| context noise | off / t=14 / 25 / 50 / 100 |
| cache | exact / stream / recache-8 / recache-16 |
| reproject period | 0 / 1 / 2 / 4 / 8 |
| reproject strength | 0.1 / 0.25 / 0.5 / 1.0 |
| color anchor | 0 / 0.25 / 0.5 / 1.0，带/不带 scene gate |

不建议一开始跑完全笛卡尔积。先做单因素筛选，再对前 2–3 个候选做小型 factorial，所有比较必须配对噪声。

### 阶段 C：记忆安全性

| 实验 | 比较 | 关键指标 |
|---|---|---|
| C0 | memory off vs legacy raw K/V | 非重访退化、false trigger、failure time |
| C1 | raw K/V vs isolated-cache K/V | 注入首帧跳变、对象一致性 |
| C2 | zero action vs stored action | 回望特征一致性、动作响应 |
| C3 | unwarped vs warped latent | revisit LPIPS/DINO、非重访回归 |
| C4 | action pose vs flow pose vs true pose | pose error、检索 P/R |
| C5 | 无 state machine vs departure/cooldown/streak cap | 连注长度、硬切计数 |
| C6 | 相似地点 hard negatives | false positive rate、hallucination rate |
| C7 | 1/2/4/8/12° yaw threshold | 安全—召回曲线 |

记忆的合格标准不是“某个回望 SSIM 变高”，而是：

1. true revisit 明显改善；
2. 非重访几乎不退化；
3. false trigger 很低；
4. 不锁死动作和运动；
5. 在相似纹理不同地点不会复制错误对象。

### 阶段 D：训练型 adapter

| 实验 | 变体 | 目的 |
|---|---|---|
| D0 | late-4 blocks / every-4 blocks / all blocks | 找最小有效注入位置 |
| D1 | relative pose off/on | 验证状态条件价值 |
| D2 | timestamp off/on | 处理动态世界变化 |
| D3 | teacher-forcing / mixed / self-forcing | 测 exposure bias |
| D4 | 1-frame / 2-frame / 4-frame joint denoise | 测误差传播 |
| D5 | 无 hard negative / 有 hard negative | 控制误检 |
| D6 | 10M / 20M / 30M trainable adapter | 容量—性能 Pareto |

### 阶段 E：轻量化与部署

| 实验 | 变体 | 主指标 |
|---|---|---|
| E0 | MPS fp32/fp16/bf16 | p50/p95 latency、峰值统一内存、长期质量 |
| E1 | MLX fp16 / int8 / int4 | 同上 + 200/1000 帧退化 |
| E2 | VAE 原版 / 蒸馏 VAE | 重建 LPIPS、延迟、世界模型累计漂移 |
| E3 | 608M / 350M / 250M dynamics student | action fidelity、长期一致性、内存 |
| E4 | 固定 4/6 步 / 自适应步数 | 速度—失败率 Pareto |

---

## 11. 评价协议与指标

### 11.1 数据划分

按世界 seed、地图区域、biome、光照和路径划分，禁止同一场景近邻帧跨 train/test。建议测试集至少包含：

- 静止；
- 前进/后退；
- 低速/高速 yaw、pitch；
- 离开并原路返回；
- 闭环路径；
- 物体放置/破坏/交互；
- 室内外与昼夜；
- 相似纹理但不同地点；
- 动态实体穿过；
- 长达 1000 帧的压力测试。

### 11.2 指标

| 维度 | 指标 | 使用条件 |
|---|---|---|
| 单帧保真 | LPIPS、DINOv2 cosine、DreamSim、PSNR/SSIM | 仅 pose/可见区域匹配时 |
| 时序一致 | tLPIPS、遮挡感知 flow-warp error、flicker、jerk | 全序列 |
| 动作服从 | command-flow correlation、逆动力学 action accuracy/F1 | 有动作标签 |
| 空间闭环 | pose-verified revisit LPIPS/DINO/SSIM | 达到相同真实 pose 后 |
| 对象身份 | 实例 tracker ID switch、区域特征漂移、实体 appearance consistency | 有实体 ID/mask 最佳 |
| 幻觉 | 对象无因出现/消失、错误复制、scene cut、人工盲评 | 有 GT simulator replay |
| 失败率 | time-to-failure、200/1000 帧 catastrophic failure rate | 多 seed |
| latent/KV | norm drift、kurtosis、attention entropy、NaN/clamp rate | 逐层 telemetry |
| 系统 | first-frame、p50/p95 frame latency、峰值内存、能耗、崩溃率 | 目标设备 |

VBench 的细分维度可作为补充，但它面向一般视频生成，不能替代动作和真实 pose 评测。[R11] FVD 只作为多样本分布级辅助指标，不用于单次 rollout 或 loop closure 主判据。[R12]

### 11.3 建议工程验收目标

以下是建议目标，不是当前项目已达到的结果：

- paired non-revisit 指标相对 memory-off 退化不超过 2–3%；
- memory false-trigger rate <1%；
- 同一 memory 连续注入不超过配置上限；
- verified revisit 的 DINO/LPIPS 至少改善 15–20%；
- 200 帧 catastrophic failure rate 比当前可靠基线下降 ≥50%；
- 1000 帧测试中 catastrophic collapse <5% episode；
- M2 Pro 16GB：p50 ≤0.8 s/frame，p95 ≤1.0–1.2 s/frame，峰值统一内存 ≤6GB；
- 所有结果至少 5 seeds，报告均值、标准差和 bootstrap CI。

项目 README 声称 0.6–0.9 s/frame、3.5–4GB 等结果，但压缩包没有原始 timing/memory 日志，本次不能确认。

---

## 12. 数据建设方案

要从 demo 进入可训练世界模型，需新增游戏数据 recorder，逐帧同步保存：

```text
rgb_frame
25D action + raw keyboard/mouse event
true camera pose / quaternion / position
world seed + map chunk id
simulation tick + render timestamp
velocity / angular velocity
(optional) depth
(optional) semantic/instance segmentation
(optional) entity IDs and states
world-changing events: block place/destroy, item use, attack
```

### 12.1 数据 QA

- 检查帧—动作延迟和 tick 对齐；
- 检查掉帧、重复帧、可变 FPS；
- 检查 teleport/respawn/菜单/HUD 状态；
- 记录 FOV；
- 检查 pose jump；
- 输出每段的可视化轨迹与 action histogram；
- 对闭环片段自动验证实际到达误差。

### 12.2 记忆训练样本

构造三元组：

```text
query current view
positive historical view with real overlap / same world state
hard negative visually similar but different location or stale world state
```

动态世界中，同地点在物体被破坏后不能盲目恢复旧状态，因此 timestamp/world-state version 必须进入 memory unit。

---

## 13. 资源需求

### 13.1 推理与消融

- 当前 M2 Pro 16GB 可用于单次交互与小规模验证；
- 全量 5 seeds × 多配置 × 1000 帧建议使用至少一张 24–48GB NVIDIA GPU 提高吞吐，并保留 M2 Pro 做最终设备测量；
- 原始视频、逐帧 telemetry 和 latent 抽样会产生较大存储，建议至少预留 200–500GB 实验空间。

### 13.2 Adapter 微调

保守估计：

- 冻结 608M DiT，仅训练 10–30M adapter；
- 8–16 帧 latent clip、microbatch 1、mixed precision、gradient checkpointing；
- 24GB 可能可跑小配置，但应以 48GB GPU 为更稳妥起点；
- 若做 32 帧 self-forcing、联合去噪和多 loss，可能需要 2×24GB 或 1×80GB；
- 具体峰值需先做最小 batch profile。

### 13.3 蒸馏

长 rollout teacher-student 蒸馏计算更重，建议 2–4×48/80GB 级 GPU。若资源有限，应先完成 adapter 与数据闭环，确认方法有效后再蒸馏，避免在错误 memory 机制上投入算力。

---

## 14. 实施路线图

### M0：可复现基线

- memory 默认 off；
- 权重严格加载；
- 依赖锁和 manifest；
- 配对 RNG；
- 有效 pose 协议；
- 原始结果完整保存。

**退出条件：** 同一设备、配置和噪声可重复；play 与 eval 完全同配置。

### M1：无记忆长时稳定

- exact/stream/periodic recache；
- context noise、采样步、reproject 的严格消融；
- health telemetry + failure detector；
- 选出无 memory 的 200/1000 帧 Pareto baseline。

**退出条件：** 关闭强色彩锚定后仍显著降低结构 failure rate。

### M2：安全重访记忆

- 真实 pose recorder；
- departure/return state machine；
- 对齐、遮挡 mask、hard negative；
- memory 非重访无退化。

**退出条件：** false trigger <1%，verified revisit 提升且动作不锁死。

### M3：训练型记忆和自生成历史

- zero-init memory adapter；
- self-forcing rollout；
- 2–4 帧联合去噪；
- 多场景数据与长期评测。

**退出条件：** 1000 帧稳定性、对象身份、动作服从同时改善。

### M4：本地小模型

- student dynamics + distilled VAE；
- 8-bit/4-bit 选择性量化；
- MLX/MPS 设备优化；
- 删除每帧 VAE 回投依赖。

**退出条件：** 达到目标延迟/内存，且长期质量没有因压缩明显倒退。

### 推荐顺序

```text
正确性与可复现性
    → 无记忆稳定基线
    → 对齐且保守的记忆
    → 训练型 memory adapter + self-generated rollout
    → 少步蒸馏
    → 模型/VAE 压缩与量化
```

不建议的顺序是继续在当前 raw K/V memory 上调 `yaw_thresh`、`gain`、`color_anchor`，因为其核心空间错位和状态关联问题无法由阈值消除。

---

## 15. 最终结论

### 15.1 已能确定的结论

1. 当前仓库是推理改造 fork，不是完整可训练项目。
2. 默认 memory 路径存在已知严重误注入，且项目自身最新文档承认修复未实现。
3. 历史 K/V 未做空间对齐，与模型同 patch temporal attention 的结构直接冲突。
4. memory K/V 提取读取 live cache、使用 zero action、受随机 context noise 影响。
5. pose 更新与 memory 写入顺序存在一帧语义错配。
6. `mem_lock`、ramp 等实现与文档不一致。
7. 交互默认配置没有被 long-rollout 评测覆盖。
8. 标称 72°/140°/360°协议无效，早期闭环结论需要撤回并重做。
9. 色彩锚定改善了颜色统计，却未证明几何、物体身份和世界状态稳定。
10. 项目缺少权重、依赖锁、训练链路和原始实验资产，当前报告无法独立复现。

### 15.2 高概率但仍需实验量化的结论

1. 无 memory 时的长期漂移主要来自 exposure bias、有限训练时长、stream cache 近似和少步采样误差累积。
2. 光流位姿与生成停滞构成正反馈，放大 memory 错误。
3. 每帧 VAE 回投可降低 latent 统计漂移，但也引入重建误差和延迟。
4. 4 步 DPM2M 可能在长时程中比单帧比较显示的代价更大。

### 15.3 达成最终目标的最现实路线

仅靠推理侧补丁可以把项目变成更可靠的短时 demo，但很难达到稳定的长期世界状态。要实现“可本地推理、画面稳定、时序一致、低幻觉的小型世界模型”，推荐采用：

> **无记忆可靠基线 + 真实 pose 数据 + 对齐的显式记忆 adapter + self-generated rollout 训练 + 少步蒸馏 + 选择性量化。**

其中第一步不是添加更多功能，而是关闭已知有害路径并建立严格的因果评测。只有在非重访场景不退化、真实闭环得到改善后，memory 才应重新进入默认配置。

---

## 参考资料

- **[R1]** Etched AI, *open-oasis* official repository, Oasis 500M weights and action-conditioned inference code. https://github.com/etched-ai/open-oasis
- **[R2]** Decart & Etched, *Oasis* official project page, architecture and dynamic noising. https://oasis-model.github.io/
- **[R3]** Chen et al., *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*, arXiv:2407.01392.
- **[R4]** Xiao et al., *WorldMem: Long-term Consistent World Simulation with Memory*, arXiv:2504.12369.
- **[R5]** Huang et al., *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*, arXiv:2506.08009.
- **[R6]** Liu et al., *Rolling Forcing: Autoregressive Long Video Diffusion in Real Time*, arXiv:2509.25161.
- **[R7]** Yi et al., *Deep Forcing: Training-Free Long Video Generation with Deep Sink and Participative Compression*, arXiv:2512.05081.
- **[R8]** *Rolling Sink: Bridging Limited-Horizon Training and Open-Ended Testing in Autoregressive Video Diffusion*, arXiv:2602.07775.
- **[R9]** *WorldPack: Compressed Memory Improves Spatial Consistency in Video World Modeling*, arXiv:2512.02473.
- **[R10]** *Context Forcing: Consistent Autoregressive Video Generation with Long Context*, arXiv:2602.06028.
- **[R11]** Huang et al., *VBench: Comprehensive Benchmark Suite for Video Generative Models*, arXiv:2311.17982.
- **[R12]** Ge et al., *On the Content Bias in Fréchet Video Distance*, arXiv:2404.12391.
- **[R13]** PyTorch documentation, *MPS backend*. https://docs.pytorch.org/docs/stable/notes/mps.html
- **[R14]** Apple MLX documentation, `mlx.nn.quantize`. https://ml-explore.github.io/mlx/
- **[R15]** Lu et al., *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*, arXiv:2211.01095.
- **[R16]** Hugging Face safetensors documentation, Torch API. https://huggingface.co/docs/safetensors/api/torch

