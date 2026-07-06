# 小规模可本地世界模型盘点(2024–2026,重点新增/遗漏项)

## 先回答核心问题:色调慢漂移是不是参数量问题?

**证据指向"不是"**。最直接的反例是 WorldMem 和 Memory Forcing——两者都用**与你完全相同的 open-oasis 500M DiT + VAE 权重**做底座,不加参数量,只加记忆机制和训练协议,就把长程一致性从 Oasis 的 FVD 196.8 拉到 84.9(Memory Forcing 论文 Table 1,1500 帧评测:Oasis PSNR 16.83 → Memory Forcing 21.41,https://arxiv.org/abs/2510.03198)。反过来,2.3B 的 Waypoint-1-Small 模型卡也照样承认 "Long interactive rollouts may drift, collapse, or become inconsistent"。业界共识的两个真正病因:

1. **曝光偏差(train-test gap)**:训练时喂真值上下文、推理时喂自己的输出,误差沿滑窗复利累积——语义/色调这类低频统计量最先漂。解法是 Self-Forcing 类后训练(训练时就做带 KV 缓存的自回归 rollout,Waypoint 全系、Self-Forcing、Rolling Forcing 都用)。你的 stab_t=50 上下文加噪本质上是这个思路的免训练近似,治得了高频崩坏(过锐化),治不了低频统计漂移。
2. **ctx8 滑窗外无全局锚**:90 帧后第一帧早已滑出窗口,模型对"世界主题"没有任何长期参照,色调就沿数据分布的低阻力方向(Minecraft 黄昏/紫色时段大量存在于训练数据)游走。解法是 attention sink / 锚帧(Rolling Forcing、LongLive 的 frame sink + KV re-cache)或显式记忆库(WorldMem)。

**免训练可试**:把第 0 帧(或每 N 帧一个干净关键帧)的 KV 永久钉在缓存里当 sink,不随滑窗淘汰——这是 Rolling Forcing/LongLive 反漂移的核心,纯推理侧改动。

---

## 1. 新发现/遗漏的小规模开源世界模型

### Waypoint-1.5-1B(Overworld,2026)★ 本次最大发现
- **参数量**: 1.2B(BF16 checkpoint 约 2GB);另有 Waypoint-1-Small / 1.1-Small(2.3B/3B)
- **架构**: 自回归 Diffusion Transformer,rectified flow + diffusion forcing 训练,**self-forcing + DMD 蒸馏**后训练;Tiny Hunyuan VAE(4x 时间压缩、8x 空间压缩,一次生成 4 帧/输入)
- **动作接口**: 键鼠自由输入 + 文本 prompt,逐帧条件化,零延迟
- **权重**: 开源,Apache 2.0 — https://huggingface.co/overworld/Waypoint-1.5-1B 和 **360P 版**(明确面向低端硬件,Apple Silicon 支持"coming soon") https://huggingface.co/overworld/Waypoint-1.5-1B-360P
- **帧率**: RTX 5090 56–72 FPS,RTX 3090 30 FPS(w8a8 量化);推理库 world_engine(https://github.com/Wayfarer-Labs/world_engine)支持 int8/fp8/nvfp4 量化,README 明确列出 Apple Silicon,代码有 mps 分支
- **长程一致性**: **512 帧上下文窗口(~10s@50FPS)**,远超你的 ctx8;self-forcing 后训练明确针对 "noisy long rollouts";但模型卡诚实承认长 rollout 仍可能漂移
- **M2 Pro 16GB 可行性**: 内存上完全放得下(2GB 权重 + tiny VAE);MPS 路径存在但未官方调优,预计个位数 FPS——和你现在 0.75s/帧一个量级

### WorldMem(NTU/NUS,NeurIPS 2025)★ 与你的问题最对口
- **参数量**: 与 open-oasis 同级(README 原话:"Our model architecture is based on Open-oasis. We also use pretrained VAE and DiT weight from it")
- **机制**: 外挂记忆库存储历史帧 + pose/时间戳,按视野/位姿检索,用 memory attention 注入生成——专治"离开再回来世界变样"和窗外遗忘
- **权重**: 已发布,https://huggingface.co/zeqixiao/worldmem_checkpoints(diffusion_only.ckpt + vae_only.ckpt + pose 预测器,共 ~4.7GB);GitHub: https://github.com/xizaoqu/WorldMem;HF demo: https://huggingface.co/spaces/yslan/worldmem
- **长程表现**: 5000 帧评测 PSNR 24.01 / FID 15.13,"beyond context window" 一致性
- **M2 Pro 可行性**: 底座就是你正在跑的模型,你的全套优化(KV 缓存/dpm2m/滑窗)理论可迁移;记忆检索+额外 attention 会拖慢,估 1.5–2s/帧

### Memory Forcing(2025-10,arXiv 2510.03198)
- Oasis 级 DiT 底座 + **几何索引空间记忆**(增量 3D 重建 + Point-to-Frame 检索)+ Hybrid Training / Chained Forward Training
- 长程一致性数据最漂亮(上文 Table 1),显式区分"探索用时间记忆、重访用空间记忆"
- **但代码仓库还是占位符**("Coming soon",https://github.com/Junchao-cs/Memory-Forcing)——观察名单

### Matrix-Game 2.0(Skywork,2025-08)
- **1.8B**(SkyReels-V2-I2V-1.3B 底座改造,去文本分支加动作模块),MIT,权重开源:https://huggingface.co/Skywork/Matrix-Game-2.0
- 25 FPS 自回归 few-step diffusion,"minute-level" 长视频;GameWorld 基准上键鼠动作准确率 0.91/0.95,**显著超 Oasis(0.73/0.56)**
- 场景:通用/GTA 驾驶/TempleRun,**无 Minecraft**;官方要求 24GB 显存(A100/H100 测试)——16GB M2 Pro 很勉强,540p 下 fp16 或可硬挤但无人验证

### Rolling Forcing(NTU+腾讯 ARC,arXiv 2509.25161)/ LongLive(NVIDIA,1.3B/5B)
- 非游戏世界模型(流式文本→视频),但**反漂移技术拼图最全**:attention sink 锚定初始帧 KV + 滚动去噪;LongLive 加 KV re-cache + streaming long tuning,Apache 2.0,权重在 HF Efficient-Large-Model org(https://github.com/NVlabs/LongLive)
- 价值在于技术可移植到你的 open-oasis 推理管线(frame sink 免训练可试)

### Self-Forcing(Wan2.1-1.3B,Apache 2.0)
- https://github.com/guandeh17/Self-Forcing,权重 https://huggingface.co/gdhe17/Self-Forcing——曝光偏差修复的原型工作,单 4090 实时;非动作条件化,参考价值为主

### 其他查证结果
- **Odyssey-1/2**: 闭源托管 research preview,40ms/帧、宣称 5 分钟+连贯,无权重(https://odyssey.ml)
- **Mirage 1/2(Dynamics Lab)**: 闭源云端
- **Oasis 2.0 / MirageLSD(Decart)**: Oasis 2.0 只是 Minecraft mod 形态的云服务,无权重
- **NitroGen(NVIDIA)**: 是游戏智能体(像素→手柄),不是世界模型,排除
- **Jasmine**(arXiv 2510.27002): JAX 开源世界模型训练框架(Genie 复现 + common-craft 超大 Minecraft 数据集)——如果你想自己训小模型值得看
- **NFD(Next-Frame Diffusion,arXiv 2506.01380)**: 310M,A100 上 30+ FPS,block-causal attention + 一致性蒸馏 + 投机采样,未见权重
- **MineWorld(微软)补充**: 确认有 300M/700M/1.2B 三档、16/32 帧上下文,MIT,4–7 FPS(A100 对角解码)

## 2. 蒸馏/量化版 Oasis 社区项目

基本不存在成品。查到的全部:
- **iambhuvan/efficient-inference-world-models**: 训练免费优化,DPM-Solver++ 2M 5 步 + 动作幅度自适应步数,3.54x 加速(H100)。**关键负结果与你直接相关**:他们试过 KV-cache 量化/压缩、value 复用等 per-step 替换,全部在 950 帧 rollout 上复利崩坏(掉 5–22 dB)——结论是"减步数安全,per-step 近似不安全"。你该庆幸没走量化 KV 缓存这条路
- **blackfirebitcoin/Open-Oasis-500M-GB10**: FastAPI/WebSocket 服务器封装,负结果记录
- MLX/CoreML/int8 移植:**没有**。你现在的 MPS 管线可能已是 Apple Silicon 上最深入的 open-oasis 优化之一

## 3. 「更小但更稳」的存在吗?

严格 <500M 且长程更稳的:**没有**。但同尺寸更稳的路径已被验证,靠的全是三件事,没有一件是加参数:
1. **Self-forcing 后训练**(Waypoint、Self-Forcing、Matrix-Game 2.0)——治曝光偏差
2. **Attention sink / 锚帧 KV**(Rolling Forcing、LongLive)——治滑窗遗忘,免训练可移植
3. **显式空间记忆**(WorldMem、Memory Forcing)——治重访不一致,WorldMem 直接证明 500M 够用

---

## 值得本地试的 Top 3(M2 Pro 16GB)

| # | 项目 | 为什么 | 成本/风险 |
|---|------|--------|-----------|
| 1 | **WorldMem** (github.com/xizaoqu/WorldMem) | 底座=你手上的 open-oasis 权重,专治你这个症状;你的 KV 缓存/dpm2m 优化大概率可移植;权重已在 HF | 记忆 attention 拖慢至 ~1.5–2s/帧;代码按 CUDA 写,MPS 适配要动手 |
| 2 | **Waypoint-1.5-1B-360P** (huggingface.co/overworld/Waypoint-1.5-1B-360P) | 1.2B/2GB、Apache 2.0、512 帧上下文 + self-forcing 蒸馏 = 架构层面反漂移;world_engine 明确支持 Apple Silicon,官方 MPS 支持在路上 | 通用游戏画面非纯 Minecraft;MPS 下帧率未知,估 1–3 FPS |
| 3 | **免训练 frame-sink 实验(在你现有管线上)** | 把 Rolling Forcing/LongLive 的 attention sink 移植进 open-oasis:第 0 帧 KV 永久保留不随 ctx8 滑窗淘汰,给色调一个全局锚 | 零下载零训练,几十行改动;不保证根治(sink 帧的 KV 与新帧噪声水平不匹配时需配合你的 stab_t 调) |

观察名单:Memory Forcing(代码放出即为 WorldMem 的更强替代)、Waypoint 官方 Apple Silicon 支持落地。