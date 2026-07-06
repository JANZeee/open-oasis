# 残余色调/语义慢漂移是不是参数量问题?

## 1. 直接回答:**部分是,但只是次要因素**

参数量决定"漂移多快",不决定"是否漂移"。三层证据:

- **正相关存在**:同系列消融显示规模↑→一致性↑(WHAM 15M→1.6B,FVD 单调改善,1.6B 稳 ~2 分钟,Nature s41586-025-08600-3;MineWorld FVD 246→227,arXiv:2504.08388)。
- **大模型不免疫(上界)**:Decart 自己更大的线上 checkpoint 仍承认长上下文一致性未解,"scaling 可解"只是 hypothesis(oasis-model.github.io);2.3B 的 Waypoint-1-Small 模型卡照样写明长 rollout 会 drift/collapse。
- **小模型能稳(下界)**:DIAMOND 4M 参数在窄域长程稳定(arXiv:2405.12399);**WorldMem/Memory Forcing 用与你完全相同的 open-oasis 500M 权重,零加参、只加记忆机制,1500 帧 PSNR 16.83→21.41、FVD 196.8→84.9**(arXiv:2510.03198)——这是"不是参数问题"的最直接证明。

真正病因三条:exposure bias(训练喂真值、推理喂自产,误差沿滑窗复利)、ctx8 窗外无全局锚、昼夜/群系是训练分布内的"合法漂移方向"(WorldMem 证明无时间条件时模型混淆同地不同时刻,arXiv:2504.12369)。2025-26 全部长程稳定工作(Self Forcing arXiv:2506.08009、Rolling Forcing arXiv:2509.25161、MirageLSD 等)修的都是训练目标/记忆机制,没有一篇靠加参数;也**没有任何论文给出"参数量→稳定帧数"的显式 scaling 曲线**(最接近的 arXiv:2411.04434 只测 loss)。

## 2. 规模 vs 漂移证据表

| 模型 | 规模 | 长程表现 | 归因 | 出处 |
|---|---|---|---|---|
| WHAM/Muse | 15M→1.6B | 一致性随规模单调改善,1.6B 稳 ~2min | 唯一干净的正相关消融 | Nature s41586-025-08600-3 |
| MineWorld | 300M→1.2B | 短程指标改善,但 16 帧窗外一致性不保证 | 滑窗结构缺陷与规模无关 | arXiv:2504.08388 |
| Oasis 线上版 | >500M | 官方承认长上下文困难未解 | scaling 仅是假设 | oasis-model.github.io |
| Waypoint-1-Small | 2.3B | 模型卡承认长 rollout 漂移 | 大参数不免疫 | HF overworld |
| DIAMOND | 4M | Atari 长程稳定 | 窄域+EDM 参数化 > 参数量 | arXiv:2405.12399 |
| WorldMem / Memory Forcing | =你的 500M | 5000 帧 PSNR 24.01 / 1500 帧 21.41 | 同参数,加记忆即大幅改善 | arXiv:2504.12369 / 2510.03198 |
| Genie 1→3 | 11B→未公布 | 1.6s→分钟级 | 混杂架构/记忆改进,不能归因参数 | arXiv:2402.15391 |

## 3. 值得本地试的 Top 3(M2 Pro 16GB)

| # | 方案 | 参数 | 预计帧率 | 一致性 | 工作量 |
|---|---|---|---|---|---|
| 1 | **WorldMem**(github.com/xizaoqu/WorldMem) | ~500M,底座=你手上权重 | 1.5–2s/帧 | 5000 帧 PSNR 24.01,专治重访不一致 | 中:CUDA→MPS 适配;你的 KV 缓存/dpm2m 优化可迁移;权重 ~4.7GB 已在 HF |
| 2 | **Waypoint-1.5-1B-360P**(HF overworld) | 1.2B/2GB,Apache 2.0 | MPS 未调优,估 1–3 FPS | 512 帧上下文 + self-forcing 蒸馏,架构级反漂移 | 低-中:world_engine 有 mps 分支;非纯 Minecraft 画风 |
| 3 | **现有 500M + frame-sink 改造** | 0 新参数 | 不变(~0.75s/帧) | 移植 Rolling Forcing/LongLive 的 attention sink:第 0 帧 KV 永久钉住,给色调全局锚;不保证根治 | 低:几十行推理侧改动,零下载零训练 |

观察名单:Memory Forcing(代码"coming soon",放出即为 WorldMem 更强替代)、Waypoint 官方 Apple Silicon 支持。

## 4. 对现有管线的含义

**优先级:继续优化推理 > 换同级带记忆模型 > 等训练 > 换大模型。**

- **换大模型最不划算**:只延迟不治愈(90 帧推到几百帧),16GB 内存和 0.75s/帧交互性都会牺牲,而官方"scaling 可解"未被验证。
- **推理侧还有免训练余地**,且与残余漂移的低频形态对症(stab_t 加噪和 VAE 回投都只管高频、不约束低频统计):(a) frame-sink 实验;(b) 评测台加低频监控——latent 每通道均值滑动漂移,比直方图报警早;(c) 行为实验:多 seed 跑 200 帧,若漂移恒朝黄昏方向而非随机色偏,即证实"不受控昼夜转换"假说,顺带回答 FiLM 全零线关心的"模型学了什么条件"。
- **避坑**:per-step 近似(KV 量化/value 复用)已被验证在 950 帧 rollout 复利崩坏,掉 5–22 dB(iambhuvan/efficient-inference-world-models);减步数安全。
- **中期**:WorldMem 迁移;你 LONGHORIZON.md 里的位姿里程计 latent replay 本质是它的轻量版,旧干净 latent 自带正确白天色调锚,一石二鸟。
- **长期**:窄域重训(tinyworlds 单场景 + scheduled sampling)比等大模型更可能根治——DIAMOND 4M 是存在性证明。