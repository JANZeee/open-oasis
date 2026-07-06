已收集足够证据,以下为调研结果。

# 可玩/交互式神经世界模型调研(2023–2026)

面向 16GB M2 Pro(MPS)准实时键盘交互 demo 的公开工作横评。

---

## 一、逐项对比

### 1. Oasis(Decart/Etched, 2024.10)
- **规模/架构**:开源 500M(DiT 骨干 + ViT-VAE 空间自编码器,即你本地这套);线上 demo 用更大 checkpoint。Diffusion Forcing 训练,支持逐 token 独立噪声等级。
- **动作接口**:真实键盘输入(移动/跳/破坏方块),训练时真动作条件。
- **延迟/硬件**:官方 20fps(0.04s/帧)靠 Decart 自研推理引擎 + H100,后续目标 Etched Sohu ASIC(号称 4K)。**实时是硬件+推理引擎堆出来的,不是模型本身快**。
- **开源**:代码 + 500M 权重,MIT。https://github.com/etched-ai/open-oasis / https://oasis-model.github.io/
- **对 M2 Pro 借鉴**:官方"dynamic noising"(在推理时按 schedule 注入/移除上下文噪声)是抗漂移关键;你已有的 500M 版没有任何官方推理优化,减步/截断上下文/fp16 空间全在自己手里。

### 2. Genie 1 / 2 / 3(DeepMind)
- **Genie 1**(2024.2):11B 总参 = 200M ST-ViViT tokenizer + 300M 潜动作模型(LAM, VQ codebook 仅 8 个动作)+ 10.1B MaskGIT dynamics;160×90,推理仅 ~1fps,不开源。https://arxiv.org/abs/2402.15391
- **Genie 2**(2024.12):自回归 latent diffusion,键鼠输入,基础模型非实时,"蒸馏版可实时但降质";不开源。https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/
- **Genie 3**(2025):720p 24fps 实时,数分钟一致性,限量研究预览,不开源。https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/
- **借鉴**:tinyworlds 就是 Genie 1 的 12M 复刻;Genie 的 LAM 证明**无标注视频也能学出可控动作空间**(仅 8 个离散动作即可玩)——这是 tinyworlds 重训 dynamics 的理论依据:动作码本极小,dynamics 重训代价可控。社区复刻:open-genie(https://github.com/myscience/open-genie)、GenieRedux(https://github.com/insait-institute/GenieRedux)、Jafar(JAX)。

### 3. DIAMOND(NeurIPS 2024)⭐ 最贴合你的场景
- **规模/架构**:EDM 扩散(UNet 非 DiT);Atari 版仅 **4M 参数**、64×64;CS:GO 版 381M(含 51M 上采样器),dynamics 实际在 **56×30 超低分辨率**跑,再 10 步上采样到显示分辨率。
- **动作接口**:真动作训练——动作经 adaptive group norm 注入残差块,历史帧 channel-wise 拼接。
- **延迟/硬件**:**dynamics 仅 3 步去噪**(EDM 参数化下 n=1 也稳定);CS:GO 10Hz@RTX 3090;README 明确 CPU 可跑(降 fps)且给出 Apple Silicon 指引 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- **开源**:MIT,代码+权重+可玩 demo(键盘控制,`--fps` 可调)。https://github.com/eloialonso/diamond / https://arxiv.org/abs/2405.12399
- **借鉴**:这是**唯一官方支持 MPS 的可玩扩散世界模型**。三大杀招你都能搬到 Oasis:① EDM/velocity 参数化下 1–3 步去噪仍稳(你 DDIM 10 步有 3 倍以上压缩空间);② 低分辨率 dynamics + 独立上采样;③ 动作走 norm 层注入、开销为零。

### 4. GameNGen(Google, DOOM, 2024.8)
- **规模/架构**:SD 1.4(~860M UNet)改造;条件 = 过去 64 帧 + 动作;320×240。
- **关键技巧**:**推理仅 4 步 DDIM**;上下文帧噪声增强(max 0.7,10 个 bucket)防自回归漂移;decoder 单独微调修复 VAE 细节;蒸馏到 **1 步→50fps**。20fps@单 TPU-v5。
- **开源**:否(仅论文)。https://arxiv.org/abs/2408.14837
- **借鉴**:4 步 DDIM + 上下文噪声增强是"少步数不崩"的标准配方;Oasis 的 Diffusion Forcing 天然兼容这个思路。

### 5. Lucid v1(独立开发者 ramim, 2024.12)⭐ 消费级实时的极限压缩样本
- **规模/架构**:VAE + DiT + Diffusion Forcing(rolling),扫过 50M–1B,最终 1B;**每帧仅 15 个 latent token**(常规 DiT 需 500+),2 秒 gameplay 才 600 token;Rectified Flow 少步采样。
- **数据**:仅 10 万帧 Minecraft(对比 GameNGen 9 亿帧)。
- **延迟/硬件**:20+fps@RTX 4090(消费级单卡)。
- **开源**:权重 HF `ramimmo/lucidv1`,代码 github.com/sonicCodes/lucid-v1。https://ramimo.substack.com/p/lucid-v1-a-world-model-that-does
- **借鉴**:实时的第一性原理是**砍 token 数**——Oasis 360×640 的 latent token 数是它的几十倍,这是你 5–18s/帧的根因;降分辨率比减步数收益大。
- (注:LucidSim 是 MIT 的机器人 sim-to-real 数据生成工作,与交互世界模型无关,勿混淆。https://lucidsim.github.io/)

### 6. MineWorld(Microsoft, 2025.4)
- **规模/架构**:纯自回归 Transformer(非扩散),300M/700M/1.2B;VQ-VAE 16× 压缩、codebook 8192、224×384 → 336 token/帧;动作 token 化(11 token/动作,VPT 风格 7 类动作+2 相机)。
- **延迟/硬件**:**对角并行解码**(Diagonal Decoding,~3× 加速)后 300M 版 5.91fps、1.2B 版 3.01fps@A100;上下文 16 组状态-动作对(5.5k token)。
- **开源**:MIT,权重可下,但官方只在 A100/H100 测过。https://github.com/microsoft/mineworld / https://arxiv.org/abs/2504.08388
- **借鉴**:**300M、真动作训练、开源、Minecraft**——是 Oasis 之外你最值得本地试的候选;自回归 token 模型在 MPS 上比扩散更好优化(KV cache 直接可用),但 336 token/帧 × 16 帧上下文对 M2 Pro 内存带宽是考验,fps 预期 <1。

### 7. The Matrix(Alibaba/HKU 等, 2024.12)
- **规模/架构**:预训练视频 DiT + Swin-DPM(移位窗口去噪)实现无限长生成 + LoRA 交互模块;键盘控制,响应延迟约 4 帧。
- **延迟**:16fps、720p、可无限时长(GPU 数未公开)。
- **开源**:代码/demo 长期"Coming Soon",实际不可用。https://thematrix1999.github.io/ / https://arxiv.org/abs/2412.03568
- **借鉴**:LoRA 只训交互模块、冻结基座——与你"给 Oasis/tinyworlds 加轻量动作控制"思路同构。

### 8. GameGen-X(ICLR 2025)
- **规模/架构**:游戏向 MSDiT + 3D VAE + InstructNet(冻结基座、只训控制分支);OGameData 100 万клип。
- **延迟/硬件**:离线生成,非实时;参数量/推理耗时论文摘要与 repo 均未给消费级数字。
- **开源**:代码/数据集开源(CC BY 4.0),权重情况不明。https://github.com/GameGen-X/GameGen-X / https://arxiv.org/abs/2411.00769
- **借鉴**:InstructNet 范式(冻结基座+旁路控制网)可参考,但整体对 16GB 不可行。

### 9. WorldDreamer(2024.1)
- **规模/架构**:masked token 预测(STPT),多模态提示;论文/repo 均未公布参数量、速度;**代码仓库空壳,权重未放出**。https://arxiv.org/abs/2401.09985 / https://github.com/JeffWang987/WorldDreamer
- **结论**:不可用,跳过。

### 10. Cosmos(NVIDIA, 2025)
- **规模**:WFM 家族 7B/14B(扩散)、4B/12B(自回归),新版 16B/64B;256p–720p。
- **交互性**:官方明示扩散推理"compute-heavy…对交互不实用";动作条件面向机器人/自驾(相机 9D、机械臂 10D、人形 29D),非游戏键盘。
- **开源**:开放权重、宽松许可,但 Ampere+ 起步、Linux only,16GB M2 Pro 完全无缘。https://github.com/NVIDIA/Cosmos / https://arxiv.org/abs/2501.03575

### 11. 补充:同类高相关工作
| 工作 | 要点 | 出处 |
|---|---|---|
| **PlayGen**(2024.12)⭐ | **186M 总参**(55M VAE+131M DiT),128×128,动作嵌入与 DiT cross-attn,RNN 式隐状态(无限记忆、无 KV 增长),**4 步 DDIM → 20fps@RTX 2060**(8 步 10fps);Mario/DOOM 权重开放,MIT | https://arxiv.org/abs/2412.00887 / https://github.com/GreatX3/Playable-Game-Generation |
| **WHAM/Muse**(Microsoft, 2025.2) | 200M/1.6B 自回归 + VQGAN,300×180,Xbox 手柄动作真训练;官方承认**太慢不能实时**(A6000/A100);MSR 非商用许可 | https://huggingface.co/microsoft/wham |
| **Matrix-Game 2.0**(Skywork, 2025.8) | 1.8B(基于 SkyReels-V2-I2V-1.3B),Self-Forcing 式少步自回归扩散,键鼠帧级注入模块,**25fps@≥24GB GPU**、540P,MIT 开源 | https://huggingface.co/Skywork/Matrix-Game-2.0 |
| **Self-Forcing**(2025.6) | 训练时自回归 rollout + KV cache 消除曝光偏差,DMD 少步蒸馏,Wan2.1-1.3B 单 RTX 4090 亚秒延迟流式生成,Apache-2.0 | https://arxiv.org/abs/2506.08009 / https://github.com/guandeh17/Self-Forcing |
| **Hunyuan-GameCraft**(Tencent, 2025.8) | HunyuanVideo 基座,WASD→连续相机轨迹共享表示,蒸馏 50→8 步,但最低 24GB VRAM(还"很慢") | https://github.com/Tencent-Hunyuan/Hunyuan-GameCraft-1.0 |

---

## 二、直答两个核心问题

### Q1:<1B、开源、动作条件真实训练过的有哪些?
按对你硬件的可行性排序:

1. **DIAMOND**(4M Atari / 381M CS:GO,MIT,官方 MPS fallback 指引,CPU 也能跑)— 唯一在 Mac 上有官方可玩路径的
2. **PlayGen**(186M,MIT,RTX 2060 即 20fps → M2 Pro MPS 大概率 1–5fps 量级)
3. **MineWorld-300M**(MIT,真 VPT 动作 token,A100 上 5.9fps,MPS 上估计 <1fps 但可试)
4. **Oasis 500M**(你已部署,动作已验证有效)— 差的只是推理优化
5. WHAM-200M(动作真实但非商用许可、自称不实时)
6. Lucid v1 最终版 1B 超线,但其 50M–500M 中间 checkpoint 思路可借鉴

### Q2:它们如何做到实时?帧率优化手段清单(按收益排序)
1. **砍每帧 token 数**(Lucid v1: 15 token/帧;DIAMOND: dynamics 在 56×30 跑)→ 对 Oasis:降分辨率是收益最大的一刀,注意 DiT 计算 ∝ token²
2. **少步去噪**:GameNGen 4 步 DDIM、DIAMOND 3 步 EDM、PlayGen 4 步、Hunyuan 蒸馏 50→8 → 你的 10 步可压到 3–4 步先试,免训练
3. **上下文噪声增强 / Diffusion Forcing**:GameNGen(0.7 max noise)与 Oasis 官方"dynamic noising"都靠它防少步+自回归下的漂移——open-oasis 训练时就是 Diffusion Forcing,推理侧可直接利用
4. **固定短上下文 + KV/隐状态复用**:Self-Forcing rolling KV cache;PlayGen 用 RNN 隐状态彻底摆脱上下文增长 → 解你"5→18s 随上下文增长"的痛点:滚动窗口 + 缓存历史帧的 K/V(历史帧去噪已完成,K/V 跨 DDIM 步不变,可缓存)
5. **一步蒸馏**:GameNGen 1 步 50fps、Self-Forcing/DMD、Matrix-Game 2.0 — 需训练资源,M2 Pro 上不现实
6. **低分辨率 dynamics + 独立上采样器**(DIAMOND):Oasis 可在半分辨率生成、VAE decode 后传统 upscale
7. **并行解码**(MaskGIT / MineWorld 对角解码):对 token 自回归类(tinyworlds)适用
8. **专用推理引擎/ASIC**(Oasis 官方 20fps 的真相)— 不可复制,不必对标

### 对你两条路线的落地判断
- **Oasis 路线**:降分辨率(360×640→180×320,~4×)+ DDIM 10→4 步(~2.5×)+ 滚动窗口封顶 8–16 帧 + 历史帧 KV 缓存,理论上 5s→0.5–1s/帧量级,是达到"可接受 <3s/帧"最现实的组合,全部免训练。
- **tinyworlds 路线**:Genie 1 的 LAM 仅 8 个动作码、300M 都能学会可控性,12M 模型在 M2 Pro 上重训 dynamics(冻结 tokenizer,只训 dynamics 对真动作的响应)可行性高;PlayGen 的 4 步 DDIM + RNN 隐状态和 GenieRedux 的复刻经验可作参考实现。
- 若想直接体验"Mac 上可玩的扩散世界模型",先跑 **DIAMOND**(`PYTORCH_ENABLE_MPS_FALLBACK=1`)作为体感基线和优化技巧的活教材。