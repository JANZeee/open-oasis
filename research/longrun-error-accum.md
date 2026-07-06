调研完成,以下为结构化报告。

# 自回归世界模型误差累积缓解——推理侧免训练手段调研 (2023-2026)

**针对场景**:Oasis 500M @ M2 Pro,dpm2m 4步 + ctx8 滑窗 + 上下文加噪 t=14,误差模式 = **过锐化累积**(60帧 Laplacian 2.2x,200帧失控)。

**核心结论先行**:文献将你的症状归为 **exposure bias / sampling drift**,机制上有两条已被反复证实的推理侧对抗路径:(a) **随机性收缩误差**(Restart Sampling / EDM S_churn 证明噪声注入是误差收缩算子,而纯确定性 ODE 只会累积);(b) **幅度回拉**(Epsilon Scaling / CFG-rescale / APG 证明"预测幅度系统性偏大"正是过曝/过锐化的直接来源,乘一个 <1 的标量即可修)。对你最高性价比的组合:**Epsilon Scaling(λ≈1.005 缩 ε)+ DDIM/SDE 加 eta 随机性 + 生成 latent 时域低通(FreeLong 式 D₀≈0.25 频谱混合)**,三者都是 O(1) 张量操作,不碰 0.6s/帧。

---

## 1. 上下文噪声注入的最优 schedule

### 查证结果

**GameNGen** (arXiv:2408.14837, 2024) — 全文已核实:
- 训练时对上下文 latent 加高斯噪声,noise level α **均匀采样至最大 0.7,离散化为 10 个 embedding bucket**,noise level 作为输入喂给模型
- 消融(Fig.4/Fig.7):无 noise augmentation 时"**quality degrades fast after 20-30 steps**",LPIPS 快速上升、PSNR 下降 —— 和你的 30 帧崩坏时间点惊人一致
- 附带重要数据:**4 步 DDIM 与 20+ 步无质量差异**(Table 3: 2-64 步 PSNR 均 ~31.9-32.6),与你"4 步比 10 步漂移低 30%"互证
- CFG 仅对 past-observation 用且**权重只有 1.5,"larger weights create artifacts which increase due to our auto-regressive sampling"** —— 直接证实高 CFG 在自回归下放大伪影

**Oasis 官方** (oasis-model.github.io) — 已核实:dynamic noising 描述为"在前几个 diffusion forward pass 注入噪声抑制误差累积,后期逐渐去掉";**未公开 stabilization level 的选择依据**,repo 里 `stabilization_level=15` 是经验值。你现在的恒定 t=14 实际是官方 schedule 的简化版(官方是"先加后减"的动态 schedule,不是恒定)。

**Diffusion Forcing** (arXiv:2407.01392):逐 token 独立噪声训练使模型天然容忍带噪上下文;官方 repo 默认"autoregressive sampling with stabilization",但 README 未给扫描曲线。

**系统扫过「噪声级 vs 长程稳定性」曲线的工作**:
- **History-Guided Video Diffusion / DFoT** (arXiv:2502.06764, ICML 2025) — 最接近的系统研究。Fractional History Guidance:对历史帧按 k_H∈(0,1) 部分加噪,**Fig.5(b) 扫了 k_H 曲线**:加大历史噪声单调提升动态性且保质量,FVD 181.6→170.4;并展示 **862 帧** RealEstate10K 单图 rollout。低 k_H 只保留历史低频、放开高频 —— 理论上正对你的高频累积。但注意 DFoT 需要模型支持 history CFG(两次前向,~2x 开销),Oasis 权重无法直接用其 guidance 形式,**可借鉴的是"历史噪声级扫描"方法论**
- **Meta-ARVDM** (arXiv:2503.10704, 2025) — 理论框架,证明**记忆瓶颈与误差累积此消彼长**:"retrieval rate 越高(记多),PSNR 衰减越快(错得越快)"。这解释了你锚帧钉扎失败的原因:强行保留久远历史本质上会把旧误差重新注入

### 评估

| 维度 | 评估 |
|---|---|
| 对过锐化的针对性 | **高**。上下文噪声直接抹掉 latent 高频尖峰,是你唯一已验证有效的手段的机制解释 |
| 实现工作量 | **极小**:你已有 t=14 恒定档;值得做的增量是 (a) 扫 t∈{10,14,18,22,26} vs 200帧 Laplacian 曲线(GameNGen 的 0.7 max ≈ 相当高的噪声,暗示你可以更激进);(b) 复刻官方"动态 schedule":对更旧的帧用更高噪声级(Rolling Diffusion, arXiv:2402.09470 的时序渐增噪声思想) |
| 开销 | 零 |

---

## 2. Rolling / receding horizon 与短窗重规划

### 查证结果

- 你的 **ctx8 滑窗本身就是 receding horizon**——文献里没有找到"每 N 帧丢光历史只留 1-2 帧重启"作为独立发表的技术;它以隐含形式存在于:**GameNGen(固定 64 帧短上下文,靠 noise aug 而非长历史)**、**Diffusion Forcing 的 MPC/滑窗采样**、**FIFO-Diffusion** (arXiv:2405.11473) 的对角去噪队列(帧以递增噪声排队,头出尾进,天然有限视野)、**Ouroboros-Diffusion** (arXiv:2501.09019, AAAI 2025) 在 FIFO 上加 coherence-aware 尾部噪声采样
- 模型 RL 世界模型一侧的共识(Policy-Guided Diffusion, arXiv:2404.06356 等):对抗复合误差的标准做法就是**严格截断 rollout 长度** —— 代价明确:**丢场景记忆**(转头回来东西变了)+ **重启瞬间的分布跳变**(新起点等于强制重锚定,视觉上是一次"闪变")
- 解决"reset 丢记忆"的工作全是训练侧:WorldMem (arXiv:2504.12369, NeurIPS 2025) 外部记忆库 + 检索注意力;Meta-ARVDM 证明"多记必错"的对偶性
- KV-cache 管的免训练变体(2025-26,仅见摘要,置信度中):Deep Forcing (arXiv:2512.05081) sink token + 重要性压缩;Head Forcing (arXiv:2605.14487) 按注意力头类型差异化 KV 策略;Future Forcing (arXiv:2605.30083)

### 评估

| 维度 | 评估 |
|---|---|
| 对过锐化的针对性 | **中**。截断能封顶误差但不消除锐化速率;你 ctx8 已在做,进一步缩到 ctx2-4 的"硬重启"会牺牲动作响应连贯性 |
| 实现工作量 | 小(引擎里已有滑窗,加个周期性 cache flush 即可) |
| 开销 | 零;代价是重启帧视觉跳变 + 场景失忆。**建议只作为兜底**(如每 150 帧软重启),不作主方案 |

---

## 3. 频域 / 信号处理手段 —— 与你的误差模式最对口

### 查证结果

- **FreeLong** (arXiv:2407.19918, NeurIPS 2024) — 全文已核实,与你的观测**同构的频谱诊断**:长视频生成中"**时域高频分量随视频长度增加**(128帧时 1.5x),导致闪烁与不连贯"——这就是你的"高频噪点滚雪球"的频域表述。方案 SpectralBlend:全局(平滑但糊)特征做低通、局部(细节)特征保高频,**高斯低通滤波器归一化截止频率 D₀=0.25**,3D FFT,只在前半程去噪步骤生效。开销几乎为零(反而比对比方法快)
- **FreeInit** (arXiv:2312.07537):诊断"推理初始噪声的时空频谱与训练不符",迭代精炼初始噪声**低频**分量;代价大(每次迭代 = 一整轮采样,2-3x),不适合你
- **FreqPrior** (arXiv:2502.03496, ICLR 2025):改进版频域滤波噪声先验 + 中间时刻扰动,开销低于 FreeInit
- **FLEX** (arXiv:2602.14027, 2026) — 全文已核实,训练免调长视频外推:诊断之一恰是正相关噪声策略导致动态退化;其 **Antiphase Noise Sampling** 用 AR(1) 负相关噪声(z_u = ρ·z_{u-1}+√(1-ρ²)ε, ρ<0)在保持每帧 N(0,I) 边际的同时重分配频谱能量;30s 外推 quality drift -0.06 vs 基线 -1.78
- **Ouroboros-Diffusion**:队尾入队噪声的低频从前帧 latent 导出、高频重随机 —— "低频继承、高频重掷"配方的又一实例

### 评估

| 维度 | 评估 |
|---|---|
| 对过锐化的针对性 | **最高**。你的误差被三篇工作独立诊断为"时/空高频能量超增";且它精确规避了你两次失败的原因:AdaIN 是全局矩回拉(动全部频段→发绿/糊),锚帧是注意力平均(压掉合法高频→糊)。频域手段**只衰减超出参考包络的高频段,保低频结构** |
| 实现工作量 | **小**(~30-50 行):对每帧新生成的 latent x₀ 做 `torch.fft.fftn`(空间 2D 即可,ctx8 内可加时间维),高频段向"真实帧频谱包络"(从 sample_data 真实 latent 统计一次,离线)做软收缩,或简单高斯低通+高频按系数 γ<1 衰减。MPS 支持 FFT;latent 尺寸小(如 32×32×16),单帧 FFT 微秒级 |
| 开销 | **可忽略**(<1ms/帧)。风险:γ 过强会重演"糊",需要和第 1 项的噪声级联合扫参 |

---

## 4. 采样侧:随机性 / CFG / 幅度

### 查证结果

**随机性收缩误差 —— 有直接理论工作**:
- **Restart Sampling** (arXiv:2306.14878, NeurIPS 2023):明确论证"ODE 采样离散误差小但**只会累积**;SDE 的随机性**收缩累积误差**(contraction)";Restart 算法 = 前向再加噪 + 确定性回退,兼得两者
- **EDM** (Karras 2022, arXiv:2206.00364):随机采样一节同样论证噪声注入修正早期步骤误差;但过量随机性导致**细节丢失与色彩漂移**,须配 **S_noise 略大于 1**(官方 repo 核实 ImageNet-64 用 `S_churn=40, S_noise=1.003`)补偿 L2 回归的细节损耗
- **DIAMOND** (arXiv:2405.12399, NeurIPS 2024) — 全文已核实,世界模型侧最系统的研究:DDPM 参数化下自回归 rollout "severe compounding error, quickly drift out of distribution",EDM 参数化"即使单步也长程稳定";1 步 = 多模态后验取均值 → 糊,多步 = 走向单一 mode → 锐;**取 n=3 折中** —— 这从机制上解释了你"4 步优于 10 步":步数越多越贴 mode、锐化反馈越强

**CFG 幅度 —— 过锐化的直接嫌疑人**:
- GameNGen:CFG 权重仅 1.5,更高"artifacts increase due to autoregressive sampling"(见第 1 节)
- **CFG-Rescale** (arXiv:2305.08891, Lin et al. 2023):高 CFG → 过曝/过饱和,按 std 回缩 guided 预测,免训练一行公式
- **APG** (arXiv:2410.02416, ICLR 2025):把 CFG 更新分解为平行分量(**导致过饱和/过锐**)与正交分量(提质量),降权平行分量;免训练、零开销、drop-in

**幅度系统偏差**:
- **Epsilon Scaling** (arXiv:2308.15321, ICLR 2024) — 全文已核实:采样时网络 ε 预测的 L2 范数**系统性大于训练时**,方差误差随步数爆炸 = sampling drift;**推理时把 ε 输出乘 1/λ(λ_t≈1.005,uniform schedule,步数越多 λ 越小)**即显著修正过曝与细节缺陷。免训练、零开销、一行改动。**这是对"过锐化=幅度超增"最外科手术式的对症药**

### 评估

| 维度 | 评估 |
|---|---|
| 对过锐化的针对性 | **高**。三个正交旋钮:(a) ε 缩放 λ≈1.003-1.01(直接压幅度膨胀);(b) dpm2m 换成带 churn 的随机采样或 DDIM eta>0(误差收缩,配 S_noise≈1.003);(c) 若你在用 CFG>1:先降到 ≤1.5 或换 APG/rescale —— **先查 oasis_engine 当前 CFG,这可能是最大单一来源** |
| 实现工作量 | 极小:ε 缩放 1 行;eta/churn 是采样器参数;APG ~20 行 |
| 开销 | 零(不增加 NFE)。注意 4 步下 λ 需偏大些(论文:步数少→λ 大),建议扫 λ∈{1.00, 1.005, 1.01, 1.02} 看 200 帧 Laplacian 曲线 |

---

## 5. VAE 往返(decode→encode)矫正 latent 分布

### 查证结果

- **没有找到把 VAE 往返作为独立矫正手段发表的工作**(2023-2026 检索多轮)。最接近的:
  - **GameNGen 明确反其道而行**:"we only condition auto-regressively on the latents, not the pixels" —— 刻意让 AR 回路不过像素域,以隔离 decoder 误差
  - **ACDC** (arXiv:2410.04721, 2024):训练免调,但做的是 **SDEdit 式矫正**(把 AR 生成的帧加噪到中间时刻再用扩散模型去噪回来)而非 VAE 往返 —— 这其实是比 VAE 往返更有依据的"回投影":把 t≈0.3-0.5 的前向噪声打在漂移帧上再走几步去噪,天然把样本拉回模型流形。你的引擎里这等价于"对上下文帧一次性做深度 renoise-denoise",与第 1 项的上下文加噪同族但更强
  - VAE 往返的已知性质是**有损**(每次 round trip 累积模糊/色偏),重复往返会引入新漂移而非矫正;仅当"decoder-encoder 复合恰好投影回训练 latent 流形"时才有益,无文献背书
- 结论:**低优先级,当一次性小实验即可**(单次往返 + 每 K 帧一次,看 Laplacian 曲线),不值得当主线

### 评估

| 维度 | 评估 |
|---|---|
| 对过锐化的针对性 | 未知/无先例;理论上 ViT-VAE decoder 可能本身就会重建出高频伪影,往返未必去锐 |
| 实现工作量 | 小(decode/encode 已有) |
| 开销 | **大**:ViT-VAE 一次往返约等于再多一次 VAE decode+encode,估 +0.1-0.3s/帧,每 K 帧摊薄可接受,但收益无背书 |

---

## 落地优先级建议(按 收益/成本)

1. **Epsilon Scaling**(λ≈1.005 起扫)— 1 行,零开销,机制上正中"幅度膨胀→过锐化"
2. **检查/降低 CFG,或换 APG/CFG-rescale** — 若引擎 CFG>1.5,这可能是主犯
3. **latent 高频软衰减**(FreeLong 式 D₀≈0.25,向真实帧频谱包络收缩)— ~50 行 FFT,<1ms/帧,与失败过的 AdaIN 本质区别是"只动高频"
4. **上下文噪声级扫描 + 动态化**(t 恒定 14 → 扫 10-26 + 旧帧更噪的 Rolling Diffusion 式梯度)— 你已验证方向有效,只差扫出最优点
5. **采样随机性**:dpm2m→带 eta/churn 的变体,配 S_noise≈1.003 — 采样器参数级改动
6. 兜底:每 ~150 帧软重启(cache flush 保 2 帧);VAE 往返仅作一次性对照实验

**关键出处汇总**:GameNGen arXiv:2408.14837 · DIAMOND arXiv:2405.12399 · Diffusion Forcing arXiv:2407.01392 · DFoT arXiv:2502.06764 · Meta-ARVDM arXiv:2503.10704 · FreeLong arXiv:2407.19918 · FreeInit arXiv:2312.07537 · FreqPrior arXiv:2502.03496 · FLEX arXiv:2602.14027 · Ouroboros arXiv:2501.09019 · FIFO arXiv:2405.11473 · Restart arXiv:2306.14878 · EDM arXiv:2206.00364 (repo: github.com/NVlabs/edm) · Epsilon Scaling arXiv:2308.15321 · CFG-Rescale arXiv:2305.08891 · APG arXiv:2410.02416 · ACDC arXiv:2410.04721 · Rolling Diffusion arXiv:2402.09470 · WorldMem arXiv:2504.12369 · Self Forcing arXiv:2506.08009(训练侧,证 exposure bias 是根因)

置信度说明:GameNGen/DIAMOND/FreeLong/FLEX/Epsilon Scaling/DFoT/Meta-ARVDM/EDM-repo 的数字均经全文核实;2026 年新 arXiv(Head/Deep/Future Forcing 等)仅见摘要,置信度中;"VAE 往返无先例"为多轮检索后的否定性结论,存在漏检可能。