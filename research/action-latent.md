我已完成多源调研并对关键论断做了交叉验证（论文全文 + 本地两份代码库实际实现）。以下为最终报告。

# 动作条件建模与潜空间预测:设计模式调研报告

面向:16GB M2 Pro (MPS) 上 Oasis 500M / tinyworlds 的准实时键盘交互改造。所有关键论断附出处;标注了在两份本地代码上的加装成本。

---

## 1. 动作注入方式对比

### 1.1 三种机制的证据

**AdaLN/FiLM(调制式)— 质量最好、开销最低**
- DiT 原论文的 block 设计消融(400K 步 FID-50K):in-context拼接 35.24 / cross-attention 26.14 / adaLN 25.21 / **adaLN-Zero 19.47**;cross-attention 增加约 15% Gflops(119.4→137.6),adaLN 系"adds the least Gflops"且 adaLN-Zero 的关键在于零初始化使每个 block 初始为恒等映射。出处:Peebles & Xie, *Scalable Diffusion Models with Transformers* (arXiv:2212.09748, ablation 表)。
- DIAMOND(Atari 扩散世界模型):动作经 **adaptive group norm** 注入 U-Net 残差块,过去帧观察走 channel 拼接——"concatenate these past observations to the next noisy observation channel-wise"。出处:arXiv:2405.12399。
- **Oasis 500M(本地代码证实)**:`dit.py` 中 `self.external_cond = nn.Linear(25, hidden_size)`,动作嵌入**加到 timestep embedding 上**(`c += self.external_cond(external_cond)`),再由 c 驱动每个 block 的 6 参数 adaLN(shift/scale/gate × attn/mlp)。即 Oasis 的动作注入 = *AdaLN-Zero(t_emb + action_emb)*,逐帧条件(c 形状 [B,T,D])。文件:`~/Experiments/open-oasis/dit.py`(forward 第 292-320 行)。
- **tinyworlds(本地代码证实)**:`models/norms.py` 的 `AdaptiveNormalizer` 即 FiLM——`to_gamma_beta: Linear(cond_dim, 2*embed_dim)`,注释明确写"initialize with small non-zero weights (std=1e-3) so conditioning is active from step 1 (helps prevent ignoring conditioning)"。这印证你的行为实验:预训练权重若该层仍处于 ~1e-3 量级,动作就是安慰剂。

**Cross-attention(检索式)— 离散动作条件强度更高,但有量级不敏感问题**
- GameFactory(arXiv:2501.08325)做了直接对比:"For discrete keyboard inputs, **cross-attention outperforms concatenation**…concatenating the action control signal with the input leads to poor action following";而连续鼠标位移相反,"**concatenation is more effective than cross-attention**. This may be due to cross-attention's similarity computation, which tends to reduce the influence of the control signal's magnitude"。→ **离散按键用 cross-attn/强调制,连续视角增量用拼接/FiLM 保量级**,这是目前最明确的一条设计准则。
- GameNGen(DOOM, arXiv:2408.14837):动作 embedding **顶替 SD1.4 的文本 cross-attention 槽位**,过去帧在 latent channel 维拼接。

**输入拼接(token/channel concat)— 最简单、训练最稳,但条件最弱、算力最贵**
- DiT 消融中 in-context 拼接 FID 最差(35.24)。
- 例外是**全自回归 token 模型**:MineWorld(arXiv:2504.08388)把动作 token 化(11 tokens/动作)与图像 token **交错进同一序列**,GAIA-1 同理("text - image - action" 交错)。在 next-token 架构里拼接就是标准做法,条件强度靠数据与损失保证。
- Genie(arXiv:2402.15391):"treating the latent actions as **additive embeddings** for both the latent action and dynamics models helped to improve the controllability"——加性嵌入优于拼接,是介于两者之间的轻量方案。

### 1.2 对本地改造的含义
- **Oasis 不用动**:它已是最优的 AdaLN-Zero 方案且 VPT 25 维动作已验证有效。加大动作服从度可在推理期对 action_emb 做**外推放大**(`c = t_emb + s·a_emb`, s>1),零训练成本,类似 CFG 的穷人版(GameNGen 证实动作 CFG 无收益,见 §2.3,所以先试线性放大而非双次前向)。
- **tinyworlds 重训 dynamics 时**:保留 FiLM 但把 `std=1e-3` 初始化调大或改 AdaLN-Zero 的 gate 版本;若键盘动作是离散 8 类,依 GameFactory 结论 FiLM/调制已够(动作数极少时 cross-attn 收益有限,且 12M 模型加 cross-attn 层性价比低)。

---

## 2. Latent Action Model:如何保证动作被使用而非被忽略

### 2.1 信息瓶颈(Genie 路线)
- Genie:LAM 用 VQ 目标把动作压到 **|A|=8 个离散码**,"limit the number of predicted actions to a small discrete set of codes",迫使编码"the most meaningful changes between the past and the future";推理时"The entire LAM is discarded…replaced with actions from the user"。增大码本会提升重建但"at the cost of reduced playability"。出处:arXiv:2402.15391。
- 机制本质:LAM decoder 要**仅凭 a_t 从 x_{≤t} 预测 x_{t+1}**,若动作不携信息则重建损失无法下降——瓶颈越窄,动作被迫携带的信息越多。
- **tinyworlds 已实现同款且更狠**:`latent_actions.py` 中 LAM decoder 训练时 `keep_rate=0.0` **遮掉除第一帧外的全部视频 token**,注释"this strongly forces actions to contain most useful info (I recommend to keep based on experiments)";FSQ 3 维 × 2 bins = 8 动作。→ **LAM 侧瓶颈没问题;失效点在 dynamics 训练**——dynamics 的 MaskGIT 损失里上下文帧本身信息充足,FiLM 又近零初始化,模型可以完全绕开动作把损失降到不错水平。这正是"动作被忽略"的教科书案例:*瓶颈要加在 dynamics 无法绕过的地方,或让条件通路初始就有梯度*。

### 2.2 IDM(VPT 路线):用真动作监督替代无监督 LAM
- VPT(arXiv:2206.11795):IDM 约 0.5B 参数,**非因果**(看过去+未来帧,128 帧窗口),仅 1962 小时标注数据训练即达 **按键准确率 90.6%、鼠标 R²=0.97**;"inverting environment mechanics is far easier and more data efficient to learn"(比行为克隆数据效率高两个数量级)。动作空间:11 个二值键 + mu-law 分桶鼠标(11 bins/轴)——即 Oasis 用的 25 维条件的来源。
- MineWorld 反向用法:拿 IDM 当**评委**,对生成的相邻帧预测动作、与输入动作比 F1,与人类评分相关 r=0.56。→ 你验证 Oasis/tinyworlds 动作真伪的行为实验,学界的标准化版本就是"IDM 判别法",可写进 demo 的评测脚本。

### 2.3 Action dropout / CFG on actions
- GAIA-1(arXiv:2309.17080):训练时"randomly dropout conditioning tokens…so that the world model can do unconditional / action-conditioned / text-conditioned generation",推理可对条件做 CFG 放大。
- 但 GameNGen 的反例很重要:"We employ Classifier-Free Guidance only for the **past observations** condition…We didn't find guidance for the past **actions** condition to improve quality"。→ **动作 CFG 不是免费午餐**;条件 dropout 的主要价值是防塌缩+保留放大选项,而非必然提升。
- 综合可行清单(重训 tinyworlds dynamics 时):① 动作 dropout 10-20%(留 CFG 选项);② FiLM 初始化非零/gate 可学;③ 训练中 **加大上下文帧的 mask 比例或对上下文加噪**,削弱"只靠上下文"捷径(与 tinyworlds LAM decoder 的 keep_rate=0 同思路搬到 dynamics);④ 用 IDM/动作分类探针做训练中监控。

---

## 3. 世界模型的状态表示

### 3.1 纯上下文窗口(现状)
- GameNGen:64 帧上下文(约 3 秒),靠**上下文噪声增强**防漂移:训练时对 context 帧加均匀采样噪声(最大 0.7,10 个离散 bucket 的 level embedding)。
- Oasis/Diffusion Forcing(arXiv:2407.01392):逐 token 独立噪声等级训练;推理时**把已生成的上下文帧保持在小的非零噪声级**以抑制误差累积("noise as masking")。本地代码证实:`generate.py` 中 `stabilization_level=15`,`t_ctx = 14`——上下文永远以噪声级 15/1000 参与去噪。→ 这是你截断上下文时**必须保留的机制**;也解释了为何 Oasis 上下文可以砍短:上下文只是软条件,不是精确状态。
- FramePack(arXiv:2504.12626):老帧用递增 patchify kernel(λ=2: (1,2,2)→(2,4,4)→(4,8,8))压缩,"total context length converges to a fixed upper bound regardless of video duration";另有反漂移的反向采样。→ 思想可低配移植:Oasis 的老帧在 latent 里降采样后再喂,但需微调,成本中等。

### 3.2 外显记忆(检索式)
- **WorldMem(arXiv:2504.12369,直接建在 Oasis 上!)**:记忆单元 = 帧 + 位姿 + 时间戳;按 **FOV 重叠率 − 时间差加权** 贪心检索(α = o·w_o − d·w_t);检索到的记忆帧作为"clear latents"经**专门 memory block 的 cross-attention** 注入;8 帧时间上下文 + 8 帧记忆窗,推理可扩到 600 帧记忆库;重访一致性 PSNR 25.32 vs Diffusion Forcing 18.04。→ 它证明"Oasis + 记忆改装"路线成立,但需**新增 memory block 并训练**,且需要位姿标注——对你属于高成本选项,demo 阶段不建议。
- StreamingT2V(arXiv:2403.14773):CAM(短期:上一 chunk 末 8 帧特征经 temporal cross-attn 注入 skip connection)+ APM(长期:锚帧 CLIP embedding 混入 cross-attn 防外观漂移)+ 重叠区随机混合。→ APM 思想的零训练近似:交互 demo 里定期把"锚帧"重新插入上下文窗口首位,缓解长程外观漂移,Oasis 上纯推理侧可试。

### 3.3 3D/几何缓存
- Persistent Nature(arXiv:2303.13515):持久化 2D layout 网格 + skydome,体渲染保证重访一致——真持久状态,但整套生成范式不同,不可加装。
- 定位:上下文窗口 = O(分钟内)一致性;外显记忆 = 重访一致性;3D 缓存 = 强几何一致。**demo 级取上下文窗口 + 锚帧即可**。

---

## 4. 帧间冗余利用与少步加速

### 4.1 几何 warp + 修复
- Infinite Nature(arXiv:2012.09855)render-refine-repeat:"Representing geometry with a disparity map allows much of the heavy lifting of moving pixels from one frame to the next to be handled by differentiable rendering",合成退化为 inpaint 遮挡区+外扩+超分。→ 概念上适配视角旋转类动作(Minecraft 视角移动 ≈ 相机旋转,可 homography warp 上一帧再让模型少步精修),但要在 Oasis 潜空间做 warp+partial denoise 属研究级改造,非低成本。

### 4.2 训练无关的缓存复用(最值得先做)
- **DeepCache**(arXiv:2312.00858):相邻去噪步之间高层特征高度冗余,缓存深层特征只重算浅层,SD1.5 免训练 2.3×。
- **TeaCache**(arXiv:2411.19108):用 timestep embedding 估计输出变化,变化小的步直接复用缓存残差,Open-Sora-Plan 免训练最高 4.41×(VBench −0.07%)。→ **对 DiT 直接适用**:Oasis 10 步 DDIM 中相邻步的 block 输出可做同款复用,纯推理侧改 `dit.py`/引擎层,是 DDIM 步数已压到 10 之后的下一档免训练加速。
- StreamDiffusion(arXiv:2312.12491)管线级技巧:stream batch(把不同帧的去噪步打成一个 batch,~1.5×)、相似度过滤(输入没变就跳过计算——**键盘无输入时冻结生成,交互 demo 直接受益**)、输入输出队列、TAESD 小解码器。RTX4090 达 91 fps(img2img)。其中 stream batch/SSF/队列均模型无关。

### 4.3 少步与因果蒸馏(中期方案)
- DIAMOND:选 **EDM 而非 DDPM** 是少步稳定的根源——DDPM 的 ε-预测在高噪声段退化为恒等映射,≤10 步自回归"quickly drift out of distribution";EDM 高噪声段直接预测干净帧,**n=3 甚至 1 步仍稳**(arXiv:2405.12399 Fig.3)。→ Oasis 是 DDPM/sigmoid β 调度 + Diffusion Forcing,不能直接换 EDM,但这解释了"再砍 DDIM 步数质量崩"的机理;想到 1-4 步需蒸馏。
- LCM-LoRA(arXiv:2311.05556):一致性蒸馏可以**以 LoRA 形式**训练(SDXL 约 32 A100 小时),得到 2-8 步的即插加速模块。→ 500M 模型的蒸馏 LoRA 算力远小于 SDXL,但仍需教师采样数据管道,M2 Pro 上单卡不现实,属"有 GPU 时段再做"。
- CausVid(arXiv:2412.07772):双向教师 →4 步因果学生(DMD + block-wise causal attention + KV cache),H100 9.4 fps、首帧延迟 1.3 s,较 CogVideoX 延迟降 160×;Self-Forcing(arXiv:2506.08009):训练时自 rollout + 滚动 KV cache(满了丢最旧 entry,O(TL)),Wan2.1-1.3B 上 4 步 [1000,750,500,250],H100 17 fps/0.69 s 延迟。→ 这是"交互式扩散世界模型"的正统方向,但均需大规模蒸馏训练,超出本机能力;其**滚动 KV cache 思想**可无训练借鉴到 Oasis 引擎的上下文管理。

---

## 5. 低成本加装总表(按成本升序)

| 手段 | 目标 | 训练? | 依据 | 预估 |
|---|---|---|---|---|
| 上下文截断至 8-16 帧 + 保留 stabilization_level=15 | Oasis 提速 | 否 | WorldMem 8 帧上下文即工作;Diffusion Forcing 噪声稳态 | 直接改 `generate.py`,已在你的 engine 中 |
| 无输入时冻结/降频生成(SSF 思想) | 交互体感 | 否 | StreamDiffusion SSF | 引擎层 if 语句 |
| 动作嵌入线性放大 `c=t+s·a` | 增强动作服从 | 否 | DiT adaLN 通路;GameNGen 示动作 CFG 无益故先试单前向放大 | `dit.py` 一行 |
| 锚帧重插上下文 | 抗长程外观漂移 | 否 | StreamingT2V APM | 引擎层 |
| TeaCache/DeepCache 式步间特征复用 | Oasis 再 1.5-3× | 否 | arXiv:2411.19108 / 2312.00858 | 改 DiT forward,中等工作量,最值得做的下一步 |
| 降分辨率(VAE 端 180×320) | 4× 计算 | 否 | Oasis PatchEmbed 支持任意网格但 RoPE/预训练分布外,需实验 | 有质量风险 |
| tinyworlds 重训 dynamics(FiLM 初始化加强 + 动作 dropout 15% + 上下文遮蔽加强) | 真动作控制 | 是(12M 可在 M2 Pro 训) | Genie 瓶颈原理;GAIA-1 dropout;tinyworlds 代码注释自证 | **唯一能"<1s/帧+真控制"两全的路线** |
| IDM 判别评测脚本 | 验证动作有效性 | 否(用规则/小分类器) | MineWorld IDM-as-judge | 评测用 |
| LCM-LoRA 蒸馏 Oasis 至 2-4 步 | Oasis 1-2s/帧 | 是,需外部 GPU | arXiv:2311.05556 | 中期 |
| WorldMem 式记忆 block / CausVid-Self-Forcing 蒸馏 | 重访一致/真实时 | 是,大 | arXiv:2504.12369 / 2412.07772 / 2506.08009 | 超本机,仅作方向 |

**核心结论**:短期 demo 双轨——Oasis 走"纯推理侧优化栈"(截断+缓存复用+冻结生成,目标 2-3s/帧,卖点是画质与真动作),tinyworlds 走"重训 12M dynamics"(FiLM 非零初始化+动作 dropout+上下文遮蔽,M2 Pro 单机可训,卖点是 0.3s/帧真交互)。两者用 IDM 判别法统一评测动作服从度。

本地代码锚点:`~/Experiments/open-oasis/dit.py`(AdaLN-Zero 动作通路)、`~/Experiments/open-oasis/generate.py`(stabilization_level=15)、`~/Experiments/tinyworlds/models/norms.py`(FiLM std=1e-3 初始化)、`~/Experiments/tinyworlds/models/latent_actions.py`(LAM keep_rate=0 瓶颈)、`~/Experiments/tinyworlds/models/dynamics.py`(MaskGIT + conditioning_dim=3)。