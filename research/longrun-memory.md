# 长时序场景一致性记忆机制调研报告

针对:Oasis 500M (DiT-S/2 轴向注意力 + ViT-VAE, diffusion forcing) / M2 Pro 16GB / KV 缓存引擎 0.6s/帧 / 失败模式=过锐化累积漂移

---

## 1. WorldMem (arXiv:2504.12369, NeurIPS 2025)

**架构与成本**(来源: [arXiv HTML v2](https://arxiv.org/html/2504.12369v2), [GitHub xizaoqu/WorldMem](https://github.com/xizaoqu/WorldMem))
- **就是建在 open-oasis 上**:README 明确 "Our model architecture is based on Open-oasis. We also use pretrained VAE and DiT weight from it",训练方式为 diffusion forcing。
- **有开源权重**:HuggingFace `zeqixiao/worldmem_checkpoints` — `diffusion_only.ckpt` 3.78GB、`vae_only.ckpt` 917MB、`pose_prediction_model_only.ckpt` **仅 807KB**。
- 训练成本:4×H100、~500K steps、~12K 条长视频(各 1500 帧)、三阶段渐进训练。**不可本地复现训练**,但权重可直接换装。
- 推理开销:20 步去噪 ~0.9s/帧(A100);检索本身极便宜(600 候选帧 0.10s,1000 候选 0.16s,占推理 10-20%);显存 11GB vs 基线 9GB。

**检索机制**(可推理侧简化复用,代码在 `algorithms/worldmem/df_video.py::_generate_condition_indices`):
- FOV 重叠:球内 Monte Carlo 采样 10,000 点(半径 30),`is_inside_fov_3d_hv()` 用 azimuth/elevation 解析判断点是否同时落在两相机视锥内 → 重叠率。
- 置信分 = `overlap_ratio − 0.2 × 归一化时间距离`,再按相似度阈值 0.9 去冗余,greedy topk 选 8 帧(消融 1/4/8/16,8 最优)。
- **这套检索纯几何、零参数、纯 PyTorch,可原样搬进 oasis_engine.py**,开销 <0.1s 且可异步。

**关键消融(泼冷水的部分)**:把检索到的帧直接塞回上下文(random/无 memory attention)PSNR 只有 12.32 vs 完整方法 19.32——**WorldMem 的结论是必须有训练过的、带相对 Plücker 位姿嵌入的 memory cross-attn**。位姿用 (x,y,z,pitch,yaw) → Plücker 嵌入,query 帧位姿归零、memory 帧取相对值。

**评估**:检索机制免训练可移植(复杂度低、开销可忽略);memory attn 无法免训练获得。**最快路径其实是直接加载 WorldMem 的 3.78GB checkpoint 替换你的 DiT 权重**(同架构族,MPS 上体积与 oasis500m.pt 相当,fp16 后约 2GB),把它的 memory attn 接进你的 KV 缓存引擎——工作量在工程而非训练。807KB 的位姿预测器也证明 <1M 参数一夜可训档位足够学位姿(你甚至不需要:动作已知可积分)。

---

## 2. StreamingT2V CAM/APM (arXiv:2403.14773) 与 FramePack (arXiv:2504.12626)

**StreamingT2V**([HTML v2](https://arxiv.org/html/2403.14773v2)):
- CAM(短期记忆):**训练模块**——图像编码器 + UNet 特征经 temporal MHA 注入 skip connection,zero-init 输出投影。不可免训练移植。
- APM(长期记忆):**也是训练模块**——锚帧 CLIP 图像 token 经 MLP 扩成 16 token 与文本 token 拼接进 cross-attn,逐层可学习 α(初始化 0)。Oasis 没有语义 cross-attn 流,没有可挂载点。
- 唯一免训练组件:**randomized blending**(增强阶段重叠 chunk 的 latent 概率混合)——对你的单帧自回归场景不适用。
- **结论:CAM/APM 对你基本不可移植。**

**FramePack**:
- 递增压缩 patchify:第 i 老的帧上下文长度 φ(F_i)=L_f/λ^i(λ=2),kernel 从 (1,2,2) 递增到 (16,32,32),总上下文收敛于固定上界。**但新 patchify 投影层需要初始化(从预训练投影插值)+ 微调**(HunyuanVideo/Wan,H100 集群 48h/消融、终版一周)——不可免训练。
- **可白拿的是它的漂移理论分析**:「更强的记忆 → 更好的一致性,但也记住更多错误、加速误差传播」;实证结论「哪怕只给一帧未来帧,漂移就会消失」,inverted anti-drifting(倒序生成、逼近已知好帧)在全部漂移指标上最优。这解释了你的 4 步 < 10 步现象(弱化误差记忆反馈),也支持"关键帧先行"思路(见 §3)。

**你的锚帧钉扎为什么必然糊——结构性原因**(基于 open-oasis 源码 `attention.py::TemporalAxialAttention`):
1. **轴向时间注意力是逐空间位置的**:`(B H W) h T d` — 像素 (h,w) 只能沿时间轴与**同一 (h,w) 位置**的历史值做注意力。相机一动,锚帧在该位置的内容就与当前帧空间错位;softmax 分给锚帧的任何权重都在把**错位的内容值平均进来** = 低通糊化。这与 WorldMem 消融一致:没有位姿对齐的 memory attn,裸检索帧只会伤害生成。WorldMem/Context-as-Memory 能用远帧,靠的分别是全 token cross-attn + 相对 Plücker 位姿、以及全时空注意力 DiT——Oasis 的轴向分解结构上不支持"跨空间找对应"。
2. **RoPE 相对距离越界**:模型只在短窗口(相对距离 ≤ 上下文长度)上训练过,锚帧钉在远距绝对位置时,时间 RoPE 产生训练中从未见过的相对旋转角,注意力得分不可靠。**推理侧修法 = 位置重映射**:把锚帧的 rotary 位置重写为窗口内紧邻位置(如 pos_base−1),即 StreamingLLM(arXiv:2309.17453,训练免费,cache 内重新编位)的做法。这能修 (2) 但修不了 (1)。
3. **推论:免训练的锚帧注入只在"当前视角 ≈ 锚帧视角"时才可能有效**——此时空间对齐近似成立,(1) 失效条件消失。这正好把出路指向 §4/§5。

另一个免训练思路针对你的过锐化本身:**FreeLong (arXiv:2407.19918,完全免训练)** 诊断长视频退化为"空间高频下降、时间高频上升"的频域失衡,用 FFT 把全局特征低频 + 局部窗口高频融合。直接搬其注意力方案不适配轴向结构,但其频域视角支持一个廉价变体:对每步去噪输出 latent 做频域软钳制(高频能量对齐参考帧统计),比你失败的 AdaIN(全局均值/方差)更有针对性——AdaIN-std 修的是全谱方差,你的病是高频段单独超标。开销:两次 2D FFT/帧,毫秒级。

---

## 3. 关键帧 + 插值架构

- **NUWA-XL (arXiv:2303.12346)**:"Diffusion over Diffusion"——全局模型先生成整段关键帧,局部模型递归插值,并行生成(1024 帧 7.55min→26s)。**但它假设整段视频规格预先给定,与交互式因果设定根本冲突**:你无法先生成"未来关键帧",因为未来动作还没发生。
- 交互世界模型里**没有成熟的关键帧+插值先例**——因果性是硬约束。可行的弱化版是 FramePack 的启示反过来用:**每 N 帧做一次"高成本净化帧"**(如 10 步采样 + 更强上下文加噪),作为后续 N−1 帧的临时锚,相当于周期性打断误差反馈链。免训练、可落地、开销可摊销(N=8 时平均每帧 +~0.1s)。
- **评估**:严格关键帧插值不可行(因果冲突);周期性净化帧免训练、复杂度低,值得实验。

---

## 4. 显式状态:已知动作 → 位姿积分 → 几何一致性(你的独有优势)

利用已知相机/位姿做几何重注入的工作确实存在,而且是 2025 年的活跃方向:

- **WorldMem** 本身:训练时位姿来自模拟器,推理可用 807KB 位姿预测器(PSNR 19.32→17.13,"可接受")。**你连预测器都不用**:VPT 25 维动作中 camera(yaw/pitch)直接积分得朝向;位置可用 Minecraft 固定行走速度(~4.317 m/s)+ WASD + 朝向做航位推算。位姿误差容忍度有 WorldMem 数据背书(2 PSNR 的降幅仍远优于无记忆)。
- **Context-as-Memory (arXiv:2506.03141, SIGGRAPH Asia 2025)**:证明**不需要专门 memory attn block**——检索到的干净 latent 直接沿帧维拼进 DiT 上下文、参与常规注意力(配 RoPE 新位置编码)就够,"no external control modules"。FOV 判定用四条射线相交的解析法(比 WorldMem 的 Monte Carlo 更便宜)。消融:FOV 检索 20.22 PSNR vs 随机 17.70。**注意它仍是训练出来的**(1B DiT,8×A100,>10K iter),且是全时空注意力——但它把"训练需求"的下限从"专用模块"压到了"见过检索式上下文的普通模型"。
- **VMem (arXiv:2506.18903, ICCV 2025 highlight)**:用 surfel(面元)做几何索引,按当前视点可见面元检索历史视图作为条件,成本远低于全历史上下文。思想可借鉴,完整实现需重建管线,对你偏重。
- **GEN3C (arXiv:2503.03751)**:维护深度点云 3D cache,把缓存几何按新相机轨迹**重投影渲染成条件图**输入生成模型——"模型不需要记住它生成过什么"。这是"显式状态"路线的极致,但条件化需要训练,且深度估计+点云在 M2 Pro 上会吃掉你的帧预算。
- **Video World Models with Long-term Spatial Memory (arXiv:2506.05284)**:几何接地的 3D 记忆 + 存取机制,同样需要定制数据集训练。

**评估**:位姿积分本身零成本(纯标量运算)、复杂度极低、100% 免训练——**无论最终选哪条路线,先把位姿里程计加进引擎都是无悔操作**(还能直接输出"视角重访检测"信号供 §5 用)。完整几何重注入(GEN3C/VMem 式)免训练不可行。

---

## 5. Replay buffer / 场景 cache(latent 级,推理侧)

没有现成论文做"纯推理侧 latent 替换",但把 §1/§4 的组件拼起来,存在一条各环节都有出处的免训练管线:

1. **存**:每帧 VAE latent + 积分位姿入环形 buffer。Oasis latent 每帧仅约几十 KB(fp16),2000 帧 < 200MB 内存,可忽略。
2. **检索**:WorldMem 的置信分公式(FOV 重叠 − 0.2×时间衰减 + 相似度去冗)或 Context-as-Memory 的射线相交法,纯几何零参数,<10ms(候选数百帧时;WorldMem 实测 600 帧 0.10s 含更重的 Monte Carlo,可换解析法压到更低)。
3. **注入(关键设计,规避你的锚帧失败)**:检测到"视角重访"(FOV 重叠 > 阈值、且相对 yaw/pitch 差小)时,**不做远距注意力锚**,而是把检索到的历史干净 latent 作为上下文窗口的**替换帧/混合帧**:加噪到 t=14(和你现行 dynamic noising 一致)、rotary 位置重映射到窗口内正常位置(StreamingLLM 式,arXiv:2309.17453)。对模型而言这近似"相机静止时的正常近邻上下文"——在分布内,绕开了轴向时间注意力的空间错位问题(§2 分析点 3)。相对位姿残差大时按重叠率做 latent 插值混合或直接放弃注入(fail-safe 回落到现状)。
4. **附带收益**:重访时注入的历史帧是"未过锐化"的旧 latent,天然打断锐化累积反馈,和 FramePack 的"逼近已建立的好帧可消漂移"结论同向。

**风险(诚实评估)**:WorldMem 消融显示裸检索帧效果远差于训练过的 memory attn——但那是在"任意相对位姿的远帧 + 无位置重映射"设定下;限制到"近重访 + 位置重映射 + t=14 加噪"的窄条件,没有已发表的负面证据,属于真空地带,需要你自己实验验证。这是整份调研里**唯一能同时满足免训练、<0.05s/帧、纯引擎改动**的记忆方案。

---

## 汇总表

| 方案 | 免训练可行性 | 0.6s/帧开销 | 实现复杂度 | 出处 |
|---|---|---|---|---|
| WorldMem 权重直接换装(检索+memory attn 全套) | 权重开源,免训练但需换模型 | +~30%(0.89 vs 1.03 it/s 比例)+检索 <0.1s | 高(接权重+memory attn 进 KV 引擎) | arXiv:2504.12369; HF zeqixiao/worldmem_checkpoints |
| WorldMem/CaM 检索机制单独移植 | 完全免训练,零参数 | <10ms(解析法) | 低 | 同上; arXiv:2506.03141 |
| StreamingT2V CAM/APM | 不可行(均为训练模块,无挂载点) | — | — | arXiv:2403.14773 |
| FramePack 递增 patchify | 不可行(需新投影层+微调) | — | — | arXiv:2504.12626 |
| 锚帧位置重映射(修 RoPE 越界) | 免训练;但修不了轴向注意力空间错位 | ~0 | 低(引擎已有 pos_base 机制) | arXiv:2309.17453 |
| 频域软钳制(高频能量对齐) | 完全免训练 | ~毫秒(2×FFT) | 低 | 频域诊断出自 arXiv:2407.19918 |
| 关键帧+插值(NUWA-XL 式) | 与因果交互冲突,不可行 | — | — | arXiv:2303.12346 |
| 周期性净化帧(每 N 帧 10 步采样) | 完全免训练 | 摊销 +~0.1s/帧(N=8) | 低 | 理论依据 arXiv:2504.12626 |
| 位姿里程计(动作积分) | 完全免训练 | ~0 | 极低 | 位姿容错数据见 arXiv:2504.12369 |
| Latent replay buffer + 重访替换注入 | 免训练(需自行实验验证) | <0.05s/帧 | 中(检索+重映射+混合逻辑) | 组合 arXiv:2504.12369 / 2506.03141 / 2309.17453 |
| GEN3C / VMem 式 3D cache | 需训练+深度管线,超预算 | 大 | 高 | arXiv:2503.03751; arXiv:2506.18903 |

**建议优先级**:① 位姿里程计(无悔)→ ② 周期性净化帧 + 频域软钳制(直接打过锐化)→ ③ latent replay buffer 重访注入(打长程一致性)→ ④ 若 ③ 天花板不够,换装 WorldMem 开源权重(免训练获得真 memory attn,代价是重新调 KV 引擎和采样配置)。

**关键源码/文件路径**:
- 你的引擎:~/Experiments/open-oasis/oasis_engine.py(已有 pos_base 绝对 rotary 位置机制,位置重映射可直接实现)
- 轴向注意力(锚帧失败根因):~/Experiments/open-oasis/attention.py 第 39-48 行(`(B H W) h T d` 逐位置时间注意力)
- WorldMem 检索参考实现:github.com/xizaoqu/WorldMem `algorithms/worldmem/df_video.py::_generate_condition_indices`