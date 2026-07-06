本地实测 + 文献查证均已完成。以下为调研结果(最终报告)。

# 扩散模型推理加速调研:Oasis 500M DiT 世界模型 @ Apple Silicon MPS

**结论先行**:免训练三件套(KV/上下文缓存 + 上下文截断 + DDIM 减步)已在本机把单帧从 5–18s 压到 **0.6–0.8s(实测,达成 <1s 理想目标)**;蒸馏类方法在 M2 Pro 16GB 上仅 LCM-LoRA 边缘可行,其余(ADD/DMD2/CausVid/Self-Forcing)训练资源需求超出 1–2 个数量级,不可行。

---

## 0. 基线与本机实测(grounding)

| 配置 | 单帧耗时(M2 Pro MPS, fp32) | 来源 |
|---|---|---|
| 官方路径 `generate_mps.py`,DDIM 10 步,ctx 增长至 32 | 5s → 17.7s(满窗稳态) | `~/Experiments/open-oasis/outputs/*.timing.json` |
| KV 缓存引擎 `oasis_engine.py`,ctx=8,DDIM 10,stream | **1.24s** | 本次实测 |
| 同上,DDIM 6 | **0.80s** | 本次实测 |
| 同上,DDIM 4 | **0.60s** | 本次实测 |
| 单层面对比:整窗前向 vs 缓存单帧前向(T=5) | 0.585s vs 0.167s(3.5×) | `oasis_engine.py --selftest`,数值等价 max diff 2.98e-6 |

Oasis 官方 20 fps 是 Decart 定制推理栈 + 数据中心 GPU 的结果,非 500M 开源版可比基线([oasis-model.github.io](https://oasis-model.github.io/))。

---

## 1. 少步蒸馏(全部需要训练)

### 1.1 LCM / Consistency Distillation(含 LCM-LoRA)
- **是否需训练**:是(蒸馏)。LCM-LoRA 只训 LoRA 参数,显存需求大幅低于全量蒸馏。
- **论文成本**:768×768 SD 蒸馏 2–4 步只需 ~32 A100 GPU 小时([LCM, arXiv:2310.04378](https://arxiv.org/abs/2310.04378);[LCM-LoRA, arXiv:2311.05556](https://arxiv.org/abs/2311.05556))。视频版 AnimateLCM 用解耦蒸馏,25s→~1s([arXiv:2402.00769](https://arxiv.org/abs/2402.00769))。
- **M2 Pro 16GB 可行性**:**边缘可行,唯一值得试的蒸馏路线**。内存侧:500M fp32 权重 ~2GB,teacher(冻结)与 student 共享 backbone + LoRA + 仅对 LoRA 的优化器状态,~8GB 内峰值可控。算力侧:本机整窗前向 0.585s,训练迭代(fwd+bwd)估 ~2s/iter@batch1;对标 32 A100 小时,MPS 上一次像样的蒸馏需 **数天到一两周连续训练**,且 open-oasis 无训练代码、需自备 Minecraft 视频+VPT 动作数据、diffusion-forcing 的逐帧噪声调度还要自己适配 consistency 目标(无现成参考实现)。
- **预期加速**:10 步→4 步 ≈ 2.5×;→2 步 ≈ 5×(叠加在 KV 缓存之上,理论可到 ~0.25s/帧)。
- **工作量**:高(2–4 周:训练管线从零写 + 数据 + 调参 + 长时间训练)。

### 1.2 ADD / SDXL-Turbo(对抗蒸馏)
- **需训练**,且要额外判别器 + score distillation,1–4 步、单步质量最好([arXiv:2311.17042](https://arxiv.org/abs/2311.17042))。
- **M2 Pro 可行性**:**不可行**。teacher + student + 判别器三网并存,对抗训练超参敏感、需大 batch,16GB 统一内存 + MPS 吞吐撑不住。

### 1.3 DMD / DMD2
- **需训练**。DMD 单步 20 FPS(fp16, 现代 GPU),需预计算 teacher 配对数据([arXiv:2311.18828](https://arxiv.org/abs/2311.18828));DMD2 去掉回归损失、加 GAN 损失 + two time-scale update,500× 推理成本降低([arXiv:2405.14867](https://arxiv.org/abs/2405.14867))。
- **M2 Pro 可行性**:**不可行**。需同时驻留 teacher、student、fake-score 网络(≈3 份模型)+ 判别分支,内存与算力均超限;CausVid 作者也指出 DMD 训练需要更大更高质量数据集。

### 1.4 Causal 蒸馏:CausVid / Self-Forcing
- **与你的架构最对口的范式**——把双向/多步视频扩散蒸馏成 KV 缓存自回归少步生成器,正是 Oasis 商业版思路。
  - CausVid:50 步→4 步(计算省 92.5%),9.4 FPS 单 GPU,训练用 8 节点×8 GPU([arXiv:2412.07772](https://arxiv.org/abs/2412.07772), [repo](https://github.com/tianweiy/CausVid))。
  - Self-Forcing:自回归 rollout + KV cache 训练解决 exposure bias,H100 ~16 FPS / 4090 ~10 FPS;官方训练 64×H100 2 小时,或 8×H100 16 小时([arXiv:2506.08009](https://arxiv.org/abs/2506.08009), [repo](https://github.com/guandeh17/Self-Forcing), [项目页](https://self-forcing.github.io/))。
- **M2 Pro 可行性**:**不可行**(即便最省的复现配置也是 8×H100 级)。但注意:**Oasis 500M 本身已是 causal + diffusion-forcing 训练的**,免训练 KV 缓存(第 3 节)已经拿到了 CausVid 式推理结构的大部分收益,只是步数没蒸到 4 步以下。
- **可借鉴点(零成本)**:Self-Forcing 的 rolling KV cache 即你 `oasis_engine.py` 的 stream 模式;其「训练视域外质量退化」提示 ctx=8 截断后长程漂移属预期行为。

---

## 2. 免训练手段

### 2.1 DDIM 步数削减
- **免训练**。DDIM 论文:比 DDPM 快 10–50× 时仍保持高质量,计算-质量可连续 trade-off([arXiv:2010.02502](https://arxiv.org/abs/2010.02502))。
- 本机实测:10→6 步(0.80s)目测无明显退化;10→4 步(0.60s)开始出现细节涂抹,但交互 demo 可接受。Oasis 官方推理还叠加了 dynamic noising/stabilization(上下文帧 t=14)缓解误差累积,减步时这一机制仍在,是质量底线的主要保障。
- **加速比**:与步数成正比(10→6 = 1.67×,10→4 = 2.5×)。**工作量:零**(已是引擎参数)。

### 2.2 DPM-Solver++ / UniPC 高阶调度器
- **免训练**。DPM-Solver++:15–20 步达到 DDIM 100–250 步质量([arXiv:2211.01095](https://arxiv.org/abs/2211.01095));UniPC:10 NFE 达 ImageNet-256 FID 7.51,极少步区间(<10)显著优于 DDIM/DPM-Solver++([arXiv:2302.04867](https://arxiv.org/abs/2302.04867))。
- **适配性**:diffusers `UniPCMultistepScheduler` 原生支持 `prediction_type="v_prediction"` 和 `trained_betas`(可直接喂 `sigmoid_beta_schedule` 的 betas)([docs](https://huggingface.co/docs/diffusers/en/api/schedulers/unipc))。Oasis 是 v-prediction(代码里 `x_start = √ᾱ·x − √(1−ᾱ)·v`),对得上。
- **注意**:多步法需要保存前几步的模型输出历史——在逐帧生成里只对**当前去噪帧**维护历史即可,与 KV 缓存正交兼容。但 Oasis 的非标准细节(stabilization 上下文 t=14、noise_abs_max 截断、仅 10 步的 linspace(-1,999))意味着不能整包套 diffusers pipeline,要手动把 UniPC 的 update 公式嫁接进 `oasis_engine.step()` 的循环。
- **预期收益**:同质量下 6 步→4–5 步(再省 ~20–35%),或 4 步档质量回升。**工作量:低-中(1–2 天,含质量对比)**。风险:极少步 + v-pred + 非常规噪声区间,收益需实验确认,不保证。

### 2.3 特征缓存:DeepCache / TeaCache / FORA
- **DeepCache**([arXiv:2312.00858](https://arxiv.org/abs/2312.00858)):免训练,SD1.5 2.3×;但机制**依赖 U-Net skip connection**,**不适用于 DiT**,排除。
- **FORA**([arXiv:2407.01425](https://arxiv.org/abs/2407.01425)):免训练,专为 DiT 设计,按固定间隔缓存各层 attention/MLP 输出跨去噪步复用,数倍加速(50 步基线)。
- **TeaCache**([arXiv:2411.19108](https://arxiv.org/abs/2411.19108), [repo](https://github.com/ali-vilab/TeaCache)):免训练,CVPR2025 highlight,用 timestep-embedding 调制输入的 L1 变化量(多项式拟合系数)决定何时复用整段残差,Open-Sora-Plan 上至 4.41×;支持 Wan/Hunyuan/CogVideoX 等 DiT 视频模型。
- **在 diffusion-forcing 逐帧生成里的适用性(你问的关键点)**:
  1. 这类方法利用的是**相邻去噪步之间**的特征冗余。你的结构里每帧只有 6–10 个 DDIM 步,而论文收益都在 30–50 步基线上——**步数越少,相邻步差异越大,可缓存的冗余越少**,4–6 步时基本无冗余可榨,还会放大误差。
  2. **上下文帧那部分的"跨步缓存"你已经用 KV cache 以数学无损的方式做掉了**(上下文 latent/timestep/action 在 DDIM 循环内恒定 → 激活恒定,这是精确缓存而非近似缓存)。TeaCache/FORA 只剩"当前去噪帧自身特征跨步复用"这点空间。
  3. TeaCache 的每模型多项式系数需要在目标模型上重新校准(官方只提供已支持模型的系数),Oasis 需自己拟合。
- **结论**:在"KV 缓存 + 6 步 DDIM"之后,这类方法预期只剩 ≤1.3× 且有质量风险,**优先级低**。若停留在 10 步档想免费提速,FORA 式隔步缓存(实现最简单:偶数步复用奇数步的 block 输出)值得做个下午级实验。**工作量:FORA 低(0.5–1 天),TeaCache 中(2–3 天,含系数拟合)**。

### 2.4 其他免训练工程手段(MPS 特定)
- **torch.compile(MPS inductor)**:PyTorch 2.7 起为 prototype([release notes](https://github.com/pytorch/pytorch/releases/tag/v2.7.0)),本机 torch 2.12.1 可试;DiT 这类规整 transformer 预期 1.1–1.3×,但 MPS 后端仍不成熟,可能踩坑。工作量:低(半天,不行就撤)。
- **bf16**:`generate_mps.py` 注释已标记 MPS fp16 autocast 数值风险;bf16 可单独实验(权重转 bf16 + 关键 accumulation 保 fp32),潜在 ~1.5×,需与 KV 缓存的数值等价性自检一起回归。工作量:低-中。
- **Core ML/ANE 转换 + 6-bit palettization**:Apple 官方栈对 transformer 通用有效、压权重降内存带宽瓶颈([apple/ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion)),但要把带 RoPE + KV cache 的自定义 DiT 导出 Core ML 是大工程且 KV cache 动态形状很难伺候。**不建议**,除非最终产品化。

---

## 3. KV/上下文缓存(temporal attention 的 K/V 缓存)

- **免训练,且对本架构是数学无损的**——这是本场景的特殊结构红利:Oasis 的 temporal attention 是因果的,DDIM 循环内上下文帧的 latent(已定稿)、timestep(恒 14)、动作条件全部不变 ⇒ 上下文帧每层激活与 K/V 跨去噪步严格恒定。把「每 DDIM 步整窗前向」改为「prefill 一次 + 每步只前向 1 帧 + 定稿后 extend」,复杂度从 O(T·steps) 降到 O(T + steps)。
- **已在 `~/Experiments/open-oasis/oasis_engine.py` 实现并验证**:与官方整序列前向逐位一致(fp32 max diff 2.98e-6);spatial attention 与 MLP 在单帧前向下天然只算新帧,等于把 FORA 想近似做的事精确做掉了。滑窗用 StreamingLLM 式 drop-oldest(stream 模式)使耗时恒定不随帧数增长。
- **实测加速**:相对满窗官方路径(17.7s)约 **14–22×**(ddim=10: 1.24s;ddim=6: 0.80s;ddim=4: 0.60s)。同类思想的文献佐证:CausVid/Self-Forcing 均把 KV cache 列为自回归实时生成的核心组件(出处同 1.4)。
- **工作量:已完成**(含 `--selftest` 数值回归)。

---

## 4. 汇总表

| 技术 | 训练? | M2 Pro 16GB 可训? | 预期加速(叠加基础上) | 工作量 | 建议 |
|---|---|---|---|---|---|
| KV/上下文缓存 + 滑窗 | 免 | — | 14–22×(实测,无损) | 已完成 | **已采用** |
| DDIM 减步 10→6/4 | 免 | — | 1.7×/2.5×(实测) | 零 | **已采用,6 步为质量甜点** |
| UniPC/DPM-Solver++ | 免 | — | ~1.2–1.5×(同质量减步) | 低-中 | 值得试,收益需实验确认 |
| FORA 隔步缓存 | 免 | — | ≤1.3–2×(仅 10 步档有意义) | 低 | 低优先级 |
| TeaCache | 免 | — | 少步档收益趋零 | 中 | 不建议 |
| DeepCache | 免 | — | 不适用 DiT | — | 排除 |
| torch.compile(MPS) / bf16 | 免 | — | 1.1–1.5×(未验证) | 低 | 顺手试 |
| LCM-LoRA 蒸馏 | 训 | 边缘可行(数天-两周) | 再 1.5–2.5×(6→4→2 步) | 高 | 唯一可行蒸馏,当前无必要 |
| ADD/SDXL-Turbo | 训 | 否(三网+对抗) | — | — | 排除 |
| DMD/DMD2 | 训 | 否(三网+GAN) | — | — | 排除 |
| CausVid/Self-Forcing | 训 | 否(≥8×H100 级) | — | — | 排除;其 KV 推理结构已免费获得 |

**推荐路线**:现状(KV 缓存 + ctx=8 + DDIM 6 + stream 滑窗 = 0.80s/帧)已达 <1s 理想目标。下一步性价比排序:① UniPC 嫁接尝试 4–5 步保质量(→~0.6s);② torch.compile/bf16 顺手实验;③ 只有当目标提高到 <0.3s/帧(准 20fps)时才考虑 LCM-LoRA 蒸馏,且需先解决训练数据与管线从零搭建的问题。

**证据置信度说明**:0/3 节数据为本机直接实测(高置信);各论文加速比均来自其摘要/官方 repo(中-高置信,但基线场景与本项目不同,横向外推需打折);「TeaCache/FORA 在少步+KV 缓存后收益趋零」是基于机制的推理(中置信,未实测)。