我已完成六个方向的网络查证,并在本机(M2 Pro 16GB, torch 2.12.1)用真实 Oasis DiT 权重跑了微基准验证关键结论。以下为报告。

# Apple Silicon (M2 Pro / 16GB) 深度学习推理优化调研报告

**调研日期**: 2026-07-05 | **本机环境**: M2 Pro 16GB, macOS 27.0, torch 2.12.1 (`~/Experiments/open-oasis/.venv`) | 标注「本机实测」的数据来自本次在真实 oasis500m.pt 权重上的微基准

## 结论速览(按性价比排序)

| 手段 | 成熟度 | 对 Oasis 预期收益 | 工作量 | 风险 |
|---|---|---|---|---|
| 上下文截断 (32→8 帧) | 无关框架,立即可用 | **~4x**(本机实测 fwd 1985→~500ms) | 极低 | 长期一致性下降 |
| fp16(权重+autocast) | 成熟 | **M2 Pro 上几乎无速度收益(实测 0.85–1.05x)**,内存减半 | 低 | 数值误差可接受;纯 `.half()` 会崩(见下) |
| torch.compile (MPS) | 原型,不可用 | **负收益(实测慢 3.4x)** | — | 直接排除 |
| MLX 移植 DiT | 成熟(有 FLUX 先例) | matmul 密集模型 ~1.5–2x + 4/8bit 量化 | 高(1–2 周) | 移植 bug、无现成 Oasis 实现 |
| Core ML / ANE | 对自定义 DiT 不成熟 | 理论大,实际难落地 | 很高 | fp16 ANE 数值坑、动态上下文长度不友好 |
| GGUF/sd.cpp | 对自定义模型不适用 | — | 不可行 | 只支持白名单架构 |

---

## 1. PyTorch MPS 的 fp16/bf16 现状

**成熟度:fp16 基本可用,bf16 二等公民;autocast 自 2.5 起正式支持。**

- torch 2.5.0 正式加入 MPS autocast(release notes: "[MPS] Add support for autocast in MPS")和原生 SDPA 实现([v2.5.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.5.0))。但官方 [AMP 文档](https://docs.pytorch.org/docs/2.12/amp.html)的 autocast op 白名单至今只列 cuda/cpu/xpu 等,**没有 MPS 专属 op 表**——MPS autocast 的 op 覆盖是"隐式的",遇到未覆盖 op 会静默走 fp32。
- torch 2.7 大幅扩展 MPS 算子([v2.7.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.7.0)),2.8 优化了 LayerNorm/mm/bmm/SDPA 性能并修了 SDPA 内存泄漏 [#158237](https://github.com/pytorch/pytorch/pull/158237)([v2.8.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.8.0));2.8 还引入过 SDPA 回归、2.9 修复("Fix regression in 2.8.0 for scaled_dot_product_attention using MPS", [v2.9.0](https://github.com/pytorch/pytorch/releases/tag/v2.9.0))。算子缺口由官方跟踪 issue 集中管理([#141287](https://github.com/pytorch/pytorch/issues/141287))。
- 已知数值坑:MPS 默认 fast-math 导致 exp 等超越函数与 CPU 有 ~1e-7 级差异([#84936](https://github.com/pytorch/pytorch/issues/84936));2.5.x 曾出现 SD 类负载 bf16 内存 +50%、速度 -60% 的回归([#139389](https://github.com/pytorch/pytorch/issues/139389)),说明 MPS 半精度路径的性能回归风险真实存在,升级 torch 版本需 benchmark 把关。
- **本机实测(torch 2.12.1)**:
  - softmax/layernorm/SDPA 在 fp16 下 max abs err 4e-4 ~ 2.5e-3,无 NaN;bf16 误差大一个量级(2e-2)。对 10 步 DDIM 生成任务可接受。
  - **关键陷阱(本机复现)**:对 Oasis DiT 直接 `.half()` 会触发 Metal 断言崩溃 `Destination NDArray and Accumulator NDArray cannot have different datatype in MPSNDArrayMatrixMultiplication`——根因是 `dit.py` 的 timestep embedding 和 `rotary_embedding_torch.py` 的 freqs 内部产生 fp32 张量,与 fp16 权重混算。**autocast 不崩**(它统一处理 cast),或者手工在这两处补 `.to(dtype)`。
  - **autocast fp16 在 M2 Pro 上几乎不加速真实 Oasis DiT**:ctx=4 帧 0.85x(反而慢)、ctx=16 帧 0.93x、ctx=32 帧 1.05x。原因:M2 Pro GPU 的 fp16 matmul 峰值只比 fp32 高 ~6%(实测 4096² matmul:fp32 4.8 TFLOPS vs fp16 5.1 TFLOPS,bf16 反而掉到 2.5 TFLOPS),autocast 的 cast 开销吃掉了收益。**Apple GPU 不像 NVIDIA 有 fp16 专用 tensor core,fp16 的价值主要在内存减半而非提速**。
  - autocast 输出 vs fp32:max abs err 0.35(单点)、mean 1.1e-2——对扩散采样够用,但建议肉眼验证画质。

**建议**:用「权重转 fp16 + 手工修两处 fp32 泄漏」或 autocast 拿内存收益(3.8GB→1.9GB 权重),不要指望速度;**bf16 在 M2 上直接排除**。

## 2. torch.compile 对 MPS 的支持现状

**成熟度:原型(prototype),对本任务是负优化。**

- torch 2.7 首次引入 "Prototype of torch.compile for Metal"([v2.7.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.7.0), [#143893](https://github.com/pytorch/pytorch/pull/143893));2.8 继续推进 MPSInductor([v2.8.0](https://github.com/pytorch/pytorch/releases/tag/v2.8.0))。
- 官方跟踪 issue [#150121](https://github.com/pytorch/pytorch/issues/150121) 明确列出未解决问题:reduction 性能**落后于 eager**、动态 shape 不完整、matmul decomposition 被禁用、FlexAttention 未启用、transformer 模型 shader 生成失败——即对 transformer/DiT 类负载恰好是弱项。
- **本机实测**:DiT-like block(d=1024, T=1440)eager fp32 17.5ms,`torch.compile` 后 **58.9ms(慢 3.4x)**,且首次编译耗时数十秒。

**建议:直接跳过,零收益。** 每次 torch 大版本升级后可重测一次。

## 3. MLX 框架移植 DiT

**成熟度:框架成熟,DiT 扩散模型有多个先例;但 Oasis 无现成移植。**

- MLX 是苹果官方数组框架,统一内存 + 惰性求值,`mlx.nn` API 刻意模仿 PyTorch([ml-explore/mlx](https://github.com/ml-explore/mlx))。
- **DiT 可行性已被证明**:官方 mlx-examples 有完整 [FLUX(DiT 架构)实现](https://github.com/ml-explore/mlx-examples/tree/main/flux),支持推理 + LoRA 微调;argmax 的 [DiffusionKit](https://github.com/argmaxinc/DiffusionKit) 曾用 MLX 跑 SD3/FLUX(注意:**该项目 2026-03 已归档**,只能作参考实现)。官方 [stable_diffusion 示例](https://github.com/ml-explore/mlx-examples/tree/main/stable_diffusion)展示了"text encoder 4bit + UNet 8bit 量化后 8GB M1 Mac mini 无 swap 出图"。
- **速度收益**:社区基准 [mlx-benchmark](https://github.com/TristanBilot/mlx-benchmark) 在 **M2 Pro 上 MLX GPU 平均比 torch MPS 快 ~97%**(matmul +97%、linear 更高;conv2d 等个别 op 反而慢)。DiT 是 matmul/attention 密集型,预期落在 **1.5–2x**;叠加 MLX 原生量化可再降内存。
- **量化支持**:[mlx.core.quantize](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html) 支持 affine 2/3/4/5/6/8-bit(group size 32/64/128)及 MXFP4/MXFP8/NVFP4;`nn.QuantizedLinear.from_linear()` 一行转换,但**目前仅推理**(参数冻结)。约束:最后一维需被 group_size 整除(DiT 的 1024 维满足)。
- **工作量**:DiT-S 结构简单(LayerNorm+attention+MLP+adaLN),但 Oasis 有时空分解 attention + RoPE + VPT 动作条件,加上 350M 的 ViT-VAE 也要移植(或 VAE 留在 torch 走 numpy 桥接,统一内存下开销小)。参考 FLUX 移植先例,估 **1–2 周**含数值对齐。
- **风险**:移植数值对齐 bug(逐层 diff 可控);MLX API 迭代快;8bit 量化对 500M 小模型的画质影响需实验(SD 社区经验是 8bit 基本无损,见第 6 节)。

**建议**:这是唯一有望把单次 fwd 压到 fp32-MPS 一半以下的纯软件路线。若上下文截断 + 减 DDIM 步后仍不达标,MLX 移植是下一个大动作。

## 4. Core ML / ANE 转换扩散模型

**成熟度:对标准 SD 成熟,对自定义 DiT + 动作条件 + 变长上下文不成熟。**

- [apple/ml-stable-diffusion](https://github.com/apple/ml-stable-diffusion) 证明了 pipeline:torch2coreml 转换、fp16 权重 + 2/4/6/8-bit palettization(官方建议 SD **至少 6-bit** 保画质)、`SPLIT_EINSUM` attention 适配 ANE。实测 SD2.1 512² 在 iPad Pro M2 上 7 秒/图(约 2.5–3 it/s)。但注意其 **SD3 的 MMDiT 需要 fp32、被限制在 CPU_AND_GPU**——即恰好 **DiT 架构在 ANE 上有 fp16 数值问题的先例**,这是对你最不利的信号。项目最新 release 停在 2024-05,维护趋缓。
- ANE 对 transformer 有专门改造要求((B,C,1,S) 布局、Linear→Conv2d、split softmax),做好了收益巨大(distilbert 10x 提速、14x 省内存),见苹果官方文章 [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers)——但这意味着重写模型结构,不是"转换"是"重实现"。
- 动态 shape:Core ML 的 [EnumeratedShapes](https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html)(最多 128 组,性能好)vs RangeDim(灵活但优化差)。你的滚动上下文(1→32 帧)可以枚举成固定几档(如 4/8/16 帧)绕过。KV cache 类状态自 macOS 15 起有 [Stateful Models](https://apple.github.io/coremltools/docs-guides/source/stateful-models.html) 支持(toy attention 例子 18x 提速),但与扩散模型逐去噪步全量重算的模式不匹配。
- **工作量:很高**(转换调试 + SPLIT_EINSUM 改造 + 25 维动作 cross-attention 的适配都无先例);**风险:高**(DiT-on-ANE fp16 数值问题有官方先例;M2 Pro 的 ANE 算力 ~15.8 TOPS,对 850M 扩散模型每帧 10 步去噪本身也不宽裕)。

**建议**:放弃。投入产出比全场最差,除非未来要发布成 Mac App。

## 5. 16GB 统一内存下 850M 参数的内存/速度估算

**权重内存(DiT 608M 实测 + VAE 350M ≈ 958M 总参,报告按实测口径)**:

| 精度 | DiT(实测 608M) | +VAE(350M) | 合计权重 |
|---|---|---|---|
| fp32(现状) | 2.43 GB(本机实测 allocated 2.44 GB) | 1.40 GB | ~3.8 GB |
| fp16 | 1.22 GB | 0.70 GB | ~1.9 GB |
| int8/8bit | 0.61 GB | 0.35 GB | ~1.0 GB |

加上激活/KV/框架开销,fp32 全程峰值约 5–6 GB——16GB 机器**不是内存瓶颈**(除非同时开浏览器等;diffusers 官方也建议 <64GB RAM 的 Apple Silicon 开 attention slicing 防 swap,[HF diffusers MPS 文档](https://huggingface.co/docs/diffusers/optimization/mps))。

**速度**:如上,M2 Pro fp16 matmul 仅 +6%(实测),**降精度的速度收益在 MPS 上约等于零**;真正的速度杠杆是减计算量(上下文截断:实测 fwd 随帧数近线性,32→4 帧 = 1985→327ms,×10 DDIM 步 = 每帧 20s→3.3s;再叠加 DDIM 10→4-6 步可进 <2s)。

**int8 现状**:torch 原生 quantization 和 [torchao](https://github.com/pytorch/ao) 均不支持 MPS backend(torchao 官方只列 CUDA/XPU/CPU;torch 2.5 有零星 int4mm MPS shader 但无完整量化路径)。**MPS 上要 int8/int4,实际路径是 MLX(原生支持)或 GGUF 打包+PyTorch 在线反量化(见第 6 节)**。且在内存不紧张的前提下,int8 对你只有"省内存"价值,速度还可能因反量化开销变慢。

## 6. GGUF/llama.cpp 生态对视觉扩散模型的支持

**成熟度:对白名单架构成熟,对自定义模型不可用。**

- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) 支持 SD1.x/SDXL/SD3.5/FLUX/Wan2.x 等,**明确支持 DiT 架构(FLUX/SD3)和 Metal 后端**,量化 q4_0/q4_1/q5_0/q5_1/q8_0([量化文档](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/quantization_and_gguf.md))。但它是**硬编码架构白名单**——Oasis 的自定义 DiT(时空 attention + VPT 动作条件)需要写 C++ 移植,等于重写一遍,不现实。
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) 展示了更轻的混合路径:**GGUF 只当量化权重容器,推理时在 PyTorch 里在线反量化**——DiT 类模型(FLUX/SD3.5)可行,conv2d 为主的 UNet 不适合量化。macOS/MPS 可用但曾有 torch 版本兼容坑(README 提到 Sequoia 需锁 torch 2.4.1)。社区画质经验:**q8_0 基本无损,q4 有可见退化**;与 apple/ml-stable-diffusion "至少 6-bit" 的建议一致。
- **对你的适用性**:仅当"必须把 850M 权重压到 <1GB"时才考虑借用 ComfyUI-GGUF 的反量化 op 思路;速度上无收益(反量化有开销)。**不推荐**。

---

## 综合建议(针对 <3s/帧 目标)

1. **第一优先(本周可完成,零框架迁移)**:上下文截断到 4–8 帧 + DDIM 10→4-6 步。本机实测推算:8 帧 ctx × 6 步 ≈ 每帧 3s 边缘达标,4 帧 × 4 步 ≈ 1.3s。这与你 tinyworlds 那边的经验互补——Oasis 的动作条件是真的,牺牲长期记忆换交互性最划算。
2. **搭配 fp16 权重**(手工修 timestep embedding 与 rotary freqs 两处 fp32 泄漏,`dit.py` / `rotary_embedding_torch.py`):省一半内存、减小内存带宽压力,长上下文时略有正收益(实测 32 帧 1.05x)。
3. **仍不够再上 MLX 移植**(预期 1.5–2x + 可选 8bit):有 FLUX-on-MLX 先例背书,是唯一值得投入的框架迁移。
4. **排除项**:torch.compile MPS(实测负优化)、bf16(M2 上 matmul 掉一半)、Core ML/ANE(自定义 DiT 无先例且 SD3-MMDiT 有 fp32-only 先例)、GGUF/sd.cpp(白名单架构)。

**关键文件**:`~/Experiments/open-oasis/dit.py`(timestep embedding fp32 泄漏)、`~/Experiments/open-oasis/rotary_embedding_torch.py`(freqs fp32 参数)、基准脚本 `/tmp/oasis_fp16_bench2.py`(可复跑)。