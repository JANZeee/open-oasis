# Apple Silicon / MPS 算力租赁调研

**记录日期：** 2026-07-23
**项目：** State Spine–Visual Coupler / Open OASIS
**用途：** 记录针对本项目的 MPS 云算力选择、成本判断与推荐使用方式。价格、库存和区域均具有时效性，实际租用前应重新核对官方页面。

## 1. 原始问题

> 我们这种项目，有专门针对 MPS 架构的算力租赁平台吗？

## 2. 简短答案

有，但它通常不是类似 RunPod 的“单独租一块 MPS GPU”。

严格来说，MPS 是 PyTorch 调用 Apple Metal GPU 的计算后端。要运行 MPS，一般需要租用一整台带 Apple Silicon 的 Mac，并在 macOS 上执行 PyTorch。当前市场主要提供独占的 Mac mini 或 Mac Studio 裸金属服务器，资源共享、Spot 实例和多机分布式训练生态均不如 CUDA 成熟。

对于本项目，最可行的短期方案是：

> 在进入多轨迹批量评价或新 Visual Coupler 训练阶段后，租用一台 64GB M4 Pro Mac mini 做 24–72 小时实测；云端用于扩大实验吞吐，本机 M2 Pro 用于最终复现和定稿。

## 3. 可用平台对比

### 3.1 Scaleway Apple Silicon

官方页面：

- [Apple Silicon Pricing](https://www.scaleway.com/en/pricing/apple-silicon/)
- [Apple Silicon Documentation](https://www.scaleway.com/en/docs/apple-silicon/)

2026-07-23 查询到的税前价格：

| 配置 | 内存 | 价格 |
|---|---:|---:|
| Mac mini M2 | 16GB | €0.17/小时 |
| Mac mini M2 Pro | 16GB | €0.21/小时 |
| Mac mini M4 | 32GB | €0.29/小时 |
| Mac mini M4 Pro | 64GB | €0.49/小时 |

特点：

- 独占 Apple Silicon Mac mini；
- 支持 macOS、SSH 和远程桌面；
- 按小时展示价格，也提供月度承诺方案；
- Apple Silicon 资源主要位于欧洲区域，库存和具体最低租用时间应在下单前确认；
- M4 Pro 64GB 是当前对本项目最有意义的短期配置。

判断：**短期 MPS 训练和批量评价的首选。**

M2 Pro 16GB 与当前本机 M2 Pro 16GB 基本同级，租用价值有限。M4 Pro 64GB 的确定性优势主要是统一内存容量更大，可以容纳更多 latent cache、更大的 batch 和更完整的推理上下文；实际 OASIS 单帧速度提升不能仅按 GPU 核心数估计，必须用项目代码实测。

### 3.2 Amazon EC2 Mac

官方页面：

- [Amazon EC2 Mac Instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-mac-instances.html)
- [Amazon EC2 Mac 产品页](https://aws.amazon.com/ec2/instance-types/mac/)

目前提供的 Apple Silicon 类型包括：

- M1 16GB；
- M1 Ultra 128GB；
- M2 24GB；
- M2 Pro 32GB；
- M4 24GB；
- M4 Pro 48GB；
- 部分地区还有更高规格配置。

限制：

- 只能作为 Dedicated Host 裸金属实例使用；
- 一个 Host 通常只运行一台 Mac 实例；
- 至少分配和计费 24 小时；
- 不提供普通 Spot Mac 实例；
- 价格和具体可用芯片取决于地区。

判断：**环境可靠、云存储和网络体系成熟，但个人短实验通常比 Scaleway 昂贵。** 适合需要 AWS 数据、EBS、自动化管理，或需要 128GB 统一内存的情况。

### 3.3 MacStadium

官方页面：[MacStadium Pricing](https://macstadium.com/pricing)

2026-07-23 查询到的部分月租：

| 配置 | 内存 | 参考月租 |
|---|---:|---:|
| M4 Pro Mac mini | 48GB | $349/月 |
| M2 Ultra Mac Studio | 64GB | $369/月 |
| M2 Ultra Mac Studio | 128GB | $449/月 |

特点：

- 以专用 Mac 裸金属和月租为主；
- 有较成熟的远程 Mac 管理能力；
- 适合持续数周或整月使用；
- 不适合只运行一两个短实验。

判断：**若后续进入连续一个月的密集 MPS 实验，可重新评估；当前不优先。**

### 3.4 MacinCloud 等托管 Mac 服务

官方页面：[MacinCloud](https://www.macincloud.com/)

这类服务有按小时或较低月费的共享/托管套餐，但需要特别检查：

- 是否提供 root/admin 权限；
- 是否允许安装自定义 PyTorch、ffmpeg 和项目依赖；
- 是否支持 SSH；
- 实际分配的芯片、内存和存储；
- 用户目录、长任务和网络传输限制。

部分低价套餐没有 root 权限，更适合 Xcode、CI 或普通开发，不适合本项目的自定义训练环境。

判断：**不作为首选。**

## 4. MPS 的技术边界

官方说明：

- [Apple：Accelerated PyTorch training on Mac](https://developer.apple.com/metal/pytorch/)
- [PyTorch MPS backend](https://docs.pytorch.org/docs/main/notes/mps.html)

需要明确：

- MPS 是 PyTorch 在 macOS 上调用 Metal Performance Shaders 的后端，不是一种可以像 CUDA GPU 那样独立切分出租的硬件架构；
- 远程 Mac 上执行 `model.to("mps")` 的基本方式与本机相同；
- MPS 仍可能存在算子缺失、CPU fallback、dtype 和数值差异；
- Apple Neural Engine 不会因为使用 `torch.device("mps")` 自动参与 PyTorch 运算；
- 不同芯片、macOS、PyTorch 和驱动版本不能假定输出逐位一致；
- 多台 Mac 不能自然合并成更大的统一内存池。

因此，租用多台 Mac 时，最稳妥的并行方式是：

- 一台机器运行一个随机 seed；
- 一台机器运行一个相机轨迹；
- 一台机器运行一个消融条件；
- 最后在本机统一汇总指标。

不建议当前投入跨 Mac 的 MPS 分布式训练。

## 5. 对本项目的具体价值

### 5.1 确定会改善的部分

- 64GB 统一内存可以保存更多 OASIS/VAE latent cache；
- 可以提高训练 batch 或同时缓存更多轨迹；
- 可以减少内存不足导致的分块、卸载和重复编码；
- 更适合批量运行多 seed、多轨迹和 2×2 消融矩阵；
- 可将长实验从日常使用的 MacBook 中移开。

### 5.2 不确定的部分

- OASIS 单帧速度不会按 GPU 核心数线性提高；
- PyTorch MPS 内核可能无法充分利用新芯片；
- 某些性能瓶颈可能来自 VAE、Python 调度、I/O 或串行 DDIM，而不是显存；
- M4 Pro 的结果不一定与 M2 Pro 逐位一致。

首次租用的主要目的应是**测量真实收益**，而不是预先假定可以获得数倍加速。

## 6. 推荐使用阶段

### Phase 0：独立评价和数据整理

继续使用本机，不租。

理由：该阶段主要是数据划分、评价代码、GT 隔离和小规模复测，16GB M2 Pro 已足够。租用云 Mac 不会解决证据设计问题。

### Phase 1：稀疏空间记忆与未知轨迹

先在本机完成最小 smoke test。若需要批量生成多条测试轨迹，首次租用 M4 Pro 64GB 一天。

需要记录：

- 相同代码和 seed 的单帧耗时；
- 83 帧完整 rollout 时间；
- 峰值统一内存；
- 是否发生 MPS fallback 或 OOM；
- latent cache 的最大可用规模；
- 云端结果与本机结果的数值/视觉差异。

### Phase 2：Visual Coupler 训练与因子消融

若首次基准证明确有收益，可租用 24–72 小时：

- 并行准备不同实验条件；
- 批量训练和选择候选 checkpoint；
- 执行多轨迹、多 seed 的非 oracle 评价。

最终 canonical evaluation 仍回到本机 M2 Pro 完成，确保论文中的本地硬件主张可复现。

## 7. 推荐的首次租用方案

建议配置：

```text
Provider: Scaleway
Machine: Mac mini M4 Pro
Unified memory: 64GB
Rental window: 24 hours initially
OS: macOS, not Asahi Linux
Access: SSH
Purpose: benchmark + one fixed small experiment matrix
```

若按 €0.49/小时计算，24 小时计算费用约为 €11.76，未包含税、可选网络、存储或流量费用。下单前必须重新确认当前价格、库存和最低租期。

首次租用只运行固定测试矩阵：

1. 环境导入与 MPS 可用性检查；
2. 单帧与 8 帧窗口 benchmark；
3. 一次短训练 smoke test；
4. 一条 83 帧 rollout；
5. 若稳定，再运行多 seed/轨迹批处理。

## 8. 与 CUDA 云算力的关系

如果目标只是提高训练和推理吞吐，NVIDIA CUDA 云 GPU 往往比租用 Mac 更成熟：

- 更强的混合精度和矩阵计算；
- 更成熟的分布式训练；
- 更丰富的按小时与 Spot 市场；
- 更好的性能分析工具；
- 更完整的第三方算子支持。

本项目的 State Spine、Visual Coupler 和大部分 PyTorch 逻辑原则上可以整理为 MPS/CUDA 双后端，但需要先审查 MPS 专用缓存、同步、dtype 和 fallback 代码。

长期可考虑：

- CUDA 云端用于大批量训练和搜索；
- Apple Silicon 云端用于 MPS 性能验证；
- 本机 M2 Pro 用于最终闭环、demo 和论文复现。

当前不应为了使用云算力而改变科研主线。独立 Test GT、去除测试 reference oracle 和版本化空间记忆仍然优先于硬件扩容。

## 9. 最终决策

当前决定：

> Phase 0 继续本机运行；进入稀疏空间记忆训练和多轨迹批量评价后，优先租用 Scaleway M4 Pro 64GB 一天做真实 benchmark。只有在速度、内存或稳定性收益得到实测证明后，才继续租用。

云端结果用于扩大实验吞吐，不替代本机 M2 Pro 的最终可复现验收。
