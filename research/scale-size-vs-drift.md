# 调研报告:Oasis 500M 的色调慢漂移是不是模型大小问题?

## 一句话结论

**主要不是。** 参数量是"延迟因子"不是"决定因子":同系列证据显示大模型漂移更慢(WHAM、MineWorld、Genie),但机制根源是 exposure bias + 有限上下文窗 + 训练数据里合法的低频变化方向(昼夜/群系),这三条在任何尺寸的滑窗自回归模型上都存在——Decart 自己更大的线上 checkpoint 也承认同类问题未解决。换大模型能把 ~90 帧推迟到几百帧,但不会消除;换小模型(窄域重训)反而可能更稳,因为窄域才是稳定性的主导因子。

---

## 1. 同系列不同大小的直接证据

| 系列 | 尺寸对比 | 长程稳定性结论 | 出处 |
|---|---|---|---|
| **WHAM/Muse (微软)** | 15M→206M→894M→1.6B | 有正式消融:FVD(他们的一致性指标)随模型和算力单调改善;1.6B 能生成"长期一致的游戏画面"至 **~2 分钟**。这是「参数量↑→一致性↑」最干净的证据 | https://www.nature.com/articles/s41586-025-08600-3 |
| **MineWorld (微软, Minecraft)** | 300M/700M/1.2B | 有尺寸消融但只测短程:FVD 246→231→227,PSNR 15.13→15.69,"larger models achieve better performance"。**没有**长程漂移消融;且明确承认 16 帧窗之外"一致性不保证"——和你 ctx8 滑窗同款结构性缺陷,1.2B 也一样有 | https://arxiv.org/abs/2504.08388 |
| **Oasis (Decart/Etched)** | 500M 开源 vs 更大线上 checkpoint | **官方没有量化对比**。博客只说 500M 是"downscaled version";关键是限制章节针对的是线上大模型:承认"temporal consistency of uncertain objects"和"difficulties over long contexts",并"假设(hypothesize)这些多数可通过扩大模型和数据解决"——即在他们当前更大规模上**仍未解决**,scaling 只是假设。下一代目标 100B(跑 Sohu 芯片) | https://oasis-model.github.io/ ; https://aiwiki.ai/wiki/etched_sohu |
| **Genie 1→2→3 (DeepMind)** | Genie 1: 11B;2/3 未公布尺寸 | 一致性时长演进:Genie 1 只有 16 帧记忆(~1.6s,"challenging to get consistent environments over long horizons")→ Genie 2 "up to a minute,多数示例 10-20s" → Genie 3 "several minutes",视觉记忆回溯 ~1 分钟。但 2/3 尺寸保密,改进混杂了架构/记忆机制,**不能**干净归因于参数量 | https://arxiv.org/abs/2402.15391 ; https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/ ; https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/ |

Genie 1 的 scaling 消融(40M→2.7B)只报告了**训练 loss** 随参数量下降("scales gracefully"),没测 rollout 稳定帧数。

## 2. 有没有「参数量↑→稳定帧数↑」的显式 scaling 曲线?

**没有找到。** 最接近的是:

- **Scaling Laws for Pre-training Agents and World Models** (https://arxiv.org/abs/2411.04434):确认世界模型服从 LM 式幂律,但测的是 **loss vs 最优模型大小**,不是 rollout 稳定帧数;且系数强烈依赖 tokenizer/任务/架构。
- WHAM 的 FVD-vs-scale 曲线(上表)是唯一把"一致性指标"画在 scale 轴上的,但 FVD 是短窗指标,不是稳定帧数。
- 2025-26 的长程稳定工作(Self Forcing https://arxiv.org/abs/2506.08009 、Rolling Forcing arXiv:2509.25161、BAgger arXiv:2512.12080、LIVE arXiv:2602.03747、MagicWorld arXiv:2511.18886)**全部把漂移归因于 exposure bias/训练目标,而非参数量**,修法也全是训练策略/记忆机制,没有一篇说"加参数就好"。MirageLSD(Decart 自己的后续)明确说 20-30 秒崩坏是误差累积,解法是 history augmentation + diffusion forcing 式逐帧去噪——不是加参数(https://decart.ai/publications/mirage)。

## 3. 反例:窄域小模型很稳

- **DIAMOND**:Atari 世界模型仅 **4M 参数**,靠 EDM 参数化"即使单步去噪也在长时程上稳定"(DDPM 同尺寸则"quickly drift out of distribution")。CS:GO 版 381M 也稳。→ 4M 都能长程稳定,500M 不稳,说明**决定量不是参数**,是域宽度+扩散参数化+训练分布匹配。https://arxiv.org/abs/2405.12399
- **GameNGen**(~SD1.4 量级,单一 DOOM 域):靠上下文噪声增强实现"stable auto-regressive generation over long trajectories"多分钟游玩——你已经在用的 stab_t 就是这一招。https://arxiv.org/abs/2408.14837
- **tinyworlds**(<1M-数 M,Pong/Zelda/Sonic 等单游戏):README 未量化长程稳定性,educational 定位,但社区演示在极窄域内不崩。https://github.com/AlmondGod/tinyworlds
- 结论:**窄域+小模型 > 宽域+大模型**(就长程漂移而言)。Minecraft 开放世界(昼夜、群系、维度)的输出分布是多峰的,漂移的"合法方向"太多,这是 Oasis 独有的难题,和它 500M 还是 100B 关系次要。

## 4. 色调/低频慢漂移这一具体形态

**有间接但收敛的证据链,没有单独以"色调漂移"命名的论文**:

- **FreeInit** (https://arxiv.org/abs/2312.07537):视频扩散的时空**低频分量**存在训练-推理初始化 gap,"去噪过程显著受初始噪声低频分量影响",低频错配直接破坏时序一致性。→ 低频通道正是漂移最容易积累且最难被去噪纠正的地方。
- **Train Short, Inference Long** (arXiv:2602.14027):明确区分"训练不足的低频分量"vs 高频分量在超训练时长外推时的不同退化,提出 Frequency-aware RoPE 分频处理。→ 低频漂移≠高频过锐化,是独立机制;你"治好过锐化后剩下色调漂移"正是把高频通道修复后暴露出低频通道的教科书剖面。
- **你自己的管线放大了这个选择性**:stab_t=50 加噪主要抹高频、保低频;VAE 往返回投剪的是流形外高频畸变——两招都**不约束低频统计量**,所以残余漂移必然表现为色调/影调这种低频形态。
- **昼夜/群系是"合法漂移方向"**:Oasis 官方演示里就有 "Oasis renders at night" 和 "torch becomes dark"(光照物理是训练出来的能力,https://oasis-model.github.io/),即黄昏/夜晚帧在分布内;Minecraft 黄昏天空本来就是紫红色。**WorldMem** (https://arxiv.org/abs/2504.12369, https://xizaoqu.github.io/worldmem/) 给了最直接的旁证:Minecraft 世界模型**不加 timestamp 条件时,模型无法区分同一地点的不同时刻,导致错误生成**;加时间条件后才对齐。→ 你的紫色黄昏很可能是模型在做"合法的时间流逝/群系过渡",只是无条件、不受控——每帧朝"变暗/变紫"方向的微小合法概率,在 90 帧里被自回归复利放大成单向漂移。

## 5. 直接回答

1. **是模型大小问题吗?** 次要因素。大小影响"漂移速度"(WHAM/MineWorld 曲线),不影响"是否漂移"(结构原因:exposure bias + ctx8 滑窗无长期锚 + 昼夜/群系方向在分布内)。Decart 线上更大模型同样承认长上下文一致性未解决。
2. **换大模型能好吗?** 能延迟、不能治愈;且 16GB M2 Pro 上更大模型会牺牲你 0.75s/帧的交互性,性价比极低。官方"scaling 能解决"只是 hypothesis,业界 2025-26 的实际修法全在训练目标(Self/Rolling Forcing)和记忆机制(WorldMem/Genie 3)上。
3. **换小模型能好吗?** 若同时把域收窄(如 tinyworlds 单场景重训 + scheduled sampling,正是你 LONGHORIZON.md 长期路线),长程稳定性反而可能更好——DIAMOND 4M 是存在性证明。
4. **对你现管线最对症的方向**(不与已判死路的全局 AdaIN 冲突):残余是**低频、慢、单向**的,适合(a) 你路线图里的位姿里程计 latent replay——旧干净 latent 回注上下文天然自带"正确的白天色调锚",一石二鸟;(b) 评测台加低频通道监控(latent 每通道均值的滑动漂移,比直方图更早报警);(c) 行为实验验证"合法时间流逝"假说:多 seed 跑 200 帧,若漂移方向恒定朝黄昏(而非随机色偏),即支持"不受控的昼夜转换"而非纯数值误差——这也顺带回答了你 FiLM 全零那条线关心的"模型到底学了什么条件"。

相关本地文件:`~/Experiments/open-oasis/LONGHORIZON.md`(已含高频阶段诊断,本报告补低频阶段归因)、`~/Experiments/open-oasis/research/longrun-error-accum.md`。