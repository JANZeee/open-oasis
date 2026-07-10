# Oasis 500M — 苹果芯片本地交互 + 长时序稳定性改造

> 这是 [etched-ai/open-oasis](https://github.com/etched-ai/open-oasis)(Decart & Etched 的 Minecraft 扩散世界模型)的一个 **fork**,目标是把它变成**能在 16GB MacBook M2 Pro 上键盘实时玩、并且长时间生成不崩坏**的交互 demo。原始推理代码是 CUDA + 一次生成一段;这里做的是纯推理侧的工程改造,不重训模型。原始说明见 [`README_upstream.md`](./README_upstream.md)。

**一句话成果**:官方满上下文 5→18 s/帧 → **0.6–0.9 s/帧**(加速 6–22×,数学无损),200 帧不崩,转头回望能记住原来的场景。全部在 M2 Pro / MPS / fp32 本地完成。

## 快速开始

```bash
# 1. 环境(Apple Silicon)
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision einops diffusers timm av opencv-python pygame

# 2. 下载权重(放到仓库根目录)
huggingface-cli download Etched/oasis-500m oasis500m.safetensors
huggingface-cli download Etched/oasis-500m vit-l-20.safetensors
# 本仓库代码默认读 oasis500m.pt / vit-l-20.pt,可自行改名或改路径

# 3. 键盘交互玩
python play_oasis.py           # wasd 移动 / shift 疾跑 / jl 转向 / ik 俯仰 / 空格跳 / q 退出存 MP4

# 4. 验证 KV 缓存的数值无损
python oasis_engine.py --selftest
```

## 做了什么(按时间线)

这是一段"发现问题 → 调研 → 实验 → 改进"的迭代记录,完整技术报告在 [`docs/`](./docs),更细的过程笔记在 [`INTERACTIVE.md`](./INTERACTIVE.md) / [`LONGHORIZON.md`](./LONGHORIZON.md)。

| 阶段 | 问题 | 关键改动 | 结果 |
|---|---|---|---|
| **推理加速** | 官方每帧前向整个序列,5→18s/帧,无法交互 | KV 缓存:上下文帧激活跨去噪步恒定 → prefill 一次 + 每步只前向新帧;滑动窗口 | **0.6–0.9s/帧,数学无损**(selftest 逐位一致) |
| **交互 demo** | matplotlib UI 忙循环死锁/重绘饥饿 | 换 pygame 游戏循环;动作幅度按光流校准;NaN 保险 | 键盘实时玩,待机不烧 GPU |
| **少步采样** | DDIM 10 步慢 | 接入 DPM-Solver++(2M),4 步质量≈10 步 | 再省 2.5× |
| **长时序漂移** | 30 帧后过锐化、100 帧后暗化塌缩 | 上下文加噪回训练分布(stab_t=50)+ VAE 往返回投把 latent 拉回图像流形 | 200 帧结构不崩 |
| **色调漂移** | ~90 帧后画面滑向"紫色黄昏" | 回投处像素域色彩锚定到起始帧 | 200 帧保持白天 |
| **重访失忆** | 转头离开再回来,原来的树/箱子被重编 | WorldMem-lite:动作已知→积分相机位姿→近重访时把历史 latent 的 K/V 注入注意力 | 回望一致性 SSIM 0.42→0.68 |
| **转圈丝滑度** | 记忆注入造成光流突刺/画面跳变 | 检索锁定防目标跳变 + gain 按朝向差软加权 + reproject 每帧均摊消周期抖动 | 光流突刺 8→3 |

> 诚实说明:长时序稳定性和交互流畅度有明显提升,但离"完全丝滑、任意时长不崩"还有距离——这是 500M 模型 + 纯推理侧手段的上限,根治需要带记忆的重训(见 `docs/` 结论)。

## 🚧 进行中:记忆误注入诊断(2026-07-07,已暂停)

转圈回望时用户反馈"记忆半圈就暴力切换、画面剧变"。追这个问题挖出了记忆注入的一类通病,**诊断已扎实、修复方案在手但尚未落地**,当前暂停。完整记录见 [`research/memory-misinjection-2026-07-07.md`](./research/memory-misinjection-2026-07-07.md)。

- **诊断(三条独立证据)**:① 旧转速常数 `CAM_DEG_PER_UNIT` 光流实测高估约 4×;② 画面存在"静止吸引子"(转到 ~25° 就卡死),导致"N 帧前朝向差 < 阈值"的重访判据每帧成立 → 同一历史帧被连续误注入数十帧;③ ON/OFF 逐帧 grid 对照,记忆触发帧起 SSIM 从 1.000 骤降到 ~0.54,坐实"画面乱是记忆注入引入的"。
- **附带查出代码级问题**:`mem_lock` 是死参数(从不被读取)、时间渐入退化成常数。
- **修复候选(未实现)**:连注上限+冷却、gain 随同帧连注几何衰减、"真转身才解封"守卫;用 `diag_onoff_grid.py`(误注入须消失)+ `exp_memory_revisit.py`(真重访须保住)双向验证。
- **更底层的墙**:模型物理上转不动整圈(静止吸引子),记忆修好也只服务"小角度回望","转一圈回到熟悉场景"需训练路线才治本。

`diag_*.py` 系列即本轮诊断脚本;`oasis_engine.py` 中的 flow_pose 光流位姿驱动为本轮改动(selftest 仍数值无损)。

## 核心文件

| 文件 | 作用 |
|---|---|
| `oasis_engine.py` | 交互引擎:KV 缓存 + 滑窗 + 双采样器 + 上下文加噪 + VAE 回投 + 色彩锚定 + 位姿记忆。`--selftest` 验证数值无损 |
| `play_oasis.py` | pygame 键盘交互 demo(现行入口) |
| `eval_rollout.py` / `eval_spin.py` | 长时序漂移 / 转圈丝滑度的量化评测台(固定 seed,可复现) |
| `sweep_spin.py` | 自动扫参选优 |
| `diag_*.py` | 记忆误注入诊断脚本(转速实测 / ON-OFF 对照 / 逐帧 yaw 追踪),见上文进行中小节 |
| `generate_mps.py` | 原始"一次生成一段"的 MPS 移植版(对照基线) |
| `INTERACTIVE.md` | 交互 demo 全过程笔记:架构、基准、每轮问题的实验与修复 |
| `LONGHORIZON.md` | 长时序稳定性攻坚报告:诊断、消融、短中长期路线 |
| `research/` | 技术调研原文(误差累积缓解 / 记忆机制 / 模型规模 vs 漂移 / 评测协议) |
| `docs/*.html` | 阶段性技术报告(自包含,浏览器打开) |

## 环境与已知坑(Apple Silicon)

- **纯 fp32**:MPS 上 fp16 几乎不加速(无 fp16 tensor core),bf16 matmul 反而掉一半,`torch.compile` 负优化——都别用。速度全部来自算法而非精度。
- **torchvision ≥0.22 删了 video API**:用 PyAV 平替(`video_io.py`)。
- **权重**:官方 HF 仓库需登录;代码按 `.pt` 读取,`.safetensors` 需自行转换或改加载路径。

## 致谢

- 基础模型与原始推理代码:[Decart & Etched, open-oasis](https://github.com/etched-ai/open-oasis)(MIT)
- 记忆机制思路:[WorldMem](https://github.com/xizaoqu/WorldMem)(位姿索引的历史帧检索,本项目用航位推算做了轻量化免训练版)
- 采样器:DPM-Solver++;上下文噪声:GameNGen / Diffusion Forcing

改造工作与文档由 [@JANZeee](https://github.com/JANZeee) 在 M2 Pro 本地完成。原始 LICENSE(MIT)见 [`LICENSE`](./LICENSE)。
