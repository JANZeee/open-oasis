# 可交互世界模型技术路线报告(16GB M2 Pro 本地)

2026-07-05。综合 5 路调研(原文见本目录 4 份 + 小模型训练部分见下)与本机实测。
调研原文:`playable-wm.md`(可玩世界模型横评)、`diffusion-speedup.md`(扩散加速)、
`apple-silicon.md`(MPS/MLX 优化)、`action-latent.md`(动作条件设计模式)。

## 0. 现状(已落地)

`oasis_engine.py` + `interactive_oasis.py`:KV 缓存(数学无损,selftest 3e-6)+
滑窗 ctx=8 + DDIM 6 步 + stream 模式 = **0.77s/帧(1.3fps),峰值 3.5GB**。
对比原版满窗 17.7s/帧 = 22×。已超「理想 <1s/帧」目标。

## 1. 结论速览

| 手段 | 免训练? | 预期收益 | 工作量 | 风险 | 推荐 |
|---|---|---|---|---|---|
| KV 缓存+滑窗+减步 | ✅ | 22×(实测) | 已完成 | — | ★★★ 已采用 |
| 无输入冻结生成(SSF) | ✅ | 体感巨大 | 已内建(demo 待机不算帧) | — | ★★★ 已采用 |
| UniPC/DPM-Solver++ 嫁接 | ✅ | 同质量 6→4-5 步(~1.2-1.5×) | 1-2 天 | v-pred+非标调度,收益需实验 | ★★ 下一步 |
| 锚帧重插上下文(StreamingT2V APM 思想) | ✅ | 抗长程漂移 | 半天 | 近似,可能闪跳 | ★★ |
| 动作嵌入放大 action_scale | ✅ | 动作服从度↑ | 已加参数 | >2 或致 OOD | ★★ 已加 |
| fp16 权重(修两处 fp32 泄漏) | ✅ | 内存减半,速度≈0 | 半天 | MPS 数值坑已定位 | ★ 内存紧再做 |
| FORA 隔步特征缓存 | ✅ | ≤1.3×(仅 10 步档) | 0.5-1 天 | 少步档收益趋零 | ★ 低优先 |
| torch.compile(MPS) | ✅ | **-3.4×(实测负优化)** | — | — | ✗ 排除 |
| bf16 | ✅ | matmul 掉一半(实测) | — | — | ✗ 排除 |
| TeaCache/DeepCache | ✅ | 少步+KV 后趋零/不适用 DiT | — | — | ✗ 排除 |
| Core ML/ANE、GGUF | ✅ | 自定义 DiT 无先例/白名单 | 很高 | 高 | ✗ 排除 |
| MLX 移植 DiT | ✅ | 1.5-2× + 原生 4/8bit | 1-2 周 | 数值对齐 | ★ 需 <0.4s 时再上 |
| **tinyworlds 重训 dynamics** | ❌ | 0.3s/帧+真动作控制 | **<1 天(实测基准)** | LAM 可能坍缩,先查 | ★★★ 中期首选 |
| 蒸馏 Oasis→小学生 | ❌ | 自建真动作数据集 | ~3 天(22h 数据+训练) | 教师漂移污染 | ★★ 与上条串联 |
| LoRA 微调 Oasis | ❌ | — | 1-2 周起 | **无训练代码**,数据要 VPT 标注 | ✗ 死路 |
| LCM/CausVid/DMD 蒸馏 | ❌ | 2-5× | ≥8×H100 级 | 超本机 | ✗ 排除 |

## 2. 两条主路线

**路线 A:Oasis 推理加速(已走完主干)** — 动作条件真实(光流验证)、画质好,
0.77s/帧已达标。剩余头部空间:UniPC 4 步(~0.6s)→ MLX+8bit(~0.3-0.4s)。
固有短板:世界恒常性差(lookback 实验:72° 半失忆/140° 全失忆),记忆只有上下文窗。

**路线 B:tinyworlds 重训 dynamics(真动作控制,中期首选)** — 三模块合计仅
~0.37M 参数(实测,远小于宣传口径)。本机实测训练吞吐 B=64 → 0.92s/step;
预分词 zelda 全集 1-2h,dynamics 20k-50k 步 ≈ **5-13h,一夜可完成**,内存 8-10GB。
要点(来自 action-latent 调研):
- FiLM 初始化 std=1e-3 太小是动作被忽略的根源之一,重训时加大或改 AdaLN-Zero gate;
- 动作 dropout 10-20%(GAIA-1 做法,留 CFG 选项);
- 加大上下文帧 mask 比例,堵死「只靠上下文」捷径(LAM decoder keep_rate=0 同思路);
- **先查 LAM 是否坍缩**(zelda LAM 只训了 5000 步、4 个动作码):对数据集跑
  LAM encode,看 4 个码的使用分布——若一个码占 >90% 则 LAM 也要重训。
- 评测用 IDM 判别法(MineWorld 的 IDM-as-judge):生成帧对→预测动作→与输入动作比。

**串联玩法**:B 的进阶版是用 A 的引擎自动生成带真动作标签的 rollout
(0.8s/帧×10 万帧≈22h 夜跑,动作是脚本发的、零标注成本),蒸馏出的小模型
绕开 LAM 坍缩问题。

## 3. 关键 MPS 实测数字(调研代理本机跑的,别再踩)

- fp16 matmul 仅比 fp32 快 6%(M2 无 fp16 tensor core);bf16 掉到一半 → 半精度只省内存
- torch.compile MPS(2.12.1)对 DiT block 慢 3.4× + 数十秒编译
- 直接 `.half()` 会崩:`dit.py` timestep embedding 和 rotary freqs 内部产 fp32;autocast 不崩
- tinyworlds 训练 B=128 时注意力分数张量 2GB/次分配 → OOM;B≤64 安全
- MLX 在 M2 Pro 上 matmul 比 torch MPS 快 ~97%(社区基准),DiT 移植有 FLUX 先例

## 4. 死路清单(有据可查,勿回头)

1. **LoRA 微调 open-oasis**:仓库明言 inference only,训练目标(diffusion forcing)要从零写,动作数据要 VPT IDM(0.5B 模型)标注——三座大山。
2. **大规模蒸馏(CausVid/Self-Forcing/DMD2)**:最省配置 8×H100;其推理侧成果(rolling KV cache)我们已免费拿到。
3. **torch.compile / bf16 / TeaCache(少步档)/ Core ML / GGUF**:实测或机制上无收益,见上表。
4. **降分辨率生成**:RoPE 频率 + 预训练分布强耦合 360×640,直接改分辨率是 OOD;
   要走低分辨率得配 DIAMOND 式独立上采样器(需训练),不如直接走路线 B。

## 5. 参考(核心)

- Oasis: github.com/etched-ai/open-oasis · oasis-model.github.io
- DIAMOND(唯一官方 MPS 可玩): github.com/eloialonso/diamond · arXiv:2405.12399
- PlayGen 186M/4 步/RTX2060 20fps: arXiv:2412.00887 · github.com/GreatX3/Playable-Game-Generation
- MineWorld 300M(Minecraft,真 VPT 动作): github.com/microsoft/mineworld · arXiv:2504.08388
- Lucid v1(15 token/帧,4090 20fps): ramimo.substack.com/p/lucid-v1 · HF ramimmo/lucidv1
- WorldMem(建在 Oasis 上的记忆改装,重访 PSNR 25.3 vs 18.0): arXiv:2504.12369
- GameNGen(4 步 DDIM+上下文噪声增强): arXiv:2408.14837
- Genie(LAM 8 动作码可玩性): arXiv:2402.15391 · Diffusion Forcing: arXiv:2407.01392
- Self-Forcing(rolling KV cache): arXiv:2506.08009 · UniPC: arXiv:2302.04867
- GameFactory(离散动作 cross-attn vs 连续拼接): arXiv:2501.08325
- tinyworlds 上游: github.com/AlmondGod/tinyworlds
