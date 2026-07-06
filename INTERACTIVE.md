# Oasis 交互式世界模型 Demo(M2 Pro 16GB 本地)

2026-07-05 搭建。键盘控制 Minecraft 梦境,**~0.8s/帧(1.3 fps)**,峰值内存 ~3.5GB。
对比原始 `generate_mps.py`:同等 32 帧上下文时 5→18s/帧 → 加速 **6-22×**,且帧时不再随
历史增长(恒定)。

## 快速开始

```bash
cd ~/Experiments/open-oasis
.venv/bin/python play_oasis.py                        # 默认 dpm2m 4步 = 0.6s/帧,漂移最低
.venv/bin/python play_oasis.py --turbo 2              # 每显示帧走 2 模型步,动感翻倍
.venv/bin/python play_oasis.py --sampler ddim --ddim 6  # 旧配置(更慢且漂移更大)
.venv/bin/python oasis_engine.py --selftest           # 验证 KV 缓存数值等价
```

VS Code:Run and Debug 面板 →「▶ 交互式世界模型(pygame,键盘控制)」。

操作:`wasd` 移动 · `shift` 疾跑 · `j/l` 左右转 · `i/k` 抬头低头 · `空格` 跳 ·
`f` 挖 · `g` 放 · `x` 涡轮开关 · `r` 重置 · `q`/`ESC` 退出存 MP4。按住连续生成,多键叠加。

> 旧版 `interactive_oasis.py`(matplotlib)保留作参照,但**已知会死锁/重绘饥饿**,
> 别再用——matplotlib MacOSX 后端撑不住忙循环+键盘回调,见下「三个体验问题的修复」。

## 幻觉/漂移攻关(2026-07-05 第三轮)

用户反馈「越往后越混乱、产生幻觉」。跑了 12 组 60 帧混合剧本对照(走+转+看天,
`outputs/drift_*.png`,量化指标:Laplacian 清晰度 + 对真实首帧的直方图距离):

**根因**:自回归闭环里模型把自己的输出当输入,统计误差逐帧放大。本模型的主要
误差模式是**过锐化**(60 帧后清晰度指标涨到真实帧的 2.2 倍,画面变成高频噪点画),
以及内容幻觉(凭空长出岩浆/植被)。

**对照结果**(漂移@60帧,越低越好;基线=stream+dpm2m4+ctx_noise = 0.49):
| 方案 | 漂移@60 | 结论 |
|---|---|---|
| **基线(现默认)** | **0.49** | **全场最优** |
| ctx=24 | 0.55 | 长上下文无收益 |
| ctx=16 | 0.56 | 同上 |
| exact 窗口 ddim4 | 0.60 | 比 stream 还差(重 prefill 反而放大误差) |
| stream ddim10 | 0.63 | **步数多=漂移快**(锐化反馈更强) |
| anchor 锚帧钉扎 | 0.69 | 失败:锚帧失去时间连续性,被平均成糊 |
| exact ddim10 | 0.73 | 最差组合 |
| latent renorm(full) | — | 失败:发绿水洗(均值回拉破坏内容) |
| latent renorm(std) | — | 失败:40 帧后糊化 |

三个反直觉结论,都有数据:
1. **少步反而更抗漂移**:ddim10 的漂移(0.63)比 4 步(0.49)差 30%。少步生成
   偏软,恰好抵消自回归的锐化累积;多步把每帧的高频都拟合出来,喂回去越滚越尖。
2. **锚帧钉扎(StreamingT2V APM 思想)在本架构失败**:时间注意力把 45 帧前的
   锚帧和当前帧无过渡地平均,输出变糊(0.69)。该思想需要专门的记忆 cross-attn
   (WorldMem 那样训练过的),推理侧硬插不行。
3. **上下文越长漂移越重**:窗口里坏帧越多污染越强,ctx=8 是甜点。

**落地**:默认配置切到 `dpm2m` 采样器(DPM-Solver++ 2M,二阶,少步质量更好)+
4 步,**0.6s/帧(1.7fps),同时是漂移最低配置**——速度和抗幻觉这次是同向的。
根治幻觉超出免训练范围(需 WorldMem 式记忆模块或更好的模型);实用缓解:
**勤按 `r` 重置**(回到真实帧,漂移清零),别指望连走 100 帧不崩。

## 三个体验问题的修复(2026-07-05 第二轮)

用户实测反馈 → 实验定位 → 修复:

1. **「每帧变化极不明显」** — 光流实测各动作幅度:`forward` 仅 2.5px/帧(模型按
   20fps 游戏时间训练,一帧=50ms 游戏时间,本来就小),`yaw=0.2` 4.2px,
   `yaw=0.35` 6.7px。修复:转向步长 0.2→0.30、俯仰 0.25,`shift` 疾跑
   (sprint 位实测把 forward 光流 2.5→3.1px 且画面更动感),新增 `x` 涡轮模式
   (同一动作连走 2 模型步只显示末帧,视觉步长翻倍,代价是 1.6s/显示帧)。
2. **「推理在跑但几十帧不变」** — 两个独立原因都实锤:
   a) *静止吸引子*:长按 forward 24 帧,光流从 4.5px 衰减到 0.9px——上下文窗被
   相似帧填满后模型锁死。根因:我们喂全干净的上下文 latent,而 Oasis 训练时
   上下文带 t=14 噪声(diffusion forcing),干净上下文是分布外。修复:引擎加
   `context_noise=True`(把上下文加噪到 t=14 再进缓存,即官方 dynamic noising),
   实测后 8 帧光流 1.9→3.3px,不再衰减;且**画质副作用是正的**——旧版走 24 帧
   画面发白发糊(误差累积),开噪声后草地纹理一直清晰(outputs/context_noise_compare.png)。
   b) *matplotlib 重绘饥饿*:忙循环里 `draw_idle+flush_events` 在 MacOSX 后端不保证
   真正上屏,推理照跑画面不动。修复:整个 UI 换 pygame(blit+flip 同步上屏)。
3. **「按 i 再按 k 死机」** — 纯引擎复现 i×6→k×6:latent 始终有限、无 NaN、帧时正常,
   **模型无罪**;死机在 matplotlib 的 key_press/release 回调与 MacOSX 后端事件循环的
   死锁(空 held 集合时主循环还调 flush_events 与回调竞争)。修复:pygame 事件轮询
   天然消解;另给引擎加了 NaN/发散保险(nan_to_num + clamp ±20,HUD 显示修复次数),
   杜绝真发散时的连锁污染。

## 架构:改了什么

原版 `generate.py` 推理路径的三个浪费:

1. **每个 DDIM 步都前向整个 T 帧序列**。但上下文帧的 latent、timestep(恒为
   stabilization_level-1=14)、动作在去噪循环内全部不变 → 它们每层的激活跨步恒定。
2. **上下文只增不减**(到 max_frames=32),帧时线性涨。
3. fp32 全量(这个保留了——MPS 上 fp16 autocast 数值风险,实测 fp32 已够快)。

`oasis_engine.py` 的改法(**数学上无损**,`--selftest` 验证过缓存路径与官方整序列
前向 max diff 3e-6):

```
reset:   prompt 图 → VAE encode → prefill(上下文整体前向一次,
         缓存每层时间注意力旋转后的 K/V)
step:    每个 DDIM 步只前向正在去噪的 1 帧
         - 空间注意力:本来就是帧内的,单帧算
         - 时间注意力:q=新帧,k/v = cat(缓存, 新帧自身)
         - AdaLN 条件 = timestep 嵌入 + 动作嵌入,逐帧独立
         帧定稿后再单帧前向一次(t=14)把它的 K/V 追加进缓存
滑窗:    ctx 满后丢最老帧
         - exact 模式:重新 prefill(逐位对齐官方,帧时 +0.5s)
         - stream 模式:直接丢最老 K/V(StreamingLLM 式近似,恒速,默认)
```

rotary 位置用绝对 offset(实测 offset 语义与整窗前向逐位一致 + 注意力分数平移不变,
所以滑窗后位置持续增长没有问题——相对距离永远 ≤ 窗口长)。

关键数据流:`latents [1,T,16,18,32]`(VAE 潜空间 18×32×16)→ DiT patch 2×2 →
token 网格 9×16×1024 → 时间注意力按 (H·W)=144 个空间位置独立做 T 维注意力。

## 基准(M2 Pro 16GB,fp32,360×640)

| ddim | ctx | window | 稳态 s/帧 | fps | 备注 |
|-----:|----:|--------|---------:|----:|------|
| 10 | 8 | exact | 1.66 | 0.60 | 质量参照(≈官方) |
| 6 | 8 | exact | 1.26 | 0.79 | |
| **6** | **8** | **stream** | **0.77** | **1.30** | **demo 默认** |
| 4 | 8 | stream | 0.59 | 1.69 | 木纹细节开始糊 |
| 6 | 4 | stream | 0.78 | 1.28 | 更短记忆,没更快(K/V 不是瓶颈) |
| 6 | 16 | stream | ~0.85 | ~1.2 | 记忆更长,略慢 |
| 4 | 4 | stream | 0.58 | 1.73 | 极速档 |

画质对比图:`outputs/ddim_quality_compare.png`(10/6/4 三档同种子同剧本)。
结论:**ddim 6 vs 10 肉眼几乎无差;4 有轻微纹理损失**。ctx 对速度影响很小
(时间注意力只占单帧前向的一小部分),所以记忆长度基本免费——想要更长就调大。

已知质量代价:stream 模式的 K/V 丢弃是近似(留存帧的激活仍含被丢帧信息,
类似 StreamingLLM),连续走几百帧可能积累漂移;严谨对比实验用 exact。
世界恒常性本身的边界(72°/140° 回望失忆)见 `outputs/lookback*_check.png`,
那是模型固有的,与本加速无关。

## 文件

- `oasis_engine.py` — 引擎:KV 缓存 + 滑窗 + 双采样器(`ddim`/`dpm2m`,后者为
  DPM-Solver++ 2M 二阶,4 步质量≈DDIM 6 步);`make_action()` 键盘→VPT 25 维
  (pitch/yaw 轴语义按光流校准);`action_scale` 放大动作嵌入;`context_noise`
  上下文加噪 t=14(修静止吸引子+误差累积,默认开);`memory` WorldMem-lite
  位姿索引 latent replay(见下);NaN 保险内建;`anchor`/`renorm_alpha` 为失败
  实验存档(见幻觉攻关表),勿开
- `exp_memory_revisit.py` — 记忆消融:回望一致性 SSIM(open/close memory)

## WorldMem-lite:位姿索引 latent replay(2026-07-06,治重访失忆)

残余幻觉的最后一块=**地形失忆**:转头离开再回来,原来的树/箱子被重新编造
(32 帧上下文窗外无记忆)。移植 WorldMem 本体太慢(MPS 上 11-27s/帧,见
`~/Experiments/worldmem/`),于是把它的**机制**搬进快引擎:

- **原理**:动作已知 → 积分相机位姿(yaw/pitch/xz 航位推算,`_integrate_pose`)→
  每帧检索记忆库(`_retrieve_memory`):位置<2m 且朝向差<25° 即"近重访",
  取那帧的干净 latent,per-block 算出 K/V,RoPE 位置重映射到 pos_new-1
  (相对距离=1,分布内),拼进时间注意力。
- **为什么这次不糊**(naive 锚帧翻车的对照):① 只在近重访注入 → 记忆帧 patch
  与当前视角对齐,轴向注意力不会平均错位内容;② RoPE 重映射到窗口近邻,不越界。
- **效果**(`exp_memory_revisit.py`,同 reset 同剧本,memory off→on):
  - 72° 回望 SSIM 0.421 → **0.674**(Δ+0.253)
  - 140° 回望 SSIM 0.453 → **0.683**(Δ+0.230)
  - 图 `outputs/memory_revisit_140deg.png`:mem-off 转回是陌生木墙,
    mem-on 精确复现 anchor 的白桦树+木箱。
- **代价**:只有触发帧(近重访)多一次前向,非重访帧零开销;交互典型
  0.63→0.81s/帧,200 帧长程稳定性不降反升(sharp@200 1043 vs 643)。
- **默认开**;`--no-memory` 关。位姿是航位推算(无视觉里程计),长时间纯前进
  会累积漂移,但对"转头回望"这个主场景足够准。
- `play_oasis.py` — pygame 键盘 UI(推荐);`interactive_oasis.py` — matplotlib 旧版(有死锁问题,勿用)
- `outputs/benchmark_interactive.json` — 上表原始数据
- `research/ROADMAP.md` — 调研综合:技术路线取舍、MPS 实测坑、死路清单
- `LONGHORIZON.md` — **长时序稳定性攻坚报告(2026-07-06)**:两阶段崩坏诊断、
  11 组 200 帧对照、赢家 reproject2+stab50(已设默认,150 帧结构完好)、路线图
- `eval_rollout.py` — 长程评测台(固定 seed+剧本,逐帧指标+里程碑+MP4)

## 调试

- **首帧慢(~10s)**:MPS 图编译预热,正常。
- **画面发灰/漂移**:上下文里坏帧会自回归污染,按 `r` 重置。
- **改了 engine 后必跑** `--selftest`:缓存路径和官方前向的等价性是所有加速的前提。
- **内存**:fp32 全家桶 ~3.5GB 峰值,16GB 机器远够;若并行跑生成脚本注意别叠两份模型。
- **matplotlib 键盘失焦**:点一下画面窗口再按键;MacOSX 后端偶尔吞 key_release,
  卡住时全松开再按。
- 环境:`.venv`(Python 3.12,torch MPS)。别用系统 python3(没装 torch)。
