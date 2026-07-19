# Open-Oasis 纯推理侧优化复审与建议

## 一、审阅结论

本次复审按以下顺序检查了材料：

1. `README.md`
2. `项目介绍.md`
3. `问题总结.md`
4. `code/` 中的关键源码，重点追踪 `oasis_engine.py` 的 `reset → step → _forward_one → _block_forward`
5. `demo/` 中的两段视频、逐帧指标、接触表和 JSON 记录

审阅严格遵守以下约束：

- 项目是纯推理侧 fork，不训练模型；
- 设备只有 16GB M2 Pro，无独立 GPU 和云资源；
- MPS 上 fp16、bf16 和 `torch.compile` 已实测为负优化，只能依靠减少计算量加速。

核心判断如下：

> **纯推理侧仍有优化空间，“60–70 帧就是天花板”目前没有充分证据支持。**

但现阶段更应该优先排查以下问题：

1. 每帧 VAE decode→encode 回投是否持续损伤局部纹理；
2. `color_anchor=1.0` 是否掩盖或制造了部分退化；
3. stream 模式的缓存是否积累了隐藏递归污染；
4. 当前 67 帧结论是否只是阈值截断，而非自然能力边界。

在用户提出的三个方向中：

- **Epsilon Scaling**：实现成本最低，适合作为快速筛查；
- **简单 frame-0 sink**：不建议继续；
- **最终 latent 高频 FFT 软衰减**：大概率与当前白墙/模糊问题方向相反。

合理目标应是：

> 延长稳定时长、降低灾难性崩坏概率、提高多场景和多 seed 下的健康帧数。

而不是在不训练的前提下追求无限时长或严格的物体恒常性。

---

## 二、当前若干结论需要降级

### 2.1 “67 帧全程干净”更像阈值截断，不是能力边界

两段 demo 不是独立实验：

- `demo_7s_clean` 的 68 个视频帧与 `demo_10s_full` 的前 68 帧解码后逐像素一致；
- 排除耗时字段后，前 67 个生成帧的 telemetry 也一致。

当前告警阈值为：

```text
region < 0.18 × ref_sharp
       = 0.18 × 1493
       = 268.74
```

而实际：

```text
f67 region = 284，没有报警
f68 region = 261，开始报警
```

所以“67 帧”只是刚好停在阈值前一帧，不能解释成推理上限。

另外，100 帧中的 33 次告警全部只由 `REGION↓` 触发：

- 全帧 sharpness 没有越界；
- latent std 没有下降；
- frame difference 没有触发硬切报警；
- latent std 反而从约 1.02 上升到约 1.07。

当前证据更支持：

> 某些低纹理区域逐渐扩大，局部空间细节丢失。

尚不足以证明：

> latent 全局塌缩、ε 幅度过大，或模型在近景大物体处必然失败。

建议将原结论改为：

> 在当前单一 seed、开阔起始帧和动作脚本下，67 帧内未触发现有局部清晰度阈值，但更早已经存在缓慢的结构漂移。

---

### 2.2 “三种失败模式均已确定”证据不足

| 当前结论 | 建议等级 | 原因 |
|---|---|---|
| ε 过大导致过锐化 | 待验证 | demo 的 sharpness 最大值约 1540，相对参考 1493 上升很小 |
| 过锐化进一步导致暗化塌缩 | 待验证 | 当前启用了 `color_anchor=1.0`，暗化可能被后处理掩盖 |
| 近景白墙是模型固有能力上限 | 高概率但未确定 | 缺少近景 prompt、单步、无回投、10-step 等对照 |
| exposure bias 是主要长期问题 | 高概率 | 符合架构，但仍可能与 VAE 回投和 stream cache 共同作用 |
| raw K/V 空间错位存在结构风险 | 确定 | 可由逐空间 patch 的 temporal attention 直接推出 |

“近景白墙”至少要区分三个来源：

1. **基础模型能力不足**：近景 prompt 输入后，前几帧立即白墙；
2. **自回归误差积累**：早期正常，十几帧后才逐步白墙；
3. **VAE 循环或后处理损伤**：单独反复 decode→encode 就持续丢失纹理。

三者对应的可救程度不同，不能混为一个根因。

---

### 2.3 “加速数学无损”需要限定范围

当前 self-test 仅验证了：

- 无 context noise；
- 无 memory；
- 无 reproject；
- 无 color anchor；
- 未发生 stream 滑窗累计；
- 先 prefill 历史，再对最后一帧做 cached forward。

正式 demo 则使用：

- 4 步近似采样；
- stream 滑窗；
- context noise；
- 每帧 VAE 回投；
- color anchor。

stream 模式只是删除最老 K/V，但保留下来的 K/V 已受到被删历史帧的影响，因此不是严格等价前向。

更准确的结论应为：

> 固定上下文下的 temporal K/V 复用经过数值近似等价验证；完整的 stream + 4-step + 后处理推理栈仍是近似加速方案。

最大误差约 `2.98e-6`，应称“数值近似一致”，不应称为 bitwise 完全一致。

---

### 2.4 当前默认稳定配置可能正在制造局部模糊

demo 配置中：

```python
reproject_every = 2
reproject_smooth = True
color_anchor = 1.0
```

但只要 `reproject_smooth=True`，VAE 往返实际会在每一帧执行，而不是每两帧执行。

当前每个生成帧大致包含：

```text
4 次去噪 DiT forward
1 次 cache extension DiT forward
1 次 reproject VAE decode
1 次 reproject VAE encode
1 次最终输出 VAE decode
```

也就是每帧约：

- 5 次 DiT forward；
- 2 次 VAE decode；
- 1 次 VAE encode。

当前：

```text
reproject_beta = 0.5
reproject_every = 2
```

换算后每帧约有 29.3% 的 latent 被拉向一次有损 VAE 重编码结果。对近景方块、细线、重复纹理和边缘结构，这可能持续削弱高频细节。

`color_anchor=1.0` 又会将每帧 RGB 的通道均值和标准差完全匹配到 reset 帧。它不能保持真实世界状态，却可能：

- 掩盖暗化；
- 压制真实亮度变化；
- 直接优化颜色统计类指标；
- 放大某些通道的异常值。

建议立即加入：

```python
img = torch.clamp(img, -1.0, 1.0)
```

并记录：

```text
clamp 前 img_min
clamp 前 img_max
超出 [-1,1] 的像素比例
```

**实现成本：1–2 行，约半小时。风险：低。**

---

## 三、问题 1：长帧崩坏在纯推理侧还有救吗？

### 3.1 总体判断

有救，但应把目标定义为：

> 延长 healthy horizon，降低白墙、停滞和身份漂移出现的概率。

目前不能将 60–70 帧视为硬上限，因为现有实验仅覆盖：

- 一个 open-field 起始场景；
- 一个 seed；
- 一个动作脚本；
- 一组强后处理配置；
- 一个内容敏感阈值。

### 3.2 优先级排序

| 方向 | 判断 | 实现成本 | 风险 | 优先级 |
|---|---|---:|---:|---:|
| 排查 VAE 回投和 color anchor | 最可能直接关联局部模糊，同时可提速 | 配置修改至半天 | 低 | P0 |
| 固定 context noise 后周期性 recache | 针对 stream 隐藏状态污染 | 约 50–100 行，1 天 | 中 | P0 |
| Epsilon Scaling 小范围 sweep | 已有代码，适合快速验证 | 0–10 行，半天实验 | 低 | P1 |
| 健康检测触发 rollback/resample | 不能提高模型本体，但适合短片交付 | 100–200 行，1–2 天 | 中 | P1 |
| Deep/Dynamic frame sink | 需要检索、对齐和 gate | 3–7 天以上 | 高 | P2 |
| 最终 latent 空间 FFT 高频衰减 | 很可能加重白墙和模糊 | 半天 | 高 | 不建议 |

---

### 3.3 性价比最高的结构性方案：周期性确定性 recache

当前 stream 模式保留的 K/V 含有被滑窗删除帧的间接影响。随着 rollout 增长，这些 K/V 会逐步演化成未经训练的隐藏递归状态。

建议加入：

```text
每 16 或 32 帧：
    对当前保留的 8 帧重新执行一次 _prefill()
```

但必须先修复实验混杂：每次 `_prefill()` 不能重新抽取不同的 context noise。

正确实现流程：

1. 每个生成 latent 写入窗口时，同时保存固定的 `_ctx_noise`；
2. `_extend_cache()` 和后续 `_prefill()` 都复用同一份 noise；
3. 滑窗时 latent、action 和 context noise 同步删除；
4. 比较：
   - 纯 stream；
   - 每 32 帧 recache；
   - 每 16 帧 recache；
   - 每帧 exact。

粗略估算：

- 每 32 帧 recache：约增加 5% DiT 工作量；
- 每 16 帧 recache：约增加 10%。

**实现成本：50–100 行，约 1 天。风险：中。**

如果 recache 显著延缓退化，则 stream 缓存污染是主要根因之一；如果基本无变化，则应将重点转向生成 latent、VAE 往返和基础模型能力。

---

### 3.4 Epsilon Scaling：值得做，但不要期待根治白墙

Epsilon Scaling 的优点：

- 无需训练；
- 几乎不增加计算；
- 当前代码已有基础实现；
- 适合做低成本 sweep。

但存在适配风险：

- Oasis 使用 v-prediction 后再转换为 ε；
- 只有 4 步 DPM-Solver++；
- 当前主要退化是局部纹理消失，而不是明显过锐化。

建议只测试：

```text
λ = 1.000
λ = 1.0025
λ = 1.005
λ = 1.010
```

不要一开始就测试 1.02。

重点观察：

- 局部低纹理区域面积；
- 近景方块边缘和纹理；
- action-conditioned optical flow；
- healthy horizon；
- 是否更快进入静止吸引子。

**实现成本：代码几乎已有，主要是半天实验。风险：低。预期收益：小到中等。**

---

### 3.5 Frame sink：简单版本是死路，复杂版本属于另一个项目

固定第 0 帧作为 sink 的问题：

- temporal attention 在同空间 patch 位置上进行；
- 当前 patch 的语义可能已与首帧完全不同；
- 永久保留首帧 K/V 不能产生世界坐标记忆；
- 反而会让同一位置的冲突内容长期竞争。

因此：

- **静态 frame-0 sink：建议停止。**
- **Deep/Dynamic sink：可以研究，但不是几行改动。**

真正可能有效的版本至少需要：

- 视觉相关性检索；
- RoPE 或时序位置重新对齐；
- 动态选择健康 keyframe；
- attention gate；
- 空间重叠验证；
- 重要性缓存压缩。

**实现成本：3–7 天以上，接近另起项目。风险：高。**

---

### 3.6 最终 latent 高频 FFT 衰减：当前证据下是反方向

当前现象为：

- 局部 Laplacian 方差下降；
- 大面积低纹理区域扩大；
- latent std 没有下降；
- 帧间变化逐渐减少。

这更像：

> 空间高频和结构细节正在丢失，视频也逐渐趋于停滞。

因此，对最终 latent 做空间低通或高频软衰减，大概率会继续削弱纹理。

建议只把 FFT 用作诊断：

```text
每帧空间频谱：
    低频、中频、高频能量比例

每个 patch 的时间频谱：
    时间低频和高频能量比例
```

重点验证：

- 空间高频是否持续下降；
- 时间高频是否异常增加；
- 白墙发生前频谱如何变化。

**结论：当前不建议实现最终 latent 空间高频衰减。**

---

### 3.7 更实用的纯推理补救：回滚和重采样

对于“生成几秒钟稳定短片”的交付目标，建议加入检查点和风险控制。

流程：

```text
每 4 或 8 帧保存：
    latents
    actions
    RNG state

若连续 2–3 帧出现：
    低纹理连通区域快速扩大
    commanded action 下 flow 明显衰减
    warp residual 上升
    feature diversity 下降

则：
    回滚至最近健康检查点
    更换 sample noise 重采样
    必要时临时改用 6 steps
    从多个候选中选择健康分数更高者
```

它不能改变模型本体能力，但可以避免某个随机分支进入不可逆白墙。

**实现成本：100–200 行，1–2 天。风险：中。**

---

## 四、问题 2：加速还有空间吗？

### 4.1 总体判断

还有约 **15%–35% 的工程空间**可能可挖，但这是估算，必须依赖 profiling 验证。再获得一次数量级加速基本不现实。

当前约 0.68–0.82 秒/生成帧，相当于约 1.2–1.5 fps，不应表述为实时视频生成，更准确的是“亚秒级交互步进”。

---

### 4.2 首先进行模块级 profiling

建议分别同步并计时：

```text
4 次 denoise forward 总耗时
cache extension 耗时
reproject VAE decode
reproject VAE encode
output decode
后处理
CPU copy / video write
```

建议：

- 使用 `time.perf_counter()`；
- 保留原始浮点值，不要在 `step()` 中提前 round；
- 丢弃前 5–10 帧 warm-up；
- 至少重复 3 次；
- 报告 p50、p95；
- 固定运行顺序，减少温度和 MPS 状态差异。

---

### 4.3 加速项排序

| 方案 | 可节省计算 | 成本 | 风险 | 判断 |
|---|---:|---:|---:|---|
| smooth 回投改为每 4/8 帧执行 | 大量 VAE encode/decode | 配置至半天 | 中 | 最先测试 |
| 回投帧复用已 decode 的图像 | 少一次 decode | 20–40 行，半天 | 中 | 值得 |
| turbo 隐藏帧跳过输出 decode | 每隐藏步少一次 decode | 10–20 行 | 低 | 值得 |
| 移除冗余 `torch.mps.synchronize()` | 减少 host barrier | 1 行实验 | 低 | 值得 |
| 4→3 denoise steps | 理论上最多省约 20% DiT | 半天到 1 天 | 高 | 必须严格验质 |
| cache-only 路径跳过 final layer | 很小 | 5–10 行 | 低 | 可做 |
| KV 环形缓冲减少 `cat` | 小 | 1 天 | 中 | profiling 证明后再做 |
| FORA 中间特征复用 | 可能较大 | 数天 | 高 | 当前不优先 |
| ctx 8→4 | 时间注意力部分略减 | 配置 | 高 | 基本不值得 |

#### 为什么 ctx 8→4 速度收益有限

缓存后每个 denoise step 只处理当前帧。主要计算量来自：

- QKV 和 output projection；
- 空间 attention；
- MLP；
- AdaLN 和条件分支。

减少 temporal key 数量只减少小部分 QK/AV 计算，不能减少大部分 projection 和 MLP。

---

### 4.4 3-step 采样可以试，但必须看长时指标

建议比较：

```text
DPM++ 2M 4-step
DPM++ 2M 3-step
UniPC 4-step
UniPC 3-step
```

必须固定：

- prompt；
- seed；
- sample noise；
- context noise；
- action script；
- 后处理配置。

不能只比较单帧质量，应比较：

- 100 帧 healthy horizon；
- 白墙发生时间；
- action-flow response；
- warp residual；
- 局部纹理面积；
- 速度—稳定性 Pareto 曲线。

**实现成本：半天到 1 天。风险：高。**

---

### 4.5 FORA 当前性价比不高

FORA 依赖相邻 denoising timestep 间的特征冗余。当前只有 4 个去噪步，步间跨度很大，可复用冗余有限。

此外，错误的特征复用会被写入下一帧上下文，可能放大长期漂移。

因此：

> 在完成 VAE profiling、周期性回投实验和 3-step 对照前，不建议投入 FORA。

---

## 五、问题 3：raw K/V 记忆是否应放弃？

### 5.1 结论

产品路线中应放弃：

> 未经空间对齐，直接将历史 raw K/V 拼入逐位置 temporal attention。

但现有实验还不能严格证明所有 K/V 记忆都不可行，因为当前实现本身还有多项确定缺陷。

---

### 5.2 当前实现中的四个确定问题

#### 问题一：历史 K/V 被当前 live cache 污染

`update_cache=False` 只是不写入 cache，并没有阻止 block 读取已有 cache。

因此 memory 帧在深层 block 中已经受到当前时间线影响，不再是独立历史表示。

#### 问题二：历史 action 被替换为 zero action

K/V 表示依赖 timestep 和 action embedding。用 zero action 重算历史帧会改变其条件语义。

#### 问题三：frame 与 pose 有一帧错位

当前顺序是：

```text
先以旧 pose 写入 memory
再根据当前生成帧更新视觉 pose
```

因此图像和 pose 至少错位一帧。

#### 问题四：`mem_lock` 实际没有实现

当前逻辑更接近：

> 只要仍落在阈值范围内，就继续复用 memory。

而不是固定锁定 8 帧。

另外：

- `_mem_lock_kv` 没有实际使用；
- 推荐 gain 与默认 gain 不一致；
- `_mem_ramp=[1.0]` 等于没有渐入。

因此更准确的结论是：

> 当前 raw K/V memory 在结构和实现上都不可靠，默认关闭是正确的；但该实验不能用于否定所有经过检索、对齐和 gate 的历史记忆方案。

---

### 5.3 不训练条件下可行的替代：aligned keyframe context replay

建议替代流程：

```text
1. 保存历史 RGB、latent、action 和视觉描述符
2. 当前帧与历史 keyframe 做视觉检索
3. 使用 ORB / patch descriptor / flow 做几何验证
4. 仅在高重叠、高置信度的近似重访中触发
5. 将历史 RGB 或 latent warp 到当前视角
6. 对遮挡和低置信区域生成 mask
7. 用对齐后的 latent 替换一个旧 context slot，或做小权重融合
8. 对新窗口执行一次 exact prefill
```

优点：

- 对齐发生在空间域；
- 继续使用模型原生 context；
- 不需要训练新 memory 模块；
- 可以使用现有 VAE 和 DiT。

适用范围：

- 小视角变化；
- 高重叠重访；
- 纯旋转；
- 近似平面区域；
- 可通过 RANSAC 验证的场景。

不适合：

- 大幅平移；
- 强视差；
- 大范围遮挡；
- 长时间后已经严重幻觉化的场景。

**完整实现成本：3–7 天，属于另起一个小项目。风险：高。**

最小半天版本可以先做：

```text
ORB + RANSAC homography
inlier ratio 和覆盖率阈值
纯 yaw 动作
warp 历史 RGB
encode 后替换一个 context frame
exact prefill
```

如果纯 yaw 场景都不能稳定提升，就不应继续扩展。

---

## 六、问题 4：没有游戏真值 pose 时如何评测？

不建议再寻找一个总分，应至少拆成四类指标。

### 6.1 局部时序一致性

计算前后向光流：

```text
F_t→t+1
F_t+1→t
```

使用 forward-backward consistency 生成有效像素 mask，然后将 `frame_t` warp 到 `frame_t+1`。

在有效区域计算：

- L1；
- SSIM；
- LPIPS；
- DINO feature residual。

建议报告：

- warp residual p50；
- warp residual p95；
- 连续恶化斜率；
- residual heatmap；
- 有效像素覆盖率。

SLAM 或视觉里程计可作为辅助诊断，但不能把估计 pose 当真值。SLAM 失败率本身也可以作为一个结构稳定性信号。

---

### 6.2 动作服从与运动衰减

利用已有 action 作为弱监督。

例如：

```text
yaw > 0：
    median flow_x 应符合预期方向

pitch > 0：
    median flow_y 应符合预期方向

forward：
    边缘扩张流和视差应增强

zero action：
    全局运动应显著减小
```

统计：

- flow sign accuracy；
- action-to-flow gain；
- 动作到视觉响应的滞后；
- 持续同一 action 下 flow magnitude 衰减率；
- 进入静止吸引子的时间。

当前 demo 后期 `dframe` 持续下降，在持续运动指令下未必是好现象，可能意味着运动停滞。

---

### 6.3 长程身份和重访一致性

不要假定固定动作幅度等于固定角度。

推荐动作反转协议：

```text
左转 N 帧
停止
右转 N 帧
```

然后：

1. 在返回段中检索与初始视角最相似的帧；
2. 使用 ORB、DINO patch 或 point tracking 做对应；
3. 使用 RANSAC 过滤；
4. 在有效匹配区域计算 feature drift；
5. 统计 cycle error 和覆盖率。

推荐指标：

```text
return retrieval similarity
RANSAC inlier ratio
matched area coverage
track survival@16/32/64
cycle consistency error
```

这比直接计算首尾 SSIM 更可信。

---

### 6.4 白墙与结构退化指标

替换当前最糊 2×2 区域阈值。

先 mask：

- HUD；
- 准星；
- 固定 UI；
- 纯天空和纯水面等天然低纹理区域。

再对 16×16 或 32×32 patch 计算：

- Laplacian variance；
- gradient entropy；
- edge density；
- spatial spectral entropy；
- DINO patch feature diversity；
- 最大低纹理连通区域。

报告：

- local sharpness 的 p10、p25 和 median；
- 低纹理 patch 面积比例；
- 最大低纹理连通区域；
- 低纹理面积增长速度；
- 空间高频能量变化；
- feature covariance 的有效秩。

目标是识别：

> 原本有结构的区域是否逐步变成低信息大块。

而不是惩罚天然平滑区域。

---

### 6.5 推荐主指标：Healthy Horizon Survival

定义 unhealthy 状态：

```text
连续 3 帧满足以下任意两项：
    低纹理面积超过阈值
    action-flow response 失效
    warp residual 超阈值
    track survival 低于阈值
    feature diversity 明显下降
```

对多 prompt、多 seed 报告：

```text
P10 healthy horizon
P50 healthy horizon
P90 healthy horizon
100 帧成功率
速度—稳定性 Pareto 曲线
```

这比“第 68 帧第一次触发单个 Laplacian 阈值”更可靠。

---

## 七、建议的最小实验计划

### 7.1 场景

使用 4 种起始场景：

1. 开阔水岸；
2. 近景树或墙；
3. 室内或狭窄空间；
4. 高纹理、多物体区域。

每个场景至少 3 个 seed，每个 rollout 100 帧。

### 7.2 动作脚本

```text
静止
小幅左右转并反转
持续前进接近大物体
混合探索
```

### 7.3 顺序筛选

| 阶段 | 配置 | 目的 |
|---|---|---|
| B0 | 当前配置 | 基线 |
| B1 | smooth reproject off，color anchor 0 | 判断每帧 VAE 往返是否制造模糊 |
| B2 | periodic reproject N=4，color anchor 0 | 判断低频回投是否足够 |
| B3 | periodic N=4，anchor=0.25，clamp | 测试温和颜色约束 |
| B4 | 固定 context noise + recache K=32 | 判断 stream 污染 |
| B5 | recache K=16 | 测稳定性与速度折中 |
| B6 | 最优配置 + ε scale sweep | 验证 Epsilon Scaling |
| B7 | 最优配置 + rollback/resample | 测交付成功率 |

---

## 八、明确的死路与建议保留方向

### 8.1 建议停止

- 固定第 0 帧的简单 raw K/V frame sink；
- 未对齐的历史 raw K/V 注入；
- 使用最终 latent 空间低通解决白墙；
- 为加速直接把 ctx 8 降到 4；
- 在 4-step 条件下优先投入 FORA；
- 把约 0.7 秒/帧表述为实时视频；
- 将 67 帧表述为纯推理侧硬上限。

### 8.2 建议优先保留

- context noise，但要固定每帧 noise；
- 周期性 exact recache；
- 降低 VAE 回投频率；
- 将 color anchor 降至 0.1–0.3；
- color anchor 后 clamp；
- Epsilon Scaling 小范围 sweep；
- 风险检测、回滚和候选重采样；
- 仅在高置信度重访中使用 aligned keyframe context replay。

---

## 九、文件与复现问题

当前包可进行静态审阅，但不完全独立可运行。

### 9.1 缺失 prompt 图像

缺少：

```text
sample_data/seed_open_field.png
```

因此 demo 的真实起始 prompt 未包含在审查包中。

### 9.2 缺失模块

`utils.py` 无条件导入：

```python
video_io
```

但包中没有 `video_io.py`，即使只使用图片 prompt，也可能在 import 阶段失败。

### 9.3 缺少依赖锁定

缺少：

- `requirements.txt`
- `pyproject.toml`
- lock 文件
- Python、PyTorch、macOS 和 MPS 环境记录

### 9.4 权重加载仍不够严格

当前使用：

```python
model.load_state_dict(sd, strict=False)
```

仅在零 key 匹配时硬失败。

建议默认：

```text
任何 real_missing 或 unexpected_keys 都抛出异常
```

并只在调试时显式允许：

```python
allow_partial=True
```

---

## 十、最终优先顺序

建议按以下顺序推进：

1. 加入模块级 profiling；
2. 修正测速方法；
3. 拆分测试 smooth VAE 回投与 `color_anchor=1.0`；
4. 在 color anchor 后增加 `[-1,1]` clamp 和越界统计；
5. 保存固定的 per-frame context noise；
6. 实现每 16/32 帧确定性 recache；
7. 再测试 Epsilon Scaling；
8. 加入 action-flow、warp residual、local flat-area 和 healthy-horizon 指标；
9. 为短片交付加入 rollback/resample；
10. 最后再考虑 aligned keyframe replay 或 dynamic sink。

---

## 总结

当前版本尚不能证明已经撞到 60–70 帧的纯推理硬上限。

最需要先隔离的变量是：

1. 每帧 VAE decode→encode 回投；
2. `color_anchor=1.0`；
3. stream K/V 的长期污染；
4. 单场景、单 seed 和单阈值造成的实验偏差。

从投入产出比看，近期最值得做的是：

> **降低 VAE 回投频率、固定 context noise、周期性 recache、小范围 Epsilon Scaling、增加健康检测与回滚。**

raw K/V 未对齐注入、固定首帧 sink 和最终 latent 空间高频衰减，则应停止或显著降级优先级。
