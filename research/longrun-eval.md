# 长时序视频生成时序稳定性评测协议 — 调研报告

> 面向:Oasis 500M 本地自回归 rollout 评测脚本(16GB M2 Pro / MPS / 纯 PyTorch,失败模式=过锐化累积+结构漂移)
> 方法:直接抓取 12+ 篇一手论文全文/项目页/官方仓库验证,关键论断均给出处。

---

## 1. 标准时序指标(哪些无 GT 可算)

### 1.1 VBench 系(全部无参考,只需生成视频本身)
出处:VBench, CVPR 2024, arXiv:2311.17982(公式引自 ar5iv 全文);代码 github.com/Vchitect/VBench

| 指标 | 精确定义 | 无 GT 可算 |
|---|---|---|
| **Subject Consistency** | DINO 特征,`S = 1/(T-1) Σ ½(⟨d₁·dₜ⟩+⟨dₜ₋₁·dₜ⟩)` —— 对首帧相似度 + 相邻帧相似度各占一半 | ✅ |
| **Background Consistency** | CLIP image 特征,同一公式 `½(⟨c₁·cₜ⟩+⟨cₜ₋₁·cₜ⟩)` | ✅ |
| **Temporal Flickering** | 相邻帧像素 MAE,归一化 `(255-MAE)/255`;**注意:VBench 只对静态视频算此项**,自由 rollout 有相机运动时会把运动误判为闪烁 | ✅(但需静态片段) |
| **Motion Smoothness** | 丢弃奇数帧 → AMT 帧插值模型重建 → 与原帧 MAE;衡量运动是否符合插值先验 | ✅ |
| **Imaging Quality** | MUSIQ(SPAQ 训练)逐帧打分取均值 | ✅ |
| **Aesthetic Quality** | LAION aesthetic predictor,0-10 线性归一 | ✅ |

**VBench-Long**(`vbench2_beta_long/`):PySceneDetect 切片 + **slow-fast 双分支**——slow 分支在片内逐帧算标准 VBench;fast 分支抽每片首帧,用 **DINOv2 / DreamSim** 高层特征算跨片长程一致性。这个「远帧高层特征相似度」正是 drift 曲线的标准做法。

### 1.2 FVD 及其长程变体 —— 不推荐做主指标
- FVD 有严重内容偏置:对时间破坏不敏感、可用无运动视频刷分;根因是 I3D 有监督特征;建议换自监督视频特征(VideoMAE-v2)。出处:*On the Content Bias in Fréchet Video Distance*, CVPR 2024, arXiv:2404.12391。
- 且 FVD 需要几十条真实视频建统计 + I3D 前向,本机成本高、单视频无意义。长程用法只有「滑窗分段 FVD 曲线」,但同样受上述偏置影响。**结论:本地脚本跳过 FVD。**

### 1.3 长视频专用无参考指标(StreamingT2V, arXiv:2403.14773)
- **MAWE**(Motion-Aware Warp Error):光流 warp error 与运动幅度联合,防止「静态视频刷低 warp error」——比裸 warp error 更适合自由 rollout(rollout 崩溃常伴随画面冻结或爆炸,两端都要罚)。
- **SCuts**:PySceneDetect AdaptiveDetector 数场景切变次数——对「结构突变/失控」是极便宜的哨兵指标。
- 两者均无参考。EvalCrafter(arXiv:2310.11440)的 warp error / CLIP-Temp 属同类。

### 1.4 Drift 曲线(对首帧/参考帧偏离)
- 标准做法即 VBench 公式里的 `⟨d₁·dₜ⟩` 项单独拉出来画曲线:**DINO/DINOv2 或 DreamSim 特征对首帧的距离随 t 的曲线**(VBench-Long fast 分支同款)。无 GT 可算;有 teacher-forcing GT 时可换 LPIPS(t)。
- Self Forcing(arXiv:2506.08009)确认了你的失败模式是社区公认现象:自回归扩散误差累积表现为 **"progressive over-saturation or over-sharpening"**(原文,评 CausVid),其评测=VBench + 分时段质量对比 + 人评。你的 Laplacian 清晰度比值曲线本质上就是该现象的直接仪表,应保留。

---

## 2. 世界模型特有评测

### 2.1 动作一致性
- **MineWorld**(arXiv:2504.08388):用 **VPT IDM**(Baker et al. 2022,按键 90.6% 准确率)从生成视频反推动作,与输入动作比:7 组互斥离散动作(前后/左右/疾跑潜行/use/attack/jump/drop)报 **macro P/R/F1**;相机运动离散成 X/Y 各 11 bins 报 **L1**。F1 与人评可控性相关 r=0.56 (p=0.01)。**注意:VPT IDM ≈ 0.5B 参数,M2 Pro 上能跑但属于「离线重指标」,不是秒级。**
- **Matrix-Game / GameWorld Score**(arXiv:2506.18701):同样用 IDM 做 Keyboard Accuracy + Mouse 回归(R²=0.97),另加 MUSIQ/LAION/CLIP 相邻帧相似度/AMT 插值误差——基本是 VBench 组件 + IDM 的 Minecraft 定制版。
- **Genie ΔPSNR**(arXiv:2402.15391):`Δₜ = PSNR(xₜ, x̂ₜ|真动作) − PSNR(xₜ, x̂ₜ|随机动作)`,衡量动作是否真的驱动生成——**正好可以做你「FiLM 全零、dynamics 疑似没用动作训练」的行为实验**:若 Oasis 换随机动作后 ΔPSNR≈0,即证实动作条件无效。需要 GT 帧(teacher-forcing 短程即可),成本=多跑一次 rollout。
- **轻量替代(无 IDM)**:输入相机 yaw/pitch 动作 vs 全局光流方向的相关。更便宜的做法:相邻帧 FFT 相位相关估全局平移(纯 numpy,~ms 级),与相机动作序列做 Pearson/符号相关。

### 2.2 重访一致性(WorldMem, arXiv:2504.12369)
- 指标就是普通 **PSNR / LPIPS / rFID**,特殊的是**协议**:脚本化动作「左转再右转/前进再后退」,把回到同一位姿的帧与(a)此前生成的同位姿帧或(b)模拟器 GT 帧对比;beyond-context 版本:ctx=8 生成 100 帧、600 帧 memory bank 后算后续 100 帧重建误差;RealEstate 上做 360° 全旋回原位,比较首帧 vs 终帧。
- 你的引擎可直接复刻低配版:**yaw +Δ×N 帧再 −Δ×N 帧,LPIPS/DreamSim(frame₀, frame₂N)**。注意 Oasis 无记忆机制,ctx=8 之外必然遗忘——此指标用于量化遗忘速度,而非期望通过。
- **GameWorld Score 的 Scenario Consistency** 是更宽容的版本:8 种对称相机运动,配对帧 MSE、容忍 4 像素平移。

### 2.3 几何一致性
- WorldScore(arXiv:2504.00983):**3D consistency = DROID-SLAM 稠密重建后 co-visible 像素重投影误差**;photometric consistency = 双向光流 warp 的 AEPE。GameWorld Score 的 Object Consistency 同样用 DROID-SLAM。**DROID-SLAM 在 MPS 上不现实(CUDA 定制算子),本地放弃,用光流 warp error 做穷人版几何一致性。**

---

## 3. 无参考画质与「过锐化」敏感指标

- **NIQE/BRISQUE 均基于自然场景统计(NSS)**;游戏渲染内容「统计上不同于自然视频、缺细节、多平滑区域」,绝对分不可信——出处:GAMIVAL(arXiv:2305.02422, IEEE SPL 2023)。**但作为同域相对量(rollout 第 t 帧 vs 前 10 帧基线的 ΔNIQE 曲线)仍有效**,因为 NIQE 恰好对高频噪点/非自然锐化的统计偏离敏感。pyiqa(github.com/chaofengc/IQA-PyTorch)有全套实现,NIQE/BRISQUE 可 CPU 跑。
- **CLIP-IQA**:prompt 式(“sharp/blurry”“noisy/clean”),泛化到游戏画面比 NSS 系稳,WorldScore 的 subjective quality 就用 CLIP-IQA+ + CLIP Aesthetic 集成。单帧一次 CLIP 前向,MPS 秒级。
- **对过锐化累积最敏感、也最便宜的**其实是你已在用的一类:
 1. **Laplacian 方差比值曲线**(生成帧/真实帧参考基线)——直接命中失败模式;
 2. **FFT 高频能量占比**(>某半径的谱能量 / 总能量)随 t 的曲线——对「滚成高频噪点」比 Laplacian 更早预警,纯 numpy;
 3. MUSIQ 名义上覆盖 noise/blur/over-exposure(VBench/GameWorld 都用它),可做交叉验证但非必需。

---

## 4. 现成 Minecraft/游戏基准 & 轻量性

| 基准 | 核心指标 | 本地(M2 Pro)可行性 |
|---|---|---|
| MineWorld (arXiv:2504.08388) | IDM F1 + 相机 L1;FVD/PSNR/LPIPS/SSIM | IDM 可跑但重(0.5B);FVD 放弃 |
| GameWorld Score / Matrix-Game (arXiv:2506.18701) | MUSIQ、LAION、CLIP 相邻帧、AMT 插值、IDM 键鼠、DROID-SLAM、对称运动 MSE | 除 DROID-SLAM 外全部可行;**对称运动 MSE 零依赖、最轻** |
| WorldScore (arXiv:2504.00983) | DROID-SLAM 3D 一致性、光流 AEPE、Gram 风格一致性、CLIP-IQA+ | 光流 warp、Gram、CLIP-IQA 可行 |
| WorldMem (arXiv:2504.12369) | 重访 PSNR/LPIPS/rFID + 脚本化动作协议 | 协议直接复刻,LPIPS 轻 |
| VBench-Long | DINOv2/DreamSim 跨片一致性 + 片内 VBench | 全部可行 |
| Genie (arXiv:2402.15391) | ΔPSNR 可控性 | 免费(只需两次 rollout) |

---

## 5. 本地评测脚本最小指标集建议

按「一次 200 帧 rollout(256×256 级)在 M2 Pro 上的增量成本」标注。分三层:

**T0 逐帧在线(纯 numpy/torch,<1ms/帧,可嵌进生成循环)**
1. **Laplacian 清晰度比值曲线** `lapvar(xₜ)/lapvar(真实基线)` —— 主失败模式直接仪表(你已有,保留为第一公民)
2. **FFT 高频能量占比曲线** —— 噪点累积早期预警,比 Laplacian 提前报警
3. **相邻帧像素 MAE(flicker 原始量)** + 其突变检测(穷人版 SCuts;PySceneDetect 亦可,CPU 全程 <1s)
4. **相位相关全局平移 vs 相机动作的相关系数** —— 零模型动作一致性哨兵

**T1 离线批处理(需小模型,MPS 上 200 帧共 5–30s)**
5. **DINO(v2)-S 首帧漂移曲线 + 相邻帧相似度**(= VBench subject consistency 拆开画曲线;高层结构漂移主指标,对锐化噪声鲁棒)——ViT-S 每帧 ~10ms
6. **CLIP-IQA(“noisy/clean”“sharp/blurry” 双 prompt)曲线** —— 无参考画质,游戏画面比 NIQE 可信;每帧一次 CLIP 前向
7. **重访一致性**:脚本动作 yaw+Δ×N / yaw−Δ×N,`LPIPS(f₀, f₂N)`(WorldMem 低配版;LPIPS-Alex 每对 ~20ms)+ GameWorld 式对称运动 MSE(免模型,T0 成本)
8. **ΔPSNR 可控性**(Genie):同 ctx 下真动作 vs 随机动作两次短 rollout 对 GT 的 PSNR 差 —— 验证 FiLM/动作条件是否真的活着,成本=一次额外 rollout

**T2 可选重炮(一夜级/按需)**
9. **RAFT-small 光流 warp error + MAWE** —— 更严格的时序一致性/穷人版几何一致性(~100ms/帧对,200 帧约 3–5min)
10. **VPT IDM 动作 F1**(MineWorld 协议)—— 0.5B 模型,离线数分钟~数十分钟;做里程碑评测用,不进日常循环

**明确不做**:FVD(内容偏置 + 需真实分布统计,arXiv:2404.2391)、DROID-SLAM 3D 一致性(CUDA 依赖)、NIQE/BRISQUE 绝对分(NSS 对游戏画面失效,arXiv:2305.02422;若用只用 ΔNIQE 相对曲线)。

**报告形态建议**:所有 T0/T1 指标都输出「随 t 的曲线 + 越过基线 ±2σ 的首帧号」,而非单一均值——你的问题本质是漂移动力学,拐点帧号(如「第 34 帧 DINO 漂移越界」)比全程均值对比方案 A/B 灵敏得多。

**关键出处汇总**:VBench arXiv:2311.17982;VBench-Long(Vchitect/VBench `vbench2_beta_long`);FVD 偏置 arXiv:2404.12391;StreamingT2V MAWE/SCuts arXiv:2403.14773;EvalCrafter arXiv:2310.11440;WorldMem arXiv:2504.12369;MineWorld arXiv:2504.08388;WorldScore arXiv:2504.00983;Matrix-Game/GameWorld arXiv:2506.18701;Genie ΔPSNR arXiv:2402.15391;Self Forcing(过锐化=公认误差累积形态)arXiv:2506.08009;GAMIVAL(NSS 指标对游戏失效)arXiv:2305.02422;Diffusion Forcing(超训练视野 rollout 稳定)arXiv:2407.01392;pyiqa github.com/chaofengc/IQA-PyTorch;Oasis dynamic noising 官方说明 oasis-model.github.io。