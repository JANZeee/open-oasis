# Stage 7A–7B：动态局部 Oracle 与因果历史蒸馏工作日志

日期：2026-07-29

## 1. 本轮问题

Stage 6C 已证明 State Spine 的空间蓝图不是无效信号，但稳定单帧小头仍无法自然重建被删除方块后的背景。本轮只回答两个问题：

1. 冻结 OASIS 在动态相机位置上，是否存在可用且局部的 destroyed teacher 方向？
2. 只使用运行时可获得的上一时刻信息，轻量 Visual Coupler 能否把这种动态方向学出来，并改善未见时间步？

本轮不访问 Dev/Test，不改 OASIS、VAE 或 v7 Visual Coupler，不扩展工程框架。

## 2. Stage 7A：动态局部 teacher/oracle audit

### 2.1 设计

- 数据：Train-only temporal cache，6 个场景、左右两个方向、4 个时间点，共 48 对。
- 对照：Sparse 与 destroyed-prompt frozen OASIS teacher 使用相同噪声。
- 候选：仅在 State Spine hard support 内注入 teacher delta，幅度上限 2.5。
- 评价：逐帧 ROI、边界、mask 外影响，以及相邻时刻变化匹配。
- 不训练任何参数。

### 2.2 首次结果

状态：`PASS_V8_STAGE7A_DYNAMIC_TEACHER_ORACLE_AUDIT`

- 逐帧通过：47/48；
- wall 通过：16/16；
- 相邻变化改善：36/36；
- 宏平均变化匹配改善：83.63%。

唯一未通过的是 `v7_t05_left_tick268`，原因是 teacher 与 Sparse 的 mask 外 MAE 为 2.174，高于预注册上限 2.0；局部候选本身的 ROI、边界和局部性并未失效。

### 2.3 发现的协议问题

首次 Stage 7A 为每个 pair 使用不同随机种子，因此逐帧 oracle 结论有效，但相邻帧变化指标混入了独立采样噪声，不能解释成真实因果历史。发现后没有直接进入训练，而是先补做 sequence-coherent confirmation。

## 3. Stage 7A2：共享序列种子的确认

### 3.1 修正

同一 `scene × direction` 的四个时间点共享随机种子；12 条序列各自独立。其余输入、teacher、局部约束和阈值保持不变。

### 3.2 结果

状态：`PASS_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION`

- 逐帧通过：47/48；
- wall 通过：16/16；
- 相邻变化改善：36/36；
- 宏平均变化匹配改善：83.57%；
- 改善分位数：p05 73.33%、中位数 84.30%、p95 90.92%；
- 四条 wall 序列平均改善：88.20%–90.14%。

这确认了动态局部 teacher 目标确实存在，而且不是逐帧随机种子巧合。但这些帧仍是共享噪声下分别重置 prompt 的冻结 OASIS 样本，不是自由运行的连续 rollout，因此结论严格限定为动态位置的局部 oracle 可行性。

## 4. Stage 7B：因果历史蒸馏

### 4.1 单一算法变量

比较两个完全同容量、同初始化、同预算模型：

- `history-zero control`：历史通道恒为零；
- `causal history`：输入上一时刻与当前 Sparse latent 的局部差分。

共同输入为当前 Sparse latent、hard support 和 8 通道 State Spine 空间蓝图。历史只来自过去，不使用未来帧、destroyed RGB、reference bank 或 teacher latent 作为推理输入。

训练只用 tick 268→270 的 12 对；固定 384 updates。评价使用未参与训练的 tick 270→272 与 272→274，共 24 对，并额外评价 12 条 tick 272→274 变化。

### 4.2 模型边界

- Stage 7B head：13,329 参数；
- 冻结 v7 Visual Coupler：237,378 参数；
- 合计：250,707 参数，低于 100 万；
- OASIS、VAE、v7 参数全部冻结；
- 零 gate、零 support、零 geometry 中性均通过；
- Dev/Test 均未访问。

### 4.3 执行备注

首次正式运行在报告阶段因漏导入 `stage5f` 触发 `NameError`，训练未形成结果目录。仅补齐缺失 import 后，用完全相同配置重跑；训练数值逐步复现，没有改变算法或预算。

### 4.4 结果

状态：`NO_GO_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION`

训练拟合：

| 条件 | 初始 delta MSE | 最终 delta MSE | 降幅 |
|---|---:|---:|---:|
| history-zero control | 0.05815 | 0.00424 | 92.70% |
| causal history | 0.05815 | 0.00337 | 94.20% |

未见时间步评价：

| 指标 | history-zero | causal history | causal 相对 control |
|---|---:|---:|---:|
| 全部 ROI 改善 | +8.97% | +3.73% | -5.24 pp |
| 全部 boundary 改善 | -86.36% | -117.15% | -30.79 pp |
| wall ROI 改善 | -23.05% | -21.41% | +1.64 pp |
| wall boundary 改善 | -110.45% | -125.08% | -14.63 pp |

- causal 完整通过：0/24；
- causal boundary pairwise wins：9/24；
- held transition 宏平均改善：-16.82%；
- 仅 2/12 条 held transition 优于 control；
- 四条 wall transition 只有 1 条为正；
- 所有 attribution gate 均未通过。

按时间点拆分也没有出现“仅某个 tick 被平均值掩盖”的情况：causal 在 tick272 和 tick274 均为 0 对通过，并且 boundary 与 delta-MSE 明显恶化。

## 5. 视觉诊断

Stage 7B RGB contact 中，history-zero 已在 wall 局部产生不自然修补；causal history 进一步出现大色块、空洞和边界破坏。局部 oracle 同位置仍能接近 frozen teacher。因此失败不是指标过严或 teacher 不存在，而是当前可学习表示没有把 teacher 方向稳定映射到未见相机阶段。

## 6. 失败原因判断

当前证据最支持以下解释：

1. **历史未对齐。** `Sparse_prev - Sparse_current` 同时包含视角变化、OASIS latent phase 和目标状态变化，不是对象坐标系中的稳定运动信息。
2. **不是连续 rollout。** Stage 7A2 采用共享噪声的独立重置样本，适合控制比较，但不能替代真实连续上下文。
3. **训练相位太窄。** 只在 268→270 训练，随后在更晚相机阶段评价，模型明显记住了训练相位。
4. **缺少对应关系。** 当前卷积头把历史当普通通道，没有用 State Spine 投影把上一时刻对象局部搬运到当前视角。
5. **不只是历史通道有害。** 同容量 history-zero control 也未通过，说明动态训练覆盖与基础头的跨时间泛化本身就不足。

## 7. 严格决策

- Stage 7A/7A2：`PASS`，证明动态相机位置存在局部、受限、视觉有效的 teacher/oracle 方向。
- Stage 7B：`NO_GO`，不保存 checkpoint，不声称学得短时序稳定性。
- 停止继续调整 history loss、卷积核、权重或阈值；这类微调没有机制依据。
- 不进入 Dev/Test，也不把当前失败模型接入最终闭环。

若继续，下一步应先做**无训练的 Stage 8A 投影对齐历史可行性审计**：利用 State Spine 的上一/当前相机和对象投影，把上一时刻 residual/support 变换到当前对象坐标，再检查它是否比 raw latent difference 更接近当前 teacher delta。只有该对应关系在 Train 内成立，才值得训练新的历史 Visual Coupler。

若投影对齐仍失败，则应停止架构调参，转向采集真实连续 OASIS rollout 和更多相机相位数据。

## 8. 产物

- Stage 7A 协议：`research/VISUAL_COUPLER_V8_STAGE7A_DYNAMIC_TEACHER_ORACLE_AUDIT_2026-07-29.md`
- Stage 7A 报告：`outputs/visual_coupler_v8_stage7a_dynamic_teacher_oracle_audit/report.json`
- Stage 7A2 协议：`research/VISUAL_COUPLER_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION_2026-07-29.md`
- Stage 7A2 报告：`outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation/report.json`
- Stage 7A2 视频：`outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation/dynamic_oracle_wall_sequences.mp4`
- Stage 7B 协议：`research/VISUAL_COUPLER_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION_2026-07-29.md`
- Stage 7B 报告：`outputs/visual_coupler_v8_stage7b_causal_history_distillation/report.json`
- Stage 7B 对比图：`outputs/visual_coupler_v8_stage7b_causal_history_distillation/causal_history_wall_comparison.png`
- Stage 7B 对比视频：`outputs/visual_coupler_v8_stage7b_causal_history_distillation/causal_history_wall_comparison.mp4`

Stage 7B 视频为正式 contact sheet 的机械拆帧展示，不参与算法评价。

## 9. 本轮可安全结论

> 在 Train-only 动态相机位置上，局部受限的 frozen-OASIS teacher delta 能稳定改善 destroyed 背景及其相邻变化；但未经投影对齐的上一帧 Sparse latent 差分不能被当前轻量卷积头可靠蒸馏到未见时间步。下一步瓶颈是对象坐标对应与连续轨迹数据，而不是继续增加局部 loss 权重。
