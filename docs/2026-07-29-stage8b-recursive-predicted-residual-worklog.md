# Stage 8B：递归预测 residual 投影搬运工作日志

日期：2026-07-29

## 1. 目的

Stage 8A 证明 State Spine 投影能够正确搬运上一时刻 **oracle teacher correction**。Stage 8B 移除这一不可部署输入，严格检验：

> 当历史只能来自模型自己上一帧预测的 residual 时，State Spine 对齐递归是否优于把预测留在旧图像坐标？

## 2. 预注册实验

- 12 条 Train-only 序列：6 场景 × 左右轨迹；
- 训练 ticks：268、270、272；
- held temporal tick：274，仅用于最终评价；
- 两个同容量、同初始化、同预算条件：
  1. raw previous predicted residual；
  2. State Spine-aligned previous predicted residual；
- tick268 history 严格为零；以后 history 只来自同一模型上一 tick 的预测，并在复用前 detach；
- 384 updates，Adam，lr 0.02；
- 不使用 previous teacher delta、target RGB、future frame、reference bank 或 optical flow 作为输入；
- OASIS、VAE、v7 Visual Coupler 冻结；Dev/Test 封存。

每个候选 head 为 13,329 参数；与冻结 v7 合计 250,707 参数。

## 3. Smoke test

正式训练前确认：

- 12 条序列、48 个时刻及几何投影完整；
- 两模型 initial state 和 parameter count 相同；
- initial loss 逐位相同；
- tick268 history 为零；
- 一次更新后后续 history 非零；
- 零 gate、零 support、零 geometry 中性全部通过。

## 4. 正式结果

状态：`NO_GO_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL`

### 4.1 训练拟合

| 条件 | 初始 MSE | 最终 MSE | 降幅 |
|---|---:|---:|---:|
| raw recursive | 0.06278 | 0.00857 | 86.35% |
| State Spine aligned recursive | 0.06278 | 0.00850 | 86.46% |

aligned 仅在训练 MSE 上略好 0.11 个百分点，没有形成实质优势。

### 4.2 训练内最后时刻 tick272

| 指标 | raw | aligned |
|---|---:|---:|
| 完整 pair pass | 0/12 | 1/12 |
| delta MSE 改善 | 85.06% | 85.68% |
| ROI 改善 | 58.93% | 59.73% |
| boundary 改善 | -4.42% | -2.87% |

即使 latent correction 在训练时刻拟合良好，VAE 解码后的边界仍未学好。这说明直接 latent-MSE 与真正的 RGB 自然补全边界之间存在明显错位。

### 4.3 Held tick274

| 指标 | raw | aligned | aligned 相对 raw |
|---|---:|---:|---:|
| 完整 pair pass | 0/12 | 0/12 | 无改善 |
| delta MSE 改善 | 26.08% | 23.88% | -2.20 pp |
| ROI 改善 | 34.86% | 35.66% | +0.80 pp |
| boundary 改善 | -36.27% | -41.84% | -5.57 pp |
| wall boundary 改善 | -62.25% | -69.60% | -7.35 pp |

- boundary wins：5/12，未达到 8/12；
- delta-MSE wins：4/12，未达到 8/12；
- tick272→274 change matching：宏平均 -0.92%；
- 只有 5/12 transitions 改善；
- 四条 wall transitions 中只有 2 条改善；
- 所有关键 attribution gate 均失败；
- 没有保存 checkpoint。

### 4.4 递归历史有效性

历史并非被模型完全忽略：

- raw history RMS：tick270 0.1176、tick272 0.0999、tick274 0.0928；
- aligned history RMS：tick270 0.0960、tick272 0.0794、tick274 0.0828。

因此失败不是 history 恒零或接线错误，而是预测 residual 的内容和解码边界质量不足以支撑稳定递归。

## 5. 视觉检查

held wall contact 中，raw 与 aligned 均出现目标区域内材质错置、竖向残影、空洞和局部颜色污染。aligned 在个别方向稍好，但没有稳定消除伪影；部分 wall 方向反而更差。视觉现象与 boundary、change-matching 和 pair pass 一致，不是评价阈值过严。

## 6. 结论

Stage 8A 与 Stage 8B 共同给出更精确的定位：

1. State Spine 投影对应关系正确，并能显著改善 oracle residual 搬运；
2. 当前小头自身预测的 residual 没有达到可递归搬运的结构和边界质量；
3. 直接 latent-MSE 即使达到 85% 以上训练改善，也不能保证 frozen VAE 下的 RGB boundary 自然；
4. 后续误差来自 prediction quality 与数据/目标表示，不再是空间对齐缺失。

## 7. 严格决策

- Stage 8B：`NO_GO`；
- 不保存 checkpoint；
- 不继续调整 history loss 权重、head 宽度、卷积核或阈值；
- 不进入 Dev/Test；
- 停止当前 temporal-head family。

若项目继续提升 learned persistence，下一阶段必须改变数据或表示，而不是微调当前头：

1. 采集真实连续 OASIS rollout，使训练历史与部署时 latent context 一致；
2. 保存对象坐标系中的局部 residual/feature memory，而不是把完整 16 通道预测反复作为普通卷积输入；
3. 对预测目标加入独立的 decoder-aware boundary supervision，但这属于新的方法阶段，必须重新预注册，不能用本次结果临时调权重；
4. 在资源有限时，保留现有固定场景最终 demo 的 keyframe/object transport 路线作为可靠主结果。

## 8. 产物

- 协议：`research/VISUAL_COUPLER_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL_2026-07-29.md`
- 实现：`run_visual_coupler_v8_stage8b_recursive_predicted_residual.py`
- 报告：`outputs/visual_coupler_v8_stage8b_recursive_predicted_residual/report.json`
- 对比图：`outputs/visual_coupler_v8_stage8b_recursive_predicted_residual/recursive_predicted_residual_wall_contact.png`
- 对比视频：`outputs/visual_coupler_v8_stage8b_recursive_predicted_residual/recursive_predicted_residual_wall_sequences.mp4`

正式运行约 76.33 秒；Dev/Test 未访问。
