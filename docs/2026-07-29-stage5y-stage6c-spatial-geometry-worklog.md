# 2026-07-29 Stage 5Y–6C：上下文、损失与空间蓝图实验日志

## 1. 本轮目标与边界

本轮只回答固定 Train 场景下的一个问题：在 OASIS、VAE 与既有 v7
Visual Coupler 全部冻结时，小型 residual head 能否把 destroyed target
区域补成自然、与背景结构一致的画面，尤其修复近距离大 mask 和墙体边界。

锁定条件：

- Stage 5W 的 60 个 Train pair 与 12 个同场景 tick318 评价 pair；
- 同一批 Sparse latent、same-noise OASIS teacher delta 与 hard support；
- 384 次 full-batch update、Adam、学习率 0.02、seed `2026072904`；
- 不打开 Dev/Test，不用它们选模型或阈值；
- OASIS、VAE、v7 始终冻结，v7 gate 为零；
- 零 gate、零 support，以及有几何支路时的零 geometry 必须逐位中性；
- 总新增可学习参数低于 100 万。

## 2. 结果总表

| 阶段 | 唯一机制变量 | Train 结果 | 12-pair / wall gate | 判定 |
|---|---|---:|---:|---|
| 5Y | 5×5 → 17×17 latent 感受野 | global delta MSE `-89.53%` | `0/12`，wall 未通过 | `NO_GO` |
| 5Z | 每样本、每区域 target-energy 归一化 loss | relative objective `1.0 → 0.3431`；global MSE 仅 `-60.47%` | `0/12`，wall 未通过 | `NO_GO` |
| 6A | State Spine arena blueprint 的 8 通道空间投影 | 无训练；72/72 map 审计通过 | 可视化确认空间相位 | `PASS` audit |
| 6B | 17×17 head + 空间 blueprint geometry | global delta MSE `-91.01%` | `0/12`，wall 未通过 | `NO_GO` candidate |
| 6C | 同容量、同统计但抹去空间排列 | global delta MSE `-88.42%` | 归因控制，不选 checkpoint | `SPATIAL_SIGNAL` |

完整候选门槛没有通过，因此本轮没有保存可部署 checkpoint，也没有运行
Stage 6B 的两个复现 seed。

## 3. Stage 5Y：扩大空间上下文

Stage 5Y 把 Stage 5X 的 residual head 改为三层 dilation `1/2/4` 的
depthwise residual path，有效感受野约 17×17 latent cell：

- head 参数：6,417；
- 与 v7 合计：243,795；
- Train global delta MSE：`0.057255 → 0.005995`，下降 89.53%；
- 12 对平均 ROI improvement：55.02%；
- 12 对平均 boundary improvement：-5.01%；
- 四个 wall pair 平均 ROI improvement：31.02%；
- 四个 wall pair 平均 boundary improvement：-23.33%。

结论：扩大感受野能拟合删除主体，但不能从 Sparse latent 稳定推断墙体的
隐藏材质相位和低能量边界。问题不是简单的局部窗口太小。

## 4. Stage 5Z：区域归一化损失

运行前审查发现，简单的“core/boundary/gap 各自按面积求均值后等权”反而
会把 boundary 的初始损失贡献从约 47.2% 降到约 21.2%。因此在任何训练
前把协议锁定为每样本、每区域以零预测 target energy 归一化：

```text
L = mean_(sample,region) [ region_MSE / max(zero_prediction_energy, 1e-6) ]
```

分区误差最大 `1.19e-7`，support 外为零。训练后：

- relative regional objective：`1.0 → 0.343120`；
- 原始 global delta MSE：`0.057255 → 0.022635`，只下降 60.47%；
- 12 对完整 gate 仍为 `0/12`，wall 仍失败。

结论：低能量 boundary 被 loss 掩盖并不是主要解释；继续扫 loss 权重、
epsilon 或学习率没有依据，按预注册规则停止这条路线。

## 5. Stage 6A：State Spine blueprint 空间投影

### 5.1 为什么不直接用已有 `local_voxels`

Recorder 的 `5×7×7` local voxel snapshot 在 z 方向只到目标附近，而 v7
低墙/条纹墙位于目标后方约四格，隐藏表面没有被记录。Stage 6A 因此从
既有、确定性的 `applyV7Arena` 规则恢复受控 arena blueprint；暂时无需
重新启动 Minecraft。

### 5.2 八通道 side channel

在 18×32 latent 网格投影：

1. air；
2. grass；
3. dirt；
4. stone；
5. wood；
6. sand；
7. 归一化相对深度；
8. surface-present。

投影移除 destroyed target，用解析相机和 z-buffer 得到目标后的结构，再
限制于与前序实验相同的 hard support。审计结果：

- 60 Train + 12 intra-scene eval，共 72 份；
- blueprint fingerprint 6/6 匹配；
- material partition 最大误差 `1.19e-7`；
- support 外最大值 0；
- 投影标定 scale 为 `0.99208–1.01122`；
- 缓存 SHA-256：`abfff6eb455243d04695819ffa3caaf157e2bc749ebf4990159fb7045b960645`；
- source-informed 视觉检查确认 t02 低墙和 t03 dirt/stone 条纹保留空间相位。

严谨边界：材料与深度来自 deterministic blueprint，但投影校准与 hard
support 复用了既有 RGB change mask 所得 target bbox/support。因此应称为
“blueprint geometry + RGB-derived localization/support”，不能写成完全不依赖
RGB 定位的通用 State Spine 3D 感知。

## 6. Stage 6B：空间 blueprint-conditioned head

结构只在 Stage 5Y 输入端增加上述八通道：

```text
16 Sparse latent + 1 support + 8 geometry -> 17×17 residual head
```

- residual head：8,721 参数；
- 与 v7 合计：246,099 参数；
- Train global delta MSE：`0.057255 → 0.005146`，下降 91.01%；
- 12 对平均 ROI improvement：60.41%；
- 12 对平均 boundary improvement：2.98%；
- wall 平均 ROI improvement：36.95%；
- wall 平均 boundary improvement：-6.90%；
- zero gate/support/geometry、中性、冻结与局部性检查全部通过；
- 12 对完整 gate 为 `0/12`，四个 wall pair 未全部通过。

相对 Stage 5Y，Stage 6B 的 12 对平均 ROI 增加 5.40 个百分点、boundary
增加 7.99；wall ROI 增加 5.93、wall boundary 增加 16.43。RGB contact
也显示墙后结构更接近 teacher，但仍有淡边和个别条纹相位错误。因此严格
结果仍是 `NO_GO`，但存在需要进一步归因的正信号。

## 7. Stage 6C：同容量 collapsed-geometry 归因

Stage 6B 比 Stage 5Y 多 2,304 个输入层参数。为排除“只是容量变大”，
Stage 6C 使用完全相同的 8,721 参数、初始化 seed 和预算，但把每个样本的
每个 geometry channel 在 hard support 内取均值再铺回：保留样本级材料/
深度统计，移除空间排列。

完整性检查：

- Train/Eval channel mean 最大误差均为 `5.96e-8`；
- support 外最大值 0；
- material partition 最大误差 `1.19e-7`；
- geometry frame-active 与空间版逐位相同。

空间 Stage 6B 相对 collapsed Stage 6C：

| 归因指标 | Spatial | Collapsed | Spatial − Collapsed |
|---|---:|---:|---:|
| 全部 pair ROI improvement | 60.41% | 56.05% | +4.36 pp |
| 全部 pair boundary improvement | 2.98% | -3.95% | **+6.93 pp** |
| wall ROI improvement | 36.95% | 31.00% | **+5.95 pp** |
| wall boundary improvement | -6.90% | -18.29% | **+11.39 pp** |

空间版在 12 对中的 9 对赢得 boundary 比较。预注册的四项 spatial-signal
门槛全部通过。因此可以说：**具体的空间材料排列确实提供了额外信息，
改善不是仅由新增参数或样本级全局材料统计解释。**

但这不改变 Stage 6B 的 `NO_GO`：wall boundary 仍为负，完整候选没有通过。
Stage 6C 也不能单独把“容量”和“全局材料统计”分开；它只严格隔离了空间
排列的贡献。

## 8. 本轮科学结论

1. 17×17 感受野与区域 loss 都不是充分机制。
2. State Spine blueprint 的空间材料/深度排列有可测量、可归因的正贡献。
3. 当前稳定单帧 8,721 参数头仍不能把这类离散几何稳定地转化为自然的
   VAE/OASIS 边界，尤其 t02/t03 墙体。
4. 不能宣称已得到可部署的 blueprint-conditioned Visual Coupler，也不能
   宣称跨场景、通用 3D memory 或 learned world persistence。
5. Dev/Test 继续封存；没有因 Train-scope 的局部改善提前打开。

## 9. 下一阶段：停止静态小头微调，转短时序可观测性

不再尝试 width、kernel、dilation、loss weight、geometry channel 数量或学习率
的小变体。下一步先做 **Stage 7A dynamic teacher/oracle audit**：

1. 复用现有 v7 Train 原始记录，不重新采 Minecraft；
2. 使用左右方向的动态 ticks `268/270/272/274`，预计 48 个 pair；
3. 用 same-noise 冻结 OASIS 生成动态 teacher cache；
4. 先验证 local oracle 在动态帧上的 ROI、boundary、outside 与时间平滑性；
5. oracle 不通过则停止训练，定位 VAE/teacher/support 对齐；
6. oracle 通过后，才设计只读取运行时可用的 previous Sparse latent / previous
   predicted delta 的短时序 Visual Coupler；禁止读取 future frame、teacher、
   destroyed RGB 或 time-aligned reference bank；
7. 仍只用 Train pool 判定，暂不访问 Dev/Test。

这一方向的机制理由是：空间蓝图解决了一部分“后面是什么”，但单帧头仍缺少
“上一帧已经揭示了什么、边界如何随相机移动”的短期证据。它直接针对当前视频
中“终点较对、中间过程不自然”的剩余问题。

## 10. 核心产物

- Stage 5Y protocol：`research/VISUAL_COUPLER_V8_STAGE5Y_DILATED_CONTEXT_HEAD_2026-07-29.md`
- Stage 5Y report：`outputs/visual_coupler_v8_stage5y_dilated_context_head/report.json`
- Stage 5Z protocol：`research/VISUAL_COUPLER_V8_STAGE5Z_REGION_NORMALIZED_LOSS_2026-07-29.md`
- Stage 5Z report：`outputs/visual_coupler_v8_stage5z_region_normalized_loss/report.json`
- Stage 6A audit：`outputs/visual_coupler_v8_stage6a_blueprint_projection_audit/report.json`
- Stage 6A geometry cache：`outputs/visual_coupler_v8_stage6a_blueprint_projection_audit/blueprint_geometry_maps.pt`
- Stage 6B report：`outputs/visual_coupler_v8_stage6b_blueprint_conditioned_distillation/report.json`
- Stage 6B contact：`outputs/visual_coupler_v8_stage6b_blueprint_conditioned_distillation/blueprint_conditioned_eval_tick318.png`
- Stage 6C report（含机器可读 spatial attribution）：`outputs/visual_coupler_v8_stage6c_collapsed_geometry_control/report.json`
- 墙体归因对比图：`outputs/visual_coupler_v8_stage6c_collapsed_geometry_control/wall_spatial_attribution_comparison.png`

## 11. 非阻断工程记录

运行时 macOS 报告 PyAV 与 OpenCV 各自携带的 `libavdevice` Objective-C class
重名警告。本轮全部进程正常退出、结果有限且可复现；该警告没有证据影响数值，
暂不为此扩展环境工程。

最小回归结果：

- 四个新增/修改 runner 均通过 `py_compile`；
- Stage 5Y、5Z、6A、6B、6C 五份 JSON report 均可解析；
- `test_bridge_state_v1.py`：PASS；
- `test_spatial_state_adapter.py`：PASS；
- `test_token_mixing_spatial_state_adapter.py`：PASS；
- `test_latent_reference_visual_coupler.py`：PASS。

当前 `.venv` 未安装 `pytest`，因此直接执行上述仓库自带的 `main()` 测试，
没有为本轮补装依赖。
