# Stage 8A：State Spine 投影对齐历史审计工作日志

日期：2026-07-29

## 1. 目的

Stage 7B 证明直接使用 `Sparse_(t-1) - Sparse_t` 会混入视角运动和 latent phase，无法泛化到未见时间点。Stage 8A 在不训练模型的前提下，检验一个更具体的机制：

> 由 State Spine 的权威相机和目标 voxel 坐标，将上一时刻的局部 destroyed correction 搬运到当前对象投影位置，是否比保持旧图像坐标更接近当前 correction？

## 2. 预注册设计

- 数据：Stage 7A2 Train-only sequence-shared-seed cache；
- 场景：`v7_t00–v7_t05`，左右两条轨迹；
- transition：268→270、270→272、272→274，共 36 条；
- 无训练、无参数搜索、无 Dev/Test；
- OASIS、VAE、v7 Visual Coupler 全部冻结。

三路候选：

1. `raw previous residual`：上一时刻局部 teacher correction 留在原图像坐标；
2. `State Spine aligned`：投影前后相机中的权威目标 voxel cube，以当前 latent cell 中心反查上一投影位置，双线性搬运 correction；
3. `RGB-bbox diagnostic`：使用 Train cache 的 RGB difference bbox 做同样搬运，只作为标定诊断上限，不能决定正式 PASS。

上一时刻 teacher correction 在本实验中只是 oracle source，用于判断表示可行性；它不是运行时允许输入。

## 3. Smoke test

正式计算指标前完成：

- 36 条 transition 完整；
- 恒等 bbox warp 最大误差不超过 `1e-5`；
- 所有候选有限；
- 输出严格为当前 support 局部；
- correction 幅度不超过 ±2.5。

全部通过后才运行正式冻结 VAE 解码。

## 4. 正式结果

状态：`PASS_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT`

### 4.1 Latent 对齐

| 指标 | 未对齐 | State Spine 对齐 | 结果 |
|---|---:|---:|---:|
| support delta MSE | 0.07849 | 0.03854 | 改善 52.72% |
| support cosine | 0.3436 | 0.6145 | +0.2708 |

- delta MSE：36/36 transition 获胜；
- 四条困难 wall sequence 平均 MSE 改善：50.88%–59.25%；
- 最大 correction：2.427，小于 2.5；
- support 外最大值：0，严格局部。

### 4.2 解码 RGB

| 指标 | 未对齐 | State Spine 对齐 | 结果 |
|---|---:|---:|---:|
| teacher ROI MAE | 8.631 | 7.109 | 改善 17.63% |
| teacher boundary MAE | 3.930 | 2.654 | 改善 32.47% |
| mask 外相对 Sparse 变化 | 0.278 | 0.197 | 同时降低 |

- ROI：31/36 transition 获胜；
- boundary：36/36 获胜；
- 四条困难 wall sequence 平均 boundary 改善：16.77%–36.88%；
- 所有预注册 latent、RGB 与完整性 gate 均通过。

### 4.3 标定诊断

RGB-bbox 诊断上限：

- delta MSE 改善 52.74%；
- support cosine 0.6139；
- ROI MAE 7.097；
- boundary MAE 2.670。

State Spine 的结果与这个上限几乎相同。纯几何投影相对 RGB bbox 的平均中心误差只有：

- 当前帧：0.410 px；
- 上一帧：0.485 px。

因此本数据中的主要问题不是 State Spine 相机/voxel 投影标定，而是 Stage 7B 完全没有执行对象坐标对齐。

## 5. 视觉验收

wall contact 中，未对齐 correction 会在上一位置留下明显的墙块重影、局部空洞和天空色伪影；State Spine 对齐后，大部分错位结构消失，视觉上接近当前 frozen-OASIS teacher，也接近 RGB-bbox 诊断上限。数值改善没有掩盖新的大范围伪影。

## 6. 科学结论与边界

本轮支持以下机制结论：

> 在六个固定 Train 微场景的短相机轨迹中，对上一时刻局部 destroyed correction 做 State Spine 对象投影对齐，显著优于把它留在旧图像坐标；对象坐标对应是 Stage 7B 失败的关键缺失因素。

本轮不证明：

- Visual Coupler 已经学会这一搬运；
- 推理时可以取得 teacher correction；
- 递归使用预测 correction 时不会累计误差；
- 闭环 rollout、未见场景或通用三维记忆成立。

## 7. 决策

Stage 8A 达到明确机制性改善，按持续实验原则在此阶段停止。下一步允许且只允许一个新变量：

**Stage 8B predicted-residual recursive transport**

- 同容量、同初始化比较 raw previous predicted residual 与 State Spine-aligned previous predicted residual；
- 从 tick268 开始因果递归，训练只用 268/270/272；
- tick274 完全留作时间点评价；
- history 必须来自模型上一时刻预测并 detach，不能使用上一 teacher delta；
- 若对齐模型无法稳定优于 raw control，则停止 temporal-head 路线并转向真实连续 rollout 数据。

## 8. 产物

- 协议：`research/VISUAL_COUPLER_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT_2026-07-29.md`
- 实现：`audit_visual_coupler_v8_stage8a_projection_aligned_history.py`
- 机器报告：`outputs/visual_coupler_v8_stage8a_projection_aligned_history_audit/report.json`
- wall 对比图：`outputs/visual_coupler_v8_stage8a_projection_aligned_history_audit/projection_aligned_history_wall_contact.png`
- wall 动态视频：`outputs/visual_coupler_v8_stage8a_projection_aligned_history_audit/projection_aligned_history_wall_sequences.mp4`

正式运行耗时约 22.08 秒；没有生成 checkpoint。
