# Stage 9A：Canonical Anchor 无训练审计工作日志

日期：2026-07-29

## 1. 实验问题

Stage 8A 证明单步 oracle residual 投影对齐有效，Stage 8B 证明模型自身预测 residual 的递归传递失败。Stage 9A 检验：

> 把 destroyed correction 保存为固定对象坐标 memory，并在每个视角直接从同一锚点重投影，能否比逐帧 recursive warp 更稳定？

## 2. 锁定设计

- 6 个 Train 场景、左右两条轨迹；
- tick268 为唯一 memory source；
- 每个方向的 tick268 bounded oracle residual 先规范化为 `16×12×12`；
- 同一场景左右两个 canonical tensor 取平均，只保留一份 direction-shared memory；
- 评价 ticks 270/272/274，共 36 条；
- 不训练、不搜索 canonical 分辨率、不访问 Dev/Test。

对照：

1. raw anchor；
2. stepwise recursive warp；
3. direct anchor warp；
4. shared canonical memory。

Oracle memory 明确标记为 audit-only、inference-prohibited。

## 3. Smoke 与完整性

- 6 份 direction-shared memory；
- 每份形状严格为 `1×1×16×12×12`；
- 36 条评价记录、48 个 State Spine 几何投影；
- 所有值有限；
- canonical correction 严格局部且不超过 ±2.5。

全部通过后才进行正式 frozen-VAE RGB 解码。

补充的 anchor round-trip 诊断：12 个方向的平均 delta MSE 为 0.02691，平均 cosine 为 0.8257，support 外最大值为 0。说明 12×12 canonicalization 能保留大部分 anchor 信号，但 direction sharing 与重采样不是无损过程。

## 4. 正式结果

状态：`NO_GO_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT`

### 4.1 Horizon 数值

| tick | 条件 | delta MSE | cosine | ROI MAE | boundary MAE | mask 外变化 |
|---:|---|---:|---:|---:|---:|---:|
| 270 | stepwise | 0.04857 | 0.5510 | 9.013 | 3.000 | 0.242 |
| 270 | canonical | 0.04047 | 0.5456 | 8.842 | 2.689 | 0.134 |
| 272 | stepwise | 0.06246 | 0.3541 | 12.299 | 3.098 | 0.221 |
| 272 | canonical | 0.05478 | 0.3605 | 12.137 | 2.530 | 0.145 |
| 274 | stepwise | 0.05847 | 0.3392 | 12.346 | 3.138 | 0.197 |
| 274 | canonical | 0.05183 | 0.3560 | 12.184 | 2.676 | 0.134 |

canonical 在三个 horizon 上均降低 delta MSE、boundary 和 mask 外影响，没有随 horizon 明显恶化。

### 4.2 Tick274 预注册门

| 检查 | 结果 | 是否通过 |
|---|---:|---:|
| boundary 相对 stepwise 改善 ≥10% | 14.72% | PASS |
| ROI 相对 stepwise 改善 ≥5% | 1.31% | **FAIL** |
| boundary wins ≥9/12 | 10/12 | PASS |
| 四个 wall pair 均不劣 | 4/4 | PASS |
| wall 平均 boundary 改善为正 | 17.44% | PASS |
| canonical boundary 不比 direct anchor 差 5% | 反而好 15.55% | PASS |

只有 ROI 门失败，但正式状态必须保持 NO_GO，不能事后把 5% 放宽到 1%。

补充 pairwise 结果：

- ROI wins：8/12；
- boundary wins：10/12；
- delta-MSE wins：11/12；
- mask 外影响 wins：12/12。

### 4.3 失败分布

- `v7_t00–v7_t03` 的大多数左右轨迹同时改善 ROI 和 boundary；
- `v7_t04` 左右 ROI 与 boundary 均轻度退化；
- `v7_t05` boundary 改善，但 ROI 两个方向均退化；
- 因此宏平均 ROI 只改善 1.31%。

这表明 direction-shared canonical averaging 更擅长减少边缘与外部污染，但不能稳定保存每个场景中心区域所需的具体材质内容。

## 5. 视觉验收

wall contact 中，canonical 相比 stepwise recursive 的边缘更干净、天空色扩散更少，整体位置稳定；但目标原中心仍可见错误的泥土/草色结构，无法达到当前 teacher 的自然墙面。视觉上同样属于“边界改善、中心补全仍不足”，与 ROI gate 失败一致。

## 6. 结论

可以保留的次级发现：

> 固定 canonical anchor 能减少 recursive warp 的边界和 mask 外误差，且不会随短 horizon 明显累积；但一份左右方向共享、oracle-derived 的 12×12 memory 尚不能稳定恢复目标中心的场景特定背景内容。

不能声称 canonical memory 已可用于后续模型训练或最终闭环。

## 7. 决策

- Stage 9A 严格 `NO_GO`；
- 不改变 canonical 分辨率、共享方式或 ROI 阈值进行补跑；
- 按预注册决策，不自动进入 Stage 9B0；
- 不访问 Dev/Test；
- audit-only canonical tensor 不得接入推理 demo。

现有 fixed-scene keyframe/object transport 仍是可靠主路径。如果后续要重新开启 learned memory 研究，需要提出不同机制，例如从真实连续 rollout 中学习可见背景 feature，而不是继续调整本次 canonical tensor 的尺寸或平均方式。

## 8. 产物

- 协议：`research/VISUAL_COUPLER_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT_2026-07-29.md`
- 实现：`audit_visual_coupler_v9_stage9a_canonical_anchor.py`
- 报告：`outputs/visual_coupler_v9_stage9a_canonical_anchor_audit/report.json`
- wall contact：`outputs/visual_coupler_v9_stage9a_canonical_anchor_audit/canonical_anchor_wall_tick274_contact.png`
- horizon 视频：`outputs/visual_coupler_v9_stage9a_canonical_anchor_audit/canonical_anchor_wall_horizon.mp4`
- audit-only memory：`outputs/visual_coupler_v9_stage9a_canonical_anchor_audit/oracle_canonical_memories_inference_prohibited.pt`

正式运行约 21 秒；没有训练或 checkpoint。
