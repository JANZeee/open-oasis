# H13-A：两流 DDIM 外部锁定结果

**日期：** 2026-08-11
**状态：** `NO_GO_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE`
**范围：** H12 `p4_t00` 的开发集 R/E 会话；固定场景、单目标方块、v1
destroyed 与 v2 placed 各四个 pose-indexed endpoint。不是连续 rollout、
离屏回望、跨场景测试或 learned Visual Coupler 结果。

## 问题与固定假设

H12 的版本匹配 noisy-map 在局部 ROI 上有较大收益，但 placed 的 mask 外 RGB
变化为 `0.004659 > 1/255`。H13-A 只检验一个新机制：在每一个 DDIM10 更新后，
以同一初始噪声、prompt、action 和只读 OASIS cache 并行计算：

```text
z_base     = Frozen OASIS DDIM transition
z_map      = correct-version noisy-map DDIM transition
S_lock     = (M_map > 0)
z_candidate = where(S_lock, z_map, z_base)
```

其中 `M_map` 保留 H12 的软 noisy-map mask；`S_lock` 是其无阈值、无膨胀的硬支持
集。该机制不训练任何参数、不使用 clean-`x0` replacement、不写回生成帧、不使用
Visual Coupler、传统代理方块或 RGB 叠图。

## 信息与执行边界

- OASIS 与 VAE 冻结；新增可训练参数：`0`。
- H12 R RGB 是唯一可编码参考；E RGB 仅在所有生成 PNG 落盘、MPS 生成进程退出后，
  由独立 CPU 评分进程打开。
- 当前 16GB M2 Pro 上，连续多 endpoint MPS 进程会在第二个 endpoint 前被系统中止；
  因此八个固定 query 分别在八个新 MPS 进程中生成，再由一个 CPU 进程汇总。这个
  资源隔离不改变 DDIM、seed、mask、map 或评分阈值。
- 每个 query 的 five-way controls：Frozen OASIS、zero-map、H12 map-only、H13
  outside-lock、wrong-lifecycle visual map。wrong-version control 保持 pose、mask、
  surface gate 与 epsilon 不变，只替换错误生命周期的 R RGB 内容。

## 实现不变量

所有 8 个 query 均通过：

| 不变量 | 结果 |
| --- | --- |
| zero-map RGB / latent 逐位中性 | 8 / 8 |
| H13 两流 baseline 与独立 Frozen OASIS 逐位一致 | 8 / 8 |
| lock-disabled map-only 与未修改 H12 实现逐位一致 | 8 / 8 |
| 每一个 DDIM step 的 `~S_lock` latent 逐位等于 baseline | 80 / 80 |
| map 在锁定前确实改变 `S_lock` 内 latent | 8 / 8 |
| map coverage 不超过固定 `0.038733` | 8 / 8 |
| 测试集、Visual Coupler、clean-`x0` reference、memory 均未启用 | 通过 |

因此本次 `NO_GO` 不是中性/实现错误，也不是 H12 map-only 被意外修改。

## 定量结果

指标是 State Spine 解析投影定义的开发集 RGB ROI，而非独立 engine render-ID
mask。`outside change` 是同 seed 下相对于 Frozen OASIS 的 RGB 变化。

| 生命周期 | Frozen ROI MAE | H12 map-only | H13 outside-lock | ROI 改善（H13） | map-only → H13 mean outside change | 阈值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 destroyed | 0.050449 | 0.044384 | 0.044213 | **12.36%**，4/4 改善 | **0.001372** | <= 0.003922 |
| v2 placed | 0.080580 | 0.054158 | 0.054561 | **32.29%**，4/4 改善 | **0.001438** | <= 0.003922 |

这说明锁定成功消除了 H12 的主要非局部泄漏，同时保留了超过预注册下限的 ROI
收益（v1 >= 5.62%，v2 >= 15.92%）。正确 lifecycle 与 stale lifecycle 的输出也
在所有 query 上不同；stale map 的 ROI 相对 Frozen 分别恶化 `127.68%`（v1）和
`15.26%`（v2），证明版本选择不是无效标签。

## 为什么仍然是 NO-GO

H13 的 strict gate 还要求 5px 内/外 boundary ring 不比 H12 map-only 恶化超过
2%。结果为：

| 生命周期 | 5px 内边界 MAE：map-only | H13 lock | 相对变化 | 判定 |
| --- | ---: | ---: | ---: | --- |
| v1 destroyed | 0.044540 | 0.045052 | +1.15% | 通过 |
| v2 placed | 0.065516 | 0.067479 | **+3.00%** | **失败** |

v2 的 0–5px 外边界仍通过，但内边界失败。人工 ROI contact sheet 也与指标一致：
destroyed 状态能自然保持空缺、placed 状态能恢复方块，且没有新的全图条纹；但
outside-lock 在 placed 方块轮廓附近留下轻微的硬切/柔化 trade-off。因为 VAE 的
receptive field 可以把 latent lock 的接缝扩展到 RGB 边界，这不能被写成“严格局部
视觉控制”。

## 结论与后续约束

这是一个有价值的**部分正结果**：同噪声两流锁定可以在不损失局部状态 ROI 的情况下
把 H12 的 mask 外变化降到阈值内，并验证 lifecycle-matched map 的因果作用。
但它没有满足预注册的 boundary 条件，因此严格结果为 `NO_GO`，而不是 H13-A PASS。

遵循 `STATE_SPINE_H13_PAPER_CONVERGENCE_PLAN_2026-08-11.md`：

1. 不对 H13 的 mask、strength、epsilon、ring 或 sampler 做后验扫描；
2. 不进入 H13-B 新场景采集，也不打开 H14 Test；
3. 停止把该路线写成 strict local visual control；
4. 保留它作为论文中的局部保真度—非局部扰动—边界质量三者权衡的受控消融；
5. 项目可收束为 State Spine 的真实、可验证交互合同，外加“冻结 OASIS 下的
   version-selected local routing 能改善固定场景 endpoint，但不能消除 RGB 边界
   trade-off”的诚实视觉结论。

## 可复现入口与产物

```bash
# 生成端：每个 query 一个新 MPS 进程；不读取 E RGB
.venv/bin/python run_state_spine_h13_twostream_outside_lock.py \
  --generate-only --query-index 0

# 全部分片完成后：独立 CPU 评分进程
.venv/bin/python score_state_spine_h13_twostream_outside_lock.py \
  --output outputs/state_spine_h13_twostream_outside_lock_dev_r1
```

- 机器可读报告：`outputs/state_spine_h13_twostream_outside_lock_dev_r1/report.json`
- 全局视觉联系图：`outputs/state_spine_h13_twostream_outside_lock_dev_r1/h13_twostream_contact.png`
- 放大 ROI 审计图：`outputs/state_spine_h13_twostream_outside_lock_dev_r1/h13_twostream_roi_contact.png`
- 八个生成分片及每个 `generation_manifest.json`：
  `outputs/state_spine_h13_twostream_outside_lock_dev_r1/shards/`
