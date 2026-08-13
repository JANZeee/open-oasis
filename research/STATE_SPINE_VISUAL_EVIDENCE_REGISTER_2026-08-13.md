# State Spine–Visual Coupler 视觉证据统一登记表

**日期：** 2026-08-13
**性质：** 只读汇总；不生成新视频、不调用 OASIS/VAE、不训练、不访问 Test。
**目的：** 将 H12、H13、H15 的不同固定场景开发协议分开呈现，避免把它们混合为跨场景统计或把局部参考路由误说成通用记忆。

## 可引用的正证据

1. **版本匹配参考确实有状态信息。** H12/H13 的 correct-version map 相比 Frozen OASIS，destroyed 与 placed endpoint 的 ROI MAE 均降低，且 stale-version 条件明显更差。
2. **H13 的两流锁定确实限制了 latent 外溢。** 每个 DDIM step 的锁定支持集外 latent 与 paired Frozen OASIS 逐位一致；decoded far-outside RGB change 也低于 `1/255`。
3. **这些结果只适用于固定场景、小重叠、pose-indexed endpoint 的 reference-conditioned 设定。** 它们不证明连续 rollout、离屏回望、独立 3D memory 或跨场景泛化。

## 必须保留的负证据

1. H12 placed 的 mask 外 RGB change 为 `0.004659 > 1/255`，所以原始 noisy-map 路由没有满足严格局部性；
2. H13 placed 的 5px 内边界 MAE 相比 H12 map-only **恶化 3.00%**，所以两流锁定没有解决自然边界；
3. H15 的 238,914 参数 Visual Coupler 对 placed 内边界仅改善 **0.71%**，远低于预注册的 5%；并且置零 direct-reference token 输入几乎不改变结果，无法归因于 Coupler 学得 reference fusion。

## 指标表

不同 H12/H13/H15 的数据拆分、reference policy 和比较对象不同，表内数值**不得 pooled**。
`outside change` 为候选相对其同协议对照的 paired RGB change；MAE 使用归一化 RGB。

| 实验 | 状态 | 合法比较 | ROI MAE（对照 → 候选） | ROI 改善 | 内边界变化 | 外部变化 | 严格结论 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| H12 | destroyed | noisy-map vs Frozen OASIS | 0.05025 → 0.04460 | 11.24% | — | 0.00331 | ROI/locality 通过 |
| H12 | placed | noisy-map vs Frozen OASIS | 0.08024 → 0.05469 | 31.84% | — | **0.00466** | NO-GO：超出 `1/255` |
| H13 | destroyed | outside-lock vs Frozen OASIS | 0.05045 → 0.04421 | 12.36% | 相对 map-only **-1.15%** | 0.00137 | 局部性通过；边界不显著恶化 |
| H13 | placed | outside-lock vs Frozen OASIS | 0.08058 → 0.05456 | 32.29% | 相对 map-only **-3.00%** | 0.00144 | NO-GO：内边界恶化 |
| H15 | intact | Coupler vs expanded map-only | 0.03730 → 0.03643 | 2.34% | 0.80% | 0.00042 | NO-GO：效果很弱 |
| H15 | destroyed | Coupler vs expanded map-only | 0.04509 → 0.04438 | 1.59% | 1.24% | 0.00034 | NO-GO：效果很弱 |
| H15 | placed | Coupler vs expanded map-only | 0.03719 → 0.03640 | 2.11% | **0.71%** | 0.00038 | NO-GO：未达 5% 门槛 |

“内边界变化”为正值时表示 MAE 降低；H13 的门槛是“相对 map-only 不恶化超过 2%”，
所以 destroyed 虽未改善，仍通过非劣性项。H15 的主门槛则是 placed 至少改善 5%，因此失败。

## 正确的论文表述

> State Spine 的版本选择可路由出对冻结 OASIS 有用的固定场景局部视觉参考；但在严格的外部局部性和 decoded boundary 质量条件下，当前 noisy-map 与轻量 Visual Coupler 均未形成可称为通用视觉修复的机制。

不要写成“Visual Coupler 解决背景补全”或“模型获得了通用对象记忆”。H15 的最有价值作用是清楚排除了一个合理但无效的小型学习机制。

## 对照图与机器可读产物

- 汇总 JSON：`outputs/state_spine_visual_evidence_register_20260813/visual_evidence_summary.json`
- CSV：`outputs/state_spine_visual_evidence_register_20260813/visual_evidence_summary.csv`
- 合并联系图：`outputs/state_spine_visual_evidence_register_20260813/visual_evidence_contact.png`
- 可复现只读构建器：`build_state_spine_visual_evidence_register.py`

![H12/H13/H15 visual evidence contact](../outputs/state_spine_visual_evidence_register_20260813/visual_evidence_contact.png)

## 结果边界

- H12 是固定场景 train gate；H13 是 H12 R/E 开发集；H15 是独立的新 Dev-R/E，但仍只有一个 Dev scene；
- 这些是解析 State Spine 投影定义的 ROI，而非通用实例分割评估；
- 当前结论不扩展至实时推理、完整视频连续性、离屏回望、多物体或跨材质视觉泛化。
