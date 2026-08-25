# 2026-08-25 最新结果更新与项目收束决定

**证据截止：** 2026-08-25。
**如何使用：** 本文档是 `conclusion/` 的当前优先入口；若与旧的 8 月 13 日审计正文冲突，以本文和所列 canonical JSON 为准。它不重写历史结果，也不把不同 protocol 的数字合并为总体均值。

## 当前一句话结论

**在三个受控 Java Minecraft 微场景中，State Spine 的真实交互事件与确定性账本重放通过了 48/48 个预定义合同回合；视觉上，版本匹配的局部参考对固定场景 endpoint 有信号，但当前局部 latent 路由和轻量 Visual Coupler 都未同时满足边界质量与严格局部性门槛。**

## 当前证据总表

| 证据 | 数据边界与单位 | 候选 vs 精确对照 | 核心结果 | 正确判定 / 可写结论 |
| --- | --- | --- | --- | --- |
| **H16 真机交互合同** | 3 个固定、grounded Java Minecraft 微场景；48 个脚本化回合 | 有效 break→place 与 5 类预定义反事实 | 合法 `18/18`；miss `9/9`、wrong tool `9/9`、no attack `6/6`、invalid place `3/3`、no inventory `3/3` 都符合预期；所有 48 条原始终态 voxel presence/version 与 ledger 一致 | **PASS**：受控真机 event/receipt contract 与确定性 ledger replay；不等同于开放式玩家输入或原生引擎错误请求基准。 |
| **H12 version-matched map** | 一个固定场景、world-reset R/E；destroyed 与 placed 各 4 endpoint | Frozen OASIS → correct-version noisy map | destroyed ROI `0.050248→0.044598`（`−11.24%`，4/4）；placed `0.080237→0.054686`（`−31.84%`，4/4） | **NO-GO**：placed mask 外 change `0.004659 > 1/255`；可说明 routing endpoint signal，不能说明严格局部成功。 |
| **H13 two-stream outside lock** | 复用 H12 R/E，不是独立复现 | map-only → DDIM two-stream outside lock | v1 相对 Frozen ROI `−12.36%`；v2 `−32.29%`；`80/80` DDIM step 在锁域外 latent 等于 paired Frozen | **NO-GO**：placed 0–5px inner-boundary MAE `0.065516→0.067479`，恶化 `3.00%`。 |
| **H15 reference-conditioned Coupler** | 3 个新 Train-RQ 场景，36 pairs，96 updates；新 Dev-R/E 的 12 endpoint×3 seed | expanded-support map-only → 238,914-param full Coupler | v0/v1/v2 ROI 分别改善 `2.34% / 1.59% / 2.11%`；inner-boundary 分别仅 `0.80% / 1.24% / 0.71%` | **NO-GO**：v2 inner-boundary 未达预注册 `5%`；direct-reference-zero 与 full 几乎等效，不能归因为 Coupler 独立的 reference fusion。 |
| **P0 VAE compositing barrier** | 仅 H15 Train-RQ 的 36 pairs；无 Dev/Test | token mix → RGB composite/re-encode diagnostic | raw oracle cross-boundary gradient error `−19.934%`，35/36 同向；raw far-outside `0.016436≈4.19/255`；re-localized 真正 Train-query ROI 反而恶化 `18.021%` | **机制诊断**：VAE/latent 合成存在边界信号，但不是可部署 endpoint 结果。 |
| **P1 conservative voxel router** | 复用 H15 Dev-R/E；12 endpoint×3 seed；零参数、无训练 | current H15 map → conservative voxel-visible routing | destroyed ROI `0.045180→0.047066`（`+4.20%` 更差）；inner `0.046764→0.048847`（`+4.45%` 更差）；ROI 仅 `0/4` yaw 改善 | **NO-GO**：硬剪除部分 latent token 丢失有用信息；不再扫描同一路由阈值/掩码/强度。 |

本表中的数字禁止 pooled。H12/H13 共享一个开发场景，H15/P1 共享另一个开发场景，P0 是 Train-only 诊断；它们的 ROI 均为 State Spine 投影定义的 RGB diagnostic ROI，而非独立实例分割。

## 已由数据支持的结论

1. **交互逻辑层是当前最扎实的成果。** 在受控场景与固定脚本中，真实引擎的合法 `startDestroyBlock`/`useItemOn` 事件、记录的 voxel lifecycle 和事件账本的最终状态一致。合法路径的生命周期为 `present → absent → present`，库存账本为 `0 → 1 → 0`，object lifecycle 为 `0 → 1 → 2`。
2. **版本选择本身重要。** H12/H13 中正确 lifecycle 的局部参考改善 endpoint ROI，而错误版本参考明显变差；这是 reference-conditioned visual routing 有效的直接证据。
3. **当前 Coupler 是局部且安全的，但没有实质修复贡献。** H15 的零 gate、零输出、support 外锁定等控制都通过；但核心 boundary 效果显著低于门槛，且移除 direct reference-token 输入几乎不变。
4. **当前失败不是一个简单的“把 mask 画得更准”问题。** P1 的更保守几何 token pruning 使 destroyed 结果变差；P0 又显示像素/VAE 合成存在潜在边界改善却不能局部部署。这共同支持“粗粒度 latent compositing / decoder harmonization 是瓶颈”的诊断，而不是支持继续扫小 Coupler 的学习率或卷积宽度。

## 明确不能写的结论

- 不能称 Visual Coupler 已学得通用 object memory、de-occlusion 或自然边界补全。
- 不能称结果是连续 autoregressive rollout、离屏回望、跨场景/跨对象泛化或一般三维记忆。
- 不能把 H16 写成“Minecraft 引擎对所有错误玩家动作自动拒绝”。负例是预定义的 ScenarioRunner fail-closed 分支：它记录拒绝但不调用 mutation API。
- 不能将任何开发集 endpoint ROI 写成显著性、总体平均提升，或宣称优于 LoRA、ControlNet、inpainting、MineWorld、Matrix-Game 等未运行的外部基线。

## 已收束的探索与下一步边界

### 现在停止

- 停止 H15/P1 这一族的 gate、loss、卷积宽度、support 宽度、阈值、map strength、epsilon 或 DDIM schedule 扫描。
- 停止将最好的 HUD demo 当作连续视觉系统的证明。
- 停止在同一 H12/H15 Dev 上继续后验挑选“更好”配置。

### 当前可直接用于论文的结构

1. **主正结果：** H16 真实交互合同与 State Spine ledger。
2. **受限视觉诊断：** H12/H13 的 correct-vs-stale lifecycle routing 与 strict-locality/boundary trade-off。
3. **关键负消融：** H15 Coupler 与 P1 conservative router；P0 单列为 Train-only codec mechanism diagnostic。
4. **定位：** 固定场景、reference-conditioned、state-authoritative hybrid prototype；而非新通用世界模型或独立学得的三维记忆。

### 只有在启动真正新分支时才值得做

新一轮视觉工作必须同时引入**新的数据协议和新的表示假设**，而不是旧机制的参数调整。例如：以 Minecraft 精确 voxel/depth/visibility 为索引的多参考 visual memory，显式分为 known support、uncertain boundary 和 unknown/disoccluded 区域；之后才考虑几何/事件感知的 residual Coupler。该分支需要独立 Train、Dev-R/E 和封存 Test-R/E，且先以无训练 router 验证，再训练 Coupler。

## Canonical 来源

- [H16 report](reports/H16_contract_benchmark_report.json) · [H16 result note](protocols/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md)
- [H12 report](reports/H12_multianchor_map_r2_report.json) · [H12 result note](protocols/STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md)
- [H13 report](reports/H13_twostream_lock_report.json) · [H13 result note](protocols/STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md)
- [H15 corrected public report (paths redacted only)](reports/H15_reference_boundary_report_status_fixed.public_redacted.json) · [H15 result note](protocols/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md)
- [P0 report](reports/P0_vae_compositing_report.json) · [P0 result note](protocols/STATE_SPINE_P0_VAE_COMPOSITING_BARRIER_RESULT_2026-08-25.md)
- [P1 report](reports/P1_visibility_router_report.json) · [P1 result note](protocols/STATE_SPINE_P1_VISIBILITY_ROUTER_RESULT_2026-08-25.md)

The links above resolve once the lightweight snapshot subdirectories described in the main [README](README.md) are present. The original report paths remain listed in [SOURCE_MANIFEST_2026-08-25.md](SOURCE_MANIFEST_2026-08-25.md).
