# State Spine–Visual Coupler：证据来源清单

**编制日期：** 2026-08-25
**证据截止：** 2026-08-25 的 canonical 实验报告。
**用途：** 让论文写作能够追溯每一个数字；不把旧的阶段性草稿或演示视频误当作最新结论。

## 一、一级来源：机器可读结果

| 证据线 | 机器可读来源 | 用途 | 可否作为主结论 |
| --- | --- | --- | --- |
| H16 State Spine 合同 | [`reports/H16_contract_benchmark_report.json`](reports/H16_contract_benchmark_report.json) | 48 个受控真机交互回合的 receipt、事件、voxel 与状态重放汇总 | 可以，但仅限 State Spine/控制器合同 |
| H10-F reference-free Coupler | [`../outputs/state_spine_h10f_ground_completion_dev/report.json`](../outputs/state_spine_h10f_ground_completion_dev/report.json) | 地面视角、reference-free 小 Coupler 的 Dev NO-GO | 可以，作为负消融 |
| H12 多锚点路由 | [`reports/H12_multianchor_map_r2_report.json`](reports/H12_multianchor_map_r2_report.json) | 固定场景 R/E、版本匹配 noisy-map 的 endpoint 指标 | 可以，须标为 fixed-scene development routing evidence |
| H13 两流锁定 | [`reports/H13_twostream_lock_report.json`](reports/H13_twostream_lock_report.json) | DDIM 外部 latent 锁定、局部性和边界权衡 | 可以，须保留 NO-GO |
| H15 Coupler | [`reports/H15_reference_boundary_report_status_fixed.public_redacted.json`](reports/H15_reference_boundary_report_status_fixed.public_redacted.json) | 新 Dev-R/E 上的 H15 视觉 Coupler 负结果；公开副本仅脱敏绝对路径 | 可以，须使用这个修正 status 的报告 |
| P0 VAE compositing barrier | [`reports/P0_vae_compositing_report.json`](reports/P0_vae_compositing_report.json) | H15 Train-RQ-only 的 VAE/latent 合成机制诊断 | 仅机制诊断，不能与 Dev endpoint 指标合并 |
| P1 visibility router | [`reports/P1_visibility_router_report.json`](reports/P1_visibility_router_report.json) | 复用 H15 Dev-R/E 的零参数保守体素可见性路由 | 可以，作为固定机制的 NO-GO；不是独立复现 |
| P1 geometry preflight | [`reports/P1_visibility_router_preflight.json`](reports/P1_visibility_router_preflight.json) | P1 router 在 36 个 H15 Train-RQ 对上的 Train-only 几何可行性检查 | 仅支撑实现可行性，不是视觉成功 |
| 视觉总表 | [`../outputs/state_spine_visual_evidence_register_20260813/visual_evidence_summary.json`](../outputs/state_spine_visual_evidence_register_20260813/visual_evidence_summary.json) | H12/H13/H15 统一、不可 pooled 的登记表 | 仅作索引，具体结论回到各协议 |

## 二、一级来源：人类可读协议与结论

| 文件 | 作用 |
| --- | --- |
| [`../research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md`](../research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md) | H16 真实 Minecraft State Spine 合同结果与范围声明 |
| [`../research/STATE_SPINE_H10F_GROUND_COMPLETION_RESULT_2026-08-09.md`](../research/STATE_SPINE_H10F_GROUND_COMPLETION_RESULT_2026-08-09.md) | H10-F reference-free Coupler 负结果 |
| [`../research/STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md`](../research/STATE_SPINE_H12_MULTIANCHOR_MAP_ROUTING_RESULT_2026-08-10.md) | H12 R/E 参考路由、指标和信息边界 |
| [`../research/STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md`](../research/STATE_SPINE_H13A_TWOSTREAM_OUTSIDE_LOCK_RESULT_2026-08-11.md) | H13 两流锁定及其 placed boundary NO-GO |
| [`../research/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md`](../research/STATE_SPINE_H15_REFERENCE_CONDITIONED_BOUNDARY_RESULT_2026-08-11.md) | H15 数据边界、固定训练和 Dev 负结果 |
| [`../research/STATE_SPINE_P0_VAE_COMPOSITING_BARRIER_RESULT_2026-08-25.md`](../research/STATE_SPINE_P0_VAE_COMPOSITING_BARRIER_RESULT_2026-08-25.md) | P0 Train-only VAE compositing barrier 机制诊断 |
| [`../research/STATE_SPINE_P1_VISIBILITY_ROUTER_PROTOCOL_2026-08-25.md`](../research/STATE_SPINE_P1_VISIBILITY_ROUTER_PROTOCOL_2026-08-25.md) | P1 的冻结协议、训练选择边界和信息隔离 |
| [`../research/STATE_SPINE_P1_VISIBILITY_ROUTER_RESULT_2026-08-25.md`](../research/STATE_SPINE_P1_VISIBILITY_ROUTER_RESULT_2026-08-25.md) | P1 保守体素路由 NO-GO 结果 |
| [`../research/STATE_SPINE_VISUAL_METHOD_DECISION_2026-08-25.md`](../research/STATE_SPINE_VISUAL_METHOD_DECISION_2026-08-25.md) | 当前局部 map / 小 Coupler 路线的停止决定与允许的新分支 |
| [`../research/STATE_SPINE_H11_NOISY_MAP_RESULT_2026-08-10.md`](../research/STATE_SPINE_H11_NOISY_MAP_RESULT_2026-08-10.md) | H11 Train-only 同轨迹 noisy-map 负诊断 |
| [`../research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md`](../research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md) | H12/H13/H15 正、负证据的正式不可混合说明 |
| [`../research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md`](../research/STATE_SPINE_AUGUST_2026_SNAPSHOT.md) | 8 月 canonical 快照与历史索引 |
| [`../research/STATE_SPINE_PROJECT_STATUS_AND_CONVERGENCE_PLAN_2026-08-13.md`](../research/STATE_SPINE_PROJECT_STATUS_AND_CONVERGENCE_PLAN_2026-08-13.md) | 项目收束边界和已知性能表述 |

## 三、可用于论文插图的现有资产

- [`../docs/figures/h16_contract_benchmark_contact.png`](../docs/figures/h16_contract_benchmark_contact.png)：H16 六类合同回合。
- [`../outputs/state_spine_visual_evidence_register_20260813/visual_evidence_contact.png`](../outputs/state_spine_visual_evidence_register_20260813/visual_evidence_contact.png)：H12/H13/H15 视觉证据接触图。
- [`../docs/figures/h15_boundary_result_summary.svg`](../docs/figures/h15_boundary_result_summary.svg)：H15 结果摘要。
- [`../docs/figures/august_13_evidence_summary.svg`](../docs/figures/august_13_evidence_summary.svg)：8 月汇总图。
- [`../outputs/state_spine_h15_vae_compositing_barrier_audit_r1/p0_vae_compositing_contact.png`](../outputs/state_spine_h15_vae_compositing_barrier_audit_r1/p0_vae_compositing_contact.png)：P0 合成屏障诊断图。
- [`../outputs/state_spine_p1_visibility_router_dev_r2/p1_visibility_router_dev_contact.png`](../outputs/state_spine_p1_visibility_router_dev_r2/p1_visibility_router_dev_contact.png)：P1 可见性路由对照图。

## 四、明确不作为最新主证据的材料

- 2026-07 的 `wm_5`/早期 f02 单场景、83 帧 latent recall 成果：属于历史原型，参数量、记忆注入和评价协议均不同，不能与 H12–H15 混写。
- H11：Train-only、源帧带粒子、未读取 Dev/Test；只可作为方法筛选中的负结果。
- 带 HUD 的 demo：是展示材料，不是连续 autoregressive rollout、独立 Test 或 Visual Coupler 成功证据。
- 原始 Minecraft RGB、模型权重、缓存、视频：没有复制到本目录；其路径由各机器可读 report 追溯。

## 五、解释与统计边界（必须保留）

- H12 与 H13 复用同一 H12 R/E 固定场景；H13 不是独立复现。
- H15 与 P1 复用同一 H15 Dev-R/E；P1 是后续机制诊断，不能作为 H15 的额外 Test。
- P0 仅使用 H15 Train-RQ；其 VAE compositing oracle 不能与 held-out endpoint 的 ROI MAE 合并、平均或排名。
- H12/H13 与 H15/P1 的场景、capture、候选方法和对照定义不同；不得按绝对 MAE 给它们做总排名。
- 所有视觉 ROI 都是 State Spine 的解析相机—voxel 投影诊断，尚不是独立 engine render-ID 或实例分割评价。
- H16 的有效 break/place 使用真实 Minecraft mutation API；负例是 ScenarioRunner 的 fail-closed 不转发，不是原生 Minecraft 自行拒绝任意错误 API 输入。

**公开副本说明：** `reports/` 中的 H12/H13/H16/P0/P1 JSON 是 canonical report 的逐字节副本。H15 报告含有本机绝对路径，因此只公开路径脱敏副本；其数值、状态与协议字段未改变。所有原始 canonical 文件仍保留在本地 `outputs/` 中。
