# 轻量证据快照清单

此快照用于阅读、审计和论文撰写，创建于 2026-08-25，当前约 15 MiB。它**没有**复制模型权重、VAE/OASIS cache、latent、逐帧生成结果、原始 Minecraft sessions 或完整训练数据。下列文件是 canonical 来源的只读副本；若发生任何冲突，以 [SOURCE_MANIFEST_2026-08-25.md](SOURCE_MANIFEST_2026-08-25.md) 指向的仓库原路径为准。

## JSON 报告

| 快照文件 | Canonical 来源 | 用途 |
| --- | --- | --- |
| `reports/H12_multianchor_map_r2_report.json` | `outputs/state_spine_h12_multianchor_map_r2/report.json` | fixed-scene reference routing endpoint 诊断 |
| `reports/H13_twostream_lock_report.json` | `outputs/state_spine_h13_twostream_outside_lock_dev_r1/report.json` | two-stream outside-lock 局部性/边界权衡 |
| `reports/H15_reference_boundary_report_status_fixed.public_redacted.json` | `outputs/state_spine_h15_reference_boundary_dev_r1/report_status_fixed.json` | H15 Coupler canonical 报告的公开副本；只将本机绝对路径替换为 `<LOCAL_WORKSPACE>` / `<HOME>`，数值和协议字段不变；不要改用旧 `report.json` |
| `reports/P0_vae_compositing_report.json` | `outputs/state_spine_h15_vae_compositing_barrier_audit_r1/report.json` | Train-only VAE compositing mechanism audit |
| `reports/P1_visibility_router_preflight.json` | `outputs/state_spine_p1_visibility_router_dev_r2/train_geometry_preflight.json` | P1 Train-only geometry preflight |
| `reports/P1_visibility_router_report.json` | `outputs/state_spine_p1_visibility_router_dev_r2/report.json` | P1 frozen visibility router Dev NO-GO |
| `reports/H16_contract_benchmark_report.json` | `outputs/state_spine_h16_contract_benchmark/report.json` | H16 real-engine scripted contract benchmark |

## 视觉资产

| 快照文件 | 对应实验 | 可用于什么 |
| --- | --- | --- |
| `figures/H12_multianchor_routing_contact.png` | H12 | correct-version routing 的 endpoint 对照 |
| `figures/H13_twostream_roi_contact.png` | H13 | outside-lock 的 ROI / seam 取舍 |
| `figures/H15_reference_boundary_dev_contact.png` | H15 | Coupler full / map-only / stale 的负消融 |
| `figures/P0_vae_compositing_contact.png` | P0 | codec-compositing 机制诊断；非主视觉结果 |
| `figures/P1_visibility_router_dev_contact.png` | P1 | 保守体素路由失败案例 |
| `figures/H16_contract_contact.png` | H16 | 合法与预定义反事实的真机交互合同 |
| `demo/h12_break_place_demo.mp4` | HUD demo | 展示性 breakpoint storyboard；不是连续 rollout 或 Coupler 成功证据 |

## 协议与结论说明

`protocols/` 含 H12、H13、H15、H16、P0、P1 的相应结果说明，以及 `STATE_SPINE_VISUAL_METHOD_DECISION_2026-08-25.md`。其中 P0/P1 与 H15 不可 pooled；详细的 data split、信息边界和禁止外推见 [最新结果更新](RESULTS_UPDATE_2026-08-25.md)。
