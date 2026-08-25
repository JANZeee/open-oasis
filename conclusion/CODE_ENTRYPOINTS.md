# 代码入口与复现边界

此表只指向当前 canonical 实验的入口；不要将旧 f02/`wm_5` 脚本与 H12–H16、P0/P1 的数字混合。

| 证据线 | 主入口 | 核心实现 | 复现时必须保持的边界 |
| --- | --- | --- | --- |
| H12 version-matched routing | [`../run_state_spine_h12_multianchor_map_routing.py`](../run_state_spine_h12_multianchor_map_routing.py) | [`../oasis_engine.py`](../oasis_engine.py) | 固定 R/E 角色；E RGB 只在生成落盘后评分；Coupler 关闭。 |
| H13 two-stream outside lock | [`../run_state_spine_h13_twostream_outside_lock.py`](../run_state_spine_h13_twostream_outside_lock.py) | [`../oasis_engine.py`](../oasis_engine.py) | DDIM only；非递归；锁域外 latent 必须逐位等于 paired Frozen branch。 |
| H15 boundary Coupler train | [`../train_state_spine_h15_reference_boundary.py`](../train_state_spine_h15_reference_boundary.py) | [`../spatial_state_adapter.py`](../spatial_state_adapter.py) | 仅 H15 Train-RQ；OASIS/VAE frozen；新 v7 / schema-2 checkpoint 不能与旧权重混用。 |
| H15 Dev generation / scoring | [`../run_state_spine_h15_reference_boundary_dev.py`](../run_state_spine_h15_reference_boundary_dev.py) / [`../score_state_spine_h15_reference_boundary_dev.py`](../score_state_spine_h15_reference_boundary_dev.py) | [`../oasis_engine.py`](../oasis_engine.py) | Dev-R 可做 bank；Dev-E RGB 只能在完整 manifest 生成后打开评分；使用 `report_status_fixed.json`。 |
| P0 compositing audit | [`../run_state_spine_h15_vae_compositing_barrier_audit.py`](../run_state_spine_h15_vae_compositing_barrier_audit.py) | frozen VAE path | 仅 Train-RQ；结果为机制诊断，不可写作部署方法。 |
| P1 visibility router | [`../run_state_spine_p1_visibility_router.py`](../run_state_spine_p1_visibility_router.py) | voxel/surface support routing | 已冻结并判为 NO-GO；禁止在同一 Dev 上继续扫描 threshold、strength 或 mask。 |
| H16 true-engine contract | [`../run_state_spine_h16_contract_benchmark.py`](../run_state_spine_h16_contract_benchmark.py) | [`../minecraft_recorder_mod/`](../minecraft_recorder_mod/) | 合法分支调用真机 mutation API；反事实是 runner fail-closed、无 mutation forwarding。 |

## 系统级源码

- [`../world_bridge.py`](../world_bridge.py)：StateSpineV2 与 DDA/tool/support/inventory 的合成单元合同实现。
- [`../bridge_state_v2.py`](../bridge_state_v2.py)：72-D State Spine V2 state encoding。
- [`../spatial_state_adapter.py`](../spatial_state_adapter.py)：Visual Coupler 模块。
- [`../oasis_engine.py`](../oasis_engine.py)：冻结 OASIS 的 DDIM、map condition 与 two-stream lock 接口。
- [`../voxel_schema.py`](../voxel_schema.py)：voxel/object 语义与投影相关 schema。
- [`../hybrid_renderer.py`](../hybrid_renderer.py)：presentation-only HUD；它不能反馈进 OASIS，也不能传统渲染世界目标方块。

## 复现前检查

1. 先读取对应 `research/` 协议与 `outputs/` canonical report，不以 demo 或 contact sheet 替代机器检查。
2. 对 H12/H13/H15/P1 保持 OASIS/VAE frozen、固定 DDIM seed、reference/version/source selector 与数据角色边界。
3. 对 visual 条件先生成完整输出清单，再打开 E/Test RGB 做 CPU score；禁止将评分 RGB 编码、入 bank 或用于 checkpoint 选择。
4. 对 H15、P1 只做报告复现，不在现有 Dev 上继续调参；任何新视觉机制都必须有独立 protocol/split。
