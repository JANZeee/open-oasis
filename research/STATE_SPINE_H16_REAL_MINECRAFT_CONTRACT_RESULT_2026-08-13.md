# H16：真实 Minecraft State Spine 合同基准结果

**日期：** 2026-08-13
**状态：** `PASS_H16_STATE_SPINE_CONTRACT_48_TRIALS`
**范围：** 仅验证 State Spine 的真实 Minecraft 交互合同；未调用 OASIS、VAE 或 Visual Coupler。

## 1. 目的

将此前的小规模真机 pilot 扩展为一个预注册、材料分层的合同基准。该实验不评价
生成视频质量；它只检验“哪些动作允许改变权威世界状态，哪些动作必须被拒绝”。

## 2. 固定设置

- 真实 Java Minecraft 集成服务器，grounded 单目标方块；
- 三种材料：`dirt`、`oak_log`、`stone`；
- State Spine 记录中心射线、工具、事件、库存账本、对象生命周期与 voxel delta；
- 每个回合：280 ticks，RGB 与 voxel sidecar 仅作审计证据；
- 所有回合要求无暂停、无 RGB drop、原始 recorder schema v3、20 次重放 hash 一致；
- `OASIS/VAE called = false`，`Visual Coupler training = false`，`Test accessed = false`。

## 3. 预注册回合与结果

| 类别 | 每种材料 | 总回合 | 预期状态变化 | 结果 |
| --- | ---: | ---: | --- | --- |
| 正确工具 + 中心命中 + break/place | 6 | 18 | `present -> destroyed -> placed`，库存 `0->1->0`，lifecycle `0->1->2` | 18/18 PASS |
| 准星未命中但攻击 | 3 | 9 | 不破坏 | 9/9 PASS |
| 错误工具攻击 | 3 | 9 | 不破坏 | 9/9 PASS |
| 不攻击 | 2 | 6 | 不破坏 | 6/6 PASS |
| 破坏后非法放置面 | 1 | 3 | 不放置，保持 destroyed 与库存 `1` | 3/3 PASS |
| 无库存放置 | 1 | 3 | 不放置，初始/最终均 absent | 3/3 PASS |
| **总计** | **16** | **48** | — | **48/48 PASS** |

所有正确交互的证据均包括操作前 receipt；反事实回合分别记录
`attack_rejected_miss`、错误工具 receipt、`use_rejected_invalid_support` 或
`use_rejected_no_inventory`。不依赖后验画面判断动作是否合法。

## 4. 审计结论

1. 18 个合法回合均只触发一次 `block_destroyed` 和一次 `block_placed`；
2. 30 个反事实回合没有未授权的 destroy/place 事件；
3. 所有 48 个最终 voxel presence、库存账本与对象生命周期均与 State Spine 事件重放一致；
4. 每条回合重复重放 20 次，结果 hash 完全相同；
5. 这证明的是固定受控场景下的**交互合同正确性**，而不是 OASIS 的视觉服从、连续生成或跨场景泛化。

## 5. 产物

- 计划与逐回合 receipt：`outputs/state_spine_h16_contract_benchmark/plan.json`
- 机器可读汇总：`outputs/state_spine_h16_contract_benchmark/report.json`
- 六类代表回合接触图：`outputs/state_spine_h16_contract_benchmark/h16_contract_contact.png`
- 执行器：`run_state_spine_h16_contract_benchmark.py`

![H16 contact sheet](../outputs/state_spine_h16_contract_benchmark/h16_contract_contact.png)

## 6. 对论文的作用

H16 是论文中 State Spine 主张的关键正证据：权威状态不由像素、HUD 或生成模型决定，
而由可复放的命中—工具—库存—事件合同决定。视觉结果应与 H12/H13/H15 分开报告：
H16 不为 Visual Coupler 的有效性背书，也不掩盖其目前的 NO-GO 结论。
