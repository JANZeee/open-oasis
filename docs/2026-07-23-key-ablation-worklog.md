# 2026-07-23 工作日志：用现有权重补齐关键消融

## 今日目标

不重训 OASIS、VAE 或 Visual Coupler，不更换 checkpoint，不访问封存 blind/test 数据；只使用现有权重补齐能够回答组件归因问题的关键消融，并形成可复查的视频、机器可读报告与结论。

## 实验设计

固定以下变量：

- 场景 `f02`；
- seed `2026071502`；
- 同一条 83 帧闭环轨迹；
- 同一 OASIS、VAE、Visual Coupler、corrector 与 adaptive scope 权重；
- 同一 H.264 world-frame 解码与指标实现；
- HUD、手部、工具和文字不进入世界画面评价。

六个条件为：Full、Coupler only、Transport only、No corrector、No adaptive scope，以及本轮新增的 No lifecycle invalidation。Original OASIS 与 State Spine-only 继续作为既有语义对照，不重复昂贵推理。

新增条件在运行前写入 `preregistration.json`：只取消**显式对象 transport** 的生命周期失效。方块被 State Spine 权威销毁后，实验故意继续搬运旧 intact latent。State Spine conditioning 和已有 state-aware WorldMem 均保持开启，因此该实验只定位旧视觉记忆版本失效的必要性。

## 核心修改

- `eval_visual_coupler_large_angle_closed_loop.py`
  - 新增 `no_lifecycle_invalidation` 消融；
  - 记录实际应用的视觉记忆版本和 stale-intact 帧数；
  - 保持其余条件、权重和冻结边界不变。
- `eval_visual_coupler_attribution_ablation.py`
  - 汇总为六条件评价；
  - 加入 condition-vs-Full 的 ROI / mask 外直接变化量；
  - 输出六路匿名排列视频、映射和空白盲评表；
  - 明确区分自动指标与作者逐帧视觉复核。

没有修改采集器、训练流程、checkpoint 或 OASIS/VAE 主干。

## 最小验证

- `test_bridge_state_v1.py`：PASS；
- `test_latent_reference_visual_coupler.py`：PASS；
- `test_spatial_state_adapter.py`：PASS；
- 两个修改脚本通过 `py_compile`；
- 六路视频成功编码并解码为 H.264 / `yuv420p`，960×444、9 fps、83 帧；首尾最大编码往返 MAE 为 1.345。

本地环境没有 `pytest` 命令，因此三个测试脚本直接由项目虚拟环境中的 Python 执行。零 gate / 零 mask 中性、State Spine 状态契约和 checkpoint 恢复测试均未回归。

## 结果

| 条件 | 参数 | intact 检测率 | intact ROI MAE | destroyed ROI MAE | destroyed A/B | 复活率 |
|---|---:|---:|---:|---:|---:|---:|
| Full | 161,251 | 100% | 25.95 | 17.32 | 100% | 0% |
| Coupler only | 160,593 | 41.38% | 52.64 | 31.27 | 100% | 0%* |
| Transport only | 658 | 100% | 25.64 | 16.34 | 100% | 0%* |
| No corrector | 160,818 | 100% | 25.95 | 22.92 | 100% | 0% |
| No adaptive scope | 161,026 | 100% | 25.95 | 15.75 | 100% | 0% |
| No lifecycle invalidation | 161,251 | 100% | 25.95 | **64.60** | **3.45%** | **96.55%** |

\* Coupler-only 的零复活是因为 intact 对象此前已大量丢失；transport-only 的检测器漏掉了人工可见的短暂方块状伪影。

六组 State Spine 均满足：破坏一次、库存槽位 2 恰好 `+1`、最终 state version `79`。因此新增消融的视觉复活不是状态机错误。

## 结论

1. Visual Coupler 单独不能完成大角度对象回望；不能把当前效果归因成“161K 参数独立学会记忆”。
2. 固定协议下，同源 ROI 收益主要由 State Spine-guided local latent transport 提供；Visual Coupler 主要改善局部融合与结构伪影。
3. 433 参数 corrector 对固定 `f02` 的 destroyed 画面有明确帮助。
4. Adaptive scope 呈现 ROI 数值、结构伪影和 mask 外影响之间的折衷，尚不能作普遍结论。
5. 本轮最强因果证据是：当旧 intact visual memory 不按生命周期失效时，即使逻辑状态完全正确，destroyed 复活率仍达到 96.55%。版本化视觉记忆不是装饰性模块，而是当前显式 transport 路径维持对象生命周期一致性的必要机制。

需要保留一个配对运行限制：Full 与新增消融分别执行，MPS rollout 在干预前不是像素逐位相同。权威 intact 状态下，两者直接 ROI 变化均值为 `0.51`；进入 destroyed 状态后为 `56.80`。前者相对很小，后者与清晰可见的方块复活一致，所以结论仍是强因果支持，但不是严格的逐位反事实证明。

本轮状态：`KEY_ABLATION_COMPLETE_INDEPENDENT_VISUAL_EVAL_PENDING`。

## 局限

- 固定 `f02`、单 seed、单轨迹；不证明场景或轨迹泛化。
- 注入 latent 与评分 RGB 虽不是同一张量，但来自同一对 intact/destroyed 图像；当前视觉指标只能称为 reference-conditioned diagnostics。
- Full 使用 time-aligned reference bank，是 oracle-like upper bound。
- 六路视频已经匿名排列，但盲评表尚未由独立评价者填写。
- 颜色组件检测器存在漏检，人工复核不能省略。

## 产物

- 汇总目录：`outputs/visual_coupler_f02_key_ablation_20260723/`
- 汇总说明：`outputs/visual_coupler_f02_key_ablation_20260723/summary.md`
- 机器可读报告：`outputs/visual_coupler_f02_key_ablation_20260723/report.json`
- 六路匿名视频：`outputs/visual_coupler_f02_key_ablation_20260723/attribution_6way_blinded.mp4`
- 生命周期消融终点对照：`outputs/visual_coupler_f02_key_ablation_20260723/lifecycle_invalidation_destroyed_revisit.png`
- 新增因果消融：`outputs/visual_coupler_f02_large_angle_object_transport_pilot_ablation_no_lifecycle_invalidation/`

## 下一步

停止继续做相同同源协议上的小参数消融。下一项高价值工作是：构造不参与 reference bank、训练、checkpoint 选择的独立 Minecraft Test GT，并在一条未参与构建 reference 的相机轨迹上重新评价主要系统因子。
