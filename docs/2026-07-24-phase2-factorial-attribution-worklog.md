# 2026-07-24 Phase 2：独立 Test GT 的 memory × Coupler 因子归因

## 目标

在不训练新权重、不读取测试轨迹未来帧的前提下，回答一个核心问题：
Phase 1 的视觉收益主要来自稀疏局部视觉记忆，还是来自 Visual Coupler
本身？实验在任何 rollout 完成前锁定于
`outputs/visual_coupler_phase2_factorial_v1/preregistration.json`。

## 最小代码改动

- `eval_visual_coupler_large_angle_closed_loop.py`
  - 增加 `state_only` 和 `sparse_memory_only` 开关；
  - `coupler_only` 禁用外部 reference；
  - `sparse_memory_only` 允许一个正面 destroyed 校准锚点，但禁用
    Coupler、corrector 和 adaptive scope；
  - 保留左右两条既有 Phase-1 轨迹的环境变量接口。
- `eval_visual_coupler_phase2_factorial.py`
  - 使用独立 Minecraft Test GT 统一评分四个条件；
  - 输出 ROI、边界、mask 外误差和预注册检查；
  - 生成四路同步世界画面对照视频与 destroyed contact sheet。

没有修改 OASIS、VAE、State Spine、训练数据、checkpoint 或损失函数。

## 实验条件

固定项为：seed `2026071502`、DDIM10、fp32、8 帧 exact context、冻结
OASIS/VAE/已有视觉模块，以及同一 State Spine 动作和对象生命周期。

四个条件：

1. State only：无 memory、无学习模块，0 参数；
2. Coupler only：无 memory，仅核心 Coupler，160,593 参数；
3. Sparse memory only：一个正面 destroyed anchor、无学习模块，0 参数；
4. Complete：anchor + Coupler + corrector + scope，161,251 参数。

轨迹为右转 +105° 与左转 −117°，均返回中心后攻击。所有条件的
time-aligned/background reference 帧数均为 0。

## 运行过程中的异常与处理

1. 受限执行环境一度报告 `mps_available=False`。首次 State-only CPU
   smoke 在产生完整 rollout 前立即停止，没有作为结果使用。随后在本机权限
   下确认 MPS 可用，并全部用 `mps, fp32` 重跑。
2. 第一次左转评分误写了不存在的 group id，脚本在加载 GT 时立即以
   `StopIteration` 退出，没有计算或写入评分。读取锁定 plan 后改为真实的
   `it01_dense` 原样重跑；指标、阈值和生成结果均未改变。
3. 最终静态开关打印检查先后误用了 `ABLATION` 和
   `ADAPTIVE_SCOPE_ENABLED` 两个不存在的常量名，只产生只读
   `AttributeError`。使用真实的 `ABLATION_VARIANT` 与 `SCOPE_ENABLED`
   重跑后，四路开关分别确认为 `False/False/False/False`、
   `True/False/False/False`、`False/True/False/False` 和
   `True/True/True/True`。

这些异常均未引入可用结果，也未触发算法或阈值调整。

## 结果

| 条件 | 右转 destroyed ROI MAE | 左转 destroyed ROI MAE | 均值 |
|---|---:|---:|---:|
| State only | 29.20 | 45.26 | 37.23 |
| Coupler only | 35.03 | 40.86 | 37.95 |
| Sparse memory only | 13.47 | 20.74 | 17.10 |
| Complete | **11.93** | **17.91** | **14.92** |

- memory 主效应（学习模块关闭）：右 53.88%，左 54.18%；
- Complete 相对 Sparse-memory-only：ROI 额外改善 11.43% / 13.66%；
- Complete 相对 Sparse-memory-only：边界额外改善 13.78% / 19.02%；
- mask 外 MAE 代价：+2.51 / +1.06，均小于预注册 +5；
- Complete destroyed 正确状态率：两条轨迹均 100%；
- Complete destroyed 复活率：两条轨迹均 0%；
- 八次 State Spine 运行均为：破坏一次、库存恰好 +1、最终版本 83。

两条轨迹的全部预注册检查均通过，聚合状态为
`PASS_GATE2_FACTORIAL_ATTRIBUTION`。

## 人工视觉复核

State-only 和 Coupler-only 均保留严重横向条纹与整体漂移。
Sparse-memory-only 已恢复主要草地/天空结构，但左转 destroyed 回望中央
仍有细竖向残影；Complete 对该残影和局部边界有可见清理作用。冻结 OASIS
自身的全局模糊仍然存在。

## 严格结论

本阶段证明：**稀疏局部 latent memory/transport 是固定场景持久视觉状态的
主要机制；完整可学习视觉栈在 memory 已提供正确局部状态后，带来较小但在
两条轨迹上方向一致的融合与残影清理增益。**

不能把 11.43%–13.66% 全部归给核心 Coupler，因为 Complete 同时启用了
433 参数 corrector 和 225 参数 adaptive scope。核心 Coupler 单独也没有闭合
任务。论文应继续采用“state-authoritative hybrid system”的系统贡献定位，
不表述为“161K Adapter 独立学得通用对象记忆”。

## 最小回归

- `test_bridge_state_v1.py`：PASS；
- `test_tool_mapping.py`：PASS；
- `test_latent_reference_visual_coupler.py`：PASS；
- `test_token_mixing_spatial_state_adapter.py`：PASS；
- 零 gate、零 mask、局部性、checkpoint restore、<100 万参数：PASS；
- 两个四路视频均为 H.264/yuv420p，640×444、8 fps、87 帧，并通过解码校验；
- `py_compile` 与 `git diff --check`：PASS。

## 关键产物

- `outputs/visual_coupler_phase2_factorial_v1/report.json`
- `outputs/visual_coupler_phase2_factorial_v1/summary.md`
- `outputs/visual_coupler_phase2_factorial_v1/right_105_center_revisit/`
- `outputs/visual_coupler_phase2_factorial_v1/left_117_center_revisit/`

下一阶段不应继续做 Coupler 小权重微调。最有价值的前进方向，是保持当前
固定系统不动，在一个第二微场景中预注册并测试“每场景一个稀疏校准 anchor”
能否复现；若失败，应把论文结论永久限定为 `f02` 的 per-scene calibrated
system。
