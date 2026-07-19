# tiny_voxel_interactions_v1

用于验证 World Bridge、条件编码器和状态转移数据管线的极小程序化数据集。
它不是 Minecraft 视觉训练集，也不包含任何外部游戏纹理或资产。

## 内容

- 12 个程序化场景；每个场景共享初始世界并有 3 个反事实版本：
  `break`、`wrong_tool`、`no_attack`。
- 36 episodes × 32 frames = 1152 frames，128×72，8fps。
- RGB、线性深度、语义、instance ID、25维 OASIS 动作、相机、逐帧局部 voxel、
  破坏进度和目标存在状态。
- `action[t]` 明确定义为把 `state[t]` 转移到 `state[t+1]`。
- 按场景切分 train/val/test，反事实版本不会跨 split 泄漏。

完整字段见 `dataset.json`，文件列表见 `manifest.jsonl`，完整性结果见
`validation.json`。

## 加载

```python
from tiny_voxel_dataset import TinyVoxelTransitionDataset

train = TinyVoxelTransitionDataset(split="train")
sample = train[0]
print(sample["rgb"].shape)       # [3, 72, 128]
print(sample["action"].shape)    # [25]
print(sample["voxel"].shape)     # [7, 18, 18]
```

## 边界

这批数据只证明结构化状态、动作、深度和画面能够严格同步。其视觉域与 OASIS 的
Minecraft 画面差异很大，不能据此宣称已经获得能训练真实混合世界模型的数据。
下一版需要通过合法 Minecraft/Malmo 环境采集同构字段，或使用自定义采集 Mod。
