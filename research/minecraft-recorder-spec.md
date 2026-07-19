# Minecraft 同步记录器规格

状态：`STAGE_2_METADATA_VALIDATED`。当前机器已有正版 Minecraft Java 26.2、
官方启动器、Fabric Loader 0.19.3 与 Fabric API 0.154.2+26.2。隔离开发世界已完成
tick、render frame、玩家/相机姿态和中心 raycast 的真实客户端烟雾测试；RGB、depth、
mask、输入动作与权威 voxel 仍未采集。程序化 tiny voxel 数据仍不得冒充真实游戏数据。

## 1. 时序契约

每条 transition 采用唯一顺序：

```text
state_t / rendered observation_t
  + raw input_t
  -> simulation tick_t
  -> authoritative state_(t+1) + events_t
  -> rendered observation_(t+1)
```

必须同时保存 `simulation_tick`、`render_timestamp_ns`、`state_version` 和
`transition_id`。动作定义为 `action_t` 产生 `state_(t+1)`；不得用文件名或视频PTS
隐式推断。掉帧和重复帧不能删除，必须通过标记保留：

- `dropped_render_frame: bool`
- `duplicated_render_frame: bool`
- `source_frame_index`
- `simulation_ticks_since_previous_render`

## 2. 每帧观测

| 字段 | 类型/单位 | 要求 |
|---|---|---|
| `clean_rgb` | uint8 `[H,W,3]` | 无HUD、无手部、无文字 |
| `depth` | float32 `[H,W]`，block/metre | 线性深度；无效值有固定sentinel |
| `semantic_mask` | uint16 `[H,W]` | 注册表版本化，未知类不得静默映射 |
| `instance_mask` | uint32 `[H,W]` | 同一实体/方块跨帧ID稳定 |
| `camera_position` | float64 xyz | 世界坐标 |
| `camera_quaternion` | float64 xyzw | 真相机姿态；同时记录坐标系约定 |
| `vertical_fov_deg` | float32 | 与RGB/depth同一render pass |
| `target_projected_xy` | float32 NDC xy | y向下；离屏仍保存未裁剪值 |
| `target_visible` | bool | present、frustum和遮挡判定分开记录 |

RGB、depth、semantic和instance必须来自同一个render tick、相同内外参和分辨率；
validator需要抽样验证边缘对齐，不能只检查shape。

## 3. 输入与权威状态

- `raw_keyboard`: 按键集合和press/release边沿；
- `raw_mouse_delta`: 未量化dx/dy；
- `oasis_action_25d`: 与仓库 `ACTION_KEYS` 顺序一致；
- `selected_hotbar_slot`: 1–9；
- `selected_tool_id`: 使用版本化工具注册表；
- `local_voxels`: 玩家局部 `[Y,Z,X]`，包含原点、朝向和block registry版本；
- `center_raycast`: block ID、instance ID、world position、face normal、depth；
- `break_progress`: `[0,1]`；
- `inventory`: 稀疏 `{item_id: count}`；
- `events`: `block_damaged`、`block_destroyed`、`block_placed` 等带实例ID的列表；
- `state_version`: 任意权威状态改变时单调递增。

## 4. Episode manifest

每个episode必须记录：

```json
{
  "schema_version": 1,
  "world_seed": 0,
  "world_or_save_hash": "...",
  "minecraft_version": "...",
  "mod_loader_and_recorder_commit": "...",
  "resource_pack_hash": "...",
  "resolution": [360, 640],
  "nominal_fps": 8,
  "start_tick": 0,
  "end_tick": 0,
  "transition_count": 0,
  "destroy_transition_count": 0,
  "dropped_frame_count": 0,
  "duplicated_frame_count": 0
}
```

哈希或必填字段缺失时validator必须失败。数据来源、许可和客户端所有权另存provenance；
不下载来源不明的录像或材质。

## 5. Split与事件验收

必须按 `world_seed + chunk/完整场景` 分组切分，严禁按帧随机切分。同一建筑、chunk
或反事实轨迹的任何版本不能跨split。

Pilot最低要求：

- validation、test各至少30个真实`block_destroyed` transition；
- correct tool、wrong tool、no attack数量平衡；
- 保留0、0.08/0.4、0.8、1.0等中间progress；
- 加入相似纹理但不同位置/不同instance的hard negative；
- 强结论前validation、test各至少100个真实destroy transition。

## 6. Validator退出条件

以下任一项失败则数据不可训练：

1. tick、render timestamp或action/state对齐不唯一；
2. RGB/depth/mask相机参数不同；
3. instance在遮挡前后无故变化；
4. destroy后voxel仍存在或inventory重复增加；
5. frame drop/duplicate未标记；
6. split存在world/chunk泄漏；
7. validation/test真实destroy事件不足；
8. manifest/provenance/hash不完整。

## 7. 与后续Adapter的接口

真实数据满足本规格后，下一阶段才允许：冻结OASIS与VAE，只训练State Adapter；
先做准星中心单目标；加入真正读取RGB ROI的视觉状态探针；gate-off/on共享相同噪声；
成功后才把Bridge状态投影到OASIS `9×16` latent网格。当前TinyStateModel不是RGB探针。
