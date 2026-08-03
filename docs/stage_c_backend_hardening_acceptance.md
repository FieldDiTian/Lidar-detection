# Stage C 后端加固验收

> 历史快照（已由 [`stage_c_acceptance.md`](stage_c_acceptance.md) 取代）：
> 下文保留当时的数值和术语；其中 `COMPARISON_SHORTFALL` 指当时的本地项目门
> 差额，不是当前论文 Section V 判定。当前论文判定为 `NOT_OBSERVABLE`。

状态：**后端工程验收通过；论文 Section V 对比仍为
`COMPARISON_SHORTFALL`；前端未验收。**

机器可读记录见
[`stage_c_backend_hardening_acceptance.json`](stage_c_backend_hardening_acceptance.json)。
本检查点只验收终端回放和在线算法输出，不以 Foxglove 或任何后处理结果
bag 作为运行输入。

## 运行契约

主验收同时回放：

- 原始信息 bag：
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- 已解码三雷达 bag：
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`

原始 bag 是唯一 `/clock` 来源；解码 LiDAR 和原始车辆信息在同一模拟时间线上
驱动在线 `A -> B -> C`。结果 bag
`stage_c_live_original_likelihood_bootstrap125_v1` 只用于离线评分，没有反过来
作为算法输入。

五个窗口各 120 帧。A/B/C 的 17 个输出 topic 都是 `600/600`，缺失输出帧为
零。`164` 个零目标帧仍各自包含有效的空消息，不是后端断流。窗口内名义周期为
`0.100000004 s`；仅有的四个长间隔正好位于五个刻意分开的窗口边界。

capture JSON 的 `stage_c_accepted=false` 是因为它只负责消息记账；独立 sealed
evaluator 才负责 Stage C 指标判定，其结果为 `accepted=true`、
`formal_acceptance_eligible=true`，且 `engineering_failures=[]`。

## 算法加固及论文边界

Stage C 继续与论文的二维跟踪状态对齐：测量只有 `[map_x, map_y]`，CVTR 状态为
`[x, y, v, course, yaw_rate]`。车身朝向不等于运动 course，也没有作为关联
硬条件。

论文的 Mahalanobis 门限和 M/N 生命周期保持不变：

```text
gate^2 = 5.991464547107979
N = 20, Mc = 6, Me = 5
```

Laguna 增加两个明确标注的项目扩展：

1. 门内 Munkres 代价采用
   `d2/gate + log(det(S)/det(R))/gate + 0.05*consecutive_misses`。
   留空旧轨迹并新建测量的总代价为 `2.0`，因此协方差已经扩散的旧轨迹不会
   仅因门变宽而吞掉远处新目标；Mahalanobis 门仍然强制执行。
2. Theil-Sen 常速度初始化除论文 R-NIS 检查外，要求最近样本距拟合轨迹不超过
   `1.25 m`，在速度发布前拒绝不一致的跳跃点。

在线算法不读取 ground truth 或 `/transponder/in`，没有目标数量上限、前后目标
配额、方向硬编码或车身朝向硬编码。Laguna 单次采集“最多两辆外部车”的信息只
用于离线诊断，不能变成真实比赛中的在线上限。

## 原始双 bag 在线结果

| 指标 | 结果 |
|---|---:|
| `S_all / S_ref / S_meas / S_track` | `600 / 588 / 387 / 386` |
| `S_pair / S_speed` | `363 / 386` |
| 位置误差 median / p95 | `0.8014 / 1.6680 m` |
| Stage B 配对原始位置 p95 | `1.7620 m` |
| 速度绝对误差 median / p95 | `0.4502 / 2.0495 m/s` |
| 绝对局部 x / y 偏差 | `0.6751 / 0.0317 m` |
| 上一 ID 仍可行时的意外切换 | `0` |
| fragmentation / 同 ID gap recovery | `1 / 5` |
| Stage C core mean / p95 / max | `0.1387 / 0.1984 / 0.5764 ms` |
| A+B+C mean / p95 / max | `27.7567 / 35.4400 / 74.6391 ms` |

同一 confirmed `track_uid` 在窗口内相邻帧的地图位置跳变量，共检查 `828` 对。
最大跳变由旧基线的 `22.6844 m` 降至 `3.9451 m`，当前大于 `5 m` 和大于
`20 m` 的跳变均为零。

staged 候选 `stage_c_likelihood_bootstrap125_v1` 只作为二次交叉检查。它和
原始双 bag 在线结果拥有相同的 aggregate SHA-256
`f290826c79fa047daa04acba58ca3bd6c069f77bf6a5aca686ac49e1b7a9ca59`
以及相同的 semantic-stamp SHA-256
`9418d29d6de3f4d2a13a2d734cc046e7f9af6471601afc841d3e50327e523f1c`，
因此 600 帧语义结果一致；它不是主运行验收的替代品。

## 场景一致性与开放世界限制

加固前后离线场景诊断如下。它是重复假设信号，不是在线 acceptance cap：

| 指标 | 旧基线 | 当前候选 |
|---|---:|---:|
| confirmed 目标实例 | 967 | 843 |
| 每帧目标均值 | 1.6117 | 1.4050 |
| 单帧最大目标数 | 6 | 4 |
| 超过本采集场景先验的帧 | 138 | 90 |
| 窗口内目标数量变化帧 | 29 | 21 |

当前 600 帧目标数直方图为
`{0:164, 1:130, 2:216, 3:79, 4:11}`。仍有 `90` 帧超过该次采集的两车
先验，所以不能宣称多目标歧义已经全部消除，也没有通过隐藏 top-N 或数量截断
掩盖它。

只有赛车 id=10 有 ground truth；Cybertruck 没有真值。因此 id10 门外的
`436` 个实例（分布在 `332` 帧）只能标记为 `OPEN_WORLD_UNRESOLVED`：
它们可能是 Cybertruck、另一辆车、分裂轨迹、杂波或假轨迹。当前证据无法给出
语义 false-positive rate，也不能把这些实例一律称为误检。

## 回放确定性和后端测试

同一 sealed Stage B 输入另外完成了两组纯终端审计：

- `2x` 慢速回放 600 帧；完整 track payload、track ID、语义时间戳和正式
  `20x` 回放逐帧一致。
- 同一 tracker 进程连续 `20x` 回放 4 次，共 2400 帧。四个 epoch 均为
  600 帧且均重新确认；三次时间回跳都触发状态清空，四个 epoch 的 track
  semantic sequence SHA-256 均与正式回放相同。

`stage_c_likelihood_bootstrap125_replay_time_audit_v1.json` 的证据状态为
`ROSBAG_AUDITED`、`accepted=true`、`failures=[]`。这说明结果由传感器语义
时间驱动，不随 rosbag 的墙钟播放速度改变，也不会把上一轮的轨迹泄漏到下一轮。

后端隔离测试排除了四个尚未验收的纯前端 suite，但没有排除任何 A/B/C
算法、runner、config、evaluator、replay 或 acceptance suite：`40/40`
suite 通过，xUnit 为 `588 passed + 1 expected skip`、零 failure/error。
唯一 skip 是需要显式设置 `LIDAR_DETECTION_REAL_MAP` 的 3250 万点真实地图
opt-in 审计；本次原始双 bag 在线回放已经使用并绑定了 Laguna 运行配置。
此外，ASan+UBSan 下的 CVTR、measurement adapter 和三个时间边界 suite
共 `5/5` 通过。

完整测试中的两个非后端失败均来自当前冻结的 Foxglove layout 与旧 UI 可见性
契约不一致；它们只读取前端 JSON，不涉及 tracker、在线 pipeline 或本验收
指标，留待后端提交之后单独修复。

## 当时的本地项目门和前端状态

所有工程门均通过，但原始 confirmed tracking probability 为
`386/588 = 0.65646`，低于 Stage B detection comparison
`387/588 = 0.65816`，差 `0.00170`。去掉每个重置窗口前 `Mc-1` 个冷启动
测量后的非门控诊断为：tracking `0.68384`、detection `0.64298`、差
`+0.04085`；该结果只能解释冷启动，不能替换 sealed comparison。

此外，Stage B 的 Section V shortfall 被继续携带，在线 A+B+C 平均
`27.7567 ms` 也高于论文的 `26 ms` 对比值。因此不能声称复现了文档 V.
RESULTS；准确结论是：**Stage C 后端工程验收通过，但 Section V 为
`COMPARISON_SHORTFALL`。**

Foxglove、面板布局和前端显示均未在本检查点运行或验收。
