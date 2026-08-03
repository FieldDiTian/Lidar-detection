# Laguna 组合式后端性能验收

> 历史快照（已由 [`stage_c_acceptance.md`](stage_c_acceptance.md) 取代）：
> 下文 `COMPARISON_SHORTFALL` 是旧版对本地项目门差额的称呼，不能解释为
> 论文定义的失败。当前论文 Section V 判定为 `NOT_OBSERVABLE`。

状态：**后端性能改动验收通过；算法精度不变；论文 Section V 仍为
`COMPARISON_SHORTFALL`；前端未参与本次验收。**

机器可读记录见
[`backend_composed_performance_acceptance.json`](backend_composed_performance_acceptance.json)
和
[`backend_composed_latency_comparison.json`](backend_composed_latency_comparison.json)。

## 运行契约

本次验收直接同时回放：

- 原始信息 bag：
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- `perception-ws` 已解码三雷达 bag：
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`

原始 bag 是唯一 `/clock` 来源。结果 bag 仅用于离线记账和误差评分，从未作为
A/B/C 的运行输入。五个窗口分别为 `526:12`、`702:12`、`978:12`、
`1326:12`、`1476:12`，每窗 120 帧，共 600 帧。

组合式路径把 Stage A、B、C 放进同一个
`component_container_mt`，三个组件都启用 ROS 2 intra-process
communication。原有 standalone launch 和三个可执行文件继续保留。组合式
路径只关闭 Stage A 的大体积可视化输出，算法使用的
`/lidar_detection/clustered_non_ground_points` 仍逐帧发布。

## 端到端墙钟延迟

用相同的 600 个传感器 header stamp 配对两个独立正式回放。MCAP
`publish_time` 用于同一帧的发布先后；Stage A 起点由 Stage A diagnostic
发布时刻减去该帧报告的 total latency 反推。`log_time` 是 recorder
接收时刻，组合式快路径可能先到达 B/C 再由外部 recorder 收到 A cloud，
因此不能拿 `log_time` 直接当 pipeline latency。

| 墙钟区间 mean | standalone | composed | 改善 |
|---|---:|---:|---:|
| A 发布到 B 接收边界 | 13.1083 ms | 0.2519 ms | -12.8565 ms |
| A cloud 发布到 B 输出 | 20.0113 ms | 6.7109 ms | -13.3004 ms |
| A 起点到 B 输出 | 41.1106 ms | 28.7630 ms | -12.3476 ms |
| A 起点到 C 输出 | 41.3347 ms | 28.9077 ms | -12.4270 ms |

A 起点到 C 输出的五窗口差值均为负：
`[-14.2402, -14.2256, -7.1266, -12.4801, -14.0623] ms`；
以窗口为聚类单位的 95% CI 为 `[-16.2177, -8.6362] ms`。
A→B 接收边界的 95% CI 为 `[-17.1876, -8.5253] ms`。

## 节点内部计算时间

| core mean / p95 / max | standalone | composed |
|---|---:|---:|
| Stage A | 20.6095 / 26.3558 / 63.5702 ms | 21.5399 / 27.5905 / 35.9986 ms |
| Stage B | 7.0085 / 9.9380 / 11.6873 ms | 6.5719 / 9.0609 / 11.7447 ms |
| Stage C | 0.1387 / 0.1984 / 0.5764 ms | 0.1253 / 0.1890 / 0.3358 ms |
| A+B+C 算术和 | 27.7567 / 35.4400 / 74.6391 ms | 28.2372 / 35.7527 / 46.7255 ms |

内部算术和不含进程间 transport，所以它与上面的墙钟改善并不矛盾。新回放中
Stage A mean 增加 `0.9304 ms`，而 B/C 合计降低 `0.4499 ms`；按五个窗口
计算，Stage A 和总和的差值 CI 都跨零，不能把一次独立运行中的 Stage A
波动归因于 composition。与此同时，总 pipeline 的最大内部计算时间从
`74.6391 ms` 降到 `46.7255 ms`。

Stage A 到 Stage B 的 dense-label adapter 另做了有界两遍分组：
120k 点、512 cluster 的微基准从 `1.97922 ms` 降到 `1.11808 ms`
（`1.77x`，降低 `43.5%`）。稀疏或异常大 label 自动回退到原有有序 map
语义，不会按恶意 label 值分配无界内存。

## 连续性、语义与精度

- 17 个 A/B/C 输出 topic 全部为 `600/600`。
- A、B 输入/处理/输出均为 `600/600/600`，queue drop、timeout、
  overflow 和 processing error 全为零。
- C 输入/有效/输出为 `600/600/600`；596 帧 OK，4 个 WARN 精确对应
  五个离散窗口之间的四次预期 large-gap reset。
- 两次回放的 10 个非诊断算法输出 topic 共 6000 条消息，逐 topic、逐帧
  CDR byte-for-byte 相同。因此 composition 没有改变分割、检测或跟踪结果。
- 位置误差 median/p95 仍为 `0.8014/1.6680 m`；速度绝对误差
  median/p95 仍为 `0.4502/2.0495 m/s`；意外 ID switch 为 0，
  fragmentation 为 1。

Stage A summary 唯一未通过项是 observed ground-pair guard 的单帧 maximum：
`0.0233761 > 0.02`。相同窗口的 standalone baseline 得到完全相同的 maximum
和 p95 (`0.00119289`)，其他 Stage A 语义、输入适配和 vertical cleanup
记录也相同；这是已有边界样本，不是本性能改动的回归。

本采集的 confirmed 目标数直方图仍是
`{0:164, 1:130, 2:216, 3:79, 4:11}`，有 `90/600` 帧超过本次 Laguna
场景的“两辆外车”先验。该先验只用于离线诊断，线上没有目标数量上限、top-N、
前后配额或方向硬编码。Cybertruck 无真值，所以未匹配目标仍为
`OPEN_WORLD_UNRESOLVED`，不能一律判为假阳性。重复目标和 164 个无 confirmed
目标帧仍是下一轮后端算法问题，未被本次 transport 优化掩盖。

## 测试

- 后端隔离 CTest：`41/41` suite 通过，零 failure。
- 当前 dense adapter 在 ASan+UBSan 下：`5/5` test 通过。
- 真实双 bag 回放：17 个输出 topic 各 600 条；A/B/C 零非预期错误。
- 10 个算法输出 topic：standalone 与 composed 共 6000 条 CDR 完全一致。

复现实验的核心命令：

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source install_backend_composed/setup.bash
export ROS_DOMAIN_ID=87

python3 scripts/run_stage_b_windows.py \
  --pipeline stage-c \
  --execution-mode composed \
  --raw-bag /media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap \
  --decoded-bag /media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded \
  --output /tmp/laguna_composed_backend_capture \
  --output-report /tmp/laguna_composed_backend_capture.json \
  --segmentation-config config/laguna_segmentation.yaml \
  --stage-b-config config/laguna_vehicle_detection.yaml \
  --stage-c-config config/laguna_target_tracking.yaml \
  --window 526:12 --window 702:12 --window 978:12 \
  --window 1326:12 --window 1476:12
```

本验收没有启动或依赖 Foxglove。
