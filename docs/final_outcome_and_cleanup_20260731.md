# Laguna LiDAR Detection 最终成果与清理记录

日期：2026-07-31
实现与验收基线：`main` / `afb5abe`

本记录总结论文对齐、Laguna 后端结果、已知限制以及工作区清理结果。
大体积回放 MCAP 已按用户要求删除；可复核指标、输入路径、哈希和验收判定仍
保存在 Git tracked 的 `docs/` 文件中。

## 输入与边界

- 论文：`2501.14502v1.pdf`
- 原始车辆信息 MCAP：
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- 已有 `perception-ws` 三雷达解码 bag：
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`
- 地图：
  `/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
- 地图 SHA-256：
  `6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`

没有重新实现 LiDAR 解码器，也没有复制或修改上述原始数据、decoded bag 和
地图。GT 只进入离线评估；在线 A/B/C 算法不读取 GT。Cybertruck 没有 GT，
因此 id=10 门限外的目标保持 `OPEN_WORLD_UNRESOLVED`，不能被直接标成假阳性。
在线算法也没有车辆数量上限。

## 论文维度对齐

- Stage A：处理 3D 点云，以可逆的 2D range/elevation/label 图像完成分割。
- Stage B：从 3D cluster 估计平面固定矩形
  `{x, y, psi, width, length}`。
- Stage C：平面 CVTR 状态
  `{x, y, speed, course, yaw_rate}`；`course` 不等同于车身朝向。

## 最终后端结果

### Stage A — Point Cloud Segmentation

- 五窗口同步与处理：`600/600`，无处理错误、队列丢弃或运动补偿丢弃。
- 计算延迟 mean/median/P95/max：
  `18.800 / 18.667 / 23.050 / 40.007 ms`。
- 离线几何 proxy：coverage `0.94828`，non-ground TPR `0.79041`，
  PPV `0.92904`，F1 `0.85414`，最差单雷达 F1 `0.82218`。
- 完整记录：`docs/stage_a_acceptance.md` 和
  `docs/stage_a_acceptance.json`。

### Stage B — Vehicle Detection and Pose Estimation

- `S_ref=588`，`S_meas=390`，总体 recall `390/588 = 0.66327`。
- 近距 `abs(x)<=40 m`：`165/168 = 0.98214`。
- 位置误差 median/P95：`0.868 / 1.774 m`。
- directed yaw 误差 median/P95：`1.229 / 8.159 deg`；翻转 `0`。
- 延迟 P95/max：`9.290 / 11.596 ms`。
- 最终 `1.12L` hard cap 相比 `1.10L` 只恢复一个 287 点真实车辆帧；
  id=10 外候选仍为 `731`，fragmentation proxy 仍为 `13`。
- 完整记录：`docs/stage_b_cap112_acceptance_addendum.json`。

总体 recall 未达到项目比较阈值 `0.70`，且没有通过放宽门限掩盖。精确回波审计
表明：窄 ROI 可观测帧为 `398`，再加上五个无窄 ROI 回波但已匹配帧，逐帧
LiDAR detection 的理论并集上限为 `403/588 = 0.68537`。相对速度可以过滤
静态杂波，但不能在后雷达盲区生成不存在的回波。

### Stage C — Target Tracking

- 工程验收：PASS；`S_pair=350`，`S_track=369`，`S_speed=369`。
- 跟踪位置误差 median/P95：`0.600 / 1.641 m`。
- 绝对速度误差 median/P95：`0.392 / 2.044 m/s`。
- consecutive ID switches：`0`；fragmentations：`0`；
  同 ID gap recovery：`5`。
- tracker 延迟 P95/max：`0.210 / 1.492 ms`。
- A+B+C 计算延迟 P95/max：`37.596 / 45.632 ms`。
- 物理持续性与相对运动证据用于阻止短命静态小块进入最终 canonical 输出；
  Stage B 原始候选不应直接作为最终车辆渲染。

### 连续在线回放

无结果 bag 的 `526:60` 双 bag 在线回放中：

- 10 个核心 A/B/C 主题全部 `600/600`；
- 三段 diagnostics 的最大 level 均为 `0`；
- 599 个语义间隔无倒退、无一次超过 `150 ms`；
- 所有主题的最大墙钟到达间隔为 `141.848 ms`，无一次超过 `150 ms`；
- runner 明确报告 `result_bag_created: false`。

> **历史记录说明：**本文冻结 2026-07-31 当时的数值；论文判定术语已由
> [`stage_c_acceptance.md`](stage_c_acceptance.md) 取代。下文旧的
> `COMPARISON_SHORTFALL` 只表示本地项目门差额，当前论文 Section V 判定为
> `NOT_OBSERVABLE`。

因此该运行路径不存在后端断流。若相同输入和配置下 Foxglove 仍闪烁，应从
前端 topic 选择、空数组渲染、Fixed frame 和 follow 行为继续排查。

## 验收范围与限制

工程 A/B/C 已按本数据集完成并分阶段提交，但不能声称完整复现论文 Section V：

- Laguna 后雷达存在真实盲区，总体 Stage B recall 比较项仍未通过；
- 该数据没有论文所需的完整逐点人工标签和全部 benchmark cohort；
- Cybertruck 无 GT，无法计算开放世界语义假阳性率；
- 当前 capture 没有可用于论文 75--85 m 前向结论的标注样本；
- 论文的硬件、20 Hz 条件和本机 Iris/10 Hz 条件不同。

该历史检查点当时记作 `COMPARISON_SHORTFALL`；按当前论文对齐契约应解释为
本地 `PROJECT_GATE_SHORTFALL`，论文 Section V 为 `NOT_OBSERVABLE`。

## 分阶段提交

关键提交按职责拆分，未将大量改动压进单个 commit：

- Stage A：`cfd93de`、`dc8ba5c`、`bcb152a`
- Stage B：`f0efe5b`、`bf61bd1`、`a1dd74f`、`a2de581`、`8c944e4`
- Stage C：`913b894`、`b9694fc`、`cf5b699`、`5be024f`
- 后端与回放：`5b1ccc1`、`501dd30`、`1ae0722`、`ebf7de3`
- Foxglove：`362813e`、`dac9772`、`d7fdec3`、`99cd457`、`f01a700`
- 最终 cap112 证据：`afb5abe`

清理前最后一次全仓 Python 测试为 `587 passed`。最后一次完整 CTest 为
`50/50` suites、`792` tests；其后只修改了 YAML、Python 评估/测试和文档，
没有修改 C++ 算法源文件。

## 工作区清理

清理前确认 Git tracked change 和非 ignored untracked 均为 `0`，并先优雅停止
7 月 30 日遗留的 ROS 2 Foxglove launch、overlay nodes、bridge 和 Foxglove
Desktop 会话。

已删除：

- 仓库内全部 ignored `build*`、`install*`、`log*`；
- `stage_a_artifacts/`、`stage_b_artifacts/`、`stage_c_artifacts/`；
- `foxglove_artifacts/`；
- pytest/Python 缓存；
- `/tmp` 下本项目 Stage A/B/C、Laguna、LiDAR-detection 和 Foxglove 临时文件。

空间变化：

- 仓库工作树（不含 `.git`）：约 `82 GB -> 7.3 MB`；
- 系统盘可用空间：约 `346 GB -> 437 GB`；
- `.git` 约 `1.3 GB`，作为正式提交历史保留；
- `/media/roar/data1` 可用空间保持 `53 GB`，原始数据未被清理。

清理后再次运行全仓 Python 测试：`524 passed, 63 skipped`。`-rs` 审计确认
全部 skip 都明确来自已删除的 optional recorded/ignored replay artifacts；没有
源码、配置或自包含契约测试失败。

删除的 ignored MCAP 与 build/install 文件不在回收站中；需要时必须从上述原始
双 bag 重新回放或重新构建。tracked 验收文档保留了最终指标、配置/结果哈希和
已知限制，但已删除的大型本地结果 bag 不能直接打开。

重新构建的最小入口：

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/perception-ws/install/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
colcon build \
  --symlink-install \
  --packages-select lidar_detection \
  --cmake-args \
  -DPERCEPTION_WS_ROOT=/home/roar/Documents/perception-ws
source install/setup.bash
python3 -m pytest -q
```
