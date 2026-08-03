# Stage A acceptance — Laguna run_2 + run_1 cross-dataset validation

Date: 2026-08-03
Verdict: **PASS**

> **2026-08-03 full-run closure addendum:** the `600/600` figures below are the
> frozen multi-window segmentation-quality cohort, not a claim that the whole
> recording had already been replayed continuously. Full online `1.0x`
> continuity is now separately accepted for run_1 (`16,383/16,383`, strict)
> and run_2 (`15,344/15,349`, exact source-limited completion). See
> [`stage_a_full_online_replay_acceptance_20260803.md`](stage_a_full_online_replay_acceptance_20260803.md).

本记录验收论文的 A. Point Cloud Segmentation。最终机器可读记录为
[`stage_a_acceptance.json`](stage_a_acceptance.json)：`accepted=true`，
`831/831` 项 hash-bound report consistency checks 通过，`failures=[]`。
这是一项基于真实三雷达回放、几何代理和 transponder-derived reference 的工程验收，
不是人工逐点语义真值精度声明。

## 与论文的维度对齐

论文不是全 2D，也不是全 3D：

- Stage A 输入和分割的是 **3D LiDAR 点**；2D range/elevation/label image
  只是保留原始 3D 点对应关系的可逆索引结构。
- Stage B 从 3D cluster point 估计平面矩形 `{x, y, psi, W, L}`，不估计
  高度、roll、pitch 或 3D vehicle box。
- Stage C 使用平面 CVTR 状态 `{x, y, v, course, yaw_rate}`。

Stage A 的 `CUBE` marker 仅是分割调试用 3D AABB，不能在 Foxglove 中标成
车辆 detection box。

## 最终数据 cohort

同一套最终 binary 和 `config/laguna_segmentation.yaml` 参数在两个数据集上运行：

| dataset | decoded three-LiDAR bag | raw/reference MCAP | frozen windows |
|---|---|---|---|
| `laguna_jul26_run2` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` | `380,470,720,995,1340`, each `12 s` |
| `laguna_jul26_run1` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `214,257,858,1084,1415`, each `12 s` |

run_2 是本轮新增且可用的数据；其 decoded bag 每个 front/left/right topic
各有 `16,327` 帧。既有 run_1 每个 topic 各有 `16,474` 帧。两组都复用
`perception-ws` 已验证 decoder，本仓库没有重新实现 PCAP decoder。

run_2 的 correspondence 结果表明它不是单一“追车”角色：持续化后目标位于
前方 `53.028%`、后方 `26.708%`、模糊/超出门限 `20.264%`，冻结窗口覆盖前、后、
超车和角色切换。

run_4 不作为失败样本计入：其 MCAP 无法被 rosbag2/MCAP reader 正常读取，
LiDAR PCAP 未 finalized 且没有可用的三雷达数据流，因此状态是
`DATA_UNAVAILABLE`。在拿到完整 MCAP/PCAP 或 decoded bag 前，不能把它计为算法
miss。最终新 cohort 因而是可用的新 run_2 加既有 run_1。

参数选择和最终验证使用的是同一 run_2 + run_1 cohort；它证明跨这两个已知
Laguna 记录的一致性，但**不是 held-out 泛化测试**。后续新增数据必须复用冻结
参数重新评估，不能把这里的 PASS 外推为未知数据集性能。

## 输入、外参和地图边界

assumption audit 对两个 decoded bag 都验证了三 topic、18-field
`PointCloud2` schema、frame、时间、per-point timestamp，以及
`race_common` AV-24 front/left/right 外参。输入点仍经过 Luminar SDK
`existence_probability_percent >= 128` 的 Laguna return-authenticity adapter；
所有帧满足输入点 accounting 恒等式。

Stage A 不读取地图。唯一授权给 Stage B 及后续阶段的地图是：

```text
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

其 SHA-256 为
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`。
该路径和 hash 只作为 later-stage contract 保留，不能决定 Stage A verdict。

## 最终 Stage A 方法和参数

论文的 SG ground slope、NGRIR、四邻域 BFS 和跨雷达 seam merge 保持不变；Laguna
适配器不读取 target ID、GT、车辆数量或前/后方 slot。最终关键参数是：

| parameter | final value | role |
|---|---:|---|
| SG window / ground slope | `5 / 20 deg` | paper Table I |
| BFS segment threshold | `2.5 deg` | paper Table I |
| NGRIR window | `9` | paper Table I |
| NGRIR range difference | `5.0 m` | paper Table I |
| observed-return recovery range delta | `5.0 m` | Laguna adapter |
| same-final-label original support radius | `1.0 m` | Laguna adapter |
| cross-sensor merge distance | `1.8 m` | paper Table I |
| minimum ground-pair 3D distance | `0.005 m` | Laguna observability adapter |
| post-merge vertical cleanup span | `0.03 m` | Laguna ground-leakage adapter |
| post-merge low-cluster maximum height | `0.40 m` | Laguna ground-leakage adapter |
| elevated thin-cluster support | `3 points` | Laguna isolated-speckle adapter |

NGRIR 先生成只用于 BFS 的 synthetic mean。随后仅在原始 observed return 与该 mean
的 range delta 不超过 `5 m`，并且原始 XYZ 在 `1 m` 内得到**同一最终 BFS label**
的冻结 original non-ground support 时，才恢复该 return。恢复点保留原始 XYZ/range，
输出 class `3` (`kNgrirRecovered`)；support 在恢复前冻结，所以恢复点之间不能级联
互相支持。跨雷达 merge 后，vertical span 严格小于 `0.03 m` 的 cluster 被重新归为
ground 的条件是：其最高点低于 `0.40 m`，或者合并后的 measured-return 支持少于
`3` 点。点数在跨雷达 seam union 和最终 label remap 后统计，因此 `1+2=3` 点的
elevated thin cluster 保留，`1+1=2` 点才剔除。该规则不读取 GT、target ID、车辆
数量或相对方向。

Laguna 还执行 ego-only deskew：每点按 capture time 对齐到三雷达 scan end；目标
运动不补偿，缺少 odometry bracket 时 fail closed。

## 回放完整性与性能

每个数据集的五个 `12 s` 窗口产生 `600` 个 10 Hz synchronized/processed sets 和
`120` 个 2 Hz visualization/evaluation frames；主回放不带 Stage A 参数 override。

| dataset | sync / processed | errors / queue drops | max skew | latency mean / p95 / max |
|---|---:|---:|---:|---:|
| run_2 | `600 / 600` | `0 / 0` | `0.142 ms` | `25.772 / 36.602 / 57.159 ms` |
| run_1 | `600 / 600` | `0 / 0` | `0.194 ms` | `24.726 / 34.451 / 47.705 ms` |

standalone 入口使用显式 5-thread executor；回放绑定
`rmw_fastrtps_cpp` 和仓库内 large-pointcloud Fast DDS profile。两组五个窗口均严格
transport-closed，没有把 callback starvation 当作数据完整。两组延迟都低于 Laguna
约 `100 ms` 的输入周期。论文 Section V 报告的是约 `26 ms` 的**完整 pipeline**
平均处理时间；这里的 Stage A mean 只能作为 timing 对照，不能单独宣称复现论文 A+B+C 的
`26 ms` 结果。

## Normal/PCA + KNN 质量代理

主报告均为相同输出 stamp cohort 的 `120` 帧：

| dataset | coverage | non-ground TPR | PPV | F1 | minimum sensor F1 |
|---|---:|---:|---:|---:|---:|
| run_2 | `0.959361` | `0.783974` | `0.921170` | `0.847052` | `0.814882` |
| run_1 | `0.960747` | `0.815880` | `0.953506` | `0.879341` | `0.864644` |

冻结门限分别是 coverage `>=0.90`、TPR `>=0.75`、PPV `>=0.90`、F1
`>=0.80`、每雷达 F1 `>=0.80`。default、looser、strict、n16/r2、n32/r3
五组 sensitivity 在两个数据集上全部通过：

| dataset | worst coverage / TPR / PPV / F1 / sensor F1 | F1 span |
|---|---:|---:|
| run_2 | `0.939875 / 0.778622 / 0.901935 / 0.841129 / 0.802011` | `0.006043` |
| run_1 | `0.945483 / 0.809424 / 0.945565 / 0.877097 / 0.862572` | `0.004248` |

两组 F1 span 均小于冻结上限 `0.03`。

## Opponent cluster proxy

`/perception/tracked_objects` 中 id=10 的 transponder-derived pose 仅由 offline
evaluator 读取，用于对 cluster coverage、extent、spill 和混合风险打分；运行时
Stage A 不订阅 GT/reference。Cybertruck 没有真值，不能把未匹配 id=10 的 cluster
直接标成 false positive，也不能据此写死目标数量。

| dataset | Stage A / aligned / usable frames | median coverage | cluster count p90 | max extent X/Y | max outside | probable mix |
|---|---:|---:|---:|---:|---:|---:|
| run_2 | `120 / 116 / 29` | `0.559524` | `3` | `4.763 / 1.909 m` | `0.025806` | `0` |
| run_1 | `120 / 114 / 43` | `0.653409` | `2` | `4.447 / 2.576 m` | `0` | `0` |

两组都通过 reference alignment、usable frames、coverage、p90 cluster count、extent、
outside-prism 和 zero-mix hard checks。该结果仍不是逐点 vehicle/wall ground truth。

## Equation (1) ground-pair A/B

最终 binary 在 run_1 offset `1268.8 s` 的同一 `4 s` 窗口进行了三次独立捕获：
两个 `minimum_ground_pair_distance_m=0` repeatability run，以及一个 `0.005 m`
guarded run。该 verdict 只使用最终 binary 的独立捕获。

- `40/40` semantic stamps 对齐；
- 两个 zero-threshold cloud data sequence bit-for-bit identical；
- guard fraction p95/max：`0.129585% / 0.256115%`；
- changed-XYZ fraction p95/max：`0.027207% / 0.032533%`；
- zero unsupported observed pixels。

所有值通过 `1% / 2%` p95/max scope gate。审计报告是
`/media/roar/data1/rosbags/Laguna/lidar_detection_result/stage_b/`
`stage_a_min_points_full_v1/run1_stage_a_min_points_ground_pair_audit.json`。

## Hash-bound combined verdict

[`stage_a_acceptance_manifest.json`](stage_a_acceptance_manifest.json) schema version
`3` 描述输入证据；[`stage_a_acceptance.json`](stage_a_acceptance.json) cross-dataset
schema version `4` 绑定：

- 两个 raw bag、decoded bag 和 output bag 的 content manifest；
- 两份 capture report、summary、primary normal、各五份 sensitivity 和 opponent
  report；
- 三份 ground-pair capture report 与 A/B audit；
- exact output semantic-stamp cohort；
- decoder、URDF、最终 segmentation binary、YAML 和所有 evaluator/tooling 的
  full-file SHA-256。

最终 canonical config SHA-256 为
`a59e5fccc4274b3bcba8fbecf5f01b4f1adfbb61613075353f7ba5d79fc2fcb9`，
segmentation binary SHA-256 为
`cf335a61d4e18ab9ff35f4adedcb280bce1181235eb821e67b041b10bd769ce6`。
manifest 为
`/home/roar/Documents/Lidar-detection/docs/stage_a_acceptance_manifest.json`，
SHA-256
`0c88d52473f7db47a582a339335b3e6772c9eca23799b668746dfb042c8d89e1`。

最终完整 `colcon test-result --all --verbose` 结果为：

```text
1360 tests, 0 errors, 0 failures, 34 skipped
```

底层 CTest `58/58` 项通过；其中没有 error 或 failure。机器验收报告本身另外完成
`831/831` 项一致性和数值 gate 检查。

本记录不预填尚未产生的阶段 commit hash。依照项目顺序，只有这份 PASS、最终
测试和文档一起进入独立 Stage A commit 后，才允许在该 commit 之上继续新的
Stage B 开发与验收。
