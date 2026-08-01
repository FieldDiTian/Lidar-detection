# Laguna LiDAR detection final outcome and cleanup

Date: 2026-07-31

This is the final handoff record for
`/home/roar/Documents/Lidar-detection`. It preserves the accepted metrics and
limitations after generated build, replay, and GUI artifacts were removed from
the working tree.

## Frozen input contract

The implementation consumes existing assets; it does not contain another
LiDAR decoder:

- information MCAP:
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- decoded three-LiDAR bag:
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`
- map:
  `/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
- map SHA-256:
  `6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`

The raw/decoded bags and map are outside this repository and were not changed
or deleted during cleanup.

## Paper alignment

- Stage A segments 3D points through reversible 2D
  range/elevation/label-index images.
- Stage B consumes 3D clusters and estimates the planar vehicle rectangle
  `{x, y, psi, width, length}`.
- Stage C estimates the planar CVTR state
  `[x, y, speed, course, yaw_rate]`; course is not body heading.

No online algorithm consumes ground truth. The labelled id=10 transponder is
used only for offline evaluation. The Cybertruck has no ground truth, and no
online vehicle-count cap is applied.

## Accepted results

### A — Point Cloud Segmentation

The five-window run processed `600/600` synchronized sets with no processing,
queue, or motion-compensation drop. Algorithm latency was
`18.800/18.667/23.050/40.007 ms` mean/median/P95/max.

The paper-aligned quality proxy passed:

| Metric | Result |
|---|---:|
| coverage | 0.94828 |
| non-ground TPR | 0.79041 |
| non-ground PPV | 0.92904 |
| non-ground F1 | 0.85414 |
| minimum per-sensor F1 | 0.82218 |

Authoritative record:
[`stage_a_acceptance.md`](stage_a_acceptance.md).

### B — Vehicle Detection and Pose Estimation

The final bounded size policy is `1.12L`. Relative to `1.10L`, it recovered
exactly one 287-point target frame without increasing the id10-excluded
candidate count or fragmentation proxy.

| Metric | Result |
|---|---:|
| labelled reference frames | 588 |
| associated frames | 390 |
| overall recall | 0.66327 |
| near recall, `abs(x) <= 40 m` | 165/168 = 0.98214 |
| position error median/P95 | 0.868/1.774 m |
| directed yaw error median/P95 | 1.229/8.159 deg |
| directed yaw flips | 0 |
| detector latency P95/max | 9.290/11.596 ms |

The overall `0.70` project comparison threshold remains a declared shortfall.
The exact raw-return audit limits any perfect per-frame detector to
`403/588 = 0.68537` on this capture: most far-rear labelled frames lie in the
physical three-LiDAR blind sector or contain fewer than three target points.
Relative motion can reject clutter but cannot create missing returns.

Authoritative record:
[`stage_b_cap112_acceptance_addendum.json`](stage_b_cap112_acceptance_addendum.json).

### C — Target Tracking

The canonical output requires persistent physical/motion evidence. It does not
render raw Stage B candidates as final vehicles.

| Metric | Result |
|---|---:|
| paired position frames | 350 |
| confirmed labelled-track frames | 369 |
| direct-speed reference frames | 369 |
| tracked position error median/P95 | 0.600/1.641 m |
| absolute speed error median/P95 | 0.392/2.044 m/s |
| consecutive ID switches | 0 |
| fragmentations | 0 |
| same-ID gap recoveries | 5 |
| tracker latency P95/max | 0.210/1.492 ms |
| pipeline latency P95/max | 37.596/45.632 ms |

The five-window canonical target-count histogram was
`0:225, 1:95, 2:280`. The observed maximum of two is not an online cap.
Outside-id10 outputs remain `OPEN_WORLD_UNRESOLVED` because the Cybertruck has
no truth source.

Authoritative records:
[`stage_c_motion_guard_acceptance_addendum.json`](stage_c_motion_guard_acceptance_addendum.json)
and
[`laguna_backend_terminal_acceptance.md`](laguna_backend_terminal_acceptance.md).

### Recorder-free online continuity

The accepted `526:60` dual-bag run used the original information MCAP as the
only `/clock` publisher and the existing decoded three-LiDAR bag as a separate
clock-less player. It did not create or replay a result bag.

- ten independently subscribed A/B/C topics: `600/600` each;
- all diagnostic maximum levels: `0`;
- semantic interval median/P95/max:
  `99.999998/100.000388/100.001198 ms`;
- non-positive semantic intervals: `0`;
- semantic gaps above `150 ms`: `0`;
- maximum wall-arrival gap across topics: `141.848 ms`;
- wall-arrival gaps above `150 ms`: `0`.

Therefore the accepted backend path is continuous. Any remaining Foxglove
flicker must be investigated in the frontend display/selection/fixed-frame
path rather than attributed to missing backend publications.

## Phased Git record

The implementation was kept as independently reviewable commits. The final
corrective chain is:

- `501dd30` — stabilize scan-end tracking and output;
- `1ae0722` — prevent recorder-induced false output stalls;
- `ebf7de3` — add recorder-free dual-bag live mode;
- `08335ba` — register the sealed Stage B replay contract;
- `5ce548c` — align raw observability with scan-end time;
- `a2de581` — guard frozen center bias on strong variance fits;
- `5be024f` — require persistent physical vehicle evidence;
- `8c944e4` — admit the bounded sparse-outlier vehicle cluster;
- `afb5abe` — seal the bounded Stage B cap acceptance.

Earlier Stage A, Stage B, Stage C, and Foxglove development commits remain in
the same linear `main` history.

## Verification record

Before cleanup, with local ignored replay artifacts present:

- targeted cap acceptance: `72 passed`;
- full Python suite: `587 passed`;
- latest full CTest run: `50/50` suites, `792` tests, with one opt-in exact-map
  runtime test skipped;
- no C++ source changed after that CTest run; the final `1.12L` change is a
  runtime configuration/evaluator update.

After cleanup, with optional replay artifacts intentionally absent:

- full Python suite: `524 passed, 63 skipped, 0 failed`;
- the skipped tests are opt-in recorded-artifact checks, not source failures.

## Cleanup manifest

The following generated state was removed after all results above were bound
into tracked acceptance records:

- every ignored `build*`, `install*`, and `log*` tree;
- `stage_a_artifacts/`, `stage_b_artifacts/`, `stage_c_artifacts/`, and
  `foxglove_artifacts/`;
- repository pytest and Python bytecode caches;
- project-scoped `/tmp` replay bags, reports, probes, build products, and the
  isolated Foxglove profile;
- the stale Foxglove Desktop, bridge, and overlay process tree started on
  2026-07-30.

Repository content excluding `.git` decreased from approximately `82 GB` to
`7.3 MB`. Root-filesystem free space increased from `346 GB` to `437 GB`, a
net recovery of approximately `91 GB`. The external Laguna dataset mount was
not cleaned and remains a separate capacity concern.

Large MCAP evidence is not recoverable from this workspace after cleanup. It
can be regenerated from the preserved external inputs and commands in the
acceptance records.

## Rebuild after cleanup

The repository is intentionally source-only. Before another ROS run:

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
```

Replay evidence and Foxglove demo bags must then be regenerated explicitly;
they are not build prerequisites.
