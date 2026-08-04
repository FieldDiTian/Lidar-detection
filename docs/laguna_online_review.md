# Laguna online review

Date: 2026-08-04

This is the only supported Foxglove operational entrypoint. The algorithm and
frontend remain separate: the backend consumes the original information MCAP
and the existing `perception-ws` decoded three-LiDAR MCAP concurrently, while
Foxglove is a read-only client. No result bag is recorded or replayed.

The archived v9 demo launch and `laguna_lidar_detection_abc.json` are historical
evidence only. They must not be used for current online review.

## Accepted input pairs

| recording | original information MCAP | decoded three-LiDAR bag | window |
|---|---|---|---|
| run_1 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` | `0:1638.2` |
| run_2 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` | `88.8:1534.9` |

Both use only:

```text
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

The raw player is the sole `/clock` publisher. The decoded player is clockless.
The runner reuses the decoded data and the installed A/B/C nodes; it does not
decode PCAP or build another map.

## Common environment

Use the same values in the frontend and backend terminals:

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source /home/roar/Documents/perception-ws/install/setup.bash
source /home/roar/Documents/Lidar-detection/install/setup.bash

export ROS_DOMAIN_ID=219
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/roar/Documents/Lidar-detection/config/fastdds_laguna_large_pointcloud.xml
unset FASTDDS_BUILTIN_TRANSPORTS
```

## Terminal 1: independent frontend

Start this first if the complete replay must be visible:

```bash
ros2 launch lidar_detection laguna_foxglove_online.launch.py port:=8765
```

Connect Foxglove Desktop to `ws://127.0.0.1:8765`, then import:

```text
/home/roar/Documents/Lidar-detection/config/foxglove/laguna_3lidar_detection_online.json
```

The layout uses fixed frame `map` and `followTf=base_link`. Its single combined
3D view overlays `/luminar_front/points`, `/luminar_left/points`, and
`/luminar_right/points` with one frontend-owned cyan ego box, yellow id=10 GT,
and every purple canonical track with position and velocity. It contains no
vehicle model. The three raw-cloud layers are only a programmer review aid;
their display density/quality is not an algorithm acceptance criterion.

Those three already-decoded `perception-ws` input topics are the only
PointCloud2 topics in the bridge allowlist. Stage A/B/C intermediate and result
clouds remain excluded. The frontend is read-only, and the yellow GT overlay
never enters Stage A, B, C, association, filtering, or output selection.

## Terminal 2: online A/B/C from both MCAPs

The following is a paste-ready run_1 replay. The temporary parent exists, but
the runner log directory below it does not, so prior evidence is never
overwritten:

```bash
raw_bag='/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap'
decoded_bag=/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded
replay_window=0:1638.2
review_tmp=$(mktemp -d)

python3 /home/roar/Documents/Lidar-detection/scripts/run_stage_b_windows.py \
  --pipeline stage-c \
  --execution-mode composed \
  --raw-bag "$raw_bag" \
  --decoded-bag "$decoded_bag" \
  --log-directory "$review_tmp/run_logs" \
  --window "$replay_window" \
  --repository /home/roar/Documents/Lidar-detection \
  --segmentation-config /home/roar/Documents/Lidar-detection/config/laguna_segmentation.yaml \
  --stage-b-config /home/roar/Documents/Lidar-detection/config/laguna_vehicle_detection.yaml \
  --stage-c-config /home/roar/Documents/Lidar-detection/config/laguna_target_tracking.yaml \
  --ready-timeout-s 90 \
  --active-replay-rate 1.0 \
  --decoded-read-ahead-queue-size 1000 \
  --live-only \
  --include-review-topics
```

For run_2, replace only the first three assignments with:

```bash
raw_bag='/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap'
decoded_bag=/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded
replay_window=88.8:1534.9
```

`--live-only` is mandatory: do not add `--output` or `--output-report`, because
online review must not create a result bag. `--include-review-topics` is
mandatory for the GUI because it supplies `/perception/tracked_objects`, `/tf`,
and `/tf_static`. Those topics are review-only; Stage A/B/C never subscribe to
GT. The Cybertruck has no GT.

The frontend adapter may subscribe to Stage-B and canonical Stage-C outputs to
draw honest body-yaw/fallback glyphs, but it has no publisher edge into A/B/C,
does no GT matching, and never filters or caps canonical targets.

## Current frontend runtime acceptance

On 2026-08-04 the installed combined frontend and Foxglove Desktop were audited
during a run_2 `470:30` live-only window at 1x. The online runner closed
strictly at `300/300` synchronized frames with `completion_classification=PASS`
and created no result bag. Foxglove established live subscriptions to all three
decoded PointCloud2 inputs, the canonical detection overlay, id=10 GT overlay,
`/tf`, `/tf_static`, canonical poses, all three A/B/C latency series, and target
tracking diagnostics. The active ego-follow 3D view displayed the three clouds
with the stable cyan ego box while the adjacent panels updated canonical
position, latency, and tracking state from the same live replay.

The current personal layout is `Laguna 3-LiDAR + Detection LIVE` (Foxglove ID
`lay_0eX2JaODgwtnbh0x`). The obsolete `Time Sync 3-lidar` layout and three
duplicate `laguna_lidar_detection_online` layouts were deleted through
Foxglove's layout manager after the replacement synced. The unrelated personal
`默认` layout and every organization layout were retained. Foxglove Desktop and
the independent port 8765 frontend were left open on the accepted final frame.

## Frozen backend evidence

The backend was accepted before the frontend-only delta at clean HEAD
`125211ef52e264a7aa80edde767f20d26405b1ee`:

| recording | completion | exact core frames | monitor SHA-256 | continuous Section V SHA-256 |
|---|---|---:|---|---|
| run_1 | `PASS` | `16,383/16,383` | `783e71c94e4c85639026f407e537004f0a4f4f6439a2627bd42dcd81dfcc963b` | `99c5fce792dae7338b36062b65db4ff701955e38d23a650002e45754a64bad08` |
| run_2 | `SOURCE_LIMITED_COMPLETE` | `15,344/15,344` from `15,349` source triples | `7ea2877a9fa3a1c66dae91556d84dd6d83121f2a47d8b48713d5051ce8c389be` | `9d571b388367e0c58d81d3905b64ffac0762fa75e1dbf24caae7ac16a60196da` |

Evidence root:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/full_online/run1_run2_125211e_full_live_1x_v1
```

run_2's source limitation is fully accounted: five decoded timestamp triplets
exceed the fixed 1 ms synchronization gate, and one output stamp has a real raw
odometry bracket gap (`32.548/88.115 ms` on the two sides versus a `20 ms`
limit). All 13 core outputs otherwise have exact counts and valid wire
contracts. No result bag exists.

The Section V files report descriptive paper metrics and explicitly do not
claim a numerical paper hard pass. Project engineering acceptance remains in
the staged A/B/C acceptance records.
