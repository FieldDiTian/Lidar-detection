# Laguna online review

Date: 2026-07-30

This workflow keeps the algorithm backend and the Foxglove frontend separate.
Stage A/B/C is accepted from terminal subscribers first.  Foxglove is only a
read-only review client that can be stopped or restarted without changing the
detector or tracker.

## Backend first

The accepted backend path plays two immutable inputs at the same ROS time:

- original information MCAP:
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- existing decoded three-LiDAR MCAP:
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`
- verified map:
  `/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`

The raw player is the only `/clock` publisher.  The decoded player is started
separately without publishing clock, after the three reliable LiDAR DDS edges
are ready.  No result bag is recorded or replayed.

```bash
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source /home/roar/Documents/Lidar-detection/install_online_frontend_v1/setup.bash
export ROS_DOMAIN_ID=199
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

python3 /home/roar/Documents/Lidar-detection/scripts/run_stage_b_windows.py \
  --pipeline stage-c \
  --execution-mode composed \
  --raw-bag /media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap \
  --decoded-bag /media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded \
  --log-directory /tmp/laguna_live_online_review \
  --window 526:60 \
  --repository /home/roar/Documents/Lidar-detection \
  --segmentation-config /home/roar/Documents/Lidar-detection/config/laguna_segmentation.yaml \
  --stage-b-config /home/roar/Documents/Lidar-detection/config/laguna_vehicle_detection.yaml \
  --stage-c-config /home/roar/Documents/Lidar-detection/config/laguna_target_tracking.yaml \
  --live-only \
  --include-review-topics
```

`--include-review-topics` only adds `/perception/tracked_objects`, `/tf`, and
`/tf_static` to the original information player for review.  Stage A/B/C does
not subscribe to those review-only GT topics.  The Cybertruck has no GT.

The recorder-free terminal acceptance observed 600/600 messages for Stage A,
Stage B, Stage C, the ego marker, all three diagnostic topics, and all three
latency topics.  All diagnostic levels were zero.  Canonical output arrived
continuously at 10 Hz with a 132.877 ms maximum wall-arrival interval and no
interval above 150 ms.  The observed canonical target-count histogram was
`0:116, 1:71, 2:413`; two is an observed property of this capture, not an
algorithm or frontend count cap.

## Optional frontend

Start this only after the terminal backend has passed:

```bash
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source /home/roar/Documents/Lidar-detection/install_online_frontend_v1/setup.bash
export ROS_DOMAIN_ID=199
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

ros2 launch lidar_detection laguna_foxglove_online.launch.py port:=8765
```

Connect Foxglove to `ws://localhost:8765`, then import:

`/home/roar/Documents/Lidar-detection/config/foxglove/laguna_lidar_detection_online.json`

The independent layout follows `base_link` in fixed frame `map`.  Its 240 m
top-down view keeps the stable ego box and Laguna targets about 100 m away in
the same frame.  It renders exactly one cyan ego box, yellow id=10 GT
position/velocity, and one purple body box plus velocity annotation for every
canonical Stage-C track.  The frontend has no point cloud, vehicle mesh,
Stage-B candidate markers, target selection, or target-count cap.  A track
without body-yaw history is omitted from the display rather than falsely
orienting a vehicle box with CVTR motion course.

The frontend bridge exposes only the review topics.  The id=10 overlay node
subscribes only to `/perception/tracked_objects`; the canonical-box adapter
subscribes only to Stage-B detections and Stage-C canonical tracks.  Neither
node publishes to an algorithm input.

## Online integration evidence

With the two processes above connected live:

- ego markers, canonical tracks, and canonical body boxes: 600 messages each
- paired canonical-track/body-box frames: 600
- canonical identity mismatches, missing identities, and extra identities: 0
- id=10 GT marker arrays: 612, all selected as transponder `source=1, id=10`
- live `map -> base_link` transforms changed throughout replay
- all three verified LiDAR extrinsics were available in `/tf_static`
- an additional recorder-free `545:20` GUI window completed all 200 expected
  frames with `result_bag_created: false`
- while the canonical cloud width was two, the imported 240 m view showed the
  cyan ego, both canonical body boxes, the id=10 GT overlay, position traces,
  and all three compute-latency traces
- Foxglove's Problems panel reported `No problems found`
- live GUI screenshot SHA-256:
  `ec79dfbb941eb769bfc12fa3a71cbf2f6f274f4a4c248543c7f4fa63e9ca5eb2`

GT marker gaps follow the original `/perception/tracked_objects` source and do
not interrupt Stage A/B/C.  GT markers have no lifetime, so the last valid
id=10 box remains visible between source updates.
