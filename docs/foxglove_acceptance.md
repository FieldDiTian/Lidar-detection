# Foxglove A/B/C replay acceptance

Status: **PASS for the requested replay panel and real GUI rendering.**

This checkpoint accepts the Foxglove deliverable on top of the already
committed A, B, and C engineering stages. It does not change the paper-results
verdict: Section V remains `COMPARISON_SHORTFALL`, and final paper-results
reproduction remains false. The compact machine-readable record is
[`foxglove_acceptance.json`](foxglove_acceptance.json).

## Final panel

The committed layout uses `map` as the fixed frame and has two tabs:

- **Detection & tracking:** Laguna path and boundaries, Stage B planar boxes
  and heading arrows, Stage C confirmed position rings, velocity arrows, speed
  labels in both m/s and km/h, an id10 offline reference overlay, track
  position plots, and A/B/C latency plots.
- **A/B/C diagnostics:** the exact Stage A, B, and C diagnostic identities and
  their current values.

The real Foxglove Desktop rendering was captured while the v4 MCAP was
actively replaying through `foxglove_bridge`; these are not JSON mock-ups:

![Vehicle detection, local tracks, positions, and speeds](images/foxglove_vehicle_speed_runtime_v4.png)

![Stage A, B, and C diagnostic panels](images/foxglove_diagnostics_runtime_v4.png)

The speed capture was triggered by a real map-frame marker:

```text
E0:ID4  14.2 m/s  51.3 km/h
map position = (229.62568220727275, -780.2150693761795)
paused_for_capture = false
```

`E#:ID#` is explicitly an epoch-local tracker identifier. It is not a
transponder `car_id`. Stage B heading-source labels are `YAW=TRACK` and
`YAW=VAR`; the older ambiguous `REF` heading label no longer exists.

## Audited demo artifact

The self-contained artifact is intentionally ignored by Git because it is
89 MiB, but it is reproducible with the committed builder:

```text
foxglove_artifacts/laguna_lidar_detection_abc_demo_v4

aggregate SHA-256:
907d1311ae4f8660126ca23f010d60aa91b2d415fbb989f3622d85f77a9cf234

report SHA-256:
afe0ba25691ed5593c99bfefd6b5589cbd164e70eac2b83710c902fb72e59b77

layout SHA-256:
ca2f48e85e980afcc039621f37f2048e59e841b2dcea2c6ce95c49217d00f300
```

The bag contains 19 topics, 36,259 messages, and 11.834243561 seconds of
receive-time data. Five independent count paths agree exactly:

| Count source | Messages |
|---|---:|
| `ros2 bag info` | 36,259 |
| metadata top level | 36,259 |
| metadata per-topic sum | 36,259 |
| metadata per-file sum | 36,259 |
| `SequentialReader` | 36,259 |

Jazzy's Python sequential writer emitted a doubled per-file metadata count
during generation. The builder now recognizes only that exact known defect,
normalizes it, rereads the serialized metadata, and rejects every other
mismatch. A regression test covers both the repair and fail-closed path.

The final audit independently compared all 24,556 confirmed track-instances.
Every one has a matching map-frame position ring, velocity arrow, m/s label,
and km/h label. Geometry, epoch/ID, stamp, action, type, and rounded speed all
match; visualization errors are zero.

The builder also binds:

- the accepted Stage B bag aggregate;
- the accepted Stage C bag aggregate;
- the exact accepted Stage B id10 pose-evaluation SHA-256;
- three byte-identical Stage B join topics;
- eleven byte- and receive-time-identical Stage C topics;
- eight complete Laguna path triplets from the named raw bag.

## Truth isolation and open-world meaning

`/transponder/in` and `/perception/tracked_objects` are absent from the demo's
online dataflow. The 808 resolved `/reference/id10_markers` frames are derived
from the already-accepted offline evaluation and are visibly labelled:

```text
REF id10 | transponder-derived | offline only
```

The remaining 152 frames publish cleanup only. Reference data never enters the
detector or tracker and never selects a primary track. Primary selection stays
disabled.

An unmatched local track remains `OPEN_WORLD_UNRESOLVED`. In particular, a
rear-LiDAR observation can be the uninstrumented Tesla Cybertruck rather than
the transponder racer. Its status is
`POSSIBLE_NOT_SEMANTICALLY_CONFIRMED`; it cannot be called a semantic false
positive from this dataset.

## Live runtime evidence

The accepted runtime used:

```text
Foxglove Desktop 2.56.0
foxglove_bridge 3.2.6
ros2bag 0.26.10
ROS_DOMAIN_ID=94
ws://127.0.0.1:8765
```

The bridge reported one GUI client. Its live graph subscribed to every visible
path, detection, track, position, reference, and latency topic. The confirmed
marker topic had one rosbag publisher and one `/foxglove_bridge` subscriber;
five observed rates were 19.986, 20.081, 20.006, 19.994, and 19.992 Hz.

The GUI test used an isolated clone of the Foxglove profile. The user's
existing profile and `Time Sync 3-lidar` layout were not modified. The cloned
layout baseline exactly matched the committed layout hash and had no unsaved
working copy.

## Reproduce

Build the demo once. The builder refuses to overwrite an existing output:

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/perception-ws/install/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source install/setup.bash

python3 scripts/build_foxglove_demo_bag.py \
  --stage-b-bag stage_b_artifacts/stage_b_f1dbd7f_sdk128_formal960_v2 \
  --stage-c-bag stage_c_artifacts/stage_c_f0efe5b_final_bound49_formal960_v4 \
  --raw-bag /media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap \
  --stage-b-evaluation stage_b_artifacts/stage_b_f1dbd7f_sdk128_formal960_v2_evaluation.json \
  --output-bag foxglove_artifacts/laguna_lidar_detection_abc_demo_v4 \
  --output-report foxglove_artifacts/laguna_lidar_detection_abc_demo_v4_report.json
```

Start the local-only bridge and slow looped replay:

```bash
export ROS_DOMAIN_ID=94
ros2 launch lidar_detection laguna_foxglove_demo.launch.py \
  bag:=/home/roar/Documents/Lidar-detection/foxglove_artifacts/laguna_lidar_detection_abc_demo_v4
```

Connect Foxglove to `ws://127.0.0.1:8765`, then import
[`laguna_lidar_detection_abc.json`](../config/foxglove/laguna_lidar_detection_abc.json).
The launch defaults to `rate=0.1`, `loop=true`, and a 10,000-message read-ahead
queue so the short high-density recording remains readable while the GUI
connects. Slowing receive-time replay does not alter any accepted A/B/C
algorithm output.

## Test result and remaining Results gap

The final installed-source build and complete package suite passed:

```text
473 tests, 0 errors, 0 failures, 1 expected opt-in exact-map skip
```

The exact 32.5M-point map test was already exercised at the Stage B checkpoint.
The Foxglove-specific suite contributes ten passing tests.

The UI demonstrates the requested persistence, positions, and speeds, but it
does not erase Stage C's quantitative comparison gaps: position p95 is
4.1098 m, speed-error p95 is 5.5051 m/s, and the measured A+B+C mean is
46.1823 ms rather than the paper's 26 ms. Those facts remain documented in
the [Stage C acceptance](stage_c_acceptance.md).
