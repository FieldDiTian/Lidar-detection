# Foxglove A/B/C replay acceptance

> **ARCHIVED V9 DEMO EVIDENCE — NOT THE CURRENT OPERATIONAL ENTRYPOINT.**
> This document preserves the recorded, looped v9 demo audit below. Current
> operation uses two immutable input MCAPs, online A/B/C, no result bag,
> `laguna_foxglove_online.launch.py`, and
> `config/foxglove/laguna_lidar_detection_online.json`. Follow the
> [Laguna online review runbook](laguna_online_review.md). Do not use the demo
> launch or ABC layout below for current online acceptance.

Status: **PASS for the requested replay panel and real Foxglove Desktop
rendering.**

This checkpoint accepts the Foxglove deliverable on top of the separately
committed A, B, and C engineering stages. It does not change the paper-results
verdict: Section V remains `NOT_OBSERVABLE`, not `PASS`, because this Laguna
evidence does not provide the same-reference Figure 9 benchmark, exhaustive
Figure 10/semantic-false-positive truth, or every Figure 11 distance cohort.
The raw confirmed tracking-probability threshold is retained separately as a
local project gate. The
machine-readable summary is
[`foxglove_acceptance.json`](foxglove_acceptance.json).

## Paper-aligned dimensional boundary

The pipeline is not uniformly 2D or 3D:

- A segments 3D LiDAR points through reversible 2D range/elevation/label
  images.
- B consumes 3D clusters and estimates the planar rectangle
  `{x, y, psi, W, L}`.
- C tracks the planar CVTR state `[x, y, v, course, yaw_rate]` from map-frame
  XY measurements.

The input remains the already-decoded `perception-ws` three-LiDAR bag, the
extrinsics remain those from `race_common`, and the only map is
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`. No
decoder or map was reimplemented here.

## Final panel behavior

The committed layout uses `map` as its fixed frame. Its main tab shows Laguna
paths and boundaries, Stage B planar detection boxes/headings, Stage C track
positions and speeds, and A/B/C latency plots. Its diagnostics tab shows the
exact Stage A, B, and C identities and current outcomes.

The default visible tracking layer is the truth-free, current-frame-associated
topic:

```text
/lidar_detection/tracked_vehicle_low_latency_markers
```

It has these explicit semantics:

- a first hit publishes its measured position immediately;
- before position-history kinematics exist, its label is
  `TENTATIVE speed=pending` and it has no velocity arrow;
- after initialization, the label carries speed/course and the velocity arrow
  is enabled;
- a coasting track is absent, so the panel does not display stale ghosts;
- the paper-aligned confirmed `Mc=6` stream remains available as a hidden,
  delayed comparison layer.

`E#:ID#` is an epoch-local tracker identifier, never a transponder `car_id`.
Stage B heading labels remain `YAW=TRACK` or `YAW=VAR`.

## Real Foxglove Desktop evidence

This tracked image is a real Foxglove Desktop render captured while the exact
v9 bag was replaying through `foxglove_bridge`; it is not a layout mock-up.
The screenshot was triggered by the exact bag-bound marker
`CONFIRMED E4:ID1 speed=13.9 m/s course=12.3 deg` at map position
`(527.7459499153341, -731.1911545736245)`. The trigger was 24.4791 m from
the committed camera target, and the screenshot completed 0.474006 s after
that live marker arrived.

Rendering continued during that sub-second interval. The captured frame
visibly contains multiple Stage B vehicle boxes, Stage C velocity arrows and
initialized speed/course labels, including
`CONFIRMED E4:ID10 speed=12.3 m/s course=67.2 deg`, together with the Laguna
paths and A/B/C latency plots:

![Exact-v9 vehicle detection, position, initialized speed, velocity, and latency](images/foxglove_vehicle_speed_runtime_v9.png)

The tracked PNG is 2428 by 1296 pixels, 326,449 bytes, with SHA-256
`ea9680e8cff0f79dbe360951264852a9e1d3e9b4bb3406f4f009d2d77ca513af`.

## Fail-closed GUI runtime audit

The fail-closed collector first bound the committed layout, v9 report, and v9
bag by SHA-256. It indexed all 600 messages and 600 unique stamps on each of
the two visible marker topics. During the same five-second ROS sampling
window it subscribed with `raw=True`, required each live `(stamp, CDR)` to
match that index, selected an initialized in-view state label, and triggered
the screenshot without stopping the replay.

Jazzy/RMW may append only the unique zero padding needed to align a serialized
message to four bytes. The collector therefore accepts either exact bag CDR
or exactly that deterministic transport padding; it rejects field changes,
non-zero padding, extra padding on an already aligned message, and same-stamp
spoofs. The selected low-latency marker was `EXACT_BAG_CDR`. All Stage B
detection markers matched the uniquely allowed `RMW_ZERO_PADDED_BAG_CDR`
form.

The accepted run used Foxglove Desktop 2.56.0, `foxglove_bridge` 3.2.6,
`ROS_DOMAIN_ID=181`, and `ws://127.0.0.1:8765`:

| Runtime check | Result |
|---|---:|
| sample duration | 5.000312 s |
| bridge client count | 1 |
| `/clock` forward/backward steps | 7,074 / 1 |
| low-latency marker rate and matches | 98.1952 Hz; 475 / 475 |
| Stage B detection-marker rate and matches | 98.1748 Hz; 475 / 475 |
| actual `/foxglove_bridge` subscription on both topics | yes |
| selected marker frame/type/action | `map` / `TEXT_VIEW_FACING` / `ADD` |
| marker-to-screenshot completion | 0.474006 s, limit 1.0 s |
| visible/captured canvases | 3 / 3 |

The single backward clock step is the expected boundary of the looped
7.487721 s demo, not a stalled clock.

The ignored machine artifact is
`foxglove_artifacts/gui_acceptance/final_v9_exact_bag_runtime.json`.
Its file SHA-256 is
`719159bfdb1e73382b84c7f5aa4aa81e49d65aa9c6fb00c1ede16d48cfc16620`;
its self-checked document digest is
`b6dbe0bbec14296eec79202226ad1fa3a79135082154ce5febda9e2d877a43a4`.
The runtime validator was rerun against the tracked PNG and returned `PASS`.

The GUI used an isolated clone of the Foxglove profile. The user's existing
profile and layouts were not modified. The replay player, bridge, and isolated
Desktop process were then stopped cleanly; ports 8765 and 9223 were released.

## Truth isolation and open-world meaning

`/transponder/in` and `/perception/tracked_objects` are absent from the online
tracker and demo dataflow. The 588 resolved `/reference/id10_markers` frames
are derived from already-accepted offline evaluation; the remaining 12 frames
publish cleanup only. They never enter the detector/tracker or select a
primary track.

An unmatched local track remains `OPEN_WORLD_UNRESOLVED`. A rear-LiDAR
observation may be the uninstrumented Tesla Cybertruck rather than the
transponder racer, so it is
`POSSIBLE_NOT_SEMANTICALLY_CONFIRMED`, not a proven semantic false positive.

## Truth-free UI source capture

The v3 UI capture replayed the frozen Stage B result through the exact accepted
Stage C binary/config/source:

| Binding | SHA-256 |
|---|---|
| tracker binary | `91a76cd617ec654fb876133473d804d59342a832e4415e3750bbc0c3ab9a0f9b` |
| tracker config | `1666cc483b8e0cefb6447e13d49c733c349f4abc9a0a68b981f291e66451b4c0` |
| compiled-source manifest | `a268ebef7ce58068f1059836ef68d8009fa00bbe82fca563978cc7ebd3f3f0a5` |
| complete source manifest | `a8b112fcdafcc4f2acc70c2b2e1f9e77d60c588335102ed8e69a5a05cb3842be` |
| tested-source manifest | `93cbeca99d3719bbd4488bd724860c1b48e5725ec7bf2303af1b75846e87308a` |

The capture contains 14 exact topics and 21,748 messages. All 600 detection
frames have both low-latency outputs. Across 5,109 fresh track instances,
1,102 correctly report pending speed, 4,007 have initialized kinematics, and
zero are coasting. Runtime logs contain zero blocking errors.

Receive delay from the matching Stage B detection message is:

| UI output | median | p95 | maximum |
|---|---:|---:|---:|
| low-latency cloud | 0.252686 ms | 0.357402 ms | 0.474313 ms |
| low-latency markers | 0.295736 ms | 0.429328 ms | 0.537569 ms |

The ignored bag aggregate SHA-256 is
`bc54af97e87b6a82c6ec5b3eeb40ac76496277338a324f34f008b8355fedcb65`.
The manifest file SHA-256 is
`07922e5cfd6ad831664c205cf0538b565d8ac6a026329eed1db4a9ef3467debd`,
and its semantic digest is
`265b95923710fb7ad77c7667c9fa17c25022eed3e808af48031c8eeaef582138`.
The capture runner SHA-256 is
`92d7408cb3db34b12b16e9604fa8f4371d2a3ae53d28f62bd418acb7c402c571`.
The manifest truthfully records `git_dirty=true` and base HEAD
`b9694fc33b70d4fa87cd21646473c96524fc974d`; it is not represented as a
clean-checkout capture.
This capture is visualization evidence only and cannot change Stage C metrics.

## Audited v9 demo artifact

The self-contained artifact is intentionally ignored by Git:

```text
foxglove_artifacts/laguna_lidar_detection_abc_demo_b9694fc_v9

aggregate SHA-256:
6c22f2c2e43b6cf042d35ea7e463f38e2817538c156c07cfd9c7a47d55c3bd33

report SHA-256:
46034dc4a726a619755fbde9bee212bba85439adccd6aac174c569e208fbfc65

layout SHA-256:
4c8aefebe984864e7d2d173ef55bb53afbe6c269a97635f9c10bf504f5a573cd
```

It is 41,125,130 bytes and contains 21 exact topics, 24,163 messages, and
7.487720992 seconds of receive-time data. Metadata top-level, per-topic,
per-file, and sequential-reader counts all equal 24,163. The 5,390 confirmed
instances and 5,109 fresh UI instances have zero marker-contract errors.
Stage B headings contain 5,020 `YAW=TRACK`, 90 `YAW=VAR`, and zero legacy
ambiguous `REF` labels. Five complete path/boundary triplets were selected from
168 valid raw-bag triplets.

The MCAP SHA-256 is
`88a6a0eb802e50d17d114c7cd49dc00b1ede64347d17c3a2aff262b060ff6709`;
the metadata SHA-256 is
`8b7b1ad1af028c95f23810bb1925d5616ade9875cac4572b3ee90912f509e051`.

Jazzy's Python sequential writer emitted the known doubled per-file metadata
count during generation. The builder accepts only that exact 2x defect,
normalizes it to 24,163, rereads the serialized metadata, and rejects every
other mismatch.

## Archived reproduction record (do not use for current online review)

The commands below are preserved only to explain how the historical evidence
was produced. They use a recorded result/demo bag and the non-following ABC
layout, so they are explicitly invalid for the current operational workflow.
Use [Laguna online review](laguna_online_review.md) instead.

The builder refuses to overwrite an existing output:

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/perception-ws/install/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source install/setup.bash

python3 scripts/build_foxglove_demo_bag.py \
  --stage-b-bag stage_b_artifacts/stage_b_prod_sealed5_v1 \
  --stage-c-bag stage_c_artifacts/stage_c_prod_sealed5_qualification_v3 \
  --stage-c-ui-bag foxglove_artifacts/laguna_foxglove_ui_capture_b9694fc_v3 \
  --stage-c-ui-capture foxglove_artifacts/laguna_foxglove_ui_capture_b9694fc_v3_manifest.json \
  --raw-bag /media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap \
  --stage-b-evaluation stage_b_artifacts/stage_b_prod_sealed5_v1_evaluation.json \
  --output-bag foxglove_artifacts/laguna_lidar_detection_abc_demo_b9694fc_v9 \
  --output-report foxglove_artifacts/laguna_lidar_detection_abc_demo_b9694fc_v9_report.json
```

Start the local-only bridge and slow looped replay:

```bash
export ROS_DOMAIN_ID=181
ros2 launch lidar_detection laguna_foxglove_demo.launch.py \
  bag:=/home/roar/Documents/Lidar-detection/foxglove_artifacts/laguna_lidar_detection_abc_demo_b9694fc_v9
```

Connect Foxglove to `ws://127.0.0.1:8765`, then import
[`laguna_lidar_detection_abc.json`](../config/foxglove/laguna_lidar_detection_abc.json).
The launch defaults to `rate=0.1`, `loop=true`, and a 10,000-message read-ahead
queue. Replay slowdown does not change accepted A/B/C output.

## Test result and remaining Results gap

The final installed-source build and complete registered package suite passed:

```text
603 tests, 0 errors, 0 failures, 1 expected opt-in exact-map skip
```

The Foxglove builder/UI/GUI evidence suite also passed 66/66 direct tests. Its
21 builder tests are part of the registered package suite; 45 UI/GUI
capture-only tests were run directly. The Stage C tested-source manifest
independently reverified with no failures after the Foxglove changes.

Stage C engineering metrics remain:

| Metric | median/mean | p95 | maximum |
|---|---:|---:|---:|
| position absolute error | 0.856725 m | 1.722481 m | 4.6384 m |
| speed absolute error | 0.381933 m/s | 2.845009 m/s | 10.5539 m/s |
| tracking core latency | 0.201429 ms mean | 0.323475 ms | 0.415404 ms |
| A+B+C computational latency | 26.087437 ms mean | 33.826929 ms | 41.546776 ms |

Those position/speed/engineering latency gates pass. The local tracking
probability project gate remains short (`0.6446` versus `0.6667`). This does
not define a paper failure: Figure 12 publishes distributions without a
numeric pass threshold, while the measured `26.0874 ms` pipeline mean and the
paper's approximately `26 ms` result use non-equivalent hardware/scan regimes
and are reported only as a descriptive relation. Paper Section V therefore
remains `NOT_OBSERVABLE`.
