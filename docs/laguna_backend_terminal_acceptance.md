# Laguna backend terminal acceptance

Date: 2026-07-30

This document covers the backend only. Foxglove, saved layouts, and all other
frontend work are intentionally outside this acceptance.

## Runtime contract

The accepted run starts the composed Stage A/B/C nodes first, then plays the
original information MCAP and the existing `perception-ws` decoded three-LiDAR
bag against the same ROS clock:

- original information:
  `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap`
- decoded LiDAR:
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded`
- map:
  `/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
- map SHA-256:
  `6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`

The recorded result MCAP is diagnostic output only. It is never an input to the
online algorithm.

The online path uses scan-end state time. Stage A carries each retained point's
capture offset, Stage B carries each detection's mean capture offset, and Stage
C applies that offset exactly once using integer nanosecond epoch arithmetic.
Rejected frames do not advance either the sensor-time epoch or the tracker.

## Evidence

Five-window accuracy and latency capture:

`stage_c_artifacts/stage_c_live_original_scanend_backend_final_v1`

- 5 windows x 120 frames = 600 frames
- every one of the 17 Stage A/B/C output topics has exactly 600 messages
- input, valid, and output counters are all 600
- adapter errors: 0
- processing errors: 0
- four deliberate inter-window gaps produce exactly four tracker epoch resets
- result aggregate SHA-256:
  `2d121717aef1b4ceb0c4fb7f59b57278c891b09af8c35dd7ce0b4c19470f8158`
- semantic-stamp SHA-256:
  `3cf43757db50eb936edb2ada561465bcc539c535b96c39d09771aae273889101`

Continuous-flow capture:

`stage_c_artifacts/stage_c_live_original_scanend_backend_continuous60_v1`

- 600 frames over 59.900 s of sensor state time
- nominal frame interval median: 99.999998 ms
- frame interval minimum/maximum: 99.997958/100.001198 ms
- no semantic gap above 150 ms
- every latency, canonical-track, all-track, and tracking-diagnostic topic has
  exactly 600 messages
- maximum wall-arrival gap across those topics: 130.577 ms
- wall-arrival gaps above 150 ms: 0
- `/clock` has one 3.942 s startup prefill hold, followed by one uninterrupted
  62.050 s moving segment
- moving-clock rate median: 0.999913x
- moving-clock rate P05/P95: 0.989814x/1.010581x
- no tracker epoch reset, adapter error, or processing error

### Terminal replay recheck

The backend was rechecked after the frontend was frozen.  A one-player
multi-input experiment was deliberately rejected: globally ordered raw and
LiDAR messages do not provide the future odometry bracket required to deskew
the complete scan, and the run emitted `unbracketed_pose` diagnostics.  The
accepted runtime therefore keeps the two immutable input bags separate, uses
only the raw player as the `/clock` publisher, pre-fills the causal odometry
model, and releases the decoded player only after all three reliable DDS
edges are stable.

The first recheck also identified a measurement artifact rather than a
publisher outage.  The result recorder's former 512 MiB cache filled about
45 s into the window and paused its own callbacks for about 416 ms while an
independent live `/lidar_detection/tracked_vehicles` subscriber remained near
10 Hz.  The runner now uses a 2 GiB cache so the evidence MCAP is flushed only
after the online window has ended.

Fresh post-fix evidence:

`stage_c_artifacts/stage_c_live_original_terminal_recheck60_cache2g_v1`

- exact same A/B/C component and parameter-file SHA-256 values as the formal
  five-window result
- 600 semantic frames over 59.900 s
- all 17 A/B/C output topics: 600 messages each
- all segmentation, detection, and tracking diagnostics: level 0
- motion-compensation drops, synchronization drops, queue drops, pending
  overflows, adapter errors, processing errors, and epoch resets: 0
- semantic interval median/minimum/maximum:
  99.999998/99.997958/100.001198 ms
- maximum evidence-recorder arrival gap: 147.822 ms
- evidence-recorder arrival gaps above 150 ms: 0
- moving-clock rate median/P05/P95:
  0.999977x/0.990166x/1.010151x
- canonical target-count histogram: `0:116, 1:71, 2:413`; the maximum of two
  remains an observed Laguna result, not a count cap
- minimum separation when two canonical targets exist: 17.084 m
- full A/B/C compute latency mean/median/P95/max:
  30.289/30.003/36.714/90.558 ms
- offline replay clock minus canonical semantic stamp
  median/P95/max: 79.572/89.596/139.560 ms; this includes replay odometry
  headroom and is not the algorithm compute latency

### Recorder-free online terminal recheck

The runner also supports a strict online-only mode.  In this mode `--output`
must be omitted, `ros2 bag record` is never started, and no result MCAP is
created.  The original information MCAP remains the only `/clock` publisher;
the existing decoded three-LiDAR MCAP remains a separate clock-less player.

The 2026-07-30 recheck used one continuous `526:60` window:

```bash
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source /home/roar/Documents/Lidar-detection/install_online_frontend_v1/setup.bash
export ROS_DOMAIN_ID=198
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

python3 /home/roar/Documents/Lidar-detection/scripts/run_stage_b_windows.py \
  --pipeline stage-c \
  --execution-mode composed \
  --raw-bag /media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap \
  --decoded-bag /media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded \
  --log-directory /tmp/laguna_live_backend_20260730_v2 \
  --window 526:60 \
  --repository /home/roar/Documents/Lidar-detection \
  --segmentation-config /home/roar/Documents/Lidar-detection/config/laguna_segmentation.yaml \
  --stage-b-config /home/roar/Documents/Lidar-detection/config/laguna_vehicle_detection.yaml \
  --stage-c-config /home/roar/Documents/Lidar-detection/config/laguna_target_tracking.yaml \
  --live-only
```

An independent terminal subscriber, started before the runner and not
connected to any algorithm input, observed:

- Stage A cloud, Stage B detections, Stage C canonical tracks, ego markers,
  all three diagnostic topics, and all three latency topics: 600 messages each
- every Stage A/B/C diagnostic maximum level: 0 for all 600 frames
- canonical target-count histogram: `0:116, 1:71, 2:413`
- canonical semantic interval median/P95/max:
  99.999998/100.000409/100.001198 ms
- canonical wall-arrival interval median/P95/max:
  100.018/116.939/132.877 ms
- wall-arrival gaps above 150 ms: 0
- Stage A latency mean/P95/max: 23.049/28.428/31.371 ms
- Stage B latency mean/P95/max: 6.746/8.577/9.977 ms
- Stage C latency mean/P95/max: 0.087/0.123/0.249 ms
- runner terminal result: `result_bag_created: false`,
  `expected_semantic_frames: 600`

This is the backend acceptance path to use before starting any Foxglove
frontend.  Empty canonical arrays are valid 10 Hz frames and remain visible to
the subscriber; they are not data outages.

## Stage B result

The scan-end Stage B evaluator processed all 600 frames and 1,133 detection
references without using a header-time fallback. Fourteen references required
the explicitly bounded sparse-GT extension; the maximum observed side gap was
0.373719 s under the 0.4 s limit.

- reference frames: 588
- associated frames: 389
- near-range recall, `abs(x) <= 40 m`: 164/168 = 0.976190
- map position error median/P95: 0.869/1.776 m
- directed yaw error median/P95: 1.224/8.161 deg
- directed yaw flips: 0
- Stage B latency mean/median/P95/max: 6.421/6.520/8.965/12.065 ms

The evaluator's only failed check is global recall
`0.661565 < 0.70`. The paper does not define this 0.70 threshold. The Laguna
cohort is dominated by far rear observations and contains no labelled
75--85 m forward samples, so this result is retained as an explicit project
comparison shortfall rather than hidden by retuning the gate.

An advisory join to the existing raw-return observability audit explains the
misses: of 194 misses with known raw support, 180 have no target-ROI return and
five have only one or two points. Thus 185/194 misses cannot meet the
three-point structural minimum for a planar pose. Conditioned on at least
three raw target-ROI points, recall is 380/389 = 0.976864. Expanding the
association gate from 5 m to 8 m recovers only five frames, so the production
gate is not widened.

Stage B is a candidate layer and intentionally preserves the paper's
over-segmentation bias. In this capture it has a maximum of nine raw candidates
in one frame. Those candidates must not be rendered or consumed as final
vehicles.

## Stage C result

The formal Stage C evaluator accepts the real ROS bag evidence with no
engineering failures:

- confirmed id=10 track frames: 369
- paired raw/tracked frames: 349
- raw position error median/P95: 0.863/1.698 m
- tracked position error median/P95: 0.606/1.641 m
- speed absolute error median/P95/max: 0.398/2.044/3.130 m/s
- consecutive ID switches: 0
- fragmentations: 0
- tracking gaps recovered with the same ID: 5
- Stage C latency mean/median/P95/max:
  0.122/0.116/0.184/0.282 ms
- full pipeline latency mean/median/P95/max:
  28.079/28.583/36.307/41.760 ms

The 28.079 ms value is the direct per-frame sum of Stage A/B/C computation,
not replay queue residence: synchronization drops, processing-queue drops,
odometry waits, and Stage B pending overflows are all zero.

The paper's blind-spot persistence effect is present: in the `[-50,-40) m`
rear bin Stage B has 0/19 detections while Stage C retains 14/19 confirmed
tracks.

The canonical output target-count histogram over the five-window capture is
`0:224, 1:96, 2:280`; it never exceeds two for this Laguna scene. This is an
observed result, not an online count cap. A four-target unit test verifies that
four physically valid targets remain reportable. When two canonical targets
are present, their minimum separation is 17.646 m, so there are no close-range
duplicate final boxes.

The continuous capture has only eight target-count transitions in 595
within-segment adjacent pairs. Empty target arrays are still published as valid
frames; they are not dropped messages.

Cybertruck has no ground truth. Tracks outside the id=10 gate therefore remain
`OPEN_WORLD_UNRESOLVED`; they are not labelled false positives and are never
suppressed by an online scene-count prior.

## Paper alignment and limits

The implementation follows the paper's dimensional contract:

- Stage A processes 3D points through reversible 2D range/elevation/label
  images.
- Stage B estimates the planar fixed rectangle
  `{x, y, psi, width, length}` from 3D clusters.
- Stage C is the planar position-only CVTR state
  `{x, y, speed, course, yaw_rate}`; course is not body heading.

The current Laguna evidence reproduces the paper's tracking trends: lower
position error after filtering, smooth direct-speed estimates, blind-spot
persistence, and bounded processing below both the paper's 50 ms reference
scan latency and this capture's 100 ms scan period. It does not claim a
complete reproduction of Section V:

- the paper's 26 ms mean was measured on a different Hydra/20 Hz/Xeon setup;
  this Iris/10 Hz run measures 28.079 ms
- this cohort has no labelled forward 75--85 m samples
- Cybertruck has no semantic ground truth, so a semantic false-positive rate
  is not observable
- the paper's Stage A TPR/PPV/F1 and benchmark comparisons require a labelled
  point dataset that is not present in this Laguna capture

## Tests

- backend CTest suite excluding frontend tests: 42/42 passed
- targeted scene-audit tests: 5/5 passed
- ASan/UBSan deskew, CVTR, measurement-adapter, and epoch-guard tests: 4/4
  passed
- `git diff --check`: passed before commit
