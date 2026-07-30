# Stage B acceptance: Vehicle Detection and Pose Estimation

Status: **engineering PASS; Section V comparison shortfall remains.**

```text
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

This checkpoint accepts the online Stage B implementation and allows Stage C
development to begin. It does not claim that Stage B alone reproduces the
paper's final tracking result. The bound machine-readable report is
[`stage_b_acceptance.json`](stage_b_acceptance.json).

## Why candidate count is not a Stage B cap

The paper explicitly reports that its range-image method tends to
over-segment a vehicle and says this is preferable to merging a car with a
wall or merging two close racecars. It delegates persistence and false
candidate rejection to the M/N tracker. Therefore:

- Stage B publishes all geometrically valid on-track candidates.
- There is no global, front, rear, or side target-count cap.
- Lightly overlapping hypotheses are preserved so close-following or
  side-by-side real racecars are not suppressed.
- The recording-specific fact that Laguna contains at most the id=10 racecar
  and one Cybertruck is used only as an offline diagnostic.
- The Cybertruck has no ground truth and is never labelled a false positive.

The visible “multiple targets” and temporal stability requirement are Stage C
acceptance items, not a reason to make Stage B contradict the paper.

## Paper dimensional contract

Stage A maps 3D points through reversible 2D range/elevation/label images.
Stage B consumes recovered 3D cluster points, projects them to XY, and
publishes the planar vehicle pose `{x,y,psi,W,L}`. It publishes no height
classifier, roll/pitch state, or 3D vehicle box.

## Reused Laguna inputs

No decoder or generic LiDAR primitive was reimplemented in this repository.
The formal replay used:

```text
decoded three-LiDAR bag:
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded

raw telemetry bag:
/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap

fixed map:
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
SHA-256:
6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9
```

The three sensor extrinsics and track/reference paths come from
`race_common`. `/transponder/in` is used only for offline evaluation; it is
not an input to the online detector.

## Sealed terminal replay

The formal run used the original raw information bag and the existing decoded
three-LiDAR bag concurrently. It did not use a postprocessed result bag as an
online input.

| Runtime contract | Result |
|---|---:|
| Stage A outputs / Stage B inputs / Stage B outputs | 600 / 600 / 600 |
| diagnostic and latency samples | 600 / 600 |
| runtime or pending-cloud failures | 0 |
| ROS-time epoch resets | 0 |
| Stage B build mode | Release, Stage C disabled |

The capture report binds the installed executables actually resolved by ROS:

```text
package prefix:
/home/roar/Documents/Lidar-detection/install_stage_b_safe_v1/lidar_detection

segmentation_node SHA-256:
1e31ef6a5d5dead0ff1e25b3a00e27f9bec12317cbb42ac8f2f9b2c662481ef8

vehicle_detection_node SHA-256:
b15a44fab2d5ce445a62d9d1d09595b83504f6899b5f0aedac1e45a26eae36e1
```

## Detection, pose, and latency

| Metric | Result | Gate |
|---|---:|---:|
| all `S_ref` recall | 387 / 588 = 65.82% | 70%, **shortfall** |
| `abs(x)<=40 m` recall | 163 / 167 = 97.60% | >=75%, pass |
| position error median / P95 | 1.017 / 1.799 m | <=1.5 / 3.0 m, pass |
| directed yaw error median / P95 | 1.228 / 8.001 deg | <=15 / 45 deg, pass |
| 180-degree directed yaw flips | 0 | 0, pass |
| Stage B processing P95 / max | 10.008 / 23.453 ms | <=20 / 50 ms, pass |
| Stage B total P95 / max | 10.010 / 23.455 ms | <=50 / 100 ms, pass |

The overall recall shortfall is not relabelled as a pass. The raw
observability audit found complete data from all three LiDARs for all 588
reference frames, but only 399 frames had even one raw XYZ return inside the
target-oriented ROI. This 67.86% is a diagnostic proxy, not a classifier.
It shows why the paper's Stage C persistence is necessary for the blind
regions.

## Open-world and motion diagnostics

The 600 frames contain 1,147 Stage B candidates, with a mean of 1.912 and a
maximum of 9 per frame. Offline partitioning yields 111 target fragments, 276
ambiguous candidates, 737 unresolved candidates, and 23 frames without a
resolved reference. Because the Cybertruck has no ground truth, this does not
measure a semantic false-positive rate.

The three-sensor capture spans about 99.18 ms. Laguna's relative target speed
has an 8.115 m/s P95, producing a 1.537 m P95 uncompensated target-motion
translation during a scan. Thus the paper's negligible-relative-motion
assumption is not supported by this data. Ego motion is deskewed; target
motion is not inferred from GT online.

These two diagnostics become explicit Stage C obligations:

1. reject short-lived candidates through GNN motion consistency and M/N track
   management without a target-count cap;
2. preserve confirmed tracks through short raw-return blind regions;
3. evaluate position, speed, continuity, and confirmation delay against GT
   offline.

## Wire contract and tests

The output audit passed for all 600 frames and 1,147 detections:

- exact 80-byte planar PointCloud2 records in `base_link`;
- one planar map pose per candidate at the same semantic timestamp;
- one LINE_STRIP rectangle and one heading ARROW per candidate;
- zero CUBE markers and zero non-planar vehicle geometry.

Verification:

```text
colcon: 470 tests, 0 errors, 0 failures, 1 skipped
exact laguna26_master_consistent.pcd: 1 test passed in 2.881 s
ASAN/UBSAN Stage B core: 56 tests, 0 errors, 0 failures, 1 skipped
```

The sealed evidence lives under
`stage_b_artifacts/stage_b_safe_sealed_v1*`; its aggregate result hash is
`f290826c79fa047daa04acba58ca3bd6c069f77bf6a5aca686ac49e1b7a9ca59`
and its shared semantic-stamp hash is
`9418d29d6de3f4d2a13a2d734cc046e7f9af6471601afc841d3e50327e523f1c`.
