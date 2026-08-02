# Stage B acceptance: Vehicle Detection and Pose Estimation

Status: **engineering PASS on Laguna Jul26 run_1 and run_2; Section V
comparison shortfall remains.**

```text
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

This checkpoint accepts the Stage B implementation and permits Stage C work
to begin. It does not claim that a detector without temporal tracking has
already reproduced the paper's final A+B+C result. The compact machine record
is [`stage_b_acceptance.json`](stage_b_acceptance.json); the previous
single-record checkpoint is retained as
[`stage_b_acceptance_historical_v1.json`](stage_b_acceptance_historical_v1.json).

## Paper-aligned dimensional boundary

Stage A reconstructs 3D cluster points from the reversible range/elevation
images. Stage B projects each 3D cluster to XY and estimates only the planar
rectangle `{x,y,psi,W,L}`. It has no height classifier, roll/pitch state, or
3D vehicle box. The output wire is the 84-byte `scan-end-offset-v1` planar
record; the final float is `measurement_time_offset_s`.

The paper's MBR, reference-line, variance, known-dimension, and track-surface
tests remain the classifier. Laguna adds one disclosed input-domain adapter:
a symmetric 100 m radial gate computed from the original all-return cluster
XY centroid before the expensive track/MBR/REF/VAR fits. This is the operating
envelope shown in the paper's Figure 11, not a front/rear/side vehicle-count
rule.

There is no global, front, rear, side, or per-frame target-count cap. The
recording-specific knowledge that at most two external vehicles are present is
used only for offline interpretation. The Cybertruck has no ground truth and
is never labelled a false positive.

## Reused Laguna inputs

No decoder or generic LiDAR primitive was reimplemented here. Both formal
replays opened the original information MCAP and the existing decoded
three-LiDAR MCAP concurrently:

| Dataset | Raw information MCAP | Decoded three-LiDAR bag |
|---|---|---|
| run_1 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` |
| run_2 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` |

The fixed map was
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, with
32,494,754 points and SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.
Three-LiDAR decoding comes from `perception-ws`; transforms and vehicle/track
metadata come from `race_common`. `/transponder/in` is offline evaluation
only and is not connected to the detector.

run_4 has a real raw information MCAP, but no independently validated decoded
front/left/right PointCloud2 rosbag is available. It is therefore recorded as
`DATA_UNAVAILABLE`, informational only, and neither an algorithm pass nor an
algorithm failure.

## Online replay completeness

Each dataset used five 12-second windows with 120 output frames per window.
For both run_1 and run_2:

| Runtime item | Count |
|---|---:|
| synchronized Stage A outputs | 600 |
| Stage B inputs | 600 |
| Stage B detection frames | 600 |
| detection diagnostics | 600 |
| processing/total latency samples | 600 / 600 |
| runtime failures / pending clouds at end | 0 / 0 |

The result identities are:

| Dataset | Aggregate SHA-256 | Semantic-stamp SHA-256 |
|---|---|---|
| run_1 | `06009f5ea691c0b3e28c1ff168d7477565beb149201c577ab90aaa8ea4c1ab9a` | `aacdded3af68f6185af3dbff479625bb9b284d1e743787e6479c3c9c03896cfd` |
| run_2 | `27351e0a30bf37e394b89bf5059c4863e0a884874390642e62806b5725a11149` | `3cd685d44feaff25d5cf7aa343fd17017eddc73829711e4fc1c6637828b27839` |

## Detection, pose, and latency

The full `S_ref` denominator is retained for the Section V comparison. The
engineering gate separately asks whether the online detector finds the target
when the raw three-LiDAR input contains at least three XYZ returns inside the
target-oriented ROI. That conditional diagnostic does not use GT online and
does not replace `S_ref` in the paper comparison.

| Metric | run_1 | run_2 | Gate |
|---|---:|---:|---:|
| all `S_ref` recall | 248/588 = 42.18% | 423/590 = 71.69% | 70%; run_1 shortfall |
| `abs(x)<=40 m` recall | 188/298 = 63.09% | 412/579 = 71.16% | 75%; both shortfall |
| raw ROI points >=3 conditional recall | 247/290 = 85.17% | 303/335 = 90.45% | >=80%; pass |
| position error median / P95 | 0.357 / 1.179 m | 0.844 / 2.028 m | <=1.5 / 3.0 m; pass |
| directed yaw error median / P95 | 1.026 / 6.986 deg | 1.328 / 3.241 deg | <=15 / 45 deg; pass |
| directed 180-degree flips | 0 | 0 | pass |
| processing latency P95 / max | 4.654 / 6.719 ms | 6.360 / 8.489 ms | <=20 / 50 ms; pass |
| total latency P95 / max | 4.657 / 6.721 ms | 6.361 / 8.491 ms | <=50 / 100 ms; pass |

The engineering verdict is therefore `PASS`, while the unmodified Section V
verdict remains `COMPARISON_SHORTFALL`. Stage C must supply temporal
persistence rather than hiding these misses with a detector count cap.

## Open-world and motion diagnostics

run_1 produced 1,662 candidates; run_2 produced 1,014. Per-candidate
capture-time reference partitioning yielded:

| Partition | run_1 | run_2 |
|---|---:|---:|
| target fragments | 60 | 365 |
| ambiguous | 187 | 66 |
| unresolved external-observation candidates | 1,401 | 563 |
| unresolved-reference candidates | 14 | 20 |

A semantic false-positive rate is unavailable because only racecar id=10 has
ground truth and the Cybertruck does not. The 100 m operating envelope reduced
the id10-excluded diagnostic proxy by 18.9% on run_1 and 40.2% on run_2 without
changing known-target recall or pose. This proxy remains non-gating.

The paper's negligible-relative-motion assumption is not supported on either
record:

| Motion diagnostic | run_1 | run_2 |
|---|---:|---:|
| three-sensor capture span P95 | 99.188 ms | 99.134 ms |
| relative speed P95 | 8.406 m/s | 6.164 m/s |
| uncompensated target-motion residual P95 | 1.527 m | 1.395 m |

Ego motion is deskewed from odometry. Target motion is deliberately not
derived from GT in the online path; motion consistency belongs to Stage C.

## Replay-time and wire robustness

The slow replay exercised real ROS-time waiting: 10/10 bundles completed,
maximum odometry wait was 1,673.446 ms, the wall/ROS elapsed ratio was 22.47,
and every safety counter remained zero. A four-epoch loop then produced 40/40
exact cluster-to-detection pairs. Three internal `/clock` backward jumps
matched three epoch resets, with one marker/pose cleanup pair per reset.

Both 600-frame wire audits passed. Every frame uses `base_link`, every
detection has one planar map pose, LINE_STRIP rectangle, and heading ARROW at
the same semantic stamp, and no CUBE or non-planar vehicle geometry is
published.

## Build and tests

The final Release build used the Stage A commit
`31b0019cbbb79d45a8c537d541f0698b7feb7db8`. The Stage B configuration SHA-256
is `01ec0f2cf3aa16053300109a41dd074d1a83cc293b53827b5836380fe3deafc3`;
the installed detection binary SHA-256 is
`5979f9421431e25e5ebbdbaa6c728e9c2890b8aee362297214afee613c7ee403`.

Verification completed with:

```text
colcon: 52/52 suites; 1008 tests; 0 errors; 0 failures
default skips: 1 fixed-map opt-in + 61 exact optional Stage C recording tests
exact laguna26_master_consistent.pcd: 1/1 passed in 2.673 s
```

The test-evidence auditor requires exact CTest/JUnit coverage, fresh binaries,
the one dedicated 32.5M-point map pass, and exact reasons for every allowed
Stage C skip. Any other skip fails closed.

The 20 MB full combined report and its source/test/provenance companions are
archived outside the repository at
`/media/roar/data1/rosbags/Laguna/lidar_detection_result/stage_b/run1_run2_range100_v1/`;
the compact installed record binds the full report by its SHA-256.
