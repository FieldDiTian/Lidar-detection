# Stage B acceptance: Vehicle Detection and Pose Estimation

Status: **engineering PASS on Laguna Jul26 run_1 and run_2; paper Section V is
not observable from Stage B alone. Local project-gate shortfalls remain.**

```text
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = NOT_OBSERVABLE
section_v_reproduced = false
final_pipeline_acceptance_passed = false
project_gates.status = PROJECT_GATE_SHORTFALL
```

This checkpoint accepts the current Stage B implementation and permits a new
Stage C validation cycle to begin after the Stage B commit. It does not claim
that a detector without temporal tracking has reproduced the paper's final
A+B+C result. The compact machine record is
[`stage_b_acceptance.json`](stage_b_acceptance.json); the previous checkpoint
is retained as
[`stage_b_acceptance_historical_v1.json`](stage_b_acceptance_historical_v1.json).

## Paper-aligned boundary

Stage A reconstructs 3D cluster points from reversible range/elevation images.
Stage B projects each 3D cluster to XY and estimates only the planar rectangle
`{x,y,psi,W,L}`. It has no height classifier, roll/pitch state, or 3D vehicle
box. The output wire remains the 84-byte `scan-end-offset-v1` planar record.

The paper's MBR, reference-line, variance, known-dimension, and track-surface
tests remain the classifier. Laguna adds disclosed operational adapters: a
symmetric 100 m input envelope, fixed-footprint oriented-IoU NMS, and a frozen
point-cloud-derived center correction. The online NMS threshold is `0.01`.
None of these uses GT, a target ID, direction, or a maximum vehicle count.

There is no global, front, rear, side, or per-frame target-count cap. Knowledge
that these recordings contain at most two external vehicles is used only for
offline interpretation. The Cybertruck has no ground truth and is never
labelled a semantic false positive.

### Section V evidence boundary

Stage B cannot by itself reproduce the paper's complete Section V. Its overall
paper status is therefore `NOT_OBSERVABLE`, independent of whether the local
project thresholds pass or fail:

| Paper result | Stage-B status | Evidence boundary |
|---|---|---|
| Fig. 9, comparison with the 2.5D benchmark | `NOT_REPRODUCED` | No same-reference 2.5D benchmark was run, so TPR, PPV, and F1 comparisons are unavailable. |
| Fig. 10, clusters per vehicle and mixed vehicle/wall clusters | `NOT_FULLY_OBSERVABLE` | Laguna is open-world: id=10 is the only telemetered opponent and the Cybertruck has no GT. Exhaustive per-vehicle and wall-cluster truth is unavailable. |
| Fig. 11, detection probability versus signed longitudinal distance | `NOT_OBSERVABLE` from this staged report | The paper reports distance-bin probabilities and range behavior. Global recall and `abs(x)<=40 m` recall are local project gates, not substitutes for that curve. Full continuous A+B+C evaluation is separate. |
| Fig. 12, signed planar pose and speed-error distributions | `MEASURED_NO_NUMERIC_PAPER_GATE` | Stage B reports planar position/yaw diagnostics only. The paper does not publish a `3 m` radial-position pass limit, and speed requires Stage C. |

Consequently, none of the local `70%`, `75%`, Wilson-lower, or `3 m` checks can
produce a paper `COMPARISON_SHORTFALL` or a paper `PASS`. They retain their
original values and outcomes under `project_gates`. The legacy
`comparison_shortfalls` field remains only as a deprecated compatibility alias
with scope
`LEGACY_ALIAS_OF_PROJECT_GATE_SHORTFALLS_NOT_PAPER_SECTION_V`.

## Reused Laguna inputs

No decoder or generic LiDAR primitive was reimplemented here. Each formal
replay opened the original information MCAP and the existing decoded
three-LiDAR MCAP concurrently:

| Dataset | Raw information MCAP | Decoded three-LiDAR bag |
|---|---|---|
| run_1 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` |
| run_2 | `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` |

The fixed map is
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, with
32,494,754 points and SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.
Three-LiDAR decoding comes from `perception-ws`; transforms and vehicle/track
metadata come from `race_common`. `/transponder/in` is offline evaluation only
and is not connected to the detector.

run_4 has a real raw information MCAP, but no independently validated decoded
front/left/right PointCloud2 bag. It is recorded as `DATA_UNAVAILABLE`,
informational only, and is neither an algorithm pass nor an algorithm failure.

## Online replay completeness

Both datasets used five 12-second windows with 120 output frames per window:

| Runtime item | run_1 | run_2 |
|---|---:|---:|
| synchronized Stage A outputs | 600 | 600 |
| Stage B inputs / outputs | 600 / 600 | 600 / 600 |
| diagnostics and both latency topics | 600 | 600 |
| runtime failures / final pending clouds | 0 / 0 | 0 / 0 |

The formal result identities are:

| Dataset | Aggregate SHA-256 | Semantic-stamp SHA-256 |
|---|---|---|
| run_1 | `e8ab59c35aad941c6fb79583eb61d78e6d53bac1ebc42eb2c4443e398d47e76e` | `aacdded3af68f6185af3dbff479625bb9b284d1e743787e6479c3c9c03896cfd` |
| run_2 | `c19502b0b15d7c587a09067c9a1365fab6aeaa44d040568fafa7d94b90c0e5d1` | `3cd685d44feaff25d5cf7aa343fd17017eddc73829711e4fc1c6637828b27839` |

## Local project gates, engineering gates, and measured values

The global/near recall and `3 m` pose limits below are repository-local project
gates, not paper requirements. Their full `S_ref` denominators, numerical
thresholds, and pass/fail outcomes are retained unchanged. The engineering gate
separately checks target recall when the raw three-LiDAR input has at least
three XYZ returns inside the target-oriented ROI. This diagnostic is offline,
does not create an online minimum-return classifier, and cannot replace
`S_ref`.

| Metric | run_1 | run_2 | Gate |
|---|---:|---:|---:|
| all `S_ref` recall | 262/588 = 44.56% | 431/590 = 73.05% | local project >=70%; run_1 `PROJECT_GATE_SHORTFALL` |
| all `S_ref` Wilson lower | 40.59% | 69.33% | local project >=55%; run_1 `PROJECT_GATE_SHORTFALL` |
| `abs(x)<=40 m` recall | 201/298 = 67.45% | 420/579 = 72.54% | local project >=75%; both `PROJECT_GATE_SHORTFALL` |
| `abs(x)<=40 m` Wilson lower | 61.94% | 68.76% | local project >=60%; pass |
| raw ROI points >=3 conditional recall | 261/290 = 90.00% | 311/335 = 92.84% | >=80%; pass |
| position error median / P95 | 0.375 / 1.193 m | 0.891 / 2.043 m | median engineering <=1.5 m; P95 local project <=3.0 m; pass |
| map-frame position P95 | 1.193 m | 2.043 m | local project <=3.0 m; pass |
| directed yaw error median / P95 | 1.076 / 6.781 deg | 1.330 / 3.623 deg | <=15 / 45 deg; pass |
| directed 180-degree flips | 0 | 0 | pass |
| processing latency P95 / max | 4.954 / 6.603 ms | 6.612 / 9.383 ms | <=20 / 50 ms; pass |
| total latency P95 / max | 5.042 / 6.678 ms | 6.735 / 9.533 ms | <=50 / 100 ms; pass |

The exact lineage audit independently joins raw point-time visibility, Stage A
cluster labels, and Stage B output labels:

| Lineage item | run_1 | run_2 |
|---|---:|---:|
| point-time-complete visible frames | 280 | 314 |
| exact Stage A target-label frames | 258 | 299 |
| exact Stage B target-family frames | 249 | 287 |
| Stage B drops after exact Stage A label | 9 | 12 |
| Stage B retention given Stage A label | 96.51% | 95.99% |

Both retention values pass the 95% gate. The assessor also recomputed the full
lineage and NMS witness directly from each result bag and obtained exact report
matches. The engineering verdict is `PASS`; local project-gate shortfalls do
not block the Stage B commit. The paper Section V verdict remains
`NOT_OBSERVABLE` and `section_v_reproduced=false`.

## Duplicate suppression and open-world diagnostics

The formal `0.01` online output contains 1,768 run_1 candidates and 1,072
run_2 candidates. Only 2 and 13 matched frames, respectively, contain more
than one target-family hypothesis. Reapplying NMS offline to these already
post-final survivors loses zero known-target matches, but cannot recover
hypotheses suppressed online and is not an online counterfactual.

As a separate sealed advisory, applying `0.01` to the earlier `0.10` survivor
population suppressed 59/1,860 run_1 and 60/1,159 run_2 candidates with zero
known-target match loss. Other runtime changes mean that advisory must not be
presented as a causal comparison with the current online bags.

Per-candidate capture-time reference partitioning is open-world:

| Partition | run_1 | run_2 |
|---|---:|---:|
| target fragments | 73 | 370 |
| ambiguous | 185 | 65 |
| unresolved external-observation candidates | 1,495 | 617 |
| unresolved-reference candidates | 15 | 20 |

A semantic false-positive rate remains unavailable because only racecar id=10
has telemetry truth and the Cybertruck does not.

## Motion and replay-time diagnostics

The paper's negligible-relative-motion assumption is unsupported here:

| Motion diagnostic | run_1 | run_2 |
|---|---:|---:|
| three-sensor capture span P95 | 99.188 ms | 99.134 ms |
| relative speed P95 | 8.406 m/s | 6.164 m/s |
| uncompensated target-motion residual P95 | 1.527 m | 1.395 m |

Ego motion is deskewed from odometry. Target motion is not derived from GT in
the online detector; temporal motion consistency belongs to Stage C.

The Stage B replay-time/odometry-wait stress case completed 10/10 bundles,
exercised a mean/max odometry wait of
1,275.336/1,455.771 ms, and had a wall/ROS elapsed ratio of 22.3545. The
four-epoch loop produced 40/40 exact cluster-to-detection pairs, three internal
`/clock` backward jumps, three epoch resets, and one exact marker/pose cleanup
pair per reset. Final pending depth and every safety counter were zero.

Both 600-frame wire audits passed. Every detection uses `base_link`, has one
planar map pose, LINE_STRIP rectangle, and heading ARROW at the same semantic
stamp. No CUBE or non-planar detected-vehicle geometry is published.

## Build, tests, and evidence

The sealed Release build is based on Stage A commit
`7103943143562dc3948acdd3ee33bd92849936da`. The Stage B configuration SHA-256
is `b4ef159876f032603d287a43cafb46ed39fd44c7da4174915e2e655060d481e0`;
the detection binary SHA-256 is
`ab5b615921cb17f96a2f80b35d442640372ee5c9ea6a34c88f30221c4d51e1d0`.

Verification completed with:

```text
colcon: 59/59 suites; 1381 cases; 0 errors; 0 failures
default skips: 1 fixed-map opt-in + 33 exact optional Stage C recording tests
exact laguna26_master_consistent.pcd: 1/1 passed and completed
```

The archived final combined assessor returned engineering `PASS`, zero blocking
failures, and `commit_allowed=true`. Its SHA-256 is
`bce1ae73d86ac7fb4bfe9f425412f42d641d14ea22317b513d3da48519d57dc9`.
That archived artifact predates the paper/project terminology migration; its
numeric values and engineering verdict remain authoritative, while its legacy
`COMPARISON_SHORTFALL` label is superseded by this document and the current
assessor contract (`NOT_OBSERVABLE` plus local `project_gates`).
The full report and its immutable companions are archived at:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/stage_b/stage_b_nms001_v1/
```
