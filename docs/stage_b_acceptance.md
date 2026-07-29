# Stage B acceptance: Vehicle Detection and Pose Estimation

Status: **engineering PASS; commit allowed.**

```text
engineering_verdict = PASS
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

All observable Stage B engineering and evidence gates pass. The only remaining
Section V comparison shortfall is overall `S_ref` recall:
`392/588 = 0.6667 < 0.70`. This is not relabelled as a pass. Near-field recall,
pose reporting, latency, replay integrity, source identity, calibration
isolation, real-map execution, and the planar wire contract pass.

This is the required Stage B checkpoint in the A -> B -> C sequence. It does
not claim that Stage B alone reproduces the paper's complete Section V result;
velocity is a Stage C quantity and exhaustive false-positive truth is not
available in this open-world Laguna recording.

The compact machine-readable summary is
[`stage_b_acceptance.json`](stage_b_acceptance.json). It binds the full local
combined report by SHA-256 without checking a multi-megabyte per-frame report
into Git.

## Paper dimensional contract

The paper is neither a purely 2D nor a purely 3D pipeline:

- Stage A represents 3D LiDAR points in reversible 2D
  range/elevation/label images.
- Stage B consumes the recovered 3D cluster points, projects them to XY, and
  estimates the planar rectangle `{x, y, psi, W, L}`.
- Stage C uses the planar CVTR state
  `{x, y, v, course, yaw_rate}` with planar `{map_x, map_y}` measurements.

Stage B therefore publishes no height, roll, pitch, or 3D bounding box. The
paper does not state whether its longest-dimension test is XY or XYZ. Because
its target model contains W/L but no height, this implementation discloses an
XY minimum-bounding-rectangle interpretation. It preserves Section III-B REF
and VAR candidates, Equation (5), and tie-to-REF behavior.

## Reused inputs and fixed map

No PCAP decoder was implemented in this repository. Runtime consumes the
existing `perception-ws` decoded three-LiDAR PointCloud2 bag and its Luminar
point schema. Sensor extrinsics and track/reference contracts are reused from
`race_common`.

```text
decoded bag:
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded

raw telemetry bag:
/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap

fixed map:
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

The map has 32,494,754 points and SHA-256:

```text
6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9
```

It is used directly in its native Laguna map frame. No fitted re-anchor or
cross-dataset origin is applied. The synchronized `/bmp/left_boundary` and
`/bmp/right_boundary` paths define the directed REF surface.

## Laguna adaptations and GT isolation

The paper-aligned hard pose remains authoritative for REF/VAR selection and is
followed by three Laguna engineering adaptations:

1. A robust size gate retains a cluster only when its untrimmed planar extent
   is at most `1.10*L` and its MBR-aligned 2%-98% span is at most `L`.
2. Deterministic greedy NMS suppresses duplicate hard-pose hypotheses at fixed
   footprint oriented IoU `>=0.10`.
3. Retained detections use a continuous boundary-evidence center followed by
   a frozen radial/tangential range correction.

The correction was fitted only on 13 development windows using whole-window
leave-one-window-out validation:

| Development metric | Baseline | 13-fold OOF | Frozen model |
|---|---:|---:|---:|
| matched samples | 646 | 648 | 648 |
| position median | 1.0762 m | 0.4818 m | 0.4189 m |
| position P95 | 3.0985 m | 1.5432 m | 1.4677 m |

The frozen parameters are:

```text
range domain: [12, 100] m
radial detector-reference = -0.9048396155951788
                            + 0.007439964410256283 * range
tangential detector-reference = -0.11638297193265519
                                + 0.02439289343425735 * range
```

Below 12 m the correction gain is a smoothstep from the sensor origin; above
100 m coefficient evaluation is clamped. The development artifact records
`sealed_offsets_read=[]`, and the combined assessor checks:

- exact development-bag and evaluation hashes;
- 13 whole-window OOF partitions;
- frozen coefficients equal the live YAML;
- calibration time precedes sealed launch time;
- sealed capture offsets are exactly `526,702,978,1326,1476`;
- capture, launch log, config, result bag, and source hashes agree.

Online code accepts no transponder/tracked-object message, target ID, reference
position or velocity, future frame, run offset, scenario, or association
result. `/transponder/in` is used only offline for development fitting and
acceptance.

## Sealed replay identity and wire contract

The one-time sealed replay contains five 12 s windows and 600 frames. Every
required Stage A/B topic has exactly 600 messages and a shared semantic-stamp
sequence. There are no runtime, pending-cloud, processing, or output
completeness failures.

```text
result aggregate SHA-256:
209cbbeb195c4674f5d3dfa17568fbfbc96d2c85a46b7c7140028ccb18b79096

semantic-stamp SHA-256:
9418d29d6de3f4d2a13a2d734cc046e7f9af6471601afc841d3e50327e523f1c

MCAP SHA-256:
00706df2638a5f120205ed1b813c159410e5ad65d28d806982a5e24f985a091f
```

The output remains planar:

- 5,110 detections in `base_link` using exact 80-byte PointCloud2 records;
- 5,110 corresponding poses in `map`;
- all detection and pose `z=0`, and map-pose `qx=qy=0`;
- one LINE_STRIP rectangle and one heading ARROW per detection;
- zero CUBE markers;
- fixed `L=4.8666334 m`, `W=2.0241857 m`.

## Section V comparison

Figure 11 retains the paper-comparable `S_ref` denominator. Raw-return
observability is diagnostic only and is not an online return-count gate.

| Cohort | Matched / eligible | Recall | Wilson 95% |
|---|---:|---:|---:|
| all `S_ref` | 392 / 588 | 0.6667 | [0.6276, 0.7036] |
| `S_ref`, `abs(x)<=40 m` | 163 / 167 | 0.9760 | [0.9400, 0.9906] |
| raw ROI points `>=1`, diagnostic | 386 / 399 | 0.9674 | [0.9451, 0.9809] |
| raw ROI points `>=10`, diagnostic | 384 / 390 | 0.9846 | [0.9668, 0.9929] |

The near-field comparison thresholds pass. Overall recall remains below 0.70,
so `section_v_verdict=COMPARISON_SHORTFALL`.

For the 392 associated scans, Stage B pose results are:

| Metric | Median/bias | absolute P95 |
|---|---:|---:|
| planar radial position error | 0.9158 m | 1.7749 m |
| base-link signed `x_rel` error | -0.5828 m bias | 1.6789 m |
| base-link signed `y_rel` error | +0.0879 m bias | 1.2359 m |
| map signed `x_map` error | +0.1035 m bias | 1.4254 m |
| map signed `y_map` error | -0.3250 m bias | 1.6436 m |
| directed yaw error | 1.1893 deg | 7.8488 deg |

There are zero directed 180-degree yaw flips. The paper's Figure 12 plots
signed axis-error distributions and does not publish a numeric radial-error
threshold; radial error is retained as a project diagnostic.

Pose metrics are conditional on nearest-member association within the
id=10 target family and are therefore GT-assisted/optimistic for target
selection. The reference anchor is target CG while the detection anchor is a
point-cloud-derived geometric center. The remaining base-longitudinal bias is
reported and is not fitted away on the sealed set.

## Open-world interpretation

The raw bag contains `/transponder/in` for `car_id=10`, converted one-for-one by
`race_common` to `/perception/tracked_objects`. This is a target-racecar CG
proxy, not exhaustive semantic ground truth. An untracked Tesla Cybertruck can
also appear in the rear-LiDAR field of view.

The accepted open-world partition is:

| Classification | Count |
|---|---:|
| all candidates | 5,110 |
| target fragments | 207 |
| ambiguous | 294 |
| unresolved | 4,507 |
| unresolved because reference is unavailable | 102 |
| definite semantic false positive | 0 |

The last row is not a measured zero false-positive rate. Outside-id10
candidates remain unresolved, and semantic false-positive probability is
`NOT_OBSERVABLE` without independent point-level labels.

## Motion and timing

All 600 Stage A outputs in the sealed replay report ego-motion deskew; no set
was dropped. The deskew target is the synchronized three-LiDAR capture
midpoint. Target motion is not compensated.

The accepted 588 `S_ref` scans span about 0.09918 s. Ego CG displacement
removed by deskew has 1.4791 m P95. Remaining uncompensated target motion over
the scan has 1.5372 m P95. Consequently, the paper's blanket
negligible-motion-distortion assumption is not supported for Laguna. This is a
disclosed dataset adapter, not a change to the paper's planar Stage B state.

Stage B processing time over 600 sealed frames is:

| Measurement | Mean | P95 | Maximum |
|---|---:|---:|---:|
| Stage B core | 7.2761 ms | 10.5456 ms | 14.2292 ms |
| Stage B total | 7.2778 ms | 10.5475 ms | 14.2307 ms |

The accepted Stage A P95 is 23.0498 ms. Same-frame arithmetic `A+B` has
25.886 ms mean, 33.578 ms P95, and 41.247 ms maximum; it is explicitly a
computational sum, not a measured end-to-end sensor-to-track delay. Stage C
confirmation delay is evaluated separately.

Replay-time tests also verify slow playback, loop/backward ROS-time epochs,
path reacceptance, and exactly one DELETEALL plus empty PoseArray cleanup per
reset.

## Build, tests, and evidence

A fresh Release build used `LIDAR_DETECTION_BUILD_STAGE_C=OFF`, so Stage C
sources, runtime, and tests cannot contaminate this checkpoint. The tested
source manifest contains 59 files:

```text
base commit:
f564c58ce17e79c11aecf4c9837c6e44385b0fae

manifest SHA-256:
a5327409afe58715acf81ea383ee809ddef2e2c215cc630f1b648a7bf031940a
```

Verification results:

- package JUnit evidence: 30/30 suites, 407 tests, 406 passed, one expected
  real-map opt-in skip;
- `colcon test-result`: 437 tests, 0 errors, 0 failures, one expected skip;
- dedicated exact-map execution: 1/1 passed against the 32.5M-point map;
- dedicated ASan+UBSan Stage B core run: 6/6 suites and 55/55 executed
  tests passed, with only the expected real-map opt-in case skipped and zero
  sanitizer/leak reports;
- all nine compiled GTest binaries and all build/install runtime binaries are
  newer than every tested source;
- all 28 engineering check groups and all evidence-integrity checks pass.

The full combined report is retained locally:

```text
stage_b_artifacts/stage_b_prod_sealed5_v1_combined_acceptance.json
size: 7,626,472 bytes
SHA-256:
342822e97853eac0f07fbcfc8978fc6898770c5621dc21780e5cee9ecf7c5262
```

Critical evidence hashes:

```text
capture:
cd933fc257fdc534fd34fa8b01fbd4aab559741393fb4ca711594860d51ed750

center calibration:
3aa35687e72e164f580ff0eb0e82cdd23ff091bd51a5f2983586b2abd4992087

tested source:
4f7b50ee7cf8a43ce05e041171e98828fa1efda93c91693c5ed850da3235abc8

test evidence:
2c9371839670f3ebbd123b2e459ec34ff3287803e43285db97054359faed4315

sealed launch log:
14e3034a0789e590049007d71e34e1138b4365f268ca4604bf14af00b7b08c99
```
