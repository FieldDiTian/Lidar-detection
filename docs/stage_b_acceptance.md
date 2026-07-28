# Stage B acceptance: Vehicle Detection and Pose Estimation

Status: **engineering PASS; commit allowed.**

The formal Laguna replay has zero blocking failures:

```text
engineering_verdict = PASS
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

This is the required Stage B checkpoint, not a claim that Stage B alone
reproduces all of Section V. The remaining detection-probability shortfalls and
the paper's velocity result stay explicit and are evaluated again after Stage C
tracking. Stage C may begin only after this checkpoint is committed.

The compact machine-readable result is
[`stage_b_acceptance.json`](stage_b_acceptance.json). It binds the full local
combined report by SHA-256 without checking a 26 MB per-candidate report into
Git.

## Paper dimensional contract

The paper is not simply “2D” or “3D”:

- Stage A segments 3D LiDAR points through 2D range/elevation/label images
  whose pixels retain the original 3D points.
- Stage B consumes 3D cluster points, projects them to XY, and estimates the
  paper's planar rectangle `{x, y, psi, W, L}`.
- Stage C uses the planar CVTR state
  `{x, y, v, course, yaw_rate}` and planar `{x, y}` measurements.

Stage B therefore does not estimate height, roll, pitch, or a 3D bounding box.
The paper does not resolve whether its “longest dimension” test is XY or XYZ.
Because the target model contains W/L but no height, the implementation
discloses an XY minimum-bounding-rectangle interpretation. Fewer than three
non-collinear XY points are rejected only as a mathematical pose degeneracy;
there is no invented minimum-return, height, PCD-distance, or semantic size
classifier.

The implementation follows Section III-B's planar track-surface
classification, REF and VAR candidates, Equation (5), and the specified
tie-to-REF behavior.

## Reuse and fixed inputs

No decoder was implemented in this repository. The runtime consumes the
existing `perception-ws` decoded three-LiDAR PointCloud2 bag and reuses its
Luminar point schema. Vehicle extrinsics and track/reference contracts come
from `race_common`.

The only accepted map is:

```text
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

It contains 32,494,754 points and has SHA-256:

```text
6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9
```

The map is used directly, with no fitted re-anchor or cross-dataset origin.
The synchronized `/bmp` left/right boundaries define the directed REF surface.

## `/transponder/in` and the Cybertruck

The raw bag contains 12,436 `/transponder/in` messages for `car_id=10`.
`race_common` converts these one-for-one to
`/perception/tracked_objects`, which supplies the target-racecar CG pose proxy.

This telemetry is not exhaustive semantic ground truth. Laguna can also
contain an untracked Tesla Cybertruck observation vehicle, including in the
rear-LiDAR field of view when another racecar is ahead. Consequently, a
detection outside the id=10 footprint is never labelled a semantic false
positive merely because it has no id=10 match.

The accepted open-world audit partitions all 21,156 candidates:

| Classification | Count |
|---|---:|
| target fragments | 509 |
| ambiguous | 195 |
| unresolved | 16,391 |
| unresolved because reference is unavailable | 4,061 |
| definite semantic false positive | 0 |

The final row is not a measured zero false-positive rate. The semantic
false-positive probability is `NOT_OBSERVABLE` without independent
point-level labels. Structural joins still fail closed; 152 reference
side-gap frames are explicitly retained as `unresolved_reference`.

## Formal replay and wire contract

Eight windows produced 960 frames. Each of the nine Stage A/B output topics has
exactly 960 messages and a shared semantic-stamp sequence. There are no
runtime, pending, processing, or output-completeness failures.

The result bag identity is:

```text
aggregate SHA-256:
34afa335ff151e0c9c14a17498753f3ed0b44d2bf372094cd5de820614e0688c

semantic-stamp SHA-256:
fd97ace20f7d25c45cf6d1b55ea85aa18ef2e28b85087a5a5fb3fa6d3f56130d
```

The output is intentionally planar:

- 21,156 detections in `base_link`, exact 80-byte PointCloud2 records;
- 21,156 corresponding poses in `map`;
- `z=0`, map `qx=qy=0`;
- one LINE_STRIP rectangle and one heading ARROW per detection;
- no CUBE or implicit 3D box marker;
- fixed `L=4.8666334 m`, `W=2.0241857 m`.

## Section V comparison

Figure 11 keeps the primary `S_ref` denominator. Raw-return observability is
diagnostic only and never changes the online classifier or denominator.

| Cohort | Matched / eligible | Recall | Wilson 95% |
|---|---:|---:|---:|
| all `S_ref` | 379 / 808 | 0.4691 | [0.4349, 0.5035] |
| `S_ref`, `abs(x)<=40 m` | 212 / 341 | 0.6217 | [0.5691, 0.6715] |

These values are below the frozen project comparison targets, so the Section V
verdict remains `COMPARISON_SHORTFALL`. For context only, the
`raw_roi_points>=10` observable stratum is 274/288 = 0.9514; this is not a
replacement Figure 11 denominator.

For the 379 associated scans, the Stage B pose results are:

| Metric | Result |
|---|---:|
| median planar position error | 0.9918 m |
| p95 planar position error | 3.8804 m |
| median directed yaw error | 2.1890 deg |
| p95 directed yaw error | 10.5707 deg |
| directed yaw flip rate | 0.00264 |

The paper's Figure 12 reports signed axis distributions and does not publish a
numeric radial-position-error threshold. Velocity error is a Stage C result,
not a Stage B quantity.

## Timing qualification

Stage B core latency over 960 frames is 6.4070 ms mean, 10.4159 ms p95, and
19.4696 ms maximum. End-to-end Stage B latency is 6.4087 ms mean, 10.4181 ms
p95, and 19.4712 ms maximum.

The paper's blanket negligible-motion-distortion assumption is not supported
on this Laguna subset: the decoded scan spans 0.098997 s, reference-resolved
relative speed has 13.5531 m/s p95, and the ego-fixed apparent planar
distortion has 1.7110 m p95. Deskew is not applied. This is reported as an
advisory because the paper provides no numeric distortion gate.

ROS-time tests also pass:

- slow 0.02x replay, maximum odometry wait 249.258 ms;
- 48/48 cluster-to-detection pairing through loop replay;
- three internal backward jumps and four epochs;
- path reaccepted and processing resumed in every epoch;
- each reset publishes exactly one DELETEALL plus one empty PoseArray cleanup.

## Build and tests

A fresh Release build was configured against the exact tested-source manifest:

```text
57 files
manifest SHA-256:
6cee2cfe89d853132c92776ee42fc7cfa28a60891c4d4ad74ce6866c4bd485bb
```

Verification results:

- `colcon test-result`: 344 tests, 0 errors, 0 failures, 1 expected skip;
- default JUnit evidence: 28/28 suites, 315 passed, only the opt-in exact-map
  test skipped;
- dedicated exact-map execution: 1/1 passed against the 32.5M-point map;
- all compiled and installed runtime binaries are newer than the tested
  source;
- 28/28 engineering checks and all evidence-integrity checks pass.

The full combined report is retained locally at:

```text
stage_b_artifacts/
  stage_b_f1dbd7f_sdk128_formal960_v2_combined_acceptance.json
```

Its SHA-256 is:

```text
680dbd50a5b957890648add757a4ed149c4e4b7513a18c632b9f6dc5e7025157
```
