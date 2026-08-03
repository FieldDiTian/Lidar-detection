# Stage C acceptance: run_1 + run_2 paper-aligned final v4b

Status: **engineering PASS; commit allowed.** The paper Section V result is
**NOT_OBSERVABLE**, not PASS and not an engineering failure. The independently
defined project gates remain **PROJECT_GATE_SHORTFALL** and are reported
separately below.

The machine-readable summary is
[`stage_c_acceptance.json`](stage_c_acceptance.json). The sealed Stage C
evidence is under:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/stage_c/
  run1_run2_nms001_motion_adaptive_final_v4b_paper_aligned_v1/
```

The independent full-continuous 1x Section V evaluations are:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/full_online/
  run1_run2_125211e_full_live_1x_v1/
    run1_full_continuous_section_v.json
    run2_full_continuous_section_v.json
```

## Verdict contract

These three result families are intentionally independent:

| Result family | Verdict | Meaning |
|---|---|---|
| Stage C engineering acceptance | **PASS** | Both sealed recordings pass the ROS-bag metric, replay-time, source-binding, and internal-invariance requirements. |
| Paper Section V | **NOT_OBSERVABLE** | Laguna lacks all reference labels and benchmark conditions needed to reproduce Figures 9--11; Figure 12 has measurements but no numeric paper pass gate. |
| Project-defined comparison gates | **PROJECT_GATE_SHORTFALL** | Local regression targets have shortfalls. They neither become paper requirements nor override the engineering PASS. |

Consequently `section_v_reproduced=false` and
`final_pipeline_acceptance_passed=false`. Missing paper observability is never
relabeled as PASS. The paper evaluator found no paper-defined numeric
shortfall; `paper_defined_shortfalls=[]`.

## Scope and input chain

The sealed cohort contains five frozen 12-second windows and 600 Stage B
frames per recording. The same implementation and parameters were developed
and evaluated on this run_1/run_2 cohort, so this is cross-record engineering
regression evidence, **not** a held-out-dataset or held-out-window claim.

| Input | run_1 | run_2 |
|---|---|---|
| Raw information MCAP | `jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` |
| perception-ws decoded LiDAR | `prep_bag/ls_jul_26_3lidar_decoded` | `prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` |
| Frozen frames/windows | 600 / 5 | 600 / 5 |

run_2's original MCAP is used directly for the offline reference. Its
`/perception/tracked_objects` stream supplies 590/590 time-aligned direct
transponder speed references with no side-gap rejection. GT is evaluation-only
and is never a detector or tracker input. The Cybertruck has no GT, so unmatched
tracks cannot be called semantic false positives.

The isolated Stage C tests consume immutable Stage B result bags. Content and
semantic-stamp hashes are bound through the Stage B handoff before the tracker
starts. Those Stage B bags were generated from the original information MCAP
and the existing perception-ws decoded three-LiDAR bag; this repository does
not add another decoder.

Jul26 run_4 remains `DATA_UNAVAILABLE`: its raw MCAP is corrupt at byte offset
799575 and there is no independently validated decoded three-LiDAR bag. This is
an unavailable-input finding, not an algorithm failure or a substitute for
run_2.

The fixed map is
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.

## Paper alignment and publication policy

Stage C remains the paper's planar, variable-step CVTR EKF:

```text
state       = [x, y, v, course, yaw_rate]
measurement = [map_x, map_y]
Qdiag       = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag       = [5, 5]
N/Mc/Me     = 20/6/5
```

Stage B body yaw is not used as course. Production association is map-XY
Mahalanobis GNN with global Hungarian/Munkres assignment and the disclosed
chi-square(2) 95% squared gate `5.991464547107979`.

Laguna retains the one-sided sparse-update extension:

```text
R_update = R_paper * clamp(20 / point_count, 1.0, 4.0)
```

It never lowers covariance below the paper R, and every positive-count
detection remains association eligible. The guarded provisional association
path remains disabled in production.

Canonical publication requires consistent map-frame motion. A weak admitted
track is published through at most two consecutive misses and hidden on the
third; a mature track with at least 20 lifetime hits is published through at
most seven misses. This changes only the truth-free canonical
confirmed/predicted publication, not association or N/M lifecycle. It uses no
GT, transponder ID, fixed target count, front/rear quota, course, body heading,
or semantic class, and it does not cap spatially distinct vehicles.

## Paper Section V result

| Paper item | Status | Evidence boundary |
|---|---|---|
| Figure 9 | `NOT_REPRODUCED` | The same-reference 2.5D benchmark comparison was not run. |
| Figure 10 | `NOT_FULLY_OBSERVABLE` | Laguna has no exhaustive point-semantic vehicle/wall cluster truth. |
| Figure 11 | `NOT_OBSERVABLE` | Signed-distance probability is observed, but semantic false-positive probability is unavailable. The frozen formal windows also have no 75--85 m samples. |
| Figure 12 | `MEASURED_NO_NUMERIC_PAPER_GATE` | Signed position and speed-error distributions are measured; the paper publishes no numeric hard pass threshold. |
| Approximate latency statement | descriptive only | The paper reports approximately 26 ms. Hardware and scan regime are not comparable, so it is not a hard gate. |

The overall paper result is therefore `NOT_OBSERVABLE`. In the frozen formal
captures, Figure 11's 75--85 m field is `NOT_OBSERVABLE` for both recordings.
The full-continuous run_2 artifact adds recording-specific distance coverage,
but does not supply the missing semantic truth required by Figure 11 overall.

Formal A+B+C computational means are `27.869691 ms` on run_1 and
`30.257414 ms` on run_2, both above the paper's descriptive approximate 26 ms.
They remain within the separate engineering latency limits. No exact paper
latency reproduction is claimed.

## Sealed tracking metrics

| Metric | run_1 | run_2 |
|---|---:|---:|
| `S_all / S_ref / S_meas / S_track / S_pair / S_speed` | 600 / 588 / 262 / 234 / 232 / 234 | 600 / 590 / 431 / 289 / 278 / 289 |
| Matched tracks by window | 0, 0, 11, 111, 112 | 0, 102, 112, 75, 0 |
| Tracking probability over all `S_ref` | 39.80% | 48.98% |
| Position median / P95 | 0.325 / 0.959 m | 0.486 / 1.505 m |
| Paired raw Stage B position median / P95 | 0.344 / 1.177 m | 0.522 / 1.464 m |
| Speed error median / P95 | 0.298 / 0.919 m/s | 0.387 / 1.261 m/s |
| Persistent matched frames | 2 | 11 |
| Consecutive feasible ID switches | 0 | 0 |
| Fragmentations / reidentifications after gap | 0 / 0 | 1 / 1 |
| Same-ID gap recoveries | 1 | 8 |
| Stage B raw-ROI observable recall | 261/290 = 90.00% | 311/335 = 92.84% |
| Raw-observable post-cold recall | 234/275 = 85.09% | 285/319 = 89.34% |
| Longest raw-observable missed run | 0 frames | 8 frames |
| Stage C core mean / P95 / max | 0.096 / 0.160 / 0.221 ms | 0.088 / 0.133 / 0.287 ms |
| A+B+C mean / P95 / max | 27.870 / 37.153 / 61.773 ms | 30.257 / 43.716 / 60.997 ms |

run_2's one fragmentation follows a long Stage B measurement dropout: the
previous track was no longer alive before the later identification. It is not
a switch while the previous ID remained feasible. Eight shorter gaps recovered
the same ID.

## Project-defined gates, kept separate

Both datasets have `PROJECT_GATE_SHORTFALL`; these are local project targets,
not paper Section V thresholds and not Stage C engineering blockers.

| Dataset | Stage B project shortfalls | Stage C project shortfalls |
|---|---|---|
| run_1 | `near_abs_x_le_40_recall`, `overall_recall`, `overall_recall_wilson_lower` | `tracking_probability` |
| run_2 | `near_abs_x_le_40_recall` | `paired_tracking_p95_not_worse_than_raw`, `tracking_probability` |

The legacy `comparison_shortfalls` field is retained only as a deprecated alias
for the Stage C project-gate shortfalls.

## Why there is a slow-rate audit

`slow` means **playback-rate invariance**, not low vehicle speed and not a
separate accuracy dataset. The same sealed 600 semantic frames are replayed at
2x and compared with the 20x formal replay. Exact stamps, IDs, and full track
payloads must match. This catches dependence on wall-clock timers, callback
queue timing, or playback rate. It does not improve, average, or replace the
formal metrics and it contributes no paper Section V score.

Each recording passed three content-bound replay modes:

- formal: 20x, 600 frames;
- slow: 2x, the same 600 frames with exact full-payload equivalence;
- loop: 20x, four epochs/2,400 frames with three backward-time resets.

Every replay-time audit passed 37/37 checks. Each loop epoch reconfirmed without
stale IDs.

The fail-closed internal-invariance audit compares the historical baseline and
final candidate:

| Dataset | `/tracked_vehicles_all` | Canonical `/tracked_vehicles` |
|---|---|---|
| run_1 | 600/600 exact; 0 mismatches | changed on 30 frames |
| run_2 | 600/600 exact; 0 mismatches | changed on 21 frames |

This proves that the serialized all-lifecycle payload is unchanged, including
published lifecycle, association, state, and covariance fields. It does not
claim equality for private in-process state or recorder receive timestamps.
The canonical difference proves that the publication fix was active rather
than a no-op. The tested-source verifier independently reopens the bound bags
and recomputes both payload streams and mismatch ordinals.

## Independent full-continuous 1x evidence

The two full online monitors cover continuous A->B->C replays at HEAD
`125211ef52e264a7aa80edde767f20d26405b1ee`. run_1 is strict `PASS`; run_2 is
`SOURCE_LIMITED_COMPLETE` because five decoded timestamp triplets exceed the
fixed 1 ms synchronization gate and one raw odometry bracket exceeds the 20 ms
side-gap limit. This is descriptive Section V evidence and is not substituted
into the sealed Stage C engineering cohort.

| Full-continuous field | run_1 | run_2 |
|---|---:|---:|
| completion | `PASS` | `SOURCE_LIMITED_COMPLETE` |
| `S_all / S_ref / S_meas / S_track / S_pair` | 16,383 / 13,489 / 9,092 / 8,141 / 7,840 | 15,344 / 14,021 / 9,594 / 9,344 / 9,056 |
| `S_ref` coverage | 82.34% | 91.38% |
| Overall Stage B detection probability | 67.40% | 68.43% |
| Overall Stage C confirmed probability | 60.35% | 66.64% |
| Figure 12 position pairs / speed samples | 7,840 / 8,141 | 9,056 / 9,344 |
| Absolute speed error median / P95 / max | 0.302 / 1.667 / 10.997 m/s | 0.329 / 1.831 / 12.518 m/s |

Unlike the frozen windows, run_1 has 51 and run_2 has 287 id=10 `S_ref`
samples at 75--85 m. Stage B detects 51/51 and 263/287 = 91.64%; Stage C
confirms 46/51 = 90.20% and 257/287 = 89.55%. These are
recording-specific id=10 proxy observations with `hard_pass_claimed=false`,
not generalized 80 m semantic proof. The Cybertruck still has no GT, id=10 is
not exhaustive scene truth, and semantic false-positive probability remains
`NOT_OBSERVABLE`.

The run_1/run_2 continuous artifact SHA-256 values are respectively
`99c5fce792dae7338b36062b65db4ff701955e38d23a650002e45754a64bad08`
and `9d571b388367e0c58d81d3905b64ffac0762fa75e1dbf24caae7ac16a60196da`.
Their bound monitor SHA-256 values are respectively
`783e71c94e4c85639026f407e537004f0a4f4f6439a2627bd42dcd81dfcc963b`
and `7ea2877a9fa3a1c66dae91556d84dd6d83121f2a47d8b48713d5051ce8c389be`.

## Frozen source identity and verification

Both sealed datasets bind the same source, binary, and configuration:

```text
pre-commit provenance HEAD:
ca1d663ae0dace27b65e4abf813916b36c12877d
source files / compiled files: 72 / 38
source manifest SHA-256:
e8b6ff1ad8605594d8531879df80b63b3703a5edd8cd2dc473f47f8a2a8a8c84
compiled manifest SHA-256:
9aa17159187fad5236a809ec1f83580742d40c9682814b7648d77187d84faed0
tracker binary SHA-256:
ceeddd2eec70a4b55dccba11cfd0360d54a768e01630d368a135cb2168ba2ed3
tracker config SHA-256:
69a33b91e9ef3b9d6c6a5e8a7548b78298dca370e877cb83802269b650b9ca50
shared runtime binding SHA-256:
b5204c9d090d51dab2806d65aca79e1f3ba2e237c014452bfe94bfc122960ab7
run_1 tested-source manifest:
bda3ef49432cfcc68a9ee19433d2df2ca561cfc5b44e3377255809d07b791406
run_2 tested-source manifest:
d5e9b655edc4762a4beed61e91770419cadfd077092436863a4d0ba237453e46
```

The focused Stage C/full-continuous regression suite reports 134 passed and 21
skipped, with zero errors or failures.
