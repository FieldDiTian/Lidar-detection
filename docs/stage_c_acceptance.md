# Stage C acceptance: Target Tracking

Status: **engineering PASS; commit allowed.**

The final Laguna replay has no blocking failures:

```text
engineering_verdict = PASS
engineering_checkpoint_passed = true
commit_allowed = true
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

This accepts the Stage C implementation and permits its required checkpoint
commit. It does not rename the remaining Section V comparison gaps as a pass.
The compact machine-readable record is
[`stage_c_acceptance.json`](stage_c_acceptance.json).

## Paper dimensional and estimator contract

The paper is neither uniformly 2D nor uniformly 3D:

- Stage A segments 3D LiDAR points through reversible 2D
  range/elevation/label images.
- Stage B consumes 3D clusters and estimates the planar rectangle
  `{x, y, psi, W, L}`.
- Stage C is planar. It estimates
  `[x, y, v, course, yaw_rate]` and consumes only the map-frame position
  measurement `[map_x, map_y]`.

The Stage B body yaw is deliberately not a Stage C measurement. The EKF
`course` state is direction of travel, not vehicle-body heading, which keeps
the implementation aligned with Equations (6) and (7).

The tracker implements the paper's variable-rate CVTR EKF, position-only
measurement update, innovation-covariance Mahalanobis distance,
Hungarian/Munkres global nearest-neighbor assignment, and `M/N` lifecycle.
Table I values are retained:

```text
Qdiag = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag = [5.0, 5.0]
N = 20, Mc = 6, Me = 5
```

The paper does not publish its discrete Jacobian, variable-step Q rule,
initial covariance/kinematics, association gate, dummy assignment cost, or
replay reset rules. The implementation therefore discloses and tests these
choices rather than attributing them to the paper:

- exact coordinated-turn propagation with its straight-motion limit;
- Table I Q interpreted as a 50 ms increment and scaled linearly with sensor
  `dt`;
- chi-square(2), 99% squared gate `9.210340371976184`;
- robust five-position Theil-Sen speed/course initialization over at least
  `0.3 s`;
- confirmation only after initialized kinematics and at least six hits;
- exact sensor-header nanoseconds, with a new epoch before processing a
  backward stamp or a forward measurement gap greater than `0.5 s`;
- replay-stable identity is `(track_epoch, track_id)`.

## Truth isolation and open-world scope

`/transponder/in` and `/perception/tracked_objects` are not subscribed by the
online tracker. The sole `car_id=10` stream is used only for offline Figure
11/12 evaluation and the clearly labelled reference-only Foxglove overlay
accepted in [`foxglove_acceptance.md`](foxglove_acceptance.md).

Laguna is open world. A rear LiDAR can observe an uninstrumented Tesla
Cybertruck when another racecar is ahead. A confirmed track without an id10
match may therefore be another real vehicle, a target fragment, clutter, or a
false track. It is recorded as unresolved with status
`POSSIBLE_NOT_SEMANTICALLY_CONFIRMED`, never as a semantic false positive.
The 24,168 unresolved value in the formal report counts confirmed
track-instances across frames, not 24,168 unique vehicles.

Primary-target selection is disabled by default. The canonical replay proves
that all 960 primary-speed samples are NaN, availability is false, and the
diagnostics report `primary_selection=disabled`,
`primary_truth_assisted=false`. No id10 truth is silently used to choose an
online track.

## Formal replay and wire contract

The accepted input is the already-validated Stage B bag:

```text
stage_b_artifacts/stage_b_f1dbd7f_sdk128_formal960_v2
```

It remains bound to Stage B aggregate SHA-256
`34afa335ff151e0c9c14a17498753f3ed0b44d2bf372094cd5de820614e0688c`
and semantic-stamp SHA-256
`fd97ace20f7d25c45cf6d1b55ea85aa18ef2e28b85087a5a5fb3fa6d3f56130d`.

The Stage C formal bag contains 960 input frames in eight 120-frame windows.
Each of the seven canonical output topics has exactly 960 messages with the
same sensor-stamp sequence. There are zero runtime or accounting failures.
The formal bag identity is:

```text
stage_c_artifacts/stage_c_f0efe5b_final_bound49_formal960_v4

aggregate SHA-256:
d706a09dbb5d26232ef16e70e74a9285e9040a41559b20d0d4e6f1c0e8958826
```

Confirmed-only and all-lifecycle PointCloud2 records are map-frame, planar,
176-byte records. They expose the complete five-state estimate, 5x5
covariance, epoch/id, lifecycle counters, initialized/associated flags,
Stage B source index, innovation distance, and position-covariance trace.
PoseArray and MarkerArray outputs share the same input-driven stamp. Marker
labels visualize every confirmed track's position, course, and speed; they do
not imply semantic identity.

## Laguna tracking result

The evaluation sets remain explicit:

| Set | Scans |
|---|---:|
| all Stage B frames, `S_all` | 960 |
| eligible id10 reference, `S_ref` | 808 |
| Stage B id10 measurements, `S_meas` | 379 |
| confirmed Stage C id10 proxy matches, `S_track` | 388 |
| paired measurement/track scans, `S_pair` | 344 |
| valid differential-speed samples, `S_speed` | 375 |

The tracker reproduces the intended persistence and smoothing effects:

| Metric | Result |
|---|---:|
| Stage B detection probability | 0.4691 |
| confirmed tracking probability | 0.4802 |
| persistent tracked frames without a current Stage B match | 44 |
| unexpected switch while previous ID remained feasible | 0 |
| median planar position error | 1.4573 m |
| p95 planar position error | 4.1098 m |
| median absolute speed error | 0.9324 m/s |
| p95 absolute speed error | 5.5051 m/s |
| signed speed bias | -0.4950 m/s |

The three project comparison checks that remain short are:

```text
p95_position_error_m <= 3.0
p95_absolute_speed_error_mps <= 3.0
paired tracking position p95 <= raw Stage B position p95
```

They are project-created comparison targets, not numeric limits published by
the paper. Figure 12 shows cropped error distributions and explicitly notes
that smooth velocity is obtained at some x/y precision cost. The result
therefore remains `COMPARISON_SHORTFALL`, not `PASS` and not a Stage C
engineering failure. Multi-candidate, open-world Stage B detections dominate
the tails; tightening association solely against id10 would leak truth or risk
merging a racer with the Cybertruck.

## Timing and replay-time qualification

Stage C core latency over 960 frames is `0.6536 ms` mean, `1.9860 ms` p95,
and `4.1203 ms` maximum. The measured A+B+C computational sum is `46.1823 ms`
mean, `72.2542 ms` p95, and `96.2932 ms` maximum. It is within the project's
100 ms maximum safety gate but does not reproduce the paper's `26 ms` mean.

Three independently recorded, runtime-identical bags pass the semantic-time
audit:

- 20x formal replay: 960 frames, seven forward-gap resets;
- 2x slow replay: 960 frames, byte-equivalent normalized track semantics and
  identical IDs to the formal replay;
- 20x four-loop replay: 3,840 frames, three backward-stamp resets and four
  independently reconfirmed epochs.

Every reset has the required empty confirmed-track cleanup and one marker
`DELETEALL`. Runtime errors are zero.

The asynchronous ROS-time prediction topic is intentionally outside the
canonical one-output-per-input evidence. On this derived Stage B bag, `/clock`
arrives about `0.5 s` behind the detection header ordering, so the independent
prediction timer reaches its `0.5 s` horizon and emits an empty fail-safe
cleanup instead of a useful non-empty extrapolation. This does not affect the
canonical EKF or confirmed markers, but it means this bag does not demonstrate
the paper's “last prediction before publication” effect. Foxglove replay must
use the canonical confirmed markers unless a clock/header-aligned demo bag is
created.

An independent noiseless 20 Hz birth probe initialized targets through about
`83.2 m/s` (`299.5 km/h`); birth association breaks near `83.4 m/s`. This
covers the paper Results dataset's stated `160–250 km/h` opponent range in the
synthetic probe, but not the full `310 km/h` vehicle envelope. Laguna itself is
far slower and cannot provide a real-data high-speed proof.

## Build, tests, and tested-source binding

A clean Release rebuild followed by the complete package test suite produced:

```text
462 tests, 0 errors, 0 failures, 1 expected opt-in map-test skip
```

The exact 32.5M-point Laguna map was already exercised and accepted in the
Stage B checkpoint. Independent Stage C review additionally passed 26/26
ASan+UBSan core cases and 47/47 Release core/adapter/time-guard cases.

Before any formal replay process started, the runner bound:

```text
49 behavior-source files
source manifest SHA-256:
dbd52dd0e335cb8399521444c38fbf5dd67a89cca4feaaded003d1a1bddd3ede

27 compilation-relevant files
compiled manifest SHA-256:
45adf31ef137a09fb61e26f7d6b58f87b685da95a6c41b030499337b295fc725

tracker binary SHA-256:
d20cf1ab6785d277e42f998ab3460d7ea5e7a14dfbefb4a3db8a6a5c1d7d0635

tracker config SHA-256:
2f1ede21e9af7eeaef1b6758ca8d6b65aa69c34b08bc71f4f811d8404ce98fcd
```

The full local evidence is retained under `stage_c_artifacts/`. The tested
source manifest embeds SHA-256
`b6f6beb9e91a471e6755639d35b556bd9b324f2a3f9aa023282cd545a0675ee6`.
The final combined acceptance report is:

```text
stage_c_artifacts/
  stage_c_f0efe5b_final_bound49_v4_combined_acceptance.json

SHA-256:
cc9201076b1b60ad825f21d5b9a6206c6b0efdaa34c0a3251233d48cc95560a9
```
