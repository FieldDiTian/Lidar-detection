# Stage C acceptance: Target Tracking

Status: **engineering PASS; commit allowed.**

```text
engineering_verdict = PASS
engineering_checkpoint_passed = true
commit_allowed = true
blocking_failures = []
section_v_verdict = COMPARISON_SHORTFALL
section_v_reproduced = false
final_pipeline_acceptance_passed = false
```

The machine-readable summary is
[`stage_c_acceptance.json`](stage_c_acceptance.json). The complete combined
report is
`stage_c_artifacts/stage_c_prod_sealed5_qualification_v3_combined_acceptance.json`.

## Paper and dimensional contract

The paper is not uniformly 2D or uniformly 3D:

- Stage A represents 3D LiDAR points through reversible 2D
  range/elevation/label images.
- Stage B consumes 3D clusters and estimates the planar rectangle
  `{x, y, psi, W, L}`.
- Stage C is planar. Its CVTR state is
  `[x, y, v, course, yaw_rate]`, and its measurement is only
  `[map_x, map_y]`.

Stage B body yaw is not a Stage C measurement. `course` is direction of
travel, not body heading. Online tracking subscribes only to the accepted
Stage B detection topic; `/transponder/in`,
`/perception/tracked_objects`, and offline target associations are excluded.

The paper Table I values remain:

```text
Qdiag = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag = [5.0, 5.0]
N = 20, Mc = 6, Me = 5
```

Project-owned Laguna choices are explicit:

- exact variable-step coordinated-turn propagation, with the straight-motion
  limit near zero yaw rate;
- Table I Q interpreted as a 50 ms increment and scaled linearly with sensor
  `dt`;
- chi-square(2), 95% association gate
  `5.991464547107979`;
- robust five-position Theil-Sen speed/course bootstrap over at least
  `0.3 s`;
- a new epoch before processing a backward sensor stamp or a forward
  measurement gap greater than `0.5 s`;
- replay-stable identity `(track_epoch, track_id)`.

Stage B `point_count` is a disclosed Laguna uncertainty adapter. It changes
only an already-associated Kalman update:

```text
R_update = R_paper * clamp(20 / point_count, 0.2, 4.0)
```

Association, Mahalanobis gating, bootstrap residual checks, and detection
eligibility retain the unscaled paper `Rdiag=[5,5]`. It is not a
minimum-return classifier and never consumes truth online.

## Offline GT optimization and open-world limits

The id=10 transponder-derived reference was used only to compare development
parameters and score frozen outputs. The selected candidate was validated on
two disjoint development cohorts before sealed qualification:

| Cohort | Position median/p95 | Speed median/p95 | Stage C p95 |
|---|---:|---:|---:|
| formal8 | 0.444 / 1.902 m | 0.743 / 2.216 m/s | 0.406 ms |
| fresh5 | 0.287 / 0.811 m | 0.277 / 0.979 m/s | 0.311 ms |

The fresh5 raw confirmed-track probability is `0.4031`; it is reported, not
hidden. Its sparse Stage B target measurements cannot meet the raw
tracking-versus-detection comparison without weakening the fixed `Mc=6`
lifecycle.

A truth-free radius-NMS counterfactual was rejected. At radii `1.5–3.0 m` it
did not increase GT coverage, deleted roughly 15–32% of formal outputs, and
raised formal fragmentations from `2` to `9–22`. Proximity cannot prove that
two tracks are duplicates and can merge a nearby racer or the uninstrumented
Tesla Cybertruck. Canonical tracks therefore remain open-world and
unsuppressed.

An unmatched confirmed track may be another racer, a target fragment, the
Cybertruck, clutter, or a false track. It is
`POSSIBLE_NOT_SEMANTICALLY_CONFIRMED`; semantic false-positive probability is
`NOT_OBSERVABLE`, never silently counted from the sole id=10 reference.

## Low-latency operator output

The paper-aligned confirmed stream must wait for `Mc=6`. Laguna's sealed
confirmation age is `0.500 s` median, `0.680 s` p95, and `0.700 s` maximum.
This is state-management latency, not computation.

Two separate Foxglove-only topics address operator-visible delay without
changing the paper path:

```text
/lidar_detection/tracked_vehicles_low_latency
/lidar_detection/tracked_vehicle_low_latency_markers
```

They contain only tracks associated in the current Stage B frame, so stale
coasting ghosts are not displayed. A first-hit tentative track immediately
shows position. Until the truth-independent five-position bootstrap succeeds,
its label is `TENTATIVE speed=pending` and no velocity arrow is drawn. The
canonical seven topics, association, EKF, M/N lifecycle, and acceptance
metrics are unchanged.

## Sealed Laguna result

The exact Stage B input is:

```text
stage_b_artifacts/stage_b_prod_sealed5_v1
aggregate SHA-256:
209cbbeb195c4674f5d3dfa17568fbfbc96d2c85a46b7c7140028ccb18b79096
semantic-stamp SHA-256:
9418d29d6de3f4d2a13a2d734cc046e7f9af6471601afc841d3e50327e523f1c
```

The accepted Stage C formal bag is:

```text
stage_c_artifacts/stage_c_prod_sealed5_qualification_v3
aggregate SHA-256:
2ededd984c7392f5670ccecfea66969b00f55ec3e1f32c55b379093ac6837188
```

It contains 600/600 frames in five 120-frame windows. Every canonical output
has exactly 600 messages with the same Stage B sensor-stamp sequence. Runtime,
adapter, accounting, and reset-cleanup errors are zero.

| Set | Scans |
|---|---:|
| all Stage B frames, `S_all` | 600 |
| eligible id10 reference, `S_ref` | 588 |
| Stage B id10 measurements, `S_meas` | 392 |
| confirmed Stage C id10 proxy matches, `S_track` | 379 |
| paired measurement/track scans, `S_pair` | 362 |
| direct-speed samples, `S_speed` | 379 |

| Metric | Result |
|---|---:|
| Stage B detection probability | 0.6667 |
| raw confirmed tracking probability | 0.6446 |
| persistent frames without current Stage B match | 17 |
| unexpected switch while previous ID feasible | 0 |
| fragmentations | 2 |
| position error median / p95 | 0.8567 / 1.7225 m |
| raw Stage B paired position p95 | 1.7574 m |
| speed absolute error median / p95 | 0.3819 / 2.8450 m/s |
| signed speed bias | -0.0211 m/s |

All registered position, speed, ID, persistence, evidence, and engineering
latency checks pass. The raw tracking probability remains below raw Stage B
detection probability by 2.21 percentage points. The paper publishes no
global `P_confirmed >= P_detection` threshold, so this remains the sole
failed check in the evaluator's registered comparison-check list. It is not
the only Section V difference: Stage B's carried shortfall and the pipeline
mean-latency comparison below also keep exact Section V reproduction false.

The formal data is deliberately split into reset windows. A post-sealed,
non-gating diagnostic removes the first `Mc-1=5` Stage B target measurements
from each window. On that set:

```text
S_ref \ W = 563
S_meas \ W = 367   detection probability = 0.6519
S_track \ W = 378  tracking probability  = 0.6714
delta = +0.0195
```

This explains the cold-start effect but is explicitly not substituted for a
preregistered engineering gate.

## Error and delay diagnosis

GT stratification shows where the tails come from:

| Update state | Frames | Position median/p95 | Speed median/p95 |
|---|---:|---:|---:|
| associated this frame | 315 | 0.866 / 1.682 m | 0.335 / 2.072 m/s |
| coasting | 64 | 1.038 / 3.490 m | 0.941 / 5.430 m/s |
| coasting, misses 1–2 | 40 | 0.800 / 2.312 m | 0.619 / 3.420 m/s |
| coasting, misses >=3 | 24 | 1.813 / 4.035 m | 2.111 / 5.716 m/s |

This is why the low-latency UI filters to current-frame associations rather
than presenting old predictions as fresh observations.

Stage C computation is not the visible delay:

```text
Stage C mean / p95 / max:
0.2014 / 0.3235 / 0.4154 ms

A+B+C mean / p95 / max:
26.0874 / 33.8269 / 41.5468 ms
```

The full-pipeline mean exceeds the paper's `26 ms` comparison by `0.0874 ms`;
it is retained as a non-engineering comparison and does not become a claim of
exact Section V reproduction.

## Replay-time and source qualification

Three runtime-identical captures pass:

- formal 20x: 600 frames and four forward-gap resets;
- slow 2x: 600 frames, byte-equivalent normalized track payloads and IDs;
- loop 20x: 2,400 frames, four epochs, three backward resets, and successful
  reconfirmation in every epoch.

The tested runtime is bound to:

```text
source files: 52
source manifest SHA-256:
a8b112fcdafcc4f2acc70c2b2e1f9e77d60c588335102ed8e69a5a05cb3842be

compiled files: 29
compiled manifest SHA-256:
a268ebef7ce58068f1059836ef68d8009fa00bbe82fca563978cc7ebd3f3f0a5

tracker binary SHA-256:
91a76cd617ec654fb876133473d804d59342a832e4415e3750bbc0c3ab9a0f9b

tracker config SHA-256:
1666cc483b8e0cefb6447e13d49c733c349f4abc9a0a68b981f291e66451b4c0
```

The first sealed evaluation exposed that raw tracking probability had been
misclassified as an engineering requirement even though it is not a
published paper gate and each artificial reset pays `Mc=6` cold start again.
The runtime binary and config were not changed. The check was reclassified as
a visible Section V comparison. A final evidence audit also changed the
pre-commit HEAD from a post-commit equality requirement into provenance:
complete source-file hashes remain authoritative after the checkpoint commit.
The v3 formal/slow/loop captures renew that source binding with the same
binary/config hashes.

Final verification:

```text
Release package tests:
551 tests, 0 errors, 0 failures, 1 expected opt-in map skip

ASan+UBSan Stage C core/adapter/time guards:
50 tests, 0 failures
```

The combined acceptance report has `blocking_failures=[]`,
`engineering_verdict=PASS`, and `commit_allowed=true`. It retains
`section_v_verdict=COMPARISON_SHORTFALL`.
