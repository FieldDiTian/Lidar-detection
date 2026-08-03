# Stage C acceptance: run_1 + run_2

Status: **engineering PASS; commit allowed.** Exact paper Section V
reproduction remains **COMPARISON_SHORTFALL**.

The machine-readable summary is
[`stage_c_acceptance.json`](stage_c_acceptance.json). The immutable bags,
capture manifests, evaluations, replay-time audits, and tested-source manifests
are under:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/
  stage_c/run1_run2_blind6_v2/
```

## Scope and input chain

Both recordings use one Release tracker binary and one configuration. Each has
an immutable cohort of six 12-second windows. v2 tuning and A/B selection used
this same cohort, so the final result is a source/runtime/artifact-bound
cross-record engineering regression, **not** held-out window or dataset
generalization. The inherited `blind6` text in contract profiles and evidence
paths is only a historical identifier. run_4 has data, but still lacks an
independently validated decoded three-LiDAR bag and is not substituted for
run_2.

run_2's original MCAP is present and was used:

| Input | run_1 | run_2 |
|---|---|---|
| Raw information MCAP | `jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` |
| perception-ws decoded LiDAR | `prep_bag/ls_jul_26_3lidar_decoded` | `prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` |
| Frozen frames/windows | 720 / 6 | 720 / 6 |

The input chain has two deliberately separate layers:

1. The upstream Stage B composed captures opened the original information MCAP
   and the existing perception-ws decoded LiDAR bag concurrently. No GT,
   transponder association, target-count cap, or front/rear quota entered A/B/C.
2. The isolated Stage C formal/slow/loop tests consumed the corresponding
   immutable Stage B result bag. Its aggregate and semantic-stamp hashes are
   checked against the Stage B handoff before the tracker starts. This freezes
   Stage C input for causal A/B and replay-equivalence testing; it is not
   presented as the later full-continuous online A+B+C replay.

The fixed map remains
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.

## Paper alignment and Laguna extension

Stage C remains planar, matching the paper:

```text
state       = [x, y, v, course, yaw_rate]
measurement = [map_x, map_y]
Qdiag       = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag       = [5, 5]
N/Mc/Me     = 20/6/5
```

Stage B body yaw is not used as motion course. Production association uses only
`[map_x,map_y]`, the paper base `R=diag(5,5)`, the disclosed 95% two-dimensional
Mahalanobis gate, and global Hungarian/Munkres assignment. Bootstrap residual
checks also use the unscaled paper R.

Laguna adds one-sided uncertainty weighting only after an association has
already been selected:

```text
R_update = R_paper * clamp(20 / point_count, 1.0, 4.0)
```

Thus a box with fewer than 20 points can pull an established state less, while
a dense box never receives covariance below the paper R. Every positive-count
Stage B detection remains association eligible; point count is not a classifier.
This truth-free change removed run_1's 34-frame fragmentation chain without
limiting the number, direction, or class of tracks.

A guarded provisional pre-bootstrap association path exists for controlled
experiments, but the production configuration keeps it disabled, so no such
edge can be selected in the accepted runtime. No provisional velocity or state
is published or serialized as official CVTR output.

Canonical publication remains a truth-free output policy: it requires
consistent map-frame motion or repeated strong vehicle-scale geometry, and it
suppresses only a physical conflict between an older coasting track and its
nearby rebirth. It does not cap spatially distinct vehicles. The Tesla
Cybertruck has no GT, so unmatched tracks remain semantically unresolved rather
than being labelled false positives.

## Raw observability

The raw-return audit separates an algorithm miss from a target absent from the
decoded LiDAR. Its engineering denominator is fixed before detector/tracker
output is read: `S_ref` frames with at least three raw XYZ returns in the
target-oriented ROI.

| Dataset | All `S_ref` | Raw-observable | Stage B matched | Stage B recall | Stage C post-cold recall |
|---|---:|---:|---:|---:|---:|
| run_1 | 707 | 481 | 457 | 95.01% | 423/456 = 92.76% |
| run_2 | 688 | 368 | 357 | 97.01% | 314/353 = 88.95% |

Among continuity-qualified windows, both datasets have a zero-frame longest
missed run after the first confirmed track. The difficult rear windows contain
almost no target returns: run_1 has only 4 and 11 raw-observable frames in its
first two windows; run_2 has 0, 0, and 8 in its first three. Admitting tiny
clusters would mainly reintroduce the short noise splashes rejected during
development. Raw observability never replaces the all-`S_ref` Section V
denominator.

## Final tracking metrics

| Metric | run_1 | run_2 |
|---|---:|---:|
| `S_ref / S_meas / S_track / S_pair` | 707 / 580 / 428 / 408 | 688 / 357 / 314 / 313 |
| Matched tracks by window | 0, 0, 100, 112, 112, 104 | 0, 0, 0, 113, 113, 88 |
| Tracking probability over all `S_ref` | 60.54% | 45.64% |
| Position median / P95 | 0.712 / 1.727 m | 0.663 / 1.688 m |
| Paired raw Stage B position median / P95 | 0.693 / 1.869 m | 0.649 / 1.724 m |
| Speed error median / P95 | 0.667 / 2.889 m/s | 0.155 / 0.558 m/s |
| Persistent unmatched-but-valid frames | 20 | 1 |
| Consecutive feasible ID switches | 0 | 0 |
| Fragmentations | 0 | 0 |
| Duplicate target-gate proxy | 0 | 0 |
| Stage C core mean / P95 / max | 0.127 / 0.247 / 0.420 ms | 0.094 / 0.166 / 1.292 ms |
| A+B+C computational mean / P95 / max | 30.14 / 40.38 / 55.67 ms | 27.18 / 33.88 / 72.47 ms |

Every Stage C engineering check passes on both recordings. The remaining
comparison shortfall on each is confirmed tracking probability over all
`S_ref`, dominated by the paper's six-hit cold start and raw-unobservable rear
windows. run_1 no longer fails the project 3 m position-P95 comparison, and its
paired tracking P95 is now lower than the paired raw Stage B P95.

These results do not reproduce the paper's approximately 26 ms full-pipeline
mean on this Laguna path: run_1 is 30.14 ms and run_2 is 27.18 ms. The paper
comparison therefore remains `COMPARISON_SHORTFALL`, not PASS. Nor is the
paper's full distance/FPR result reproduced: run_1 has only 38 local capture
samples at 75–85 m ahead (38/38 tracked, observation only), run_2 has no sample
in that band, and semantic false-positive rate is `NOT_OBSERVABLE` because the
Cybertruck has no GT and the scene is open world.

## Playback continuity

Each dataset passed three separately recorded, content-bound tests:

- formal: 20x, one 720-frame epoch;
- slow: 2x, the same 720 frames and exact full track payloads;
- loop: 20x, four epochs/2,880 frames with three backward resets.

Each replay-time audit passed all 37/37 checks.

All seven canonical Stage C outputs remain one-to-one with Stage B input. Slow
playback produces the same semantic sequence and track identities. Every
backward reset emits cleanup and each epoch reconfirms without stale IDs. This
directly tests the earlier intermittent-output and variable-playback-speed
failure mode.

## Runtime, evidence, and tests

Both datasets bind the same behavior surface and runtime:

```text
pre-commit parent HEAD:
7970654fb3f64e0b6f9c49bc83cbc8bd1f9845a2

source files / compiled files: 62 / 31
source manifest SHA-256:
ae51eb8502a51e1e8cd5c01583e724396bd5e56ef981f2a2c9e6a1b448c2d1ed
compiled manifest SHA-256:
f807f8b93064a2eb8469e9513c08ef4fff2c6d0b5bd86e153c4201590850bd64
runtime binding SHA-256:
62e340fe0f93134a1697cd1aedaa109657df628c65961c27fac47f2847936e4b
tracker binary SHA-256:
3927393e6cd82f91b0bbce8043181b205c54b5ceca9513b4c53f2c57d841ef73
tracker config SHA-256:
1fc57d5d0896229aa42108f95b87437a0d7d17081071342b54365c45123983b8
```

The pre-commit HEAD is provenance only. The 62-file source manifest, compiled
manifest, binary, config, input bindings, capture bags, and artifact hashes bind
the exact tested implementation; commit is intentionally performed only after
acceptance.

Final verification:

```text
Release registered suites: 53/53 passed
Direct pytest: 868 passed, 35 skipped
```

Stage C engineering is accepted for the run_1 + run_2 cycle and may be
committed. Full-continuous online A+B+C replay and the current-source Foxglove
layout remain separate later gates.
