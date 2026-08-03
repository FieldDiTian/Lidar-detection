# Stage C acceptance: run_1 + run_2 motion-adaptive final v4b

Status: **engineering PASS; commit allowed.** Exact paper Section V
reproduction remains **COMPARISON_SHORTFALL** and the final full-pipeline
acceptance flag remains false.

The machine-readable summary is
[`stage_c_acceptance.json`](stage_c_acceptance.json). The immutable captures,
evaluations, replay-time audits, internal-invariance audits, and tested-source
manifests are under:

```text
/media/roar/data1/rosbags/Laguna/lidar_detection_result/stage_c/
  run1_run2_nms001_motion_adaptive_final_v4b/
```

## Scope and input chain

The final cohort contains five frozen 12-second windows and 600 Stage B frames
per recording. The same implementation and parameters were developed and
evaluated on this run_1/run_2 cohort, so this is cross-record engineering
regression evidence, **not** a held-out-dataset or held-out-window claim.

| Input | run_1 | run_2 |
|---|---|---|
| Raw information MCAP | `jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` |
| perception-ws decoded LiDAR | `prep_bag/ls_jul_26_3lidar_decoded` | `prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded` |
| Frozen frames/windows | 600 / 5 | 600 / 5 |

run_2's original MCAP was used directly for the offline reference. Its
`/perception/tracked_objects` stream supplied 590/590 time-aligned direct
transponder speed references with no side-gap rejection. GT is evaluation-only
and is never a detector or tracker input.

The isolated Stage C tests consume immutable Stage B result bags. Their content
and semantic-stamp hashes are bound through the Stage B handoff before the
tracker starts. The upstream Stage B captures were generated from the original
information MCAP and the existing perception-ws decoded three-LiDAR bag. No
LiDAR decoder was added to this repository.

Jul26 run_4 remains `DATA_UNAVAILABLE`: its raw MCAP is corrupt at byte offset
799575 and there is no independently validated decoded three-LiDAR bag. This is
an unavailable-input finding, not an algorithm failure and not a substitute for
run_2.

The only authorized map remains
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.

## Paper alignment and Laguna publication policy

Stage C remains the paper's planar, variable-step CVTR EKF:

```text
state       = [x, y, v, course, yaw_rate]
measurement = [map_x, map_y]
Qdiag       = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag       = [5, 5]
N/Mc/Me     = 20/6/5
```

Stage B body yaw is not used as course. Production association remains
map-XY Mahalanobis GNN with the disclosed chi-square(2) 95% squared gate
`5.991464547107979` and global Hungarian/Munkres assignment.

After association, Laguna retains the existing one-sided sparse-update rule:

```text
R_update = R_paper * clamp(20 / point_count, 1.0, 4.0)
```

It never lowers covariance below the paper R, and every positive-count
detection remains association eligible. The guarded provisional association
path remains disabled in production.

Laguna's truth-free canonical publication gate now requires consistent
map-frame motion; the strong-geometry bypass is disabled so a large stationary
fragment cannot enter canonical output through geometry alone. Once admitted,
a weak track remains published through at most two consecutive misses and is
hidden on the third. A mature track with at least 20 lifetime hits remains
published through at most seven misses. This policy is applied only to the
canonical confirmed/predicted publication. The baseline audit below verifies
that the serialized `/lidar_detection/tracked_vehicles_all` payload is exact;
it makes no equality claim about unpublished private state.

v4b reports a coasting-gate hide separately from spatial conflict suppression.
Direct inspection of the formal diagnostic MCAPs found `0/0` hidden/conflict
instances on run_1 and `19/0` on run_2; none of run_2's bounded coasting hides
is mislabelled as a duplicate-track conflict.

The policy consumes no GT, transponder ID, target count, front/rear quota,
course, body heading, or semantic class. It does not cap spatially distinct
vehicles. Canonical conflict suppression can remove only a nearby older
coasting/rebirth duplicate and does not reserve a fixed number of tracks. The
Tesla Cybertruck has no GT, so unmatched tracks remain
semantically unresolved rather than being labelled false positives.

## Final tracking metrics

| Metric | run_1 | run_2 |
|---|---:|---:|
| `S_ref / S_meas / S_track / S_pair` | 588 / 262 / 234 / 232 | 590 / 431 / 289 / 278 |
| Matched tracks by window | 0, 0, 11, 111, 112 | 0, 102, 112, 75, 0 |
| Tracking probability over all `S_ref` | 39.80% | 48.98% |
| Position median / P95 | 0.325 / 0.959 m | 0.486 / 1.505 m |
| Paired raw Stage B position median / P95 | 0.344 / 1.177 m | 0.522 / 1.464 m |
| Speed error median / P95 | 0.298 / 0.919 m/s | 0.387 / 1.261 m/s |
| Persistent matched frames | 2 | 11 |
| Consecutive feasible ID switches | 0 | 0 |
| Fragmentations / reidentifications after gap | 0 / 0 | 1 / 1 |
| Canonical reappearances after hidden gap | 0 | 0 |
| Canonical maximum coast / over-limit frames | 7 / 0 | 7 / 0 |
| Stage B raw-ROI observable recall | 261/290 = 90.00% | 311/335 = 92.84% |
| Raw-observable post-cold recall | 234/275 = 85.09% | 285/319 = 89.34% |
| Longest raw-observable missed run | 0 frames | 8 frames |
| Stage C core mean / P95 / max | 0.093 / 0.142 / 0.308 ms | 0.081 / 0.134 / 0.260 ms |
| A+B+C computational mean / P95 / max | 27.867 / 37.147 / 61.770 ms | 30.250 / 43.708 / 60.930 ms |

run_2's one fragmentation follows a long Stage B measurement dropout: the
previous track was no longer alive before the later identification. It is not
a switch while the previous ID remained feasible. Eight shorter gaps recovered
the same ID.

All Stage C engineering checks pass on both recordings. The Section V
comparison still falls short on all-`S_ref` tracking probability for both
datasets; run_2 also has paired tracking position P95 slightly worse than its
paired raw Stage B P95. These comparison checks remain visible and are not
relabeled as engineering failures or as paper requirements.

The paper's approximately 26 ms full-pipeline mean is not exactly reproduced:
run_1 is `27.867 ms` and run_2 is `30.250 ms`, while both remain within the
separately defined engineering latency limits. Therefore the Section V latency
comparison is not claimed as PASS. Semantic false-positive probability is
`NOT_OBSERVABLE` because the id=10 transponder is not exhaustive scene truth
and the Cybertruck has no GT. Neither capture has an `S_ref` sample in the
75--85 m forward bin, so the paper's approximately 80 m result is also
`NOT_OBSERVABLE`, not PASS.

## Playback continuity and internal invariance

Each recording passed three content-bound tests:

- formal: 20x, 600 frames;
- slow: 2x, the same 600 frames with exact full payload equivalence;
- loop: 20x, four epochs/2,400 frames with three backward resets.

Every replay-time audit passed 37/37 checks. Each epoch reconfirmed without
stale IDs, and slow playback produced the same semantic sequence and IDs.

The new fail-closed internal-invariance audit compares the historical baseline
and final candidate on two topics:

| Dataset | `/tracked_vehicles_all` | Canonical `/tracked_vehicles` |
|---|---|---|
| run_1 | 600/600 exact; 0 mismatches | changed on 30 frames |
| run_2 | 600/600 exact; 0 mismatches | changed on 21 frames |

This proves that the serialized all-lifecycle output payload is unchanged,
including the published lifecycle, association, state, and covariance fields.
It does not claim equality for every private in-process tracker variable or
recorder receive timestamp. The canonical difference is required evidence
that the tested publication fix was active rather than a no-op.

The v4 tested-source verifier does not trust the comparison hashes declared by
the invariance JSON. It independently reopens the bound baseline and candidate
MCAPs, recomputes both length-framed payload streams and mismatch ordinals, and
requires those live values to match the audit before acceptance can pass.

## Frozen source identity and tests

Both datasets bind the same pre-commit source, binary, and configuration:

```text
pre-commit parent HEAD: 5f7e5207efa4cc45d4d34baf8f26b459f186ed77
source files / compiled files: 72 / 38
source manifest SHA-256:
2a965fc8a3d745f99ddb92bfcecb366593e8ca37fe22889e68614427ffe39ebf
compiled manifest SHA-256:
d314d13b71498961d7875055dd481e42560c28d242986d8cc643ecf6f64584a7
tracker binary SHA-256:
ceeddd2eec70a4b55dccba11cfd0360d54a768e01630d368a135cb2168ba2ed3
tracker config SHA-256:
69a33b91e9ef3b9d6c6a5e8a7548b78298dca370e877cb83802269b650b9ca50
shared runtime binding SHA-256:
f235fc454c8c59b5877a86a346396bc61951583c2acde3f97464803de44a166e
run_1 tested-source manifest:
1296e07f8dca31aa0cd3d30434cc6a9630f9266e5b223f3e3d8f38cc862680c4
run_2 tested-source manifest:
5ce1d8e0f17df85ad5b730afce2860123a97e7073c0b1cf9120b1dc909182ea6
```

Final verification covered 60/60 registered targets and 1,489 tests with zero
errors or failures; 35 environment/data-dependent tests were skipped.

Stage C is accepted and may be committed. A full-continuous online A+B+C
replay from the raw-information MCAP plus decoded-LiDAR MCAP, followed by the
live Foxglove layout, remains the next independent gate.
