# Stage A full online replay closure — Laguna run_1 + run_2

Date: 2026-08-03
Verdict: **PASS** for Stage A continuity and accounting

This addendum closes the failure mode that was visible as intermittent data in
Foxglove. It complements, rather than replaces, the frozen segmentation-quality
acceptance in [`stage_a_acceptance.md`](stage_a_acceptance.md). The earlier
five-window evidence still establishes Stage A geometric quality; this record
establishes that the same three-LiDAR backend can consume each formal full-run
window online without unexplained loss, replay-speed oscillation, a host-suspend
interval, or a generated result bag.

The machine-readable combined record is
[`stage_a_full_online_replay_acceptance_20260803.json`](stage_a_full_online_replay_acceptance_20260803.json).

## What was replayed

The backend consumed two existing MCAP streams concurrently at `1.0x`:

- decoded PointCloud2 from the existing `perception-ws` decoder;
- the original information MCAP for `/localization/global/odom`, path, and the
  read-only `/perception/tracked_objects` review stream.

No detection/tracking result MCAP was created or replayed. The map remained
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`, SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.
GT/reference was observed only by an independent evidence subscriber and never
entered Stage A, B, or C.

| dataset | decoded formal window | information MCAP | result |
|---|---|---|---|
| run_1 | `0:1638.2`, 16,383 sets | `jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` | `PASS`, 16,383/16,383 |
| run_2 | `88.8:1534.9`, 15,349 source triples | `jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap` | `SOURCE_LIMITED_COMPLETE`, 15,344/15,349 |

The complete monitor reports are external artifacts because they are 65.8 MB
and 46.9 MB:

- run_1:
  `/media/roar/data1/rosbags/Laguna/lidar_detection_result/full_online/run1_run2_full_live_1x_v21_inhibit_schema3_transport250/run1_full_monitor.json`,
  SHA-256
  `7146b1156cc6ba6567bbf6cfe51e0258c5a07d1c17f9d70fcab121f1978172bf`;
- run_2:
  `/media/roar/data1/rosbags/Laguna/lidar_detection_result/full_online/run1_run2_full_live_1x_v21_inhibit_schema3_transport250/run2_full_monitor.json`,
  SHA-256
  `c509267aed821c1c8c6dc1b985807089ba3493e32003b31079260a5c43eb4e25`.

Both reports bind the same start/end repository state, runtime shared-library
hashes, configs, map, source inventories, RMW implementation, and Fast DDS
profile. Runtime inputs and files remained unchanged for each replay.
The replay labels/domains were
`run1-full-inhibit-schema3-transport250-v21`/`221` and
`run2-full-inhibit-schema3-transport250-v21`/`222`; elapsed monotonic times were
`1734.364 s` and `1635.651 s`. Both ended by the runner's clean SIGINT path.

## Exact accounting

Run 1 is strict completion:

- front/left/right received: `16,383 / 16,383 / 16,383`;
- synchronized, processed, and Stage A outputs: `16,383` each;
- each of the 13 core A/B/C evidence topics: `16,383` messages;
- sync skew drops, queue overflows, processing drops/errors, odom timeouts, and
  downstream frame gaps: zero.

Run 2 is source-limited completion, not a fabricated strict pass:

- front/left/right received: `15,349 / 15,349 / 15,349`;
- source timestamp excursions rejected by the fixed 1 ms synchronizer:
  `5 / 5 / 5`, with no queue overflow;
- synchronized, processed, published, and all 13 core topic counts: `15,344`;
- one synchronized set at output ordinal `2702` lacked a legal odometry bracket;
  Stage A emitted its fail-closed empty algorithm cloud, Stage B emitted its
  counted no-pose output, and Stage C still emitted the corresponding empty
  frame. The accounting is therefore `15,344` end to end, with no hidden loss.

The exhaustive decoded-MCAP audit is
`/media/roar/data1/rosbags/Laguna/lidar_detection_result/full_online/run1_run2_full_live_1x_v1/run2_decoded_index_window_audit.json`,
SHA-256
`5b99455c7796ff9090c0766d882bfdf56560a082f601bd7827bb152f8088fac3`.
It scans the full formal window rather than sampling it. It independently
reproduces `15,349 -> 15,344` and locates the five timestamp excursions at
per-topic indices `2703, 2704, 3109, 3752, 3753`. They form three expected
semantic output gaps of about `300, 200, 300 ms`.

## Raw odometry correlation

The sole odometry-limited output was independently reproduced with a read-only
`rosbag2_py.SequentialReader`: the three decoded PointCloud2 messages were
deserialized, their `timestamp` fields were scanned for the maximum finite ray
offset, and the original information MCAP was sought around the resulting
scan-end time.

| quantity | timestamp / gap |
|---|---:|
| front header / scan end | `1785089260601961411` / `1785089260684842765` ns |
| left header / scan end | `1785089260601825062` / `1785089260700819818` ns |
| right header / scan end | `1785089260601896384` / `1785089260684913875` ns |
| common Stage A reference time | `1785089260700819818` ns |
| preceding raw odom header | `1785089260668272173` ns |
| following raw odom header | `1785089260788934449` ns |
| preceding / following raw MCAP record | `1785089260673088359` / `1785089260790818967` ns |
| before / after side gap | `32.547645 / 88.114631 ms` |
| raw odom bracket span | `120.662276 ms` |

Both side gaps exceed the frozen `20 ms` limit. The fail-closed result is thus
attributed to a real gap in the original run_2 information MCAP, not DDS loss
or executor scheduling.

The machine record also freezes the three cloud point counts, maximum per-point
offsets, header skew, MCAP record timestamps, and the `40.442 ms` ROS-time wait
that ended with `pose_side_gap`. Its monitor fields remain, verbatim,
`source_attribution_verified=false`, `source_audit_required=true`, and
`EXTERNAL_RAW_MCAP_CORRELATION_REQUIRED`; the separate direct audit is recorded
as externally verified. These two layers are intentionally not conflated.

## Transport and timing

The replay uses reliable depth-64 LiDAR QoS, a sorted bounded three-sensor
synchronizer, a depth-64 processing queue, independent callback groups, a
15-second odometry buffer, and the committed large-PointCloud2 Fast DDS profile.

Run 1 has no publisher-source or RMW-receive core gap above the `150 ms` gate;
the maxima are `138.822 / 138.789 ms`. Run 2 has only the three decoded-source
semantic gaps and the one odometry-limited ordinal described above. Every
publisher-source/RMW gap over `150 ms` is assigned to those ordinals, and no
attributed transport gap exceeds its same-ordinal semantic gap by more than the
monitor's `250 ms` ceiling. Host suspend was `0 ns` for run_1 and `57 ns` for
run_2, both below the `50 ms` rejection gate.

Callback-entry gaps are retained as observer-health diagnostics, not core
publisher/RMW loss evidence. The `250 ms` attribution ceiling deliberately
prevents multi-second stalls from being hidden, but it is not proof that an
additional stall of at most `250 ms` can never share an already source-limited
ordinal. The raw/decoded correlations above are therefore part of acceptance.

| stage latency | run_1 mean / p95 / max | run_2 mean / p95 / max |
|---|---:|---:|
| A segmentation | `24.261 / 32.503 / 64.865 ms` | `23.158 / 30.466 / 92.518 ms` |
| B processing | `3.160 / 5.871 / 19.962 ms` | `2.873 / 4.627 / 15.045 ms` |
| B total including odom wait | `3.247 / 5.959 / 20.133 ms` | `2.996 / 4.759 / 110.151 ms` |
| C tracking | `0.133 / 0.254 / 3.827 ms` | `0.118 / 0.195 / 3.468 ms` |

The one run_2 B total-latency maximum includes the intentional ROS-time odom
wait before fail-closed output; it is not an intermittent stream disappearance.

## Scope boundary and next gate

This verdict accepts Stage A full-run transport, synchronization, deskew
availability handling, EOF closure, and exact downstream propagation. It does
**not** accept current Stage B or C accuracy. The monitor's broad, non-visibility-
conditioned id=10 review sees only `66.89% / 67.42%` Stage B association on
run_1/run_2; run_1 Stage B position P95 is `4.660 m`. These are diagnostic
results and explicitly keep Stage B open.

Stage B must next be evaluated with a geometry/visibility-qualified reference
denominator and then improved with a single frozen parameter set across both
runs. Cybertruck remains open-world because it has no GT. No target count,
front/rear slot, target ID, or reference pose may enter the online detector.

## Verification

- `colcon test-result --verbose`: `1273 tests, 0 errors, 0 failures, 34 skipped`;
- current targeted monitor/runner tests: `170 passed`;
- Fast DDS XML validated against the installed schema and matched its installed
  copy;
- `git diff --check`: pass;
- independent read-only scope review: no unrelated files, MCAP results, build
  trees, logs, or cache artifacts in the source change set.
