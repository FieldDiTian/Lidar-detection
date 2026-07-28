# Stage A acceptance record

Status: **ACCEPTED — PAPER-ALIGNED 3D SEGMENTATION WITH LAGUNA
OBSERVABILITY ADAPTER**

This is the tracked acceptance record for **A. Point Cloud Segmentation**.
The final fail-closed report contains `99` passing checks, no failures, and
`accepted=true`. The exact Stage A-only candidate also passed its isolated
build and test suite. No Stage B source, dependency, node, or test is included
in this acceptance.

## Dimensional contract

The paper is not uniformly 2D or uniformly 3D:

- Stage A consumes and segments points in \(\mathbb{R}^3\). Range, elevation,
  and label images are reversible 2D indexing structures that retain the
  corresponding 3D point.
- Stage B consumes those 3D clusters but estimates only the planar vehicle
  rectangle `{x, y, psi, W, L}`.
- Stage C tracks the planar CVTR state
  `{x, y, v, course, yaw_rate}` from `{x, y}` measurements.

Accordingly, Stage A preserves XYZ and uses 3D rigid transforms and 3D seam
distances. Its `/lidar_detection/cluster_markers` output is only a translucent
3D segmentation-debug AABB. It is not a detected-vehicle box and must not be
presented as one in Foxglove. Vehicle height, roll, pitch, and a 3D vehicle box
are outside the paper's Stage B/C model.

## Frozen inputs and reuse boundary

| Item | Audited value |
|---|---|
| Paper | `2501.14502v1.pdf`, SHA-256 `cb2ec16c3e0034865bca53a5dde0a5ef8b938be48bbbbb377cf751aaf6079bb3` |
| Decoded LiDAR bag | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` |
| Decoded contract | `49,422` messages; `16,474` per LiDAR; `1,647.280357143 s`; 18-field Luminar `PointCloud2` |
| Decoder owner | `/home/roar/Documents/perception-ws`, reused read-only; no decoder is implemented here |
| Extrinsic authority | `/home/roar/Documents/race_common` AV-24 URDF |
| Front extrinsic | `[2.222, 0.005, 0.448] m`, yaw `0 deg` |
| Left extrinsic | `[1.564, 0.149, 0.535] m`, yaw `+112.5 deg` |
| Right extrinsic | `[1.574, -0.153, 0.535] m`, yaw `-112.5 deg` |
| Raw pose-reference bag | `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` |

The verified
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
is reserved for Stage B and later. It does not influence the Stage A verdict.

## Paper semantics and Laguna input observability

The implementation retains the following Section III-A semantics:

- highest-reflectance unique return per range-image pixel;
- nearest same-column non-empty arithmetic mean for an empty pixel, with the
  sole available boundary neighbour copied;
- Equation (1) slope from the 3D connecting vector, a column-wise
  Savitzky–Golay window of `5`, and the paper's `20 deg` ground threshold;
- NGRIR window `9`, strict range difference `<5.0 m`, non-cascading repair;
- four-neighbour clustering at `2.5 deg`;
- all three neighbouring LiDAR seams merged after 3D transformation to
  `base_link`, using `1.8 m`.

Laguna's interlaced 64-layer Iris stream can place distinct adjacent observed
returns only a few millimetres apart. At that scale, the direction of the 3D
connecting vector used by Equation (1) is not observable. The dataset adapter
therefore treats a raw slope sample as unavailable only when:

1. both cells are real observed returns; and
2. their full 3D connecting-vector length is strictly below `0.0075 m`.

Equality at `0.0075 m` is retained. Mean-filled cells always follow the paper
path. The paper's `20 deg` threshold is unchanged. The generic library default
is zero, while the frozen Laguna configuration is `0.0075 m`. On the audited
40-frame cohort, overriding the adapter to zero produces clustered
`PointCloud2.data` identical to the frozen pre-change reference.

Candidate values came from the frozen
`0/2.5/5/7.5/10/12.5/15/20 mm` input-only grid. It did not use predicted
point class, a target ROI, or Stage B output. The tracked broad-window
artifacts directly bind `7.5 mm` and `10 mm`. The frozen scope limits were
p95 `<=1%`, maximum `<=2%`, and zero observed pixels without local SG support:

| Threshold / replay | Guard p95 | Guard maximum | Zero support | Result |
|---|---:|---:|---:|---|
| `10 mm`, 500 frames | `1.643036%` | `3.216993%` | `0` | FAIL |
| `7.5 mm`, 40-frame A/B | `0.284931%` | `0.519995%` | `0` | PASS |
| `7.5 mm`, 100-frame formal | `0.171352%` | `0.267068%` | `0` | PASS |
| `7.5 mm`, 500-frame broad | `0.971147%` | `1.709854%` | `0` | PASS |

The retained evidence rejects `10 mm` and supports `7.5 mm` across the broad
Laguna windows; it makes no artifact-backed claim about unretained candidates.

## Threshold-zero compatibility and guarded A/B

The paired report used the same four-second source window at offset
`1268.8 s` and the same `40` semantic timestamps
`1785084644301950902..1785084648201950906` for:

- a frozen pre-change threshold-zero reference;
- current code with the adapter set to zero;
- current code with the Laguna `0.0075 m` adapter.

The frozen and current threshold-zero clustered `PointCloud2.data` payloads
were bit-for-bit identical on all `40/40` frames. Both sequences have SHA-256
`7571c638f5e19c9eb822b5f9042a5256f6c73d242dae28bc2aa3bc88a9794b93`.
This claim applies to the semantic cloud payload sequence, not to the MCAP
container bytes.

The guarded comparison was deliberately narrow:

| Metric | Measured |
|---|---:|
| Baseline / guarded XYZ points | `1,734,849 / 1,732,063` |
| Removed / added XYZ points | `3,158 / 372` |
| Changed-XYZ p95 / maximum | `0.283342% / 0.310718%` |
| Front guarded pairs / clustered-point delta / cluster delta | `822 / -228 / -32` |
| Left guarded pairs / clustered-point delta / cluster delta | `618 / -4 / -1` |
| Right guarded pairs / clustered-point delta / cluster delta | `3,212 / -2,554 / -487` |

## Real replay performance and data flow

| Metric | Formal 100 frames | Broad 500 frames |
|---|---:|---:|
| Front / left / right received | `100/100/100` | `500/500/500` |
| Synchronized / processed | `100/100` | `500/500` |
| Queue drops / processing errors | `0/0` | `0/0` |
| Maximum queue depth | `1` | `1` |
| Maximum sync skew | `0.192320 ms` | `0.192989 ms` |
| Latency mean | `31.260855 ms` | `44.036296 ms` |
| Latency median | `31.294401 ms` | `39.563680 ms` |
| Latency p95 / maximum | `35.575830 / 38.183642 ms` | `74.988077 / 84.106706 ms` |
| Guarded observed pairs | `9,054` | `190,375` |
| Collision / discarded returns | `22/22` | `181/181` |
| Segmented / non-ground / marker outputs | `20/20/20` | `100/100/100` |
| Compact cluster / diagnostic / latency outputs | `100/100/100` | `500/500/500` |
| Replay-summary verdict | `accepted=true` | `accepted=true` |

Both runs are below the measured approximately `100 ms` input period and
record every required output. The paper's `26 ms` result covers its complete
A+B+C pipeline on different hardware, sensors, and data, so it is a comparison
point rather than an equality gate for this Stage A-only Laguna replay.

## Section V-like segmentation evidence

No manually labelled Laguna point-level ground truth is available. The primary
normal/PCA plus KNN report is an automated XYZ-only geometric proxy; it does
not read prediction `label` while constructing the reference.

| Metric | Overall | Front | Left | Right |
|---|---:|---:|---:|---:|
| Coverage | `0.948411` | `0.933302` | `0.971876` | `0.945169` |
| Non-ground TPR | `0.788786` | `0.742892` | `0.843271` | `0.772920` |
| Non-ground PPV | `0.930565` | `0.913832` | `0.956208` | `0.913410` |
| Non-ground F1 | `0.853830` | `0.819543` | `0.896196` | `0.837313` |

The report covers `100` frames, `12,626,807` eligible points, and
`11,975,397` evaluated points. Five frozen sensitivity configurations produced
worst coverage/TPR/PPV/F1/minimum-sensor-F1 values of
`0.930410 / 0.781856 / 0.914846 / 0.849173 / 0.816773`; the F1 span was
`0.00586331`.

The transponder-pose opponent proxy passed on `100` total, `94` aligned, and
`51` evidence-sufficient frames. Median non-ground ROI coverage was
`0.546584`, significant cluster count p90 was `3.0`, maximum dominant extent
was `5.154483 x 3.450736 m`, maximum outside-prism fraction was `0.093264`,
and probable vehicle/environment mix count was zero.

The independent anchor-connected local-plane advisory proxy measured coverage
`0.419485` and non-ground TPR/PPV/F1
`0.835492 / 0.758796 / 0.795299`; its project-specific advisory gate failed.
It is not the paper's normal/PCA+KNN method and does not affect the combined
Stage A verdict. The failure remains recorded to avoid cherry-picking.

## Isolated candidate tests

The staged Stage A patch was applied to a detached worktree at
`db706113211b`. It did not contain `.gitignore`, `package.xml`, Stage B build
dependencies, Stage B nodes, or Stage B tests.

```text
colcon build: 1 package finished
CTest:        10/10 passed
test-result:  124 tests, 0 errors, 0 failures, 0 skipped
range image:  22/22 tests passed
adapter:      3/3 tests passed
merger:       5/5 tests passed
```

The isolated `segmentation_node` SHA-256 is
`cd198b9ce1271b9420eb95ad6536a609f455d7910aecd15a56eb855a84e6c9df`.

## Fail-closed verdict and artifact hashes

The combined report is schema `2`, has `99` checks, `failures=[]`, and
`accepted=true`.

| Artifact | SHA-256 |
|---|---|
| Combined acceptance | `f476eabac5da11826af4d3f0e457c46736a064032a1a60686ec8538fdbd5d3b8` |
| Assumption audit | `9f63ce927d036bcab78ae49c98ead4b60bb7c5e5d8ca6ccbc045a800ddf2cf14` |
| Formal summary | `ec35273451a296ffc31d0e38c1cc23a53496c99d1634e4d7105d01da38c2f6be` |
| Broad 7.5 mm summary | `6e494c5adeb7208b4a2e1065344dfed9efa8d5969053d903bae3a610ec10b475` |
| Broad 10 mm rejected summary | `e342214d7a7d8076e7348646c7ba4e74784036a4dfccc1ea7177d3c560ab4e74` |
| Ground-pair A/B | `b3d8c995ad5bd4be065424c284a18f928b027776583f75c2f2d4841d57173506` |
| Normal default | `ebb2e3d1f5f9490d660db0fcfb14abecbe686ca3cd3e15186f4fd61a21fb75d8` |
| Normal strict / looser | `b811c63b2c1211d9127e50e79c7def925cbf38e4a061e12f53d1dda8f476a8ab` / `296b4b1298929dfff5c706e49160ac6b98a3505f983e12fdb19c5bd9acdc4289` |
| Normal n16/r2 / n32/r3 | `cbee24adfdc19f277774dc17734d4340e681796a209bd4eeb26f0c3690dc4920` / `2c5210a422475e96e529c9be8d6a6753e9a3fe727324b801b643bccd2e171db9` |
| Opponent proxy | `4ccf8e9f38d2d02f352a4e9c122fbc07d05e0bedabc6a7f618822468a6c20f28` |
| Local-plane advisory | `d7080e1b5c6db2d554544236416dfce556c606f144a5e8571ad54b2beb24cab7` |
| Formal / broad MCAP | `da4c239a4db183cb194eb92d60ba7781ac72f0f4b318eb03b6dc442a66a64af7` / `829b49d6e6392d5cfa1cad64be7570b7f9bf2db4e7ef4d8abdf1fe9112caa84e` |

The large MCAP artifacts remain ignored; this tracked record and
`docs/stage_a_acceptance.json` bind their measured values and hashes.

## Section V boundary and commit gate

Stage A demonstrates real-time three-LiDAR 3D segmentation and the disclosed
Laguna geometric proxies. It does not claim human-GT accuracy. Detection
range/probability and planar pose errors belong to Stage B; confirmed-track
range, speed error, and ID stability belong to Stage C.

All Stage A gates are resolved. This record is part of the dedicated Stage A
commit. The commit hash is intentionally not embedded in the commit itself.
