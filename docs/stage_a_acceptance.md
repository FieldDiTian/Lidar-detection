# Stage A acceptance record

Status: **ACCEPTED**

This is the tracked acceptance record for **A. Point Cloud Segmentation**.
Stage B is permitted only after committing this exact Stage A source,
configuration, tests, and evidence record.

The quality references are deliberately scoped:

- normal/PCA plus KNN is an automated XYZ-only geometric proxy;
- anchor-connected local-plane scoring is an advisory geometric proxy;
- the opponent prism uses a transponder-derived pose reference;
- no manually labelled point-level Laguna ground truth is available.

Therefore `ACCEPTED` means that every frozen Laguna engineering gate passed. It
does not mean human-GT accuracy or an exact reproduction of the paper's
different vehicle, sensors, and dataset.

## Frozen inputs and reuse boundary

| Item | Audited value |
|---|---|
| Paper | `2501.14502v1.pdf`, SHA-256 `cb2ec16c3e0034865bca53a5dde0a5ef8b938be48bbbbb377cf751aaf6079bb3` |
| Decoded LiDAR bag | `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded` |
| Decoded bag | `49,422` messages; `16,474` per LiDAR; `1,647.280357143 s`; `92,180,832,118` bytes |
| Decoder owner | sibling `/home/roar/Documents/perception-ws`, `stable@cea9a41c0d6edf068f8cafac507a195bb18e15e0` |
| Decoder source | `luminar_iris_decoder.cpp`, SHA-256 `c6e814760bcdf8c6c190e36b7252db29a9f540e60456b9ed42ef60a69dff5666` |
| Extrinsic authority | clean `race_common stable@9aa958ef0c059df366cda94876f94ad416faef64` |
| Front extrinsic | `[2.222, 0.005, 0.448] m`, yaw `0 deg` |
| Left extrinsic | `[1.564, 0.149, 0.535] m`, yaw `+112.5 deg` |
| Right extrinsic | `[1.574, -0.153, 0.535] m`, yaw `-112.5 deg` |
| Raw pose-reference bag | `/media/roar/data1/rosbags/Laguna/jul_26/run_1/rosbag2_2026_07_26-09_29_12_0.mcap` |

This package consumes the decoded 18-field Luminar `PointCloud2` contract and
reuses the sibling checkout's `CombinedData`/field-registration headers. It
does not contain a raw-PCAP decoder. The existing uncommitted user changes in
`perception-ws` were audited read-only and were not edited.

The verified
`/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
belongs to Stage B and later. It was audited separately and did not influence
the Stage A verdict.

## Frozen methodology interpretation

- `line_index` is a layer identifier, not elevation order. Rows are ordered
  top-to-bottom using each frame's all-ray median elevation, including
  depth-zero placeholders. Valid-return medians are only a missing-metadata
  fallback.
- The largest-reflectance return represents a range-image pixel, while every
  valid collided return remains accounted in the output.
- Ground slope uses the angle to the horizontal plane, SG window `5`, and the
  paper threshold `20 deg`.
- NGRIR window `9` tests equal offsets `k=1..4`. Only original non-ground
  symmetric pairs with strict range difference `<5.0 m` contribute; the
  virtual range is the mean of all eligible endpoints and repairs do not
  cascade.
- Virtual NGRIR cells may join a BFS component but never relabel an observed
  ground return. Output class `3` is reserved and is not emitted.
- Four-neighbour clustering uses `2.5 deg`; configured cross-sensor seam
  merging uses `1.8 m` after transforming all sensors to `base_link`. The
  front-left, front-right, and left-right rear neighboring seams are all
  enabled, as required by paper Section III-A.
- The opponent proxy shifts both ego and opponent CG poses rearward by
  `1.248 m` along their own headings before forming the reference prism.

## Acceptance checklist

| Requirement | Result | Evidence |
|---|---|---|
| Exact `perception-ws` schema/reuse boundary | PASS | final assumptions audit, no decoder failures |
| Three topics, timestamps, FOV, frames, and AV-24 extrinsics | PASS | final assumptions audit, Stage A verdict `PASS` |
| Formula-level segmentation tests | PASS | 13 range-image tests |
| All-ray/depth-zero adapter tests | PASS | 3 adapter tests |
| Cross-sensor seam/transform tests | PASS | 4 merger tests |
| All three paper-neighbor seams active on the real bag | PASS | 500-frame rear-seam A/B audit; 412 additional unions |
| Config, audit, evaluator, summary, and combined-gate tests | PASS | 49 Python tests across six CTest suites |
| Complete build and test result | PASS | 9 CTest entries; `78 tests, 0 errors, 0 failures, 0 skipped` |
| Node receives and accounts all three real inputs; every required output is recorded | PASS | ten-second final performance recording and diagnostic counters |
| Latency, synchronization, queue, and error gates | PASS | replay summary `accepted=true` |
| Broad normal+KNN proxy | PASS | 100 frames and 11,975,435 evaluated points |
| Five broad normal-reference sensitivities | PASS | F1 span `0.005897 <= 0.03` |
| Broad opponent compactness/mix proxy | PASS | 100 total frames, 51 evidence-sufficient frames, zero probable mix |
| Conservative local-plane proxy | RECORDED, ADVISORY FAIL | disclosed below; not the paper's normal+KNN method and not a Stage A gate |
| Combined fail-closed verdict | PASS | `accepted=true`, `failures=[]` |

## Real-replay performance and data flow

Final performance artifact:
`stage_a_artifacts/stage_a_perf_rear_seam_v2_acceptance.json`.

| Metric | Measured |
|---|---:|
| Recording duration | `10.019081087 s` |
| Node diagnostic received counters, front / left / right | `100 / 100 / 100` |
| Synchronized / processed sets | `100 / 100` |
| Segmented / non-ground / marker outputs | `20 / 20 / 20` |
| Processing queue drops / errors | `0 / 0` |
| Maximum processing queue depth | `1` |
| Maximum synchronization skew | `0.19232 ms` |
| Algorithm latency mean | `32.06317068 ms` |
| Algorithm latency median | `32.4025905 ms` |
| Algorithm latency p95 / maximum | `38.15707565 / 53.956861 ms` |
| Replay-summary verdict | `accepted=true` |

The p95 algorithm latency is below the measured Laguna input period of about
`100 ms`; all node-received input sets were processed with no backlog. The paper reports
`26 ms` for its complete A+B+C pipeline. This `32.1 ms` result is Stage A only,
so it is close in magnitude but is not an exact full-pipeline reproduction.

The supplemental ten-window recording processed `500/500` sets with zero
drops/errors, maximum skew `0.192989 ms`, and p95 `80.951673 ms`. It recorded
only the segmented visualization cloud, so its replay-summary verdict is
correctly `false`; it is used only as the broad multi-scene quality input.

## Rear-seam paper-alignment audit

The original Stage A acceptance had disabled the left-right rear seam. Paper
Section III-A instead applies `thmrg` to every pair of neighboring LiDARs, so
the corrected configuration enables that seam and was replayed over the same
ten source windows.

- All `500/500` diagnostic semantic timestamps aligned between the old and new
  runs.
- The corrected run added `412` rear-seam cluster unions in `74` frames.
- Merged-cluster totals changed from `1,209,277` to `1,208,865`; every frame
  satisfied `clusters_on = clusters_off - added_rear_unions`.
- Across the `100` aligned visualization clouds and `14,012,680` points, all
  eleven non-label fields were bitwise identical. Ground/non-ground counts
  remained exactly `7,019,709 / 6,992,971`, and no cluster partition split.
- The visualized subset contained `16` newly coarsened left-right components.
  Ten were already over vehicle size before the new union and had zero extent
  growth; the other six remained compact (`1.136–1.511 m` longest XY extent).
  No component crossed from an acceptable vehicle-sized extent to an oversized
  extent because of the new seam.

This proves that the paper-alignment switch changed only the intended cluster
equivalence relation. It did not alter point geometry or ground classification.
Because Laguna has no point-level semantic labels, the absence of semantic
over-merging is still an engineering audit rather than a ground-truth proof.

## Broad normal/PCA plus KNN geometric proxy

Primary artifact:
`stage_a_artifacts/stage_a_rear_seam_normal_knn.json`.

| Metric | Overall | Front | Left | Right |
|---|---:|---:|---:|---:|
| Coverage | `0.948411` | `0.933302` | `0.971876` | `0.945169` |
| Non-ground TPR | `0.791153` | `0.746751` | `0.845418` | `0.773445` |
| Non-ground PPV | `0.929533` | `0.913897` | `0.956031` | `0.909588` |
| Non-ground F1 | `0.854779` | `0.821912` | `0.897329` | `0.836010` |

The primary report evaluated all `100` recorded broad-window clouds and
`11,975,435` points with resolved proxy labels. It constructed the reference
from XYZ only, ignored cluster `label`, and used prediction `class` only after
the reference was frozen for scoring.

All five sensitivity configurations used the same 100-frame bag:

| Configuration | Coverage | TPR | PPV | F1 | Minimum sensor F1 |
|---|---:|---:|---:|---:|---:|
| Default | `0.948411` | `0.791153` | `0.929533` | `0.854779` | `0.821912` |
| Strict orientation | `0.930410` | `0.790530` | `0.933289` | `0.855998` | `0.821147` |
| Looser orientation | `0.957738` | `0.794669` | `0.913847` | `0.850101` | `0.819106` |
| 16 neighbours / 2 m | `0.949902` | `0.784172` | `0.932563` | `0.851954` | `0.821285` |
| 32 neighbours / 3 m | `0.947821` | `0.797219` | `0.923363` | `0.855667` | `0.822083` |

The worst values passed the frozen engineering gates: coverage `>=0.90`,
TPR/PPV/F1 `>=0.75/0.90/0.80`, minimum sensor F1 `>=0.80`, and F1 span
`0.005897 <= 0.03`.

Known limitations remain: horizontal vehicle surfaces may appear ground-like;
normals are weak at edges, mixed surfaces, and sparse far range; unresolved
points are excluded and exposed through coverage; and KNN can propagate a bad
local seed. These are reasons not to call this human ground truth.

## Opponent transponder-pose proxy

Final artifact:
`stage_a_artifacts/stage_a_rear_seam_opponent_proxy.json`.

| Metric | Measured | Gate |
|---|---:|---:|
| Total / reference-aligned frames | `100 / 94` | alignment fraction `>=0.5` |
| Evidence-sufficient usable frames | `51` | `>=10` |
| Rejected for ROI `<100` / pose gap | `43 / 6` | explicitly excluded before mix judgment |
| Median non-ground ROI coverage | `0.552795` | `>=0.5` |
| Significant vehicle-cluster count p90 | `3.0` | `<=3.0` |
| Maximum dominant extent X / Y | `5.154483 / 3.450736 m` | `<=8 / 4 m` |
| Maximum outside inflated-prism fraction | `0.093264` | `<=0.10` |
| Probable vehicle/environment mix frames | `0` | `<=0` |
| Dominant share median / p10 | `0.957447 / 0.655797` | advisory only |
| Proxy verdict | `PASS` | failures `[]` |

This gate follows the paper's Figure 10 interpretation: moderate vehicle
over-segmentation is allowed, while mixing one vehicle component with the
surrounding environment is not. Frames without enough returns are reported as
insufficient evidence rather than counted as passes or failures.

## Advisory local-plane proxy

The historical 20-frame anchor-connected local-plane report measured coverage
`0.481494` and non-ground TPR/PPV/F1
`0.424877 / 0.447897 / 0.436083`, so its project-specific advisory gate failed.
That reference is much more sensor/scene selective, is not the Section V
normal/PCA plus KNN construction, and cannot independently accept or reject
Stage A. The failure is retained here to avoid cherry-picking evidence.

## Final audit, test, and combined verdict

Commands are reproduced in `README.md`.

```text
colcon build:
  1 package finished

colcon test:
  100% CTest entries passed, 0 failed out of 9

colcon test-result --verbose:
  Summary: 78 tests, 0 errors, 0 failures, 0 skipped

assumption_audit_final.json:
  Stage A PASS
  Stage B/later map preflight PASS, excluded from Stage A gate

stage_a_rear_seam_acceptance_final.json:
  accepted=true
  failures=[]
```

The final combined report SHA-256 is
`ac5dcfc435db8580709e4a148fe3b946d19abde7d591f83dba85ea04cd8e2c95`.
Its concise, tracked counterpart is `docs/stage_a_acceptance.json`.

## Section V boundary

Stage A establishes real-time three-LiDAR segmentation, stable geometric-proxy
metrics, acceptable vehicle over-segmentation, and zero probable
vehicle/environment mixing in evidence-sufficient Laguna frames. Detection
range/probability, pose accuracy, confirmed-track range, velocity error, and ID
stability belong to Stages B and C and are not claimed here.

## Commit gate

All Stage A gates are resolved. This record is part of the dedicated Stage A
commit. The commit hash is intentionally not embedded in the commit itself,
because that would be self-referential; use `git log --grep='Stage A' -1` to
resolve it. No Stage B source is included in this acceptance.
