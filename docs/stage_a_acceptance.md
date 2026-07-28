# Stage A acceptance record

Status: **ACCEPTED — STRICT-PAPER CORRECTIVE REPLAY**

This is the tracked acceptance record for **A. Point Cloud Segmentation**.
The earlier Laguna engineering run passed its then-declared gates, but a later
line-by-line comparison with paper Section III-A found two semantic
differences:

- the paper retains only the highest-intensity return when multiple returns
  collide in one Range Image pixel, whereas the accepted implementation also
  mapped weaker colliding returns back into the output;
- the paper describes a same-column mean filter for empty Range Image pixels,
  whereas the accepted implementation used arbitrary-gap linear
  interpolation.

Both semantics are now corrected. The ambiguity of the unpublished
mean-filter kernel is disclosed below, the source passed a fresh Laguna
performance replay and ten-window quality replay, the combined fail-closed
verdict is `accepted=true`, and the exact Stage A-only candidate passed its
isolated build and test suite. Stage B is permitted only after the dedicated
corrective Stage A commit containing this record.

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
- Only the largest-reflectance return is retained for a range-image pixel.
  Every weaker collision return is counted as discarded but is not labelled
  ground/non-ground and is not emitted in the segmented Point Cloud.
- Empty range-image cells use the arithmetic mean of the nearest non-empty
  same-column neighbors; a single available boundary neighbor is copied. The
  paper does not publish the mean-filter kernel size, so this is a documented
  minimal interpretation rather than a claim about unpublished author code.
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
| Formula-level segmentation tests | PASS | 18 range-image tests |
| All-ray/depth-zero adapter tests | PASS | 3 adapter tests |
| Cross-sensor seam/transform/collision-output tests | PASS | 5 merger tests |
| All three paper-neighbor seams active on the real bag | PASS | 500-frame rear-seam A/B audit; 412 additional unions |
| Config, audit, evaluator, summary, and combined-gate tests | PASS | six Python CTest suites |
| Exact Stage A-only candidate build and test | PASS | 9 CTest entries; `86 tests, 0 errors, 0 failures, 0 skipped` |
| Node receives and accounts all three real inputs; every required output is recorded | PASS | ten-second final performance recording and diagnostic counters |
| Declared unique-return/column-mean policies and point accounting | PASS | runtime diagnostics on 100/100 formal and 500/500 broad-window frames; formula-level tests bind the declarations to implementation |
| Latency, synchronization, queue, and error gates | PASS | replay summary `accepted=true` |
| Broad normal+KNN proxy | PASS | 100 frames and 11,975,397 evaluated points |
| Five broad normal-reference sensitivities | PASS | F1 span `0.005860 <= 0.03` |
| Broad opponent compactness/mix proxy | PASS | 100 total frames, 51 evidence-sufficient frames, zero probable mix |
| Conservative local-plane proxy | RECORDED, ADVISORY FAIL | disclosed below; not the paper's normal+KNN method and not a Stage A gate |
| Combined fail-closed verdict | PASS | schema 2, `accepted=true`, `failures=[]` |

## Real-replay performance and data flow

Final corrective performance artifact:
`stage_a_artifacts/stage_a_perf_strict_paper_v3_acceptance.json`.

| Metric | Measured |
|---|---:|
| Recording duration | `10.029983678 s` |
| Node diagnostic received counters, front / left / right | `100 / 100 / 100` |
| Synchronized / processed sets | `100 / 100` |
| Segmented / non-ground / marker outputs | `20 / 20 / 20` |
| Processing queue drops / errors | `0 / 0` |
| Maximum processing queue depth | `1` |
| Maximum synchronization skew | `0.19232 ms` |
| Algorithm latency mean | `34.28569871 ms` |
| Algorithm latency median | `34.298589 ms` |
| Algorithm latency p95 / maximum | `40.62972390 / 44.9612 ms` |
| Declared policy/accounting diagnostic frames | `100 / 100` |
| Pixel collisions / explicitly discarded returns | `22 / 22` |
| Replay-summary verdict | `accepted=true` |

The p95 algorithm latency is below the measured Laguna input period of about
`100 ms`; all node-received input sets were processed with no backlog. The paper reports
`26 ms` for its complete A+B+C pipeline. This `34.3 ms` result is Stage A only,
so it is close in magnitude but is not an exact full-pipeline reproduction.

The supplemental ten-window recording processed `500/500` sets with zero
drops/errors, maximum skew `0.192989 ms`, p95 `83.126168 ms`, and reported
the declared policy/accounting consistently on `500/500` frames (`181/181`
collisions discarded). It recorded only the segmented cloud, full-rate compact cluster
cloud, diagnostics, and latency, intentionally omitting the decimated
non-ground and marker visualization topics; its replay-summary verdict is
therefore correctly `false` and it is used only as the broad multi-scene
quality input.

The runtime diagnostic strings are not independent semantic ground truth.
They establish that the replayed node declared the frozen policies and that
every frame satisfied the valid = clustered + ground + discarded and
collision = discarded invariants. Synthetic unit tests establish which return
is retained and the numerical same-column fill behavior; the tracked source
and artifact hashes bind those two evidence types. The replayed
`segmentation_node` binary SHA-256 is
`7a6b035b4d83fe9686216944e61f95155d5206b172a5e97ad87ebcd92953caf5`;
the formal and broad MCAP SHA-256 values are respectively
`4399b3c263d99e7754940251a2a33783bb2f5558201588d57c038eb9b0ccd539`
and
`7a6480ea9c8da2a62dc63c90024f89b4ea54d4dcde1e5a590647992201276954`.
The isolated Stage A-only candidate rebuild has SHA-256
`5e77f2b758d40c8db2f805687c7a267a5a9f59d8568c88d8ef278eecba80765a`;
it differs bitwise because the in-progress main-worktree link graph also
contains uncommitted Stage B dependencies, while the committed algorithm,
configuration, and Stage A source inputs are identical.

## Rear-seam paper-alignment audit

This is a supporting historical A/B audit from before the strict-pixel
corrective replay. The original Stage A acceptance had disabled the
left-right rear seam. Paper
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

Primary corrective artifact:
`stage_a_artifacts/stage_a_strict_paper_v3_normal_default.json`.

| Metric | Overall | Front | Left | Right |
|---|---:|---:|---:|---:|
| Coverage | `0.948411` | `0.933302` | `0.971876` | `0.945169` |
| Non-ground TPR | `0.789221` | `0.743511` | `0.843676` | `0.773131` |
| Non-ground PPV | `0.929728` | `0.913794` | `0.956124` | `0.910332` |
| Non-ground F1 | `0.853732` | `0.819905` | `0.896387` | `0.836141` |

The primary report evaluated all `100` recorded broad-window clouds and
`11,975,397` points with resolved proxy labels. It constructed the reference
from XYZ only, ignored cluster `label`, and used prediction `class` only after
the reference was frozen for scoring.

All five sensitivity configurations used the same 100-frame bag:

| Configuration | Coverage | TPR | PPV | F1 | Minimum sensor F1 |
|---|---:|---:|---:|---:|---:|
| Default | `0.948411` | `0.789221` | `0.929728` | `0.853732` | `0.819905` |
| Strict orientation | `0.930410` | `0.788537` | `0.933542` | `0.854934` | `0.819098` |
| Looser orientation | `0.957738` | `0.792736` | `0.914033` | `0.849074` | `0.817127` |
| 16 neighbours / 2 m | `0.949903` | `0.782278` | `0.932800` | `0.850934` | `0.819189` |
| 32 neighbours / 3 m | `0.947821` | `0.795266` | `0.923580` | `0.854634` | `0.820154` |

The worst values passed the frozen engineering gates: coverage `>=0.90`,
TPR/PPV/F1 `>=0.75/0.90/0.80`, minimum sensor F1 `>=0.80`, and F1 span
`0.005860 <= 0.03`.

Known limitations remain: horizontal vehicle surfaces may appear ground-like;
normals are weak at edges, mixed surfaces, and sparse far range; unresolved
points are excluded and exposed through coverage; and KNN can propagate a bad
local seed. These are reasons not to call this human ground truth.

## Opponent transponder-pose proxy

Final corrective artifact:
`stage_a_artifacts/stage_a_strict_paper_v3_opponent_proxy.json`.

| Metric | Measured | Gate |
|---|---:|---:|
| Total / reference-aligned frames | `100 / 94` | alignment fraction `>=0.5` |
| Evidence-sufficient usable frames | `51` | `>=10` |
| Rejected for ROI `<100` / pose gap | `43 / 6` | explicitly excluded before mix judgment |
| Median non-ground ROI coverage | `0.546584` | `>=0.5` |
| Significant vehicle-cluster count p90 | `3.0` | `<=3.0` |
| Maximum dominant extent X / Y | `5.154483 / 3.450736 m` | `<=8 / 4 m` |
| Maximum outside inflated-prism fraction | `0.093264` | `<=0.10` |
| Probable vehicle/environment mix frames | `0` | `<=0` |
| Dominant share median / p10 | `0.952514 / 0.657559` | advisory only |
| Proxy verdict | `PASS` | failures `[]` |

This gate follows the paper's Figure 10 interpretation: moderate vehicle
over-segmentation is allowed, while mixing one vehicle component with the
surrounding environment is not. Frames without enough returns are reported as
insufficient evidence rather than counted as passes or failures.

## Advisory local-plane proxy

The fresh 100-frame anchor-connected local-plane report measured coverage
`0.419485` and non-ground TPR/PPV/F1
`0.836346 / 0.751903 / 0.791879`, so its project-specific advisory gate failed.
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
  Summary: 86 tests, 0 errors, 0 failures, 0 skipped

assumption_audit_strict_paper_v3.json:
  Stage A PASS
  Stage B/later map preflight PASS, excluded from Stage A gate

stage_a_strict_paper_v3_acceptance.json:
  accepted=true
  failures=[]
```

The final combined report SHA-256 is
`ba6645156b02aeacd09d9f038b3f9067b88781d1d5c922892c7a41fb0d64acc5`.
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
