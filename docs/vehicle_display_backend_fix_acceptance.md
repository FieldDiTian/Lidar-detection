# Laguna vehicle-display backend cleanup acceptance

## Scope

This acceptance closes the backend causes of the Foxglove duplicate/flicker
report without changing the paper-aligned planar state:

- Stage B still publishes fixed planar `{x,y,psi,W,L}` detections.
- Stage C still runs the paper CVTR `[x,y,v,course,yaw_rate]` filter and the
  frozen `N/Mc/Me = 20/6/5` lifecycle.
- `/transponder/in` and `/perception/tracked_objects` are used only by the
  offline evaluator. They are not runtime detector or tracker inputs.
- The AV-24 self filter is an oriented fixed-footprint overlap test in
  `base_link`, not a radial exclusion zone, so a physically separate rear
  observation vehicle is retained.

The three corrected backend defects are:

1. AV-24 body returns were previously accepted as target detections.
2. Operational center correction ran after the only oriented-IoU NMS pass, so
   final published boxes could overlap again.
3. A measurement associated to a track deleted by the same-frame M/N rule was
   marked used and could not start a replacement tentative track.

The detector also publishes one dedicated map-frame ego wireframe
`/lidar_detection/ego_vehicle_markers` per input frame. This visualization
stream is separate from target detections.

## Replayed evidence

The corrected nodes were rebuilt and replayed over the same five Laguna
windows as the sealed baseline: decoded offsets `526`, `702`, `978`, `1326`,
and `1476` seconds, each 12 seconds / 120 frames.

- Corrected Stage B bag:
  `stage_b_artifacts/stage_b_ego_dedup_v1`
- Stage B canonical manifest:
  `stage_b_artifacts/stage_b_ego_dedup_v1_manifest.json`
- Stage B aggregate SHA-256:
  `baf1f8e16bb967e3cf279f42185a6433ef7cedd40a473e46af4eeeea2a89d188`
- Corrected Stage C bag:
  `stage_c_artifacts/stage_c_ego_dedup_v1`
- Offline evaluations:
  `stage_b_artifacts/stage_b_ego_dedup_v1_evaluation.json` and
  `stage_c_artifacts/stage_c_ego_dedup_v1_evaluation.json`

Both bags contain exactly 600 semantic frames. Stage B also contains exactly
600 ego marker arrays. Stage C evaluation reports no engineering or metric
failure; its only top-level failure is the intentionally honest
`development_contract_not_formal_acceptance_eligible` label for this new
cohort.

## Baseline versus corrected result

| Metric | Sealed baseline | Corrected |
|---|---:|---:|
| Stage B detections | 5,110 | 3,105 |
| Stage B detections / frame | 8.517 | 5.175 |
| Detections overlapping ego footprint | 1,158 | 0 |
| Detection pairs closer than 1 m | 703 | 0 |
| Final detection pairs with oriented IoU >= 0.10 | 1,642 | 0 |
| Frames with multiple id=10-family hypotheses | 114 | 14 |
| Confirmed tracks / frame | 8.983 | 5.343 |
| Frames with confirmed-track pairs closer than 0.5 m | 120 | 0 |
| Duplicate target-gate track proxy | 158 | 20 |
| Confirmed id=10 proxy matches | 379 | 386 |
| Tracking probability | 0.6446 | 0.6565 |
| Track position error median | 0.857 m | 0.809 m |
| Track position error P95 | 1.722 m | 1.674 m |
| Track speed absolute error median | 0.382 m/s | 0.452 m/s |
| Track speed absolute error P95 | 2.845 m/s | 2.050 m/s |
| Unexpected feasible ID switches | 0 | 0 |
| Track fragmentations | 2 | 1 |
| Tracker core latency P95 | 0.323 ms | 0.227 ms |

The Stage B id=10 proxy still matches the same 392 frames, so cleanup did not
reduce the frozen target association coverage. The slight Stage B
single-measurement position change is recovered by CVTR: both median and P95
tracked position error improve. Median speed error changes by `+0.070 m/s`,
while the more safety-relevant P95 tail improves by `0.795 m/s`.

## Tests

The focused acceptance suite passed:

- `test_vehicle_pose_estimator`: 35/35 cases.
- `test_cvtr_tracker`: 29/29 cases.
- Stage B/Stage C config, runner, manifest, and evaluator Python tests:
  91/91 cases.
- Real Stage B runner topic accounting: accepted, including 600/600 ego
  marker arrays.
- Real Stage C capture: complete, 600/600 canonical frames.

The remaining canonical confirmed tracks are intentionally not hard-capped:
Laguna is open world and includes an uninstrumented Cybertruck, while the
single id=10 proxy cannot label all true vehicles. A separate UI-only
selection stream may show at most two stable external targets without changing
these canonical detection/tracking outputs or their paper-aligned metrics.
