# Stable external-target display acceptance

Date: 2026-07-29

This checkpoint is a Foxglove display policy layered on the paper-aligned
Stage C CVTR output. It does not change the canonical
`/lidar_detection/tracked_vehicles`, `tracked_vehicles_all`, pose, lifecycle,
association, or measurement contracts. `/transponder/in` and the converted
`/perception/tracked_objects` reference were used only for offline tuning and
evaluation; the runtime selector consumes confirmed CVTR estimates plus
display-only Stage B relative pose/body geometry.

## Runtime policy

- At most two external-target slots.
- Admission requires `CONFIRMED` and association in the current frame.
- Truth-free quality score uses hit history, maturity, covariance, misses,
  and soft near-ego/far-range penalties.
- An incumbent receives five frames of minimum tenure. Replacement requires
  the same challenger to exceed the weakest incumbent by 0.30 for two
  consecutive frames.
- A slot is released after more than two consecutive misses, 0.30 seconds
  without a fresh association, track disappearance, or epoch reset.
- The rectangle center follows CVTR `x/y`; its body orientation and dimensions
  come from the most recent associated Stage B `map_yaw/length/width`. CVTR
  course remains the velocity-arrow direction and is not relabelled as body
  heading.

## Real Laguna 600-frame replay

Input:
`stage_b_artifacts/stage_b_ego_dedup_v1`

UI capture:
`stage_c_artifacts/stage_c_ui_selected_ego_dedup_v1`

Canonical regression capture:
`stage_c_artifacts/stage_c_ego_dedup_ui_v1`

| Check | Result |
| --- | ---: |
| UI cloud frames | 600 / 600 |
| UI marker frames | 600 / 600 |
| Maximum external targets in any frame | 2 |
| Mean external targets per frame | 1.89 |
| Frames with 0 / 1 / 2 targets | 26 / 14 / 560 |
| Fresh associated instances | 1,027 / 1,134 (90.6%) |
| Bounded coasting instances | 107 / 1,134 (9.4%) |
| Body rectangles | 1,134 / 1,134 |
| Marker/diagnostic contract errors | 0 |
| Slot replacement events | 11 |
| Selected-set changes, including window resets | 38 |
| Offline known-target retention | 369 / 386 (95.6%) |

Every UI diagnostic frame reported
`ui_selection_truth_assisted=false`,
`ui_selection_canonical_outputs_changed=false`, and
`ui_selection_in_formal_latency=false`.

The new canonical capture reproduced the previous corrected Stage C scan
sets, Figure 11/12 metrics, ID continuity, and open-world counts exactly.
Detection, confirmed/all-track cloud, pose, primary-speed, and pass-through
serialized sequences were byte-identical. Canonical marker messages were
semantically equal in all 600 frames; differing serialized hashes were only
CDR padding. The rerun tracker core latency was 0.143 ms mean, 0.209 ms P95,
and 0.432 ms maximum.

Verdict: **PASS** for the stable, maximum-two-opponent Foxglove display
checkpoint. The artifact remains development-only because the corrected
Stage B cohort is intentionally not relabelled as the earlier sealed formal
acceptance cohort.
