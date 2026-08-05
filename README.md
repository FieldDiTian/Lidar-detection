# Laguna LiDAR Vehicle Detection and Tracking

This ROS 2 Jazzy package implements and validates the methodology from
Cellina, Corno, and Savaresi, “LiDAR-Based Vehicle Detection and Tracking for
Autonomous Racing” (`2501.14502v1.pdf`) on the Laguna AV-24 recording.

Development is intentionally gated:

1. **A — Point Cloud Segmentation:** implement, run unit/integration tests,
   audit a real three-LiDAR replay, and commit.
2. **B — Vehicle Detection and Pose Estimation:** start only after A passes,
   then validate and commit independently.
3. **C — Target Tracking:** start only after B passes, then validate and
   commit independently.
4. Export and verify one Foxglove 3D view showing the three existing decoded
   LiDAR clouds together with a stable ego box, id=10 GT, canonical
   detections/tracks, target position/velocity, and A/B/C diagnostics during
   replay. Vehicle meshes are intentionally excluded.

The paper is not uniformly “2D” or “3D.” This package follows its stage
boundary exactly:

- Stage A segments 3D LiDAR points through reversible 2D range/elevation
  image indices.
- Stage B consumes the 3D clusters but estimates only the planar rectangle
  `{x, y, psi, W, L}`. It has no vehicle-height gate or 3D box output.
- Stage C uses the planar CVTR state `[x, y, v, course, yaw_rate]`.

Detection and tracking markers therefore remain planar; a marker `z=0` is a
visualization convention, not a hidden height estimate.

The authoritative dataset root is:

```text
/media/roar/data1/rosbags/Laguna
```

The original accepted Stage A three-LiDAR input is:

```text
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded
```

The new usable Jul26 chasing run_2 input is:

```text
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded
```

Its information MCAP is
`/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap`.
The decoder configs, input audit, run_4 data-unavailable finding, and offline
front/rear correspondence result are recorded in the
[Jul26 run_2 data contract](docs/jul26_run2_data_contract.md).

The current cohort is this new run_2 plus the existing run_1. The same final
binary and parameters were selected and evaluated on both records, so this is
cross-record consistency evidence, not a held-out generalization claim. run_4
is excluded as `DATA_UNAVAILABLE`: its raw information MCAP is corrupt at byte
offset `799575`, and no independently validated decoded front/left/right
PointCloud2 rosbag is available. It is not counted as an algorithm miss.

Both PointCloud2 bags were decoded by the sibling checkout:

```text
/home/roar/Documents/perception-ws
```

This repository does **not** contain another raw-PCAP decoder. It consumes the
exact 18-field Luminar `PointCloud2` contract emitted by
`perception-ws/src/pcap/src/decoders/luminar_iris_decoder.cpp` and reuses that
checkout's vendored Luminar `CombinedData`/field registration headers. CMake
uses `$PERCEPTION_WS_ROOT` when set and otherwise checks `../perception-ws`.
An alternate location can always be supplied with
`-DPERCEPTION_WS_ROOT=/absolute/path/to/perception-ws`.

`small_gicp` is declared in `package.xml`, so a clean merged Colcon workspace
builds it before this package and resolves it through the normal
`CMAKE_PREFIX_PATH`. The adjacent standalone checkout remains supported. For
the exact accepted Laguna build, enable the fail-closed provenance checks:

```bash
colcon build \
  --packages-select lidar_detection \
  --cmake-args \
  -DPERCEPTION_WS_ROOT=/absolute/path/to/perception-ws \
  -DLIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE=ON
```

Nonstandard repository layouts can provide the two build dependencies
independently with `-DLIDAR_DETECTION_LUMINAR_SDK_ROOT=...` and
`-DLIDAR_DETECTION_SMALL_GICP_PREFIX=...`. The latter is a preference in the
normal mode; `small_gicp_DIR` and `CMAKE_PREFIX_PATH` remain authoritative.

The source code is Apache-2.0; see [`LICENSE`](LICENSE). The included research
paper and the externally supplied Luminar SDK retain their own copyright and
license terms and are not relicensed by this repository.

The only Laguna map authorized for Stage B and later is referenced in place,
not copied into this repository:

```text
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

No Putnam map, origin, or artifact path is valid for this project.

See [the methodology alignment](docs/methodology_alignment.md) for the frozen
paper interpretation, measured Laguna input contract, known evidence gaps, and
stage gates.

The final 2026-07-31 backend results, phased commit record, known limits, and
workspace cleanup manifest are in the
[final project outcome](docs/final_outcome_and_cleanup_20260731.md).

The 2026-08-03 corrective cycle has now closed Stage A whole-record online
continuity: run_1 is strict `16,383/16,383`, while run_2 is exact
source-limited `15,344/15,349` because the decoded source contains five
greater-than-1-ms timestamp excursions. The sole run_2 odometry failure is
correlated to a real `120.662 ms` gap in the original information MCAP. No
result bag was generated. See the
[full online Stage A closure](docs/stage_a_full_online_replay_acceptance_20260803.md).
Its broad full-run GT diagnostics do **not** accept B/C accuracy; Stage B is
evaluated separately for visibility-qualified cross-run accuracy.

The current Stage B corrective cycle is now engineering-accepted on the same
five frozen 12-second windows from run_1 and run_2. Both replays used the same
Release binary and `0.01` oriented-IoU NMS configuration, delivered 600/600
Stage A-to-B frames, and passed raw-observable recall, exact target-lineage,
pose, latency, replay-time, wire, provenance, and test gates. All-`S_ref`
recall is `44.56%/73.05%`; raw-ROI-observable recall is `90.00%/92.84%`.
The Stage B engineering verdict is `PASS`, while the paper Section V status is
`NOT_OBSERVABLE` and `section_v_reproduced=false`. The `70%` all-`S_ref`,
`75%` near-field, and `3 m` pose checks are retained as local project gates,
not paper acceptance thresholds. Stage B alone also lacks the final tracker,
the Figure 9 same-reference 2.5D benchmark, and Figure 10 closed-world
point-semantic truth. See the current
[Stage B acceptance](docs/stage_b_acceptance.md).

Current phased checkpoint: **Stage A was committed at `7103943`, Stage B at
`5f7e520`, and the fresh Stage C v4b run_1 + run_2 engineering acceptance passed
against that Stage B parent.** Stage C uses five frozen 12-second windows and
600/600 complete outputs per recording, plus a same-600-frame 2x-versus-20x
replay-rate-invariance sub-audit and four 20x replay epochs. That sub-audit is
only a determinism check; it is neither paper Section V nor the final full
1x online gate. Both datasets have zero feasible consecutive ID switches
and zero canonical hide/reappear events. Position median/P95 is
`0.325/0.959 m` on run_1 and `0.486/1.505 m` on run_2; speed-error median/P95
is `0.298/0.919 m/s` and `0.387/1.261 m/s`.

The Laguna canonical stream now requires consistent map-frame motion, prevents
stationary strong geometry from entering canonical output by itself, and
publishes through at most two consecutive misses for weak tracks or seven after
20 lifetime hits. An exact
baseline audit confirms that all 600 serialized `/tracked_vehicles_all`
payloads are unchanged on both datasets while the intended canonical output
changes are observed. This does not cap target count or consume GT.

The all-`S_ref` tracking probabilities remain `39.80%/48.98%`, and run_2 paired
tracking P95 is slightly worse than paired raw Stage B P95. Those are visible
local project-gate outcomes; neither the probability relation nor “tracking
P95 no worse than detection P95” is a paper requirement. The Cybertruck has no
GT, so exhaustive semantic false-positive scoring is unavailable. See the
[Stage A](docs/stage_a_acceptance.md), [Stage B](docs/stage_b_acceptance.md),
and current [Stage C](docs/stage_c_acceptance.md) records.

The earlier recorded v9 Foxglove demo is retained only as archived historical
evidence in the [Foxglove acceptance record](docs/foxglove_acceptance.md). It
is not the current operational entrypoint. Current review uses the original
information MCAP and the existing decoded three-LiDAR MCAP as concurrent
players, runs A/B/C online, and never records or replays a result bag. See the
[online review runbook](docs/laguna_online_review.md).

The current A+B+C paper Section V overall status is `NOT_OBSERVABLE`, not
`PASS`. Figure 9's same-reference 2.5D benchmark was not run; Figure 10 lacks
closed-world vehicle/wall point-semantic truth; and Figure 11 lacks exhaustive
semantic false-positive truth. The frozen five-window cohort has no 75--85 m
reference sample, while the full 1x replays do (`51` on run_1 and `287` on
run_2); that recording-specific id=10 coverage still is not exhaustive scene
truth. Figure 12 error distributions are measured, but the paper does not
publish `3 m` position-P95, `3 m/s` speed-P95, or
`P_confirmed >= P_detection` as numeric hard gates.

For context, in the frozen formal windows run_1 has `0.959 m` position P95 and
`27.870 ms` pipeline mean; run_2 has `1.505 m` position P95 and `30.257 ms`
pipeline mean. The paper's
approximately `26 ms` mean is a descriptive result from a different hardware
and scan regime, not a directly comparable hard threshold. Both Laguna runs
retain the paper's `Mc=6` confirmation delay and report all raw-unobservable
reference frames instead of hiding them behind the engineering observability
denominator. The Laguna-only one-sided sparse-update covariance never lowers R
below the paper value and does not remove any detection from association.

## Foxglove online A/B/C review

The supported frontend is independent of the algorithm and owns no rosbag
player. It follows `base_link` in fixed frame `map`, renders one cyan ego box,
yellow id=10 GT, every purple canonical track with position and speed, and the
front/left/right decoded LiDAR clouds in the same 3D view. It has no vehicle
mesh, GT feedback edge, target selector, or target-count cap. The bridge admits
only `/luminar_front/points`, `/luminar_left/points`, and
`/luminar_right/points` among PointCloud2 topics; Stage A/B/C intermediate and
result clouds remain excluded. The raw-cloud layers are a programmer review
aid, not an algorithm-acceptance signal, and GT never enters A/B/C.

Use one `ROS_DOMAIN_ID` in both terminals. Start the frontend and connect
Foxglove before starting the backend so the complete replay is visible:

```bash
cd /home/roar/Documents/Lidar-detection
source /opt/ros/jazzy/setup.bash
source /home/roar/Documents/race_common/install/setup.bash
source /home/roar/Documents/perception-ws/install/setup.bash
source install/setup.bash

export ROS_DOMAIN_ID=219
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_laguna_large_pointcloud.xml"
unset FASTDDS_BUILTIN_TRANSPORTS

ros2 launch lidar_detection laguna_foxglove_online.launch.py port:=8765
```

Connect Foxglove Desktop to `ws://127.0.0.1:8765` and import
[`config/foxglove/laguna_3lidar_detection_online.json`](config/foxglove/laguna_3lidar_detection_online.json).
Then run the two-input online backend from the
[online review runbook](docs/laguna_online_review.md). The backend command must
contain both `--live-only` and `--include-review-topics`: the first forbids a
result bag, and the second supplies review-only GT/TF without exposing either
to A/B/C.

## Reproducible Stage A commands

The manual single-run launch/record examples below remain useful diagnostics,
but their historical 100/500-frame outputs are not the current acceptance
cohort. The formal verdict uses the runner-captured run_2 + run_1 evidence
bound by `docs/stage_a_acceptance_manifest.json`: five 12-second windows,
`600` replay frames and `120` scored frames per dataset.

All commands below consume the already-decoded MCAP. They never read raw LiDAR
PCAP and never invoke or implement a decoder. Use these path definitions in
each terminal:

```bash
export LIDAR_DETECTION_ROOT=/home/roar/Documents/Lidar-detection
export PERCEPTION_WS_ROOT=/home/roar/Documents/perception-ws
export RACE_COMMON_ROOT=/home/roar/Documents/race_common
export LAGUNA_ROOT=/media/roar/data1/rosbags/Laguna
export DECODED_LIDAR_BAG="${LAGUNA_ROOT}/prep_bag/ls_jul_26_3lidar_decoded"
export RAW_VEHICLE_BAG="${LAGUNA_ROOT}/jul_26(chasing)/run_1/rosbag2_2026_07_26-09_29_12_0.mcap"
export STAGE_A_PERF_BAG="${LIDAR_DETECTION_ROOT}/stage_a_artifacts/stage_a_perf_final"
export STAGE_A_QUALITY_BAG="${LIDAR_DETECTION_ROOT}/stage_a_artifacts/stage_a_multiwindow_final"
export STAGE_A_ZERO_REFERENCE_BAG="${LIDAR_DETECTION_ROOT}/stage_a_artifacts/stage_a_ground_pair_zero_reference"
export STAGE_A_ZERO_CURRENT_BAG="${LIDAR_DETECTION_ROOT}/stage_a_artifacts/stage_a_ground_pair_zero_current"
export STAGE_A_GUARDED_BAG="${LIDAR_DETECTION_ROOT}/stage_a_artifacts/stage_a_ground_pair_guarded"
```

### Source, build, and test

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${RACE_COMMON_ROOT}/install/setup.bash"

colcon build \
  --symlink-install \
  --packages-select lidar_detection \
  --cmake-args \
  "-DPERCEPTION_WS_ROOT=${PERCEPTION_WS_ROOT}" \
  -DLIDAR_DETECTION_STRICT_PERCEPTION_WS_PROVENANCE=ON

source "${LIDAR_DETECTION_ROOT}/install/setup.bash"
colcon test \
  --packages-select lidar_detection \
  --event-handlers console_direct+
colcon test-result --verbose
```

Do not accept Stage A unless `colcon test` and `colcon test-result --verbose`
finish with no failures.

### Workspace cleanup before integration or release

Builds and replays must leave generated output only in ignored directories.
Preview the cleanup first, then remove ignored process output without touching
tracked reports or source files:

```bash
git status --short --branch
git clean -ndX
git clean -fdX
git status --short --branch
```

This removes local Colcon output, Python/test caches, MCAP/DB3 recordings, and
Stage A/B/C/Foxglove artifact directories. It does not rewrite the repository
history or remove the tracked acceptance evidence under `docs/`.

### Audit the decoded-bag and extrinsic contract

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"

python3 scripts/audit_laguna_assumptions.py \
  --bag "${DECODED_LIDAR_BAG}" \
  --race-common "${RACE_COMMON_ROOT}" \
  --perception-ws "${PERCEPTION_WS_ROOT}" \
  --urdf "${RACE_COMMON_ROOT}/src/external/common/race_metadata/urdf/iac_car/av24.urdf" \
  --sample-frames 4 \
  --json-out stage_a_artifacts/assumption_audit.json
```

Only the decoded schema, three topics, timing, frame IDs, and AV-24 extrinsics
belong to the Stage A verdict. A map section, if present as a later-stage
preflight, is Stage B evidence and must not determine Stage A acceptance.

### Performance replay: launch, record, and reliably play

The performance/data-flow bag and broad quality bag are separate. Start a fresh
node and recorder for each so counters and output files are unambiguous.

Terminal 1 — launch Stage A:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${LIDAR_DETECTION_ROOT}/install/setup.bash"

ros2 launch lidar_detection laguna_segmentation.launch.py
```

Terminal 2 — record `/clock`, diagnostics, latency, and every visualization
output. Input receipt is audited from the node's per-sensor diagnostic
counters; the three 10 Hz multi-megabyte inputs do not need to be duplicated
inside this evidence bag. Choose a new `STAGE_A_PERF_BAG` if it already exists:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${LIDAR_DETECTION_ROOT}/install/setup.bash"

ros2 bag record \
  --storage mcap \
  --output "${STAGE_A_PERF_BAG}" \
  /clock \
  /lidar_detection/segmented_points \
  /lidar_detection/non_ground_points \
  /lidar_detection/cluster_markers \
  /lidar_detection/segmentation_diagnostics \
  /lidar_detection/segmentation_latency_ms
```

Terminal 3 — play a reproducible ten-second window after the node and recorder
are ready:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"

ros2 bag play "${DECODED_LIDAR_BAG}" \
  --clock 100 \
  --start-offset 1063 \
  --playback-duration 10 \
  --qos-profile-overrides-path \
    "${LIDAR_DETECTION_ROOT}/config/laguna_replay_reliable_qos.yaml" \
  --wait-for-all-acked 10000
```

Stop the recorder cleanly with `Ctrl-C` after playback so `metadata.yaml` and
the MCAP footer are finalized. A process starting, a partial bag, or readable
topics without final accounting is not a successful replay.

### Replay performance and data-flow summary

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${LIDAR_DETECTION_ROOT}/install/setup.bash"

python3 scripts/summarize_stage_a_replay.py \
  "${STAGE_A_PERF_BAG}" \
  --output stage_a_artifacts/stage_a_perf_final_acceptance.json
```

This summary gates data flow and performance only. Its `accepted=true` does not
claim segmentation quality or ground truth.

### Broad multi-window quality bag

Restart the Stage A node, then record a second bag in another terminal:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${LIDAR_DETECTION_ROOT}/install/setup.bash"

ros2 bag record \
  --storage mcap \
  --output "${STAGE_A_QUALITY_BAG}" \
  /clock \
  /lidar_detection/segmented_points \
  /lidar_detection/non_ground_points \
  /lidar_detection/clustered_non_ground_points \
  /lidar_detection/cluster_markers \
  /lidar_detection/segmentation_diagnostics \
  /lidar_detection/segmentation_latency_ms
```

After the fresh node and recorder are ready, play ten five-second windows in
ascending source-time order. At the configured 2 Hz visualization rate this
produces 100 broad-scene segmented frames:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"

for OFFSET_S in 100 500 800 950 1058 1150 1300 1450 1580 1628; do
  ros2 bag play "${DECODED_LIDAR_BAG}" \
    --clock 100 \
    --start-offset "${OFFSET_S}" \
    --playback-duration 5 \
    --qos-profile-overrides-path \
      "${LIDAR_DETECTION_ROOT}/config/laguna_replay_reliable_qos.yaml" \
    --wait-for-all-acked 10000
done
```

Stop the recorder cleanly after the final window. Verify that the diagnostics,
latency, and compact cluster topics contain `500` messages and each decimated
visualization topic contains exactly `100` messages. Gate the complete broad
run separately from the formal ten-second run:

```bash
python3 scripts/summarize_stage_a_replay.py \
  "${STAGE_A_QUALITY_BAG}" \
  --output stage_a_artifacts/stage_a_broad_final_acceptance.json
```

### Equation (1) observability A/B audit

The paper has no minimum connecting-vector parameter. Laguna's 64-layer Iris
stream nevertheless contains adjacent observed returns separated by only a
few millimetres, below the sensor's spatial precision. The configured
`5 mm` value is therefore an input-observability adapter, not a replacement
for the paper's `20 deg` ground threshold.

Record the compact cluster cloud, diagnostics, and latency over the same
four-second source window (`--start-offset 1268.8`) for:

1. a first final-binary threshold-zero repeatability capture;
2. an independent second final-binary capture with
   `segmentation.minimum_ground_pair_distance_m:=0`;
3. a final-binary guarded capture with the Laguna value (`0.005 m`).

All three captures must use the same final segmentation binary, canonical
config, decoded/raw inputs, source window, and timing contract. Each runner
capture report records the exact override; only final-binary captures belong
to the final verdict.

Then run the fail-closed paired audit:

```bash
python3 scripts/audit_stage_a_ground_pair_guard.py \
  "${STAGE_A_ZERO_CURRENT_BAG}" \
  "${STAGE_A_GUARDED_BAG}" \
  --zero-threshold-reference "${STAGE_A_ZERO_REFERENCE_BAG}" \
  --zero-threshold-reference-capture-report \
    "${STAGE_A_ZERO_REFERENCE_BAG}_capture.json" \
  --baseline-capture-report \
    "${STAGE_A_ZERO_CURRENT_BAG}_capture.json" \
  --guarded-capture-report \
    "${STAGE_A_GUARDED_BAG}_capture.json" \
  --source-bag "${DECODED_LIDAR_BAG}" \
  --source-start-offset-s 1268.8 \
  --source-duration-s 4.0 \
  --qos-profile \
    "${LIDAR_DETECTION_ROOT}/config/laguna_replay_reliable_qos.yaml" \
  --segmentation-executable \
    "${LIDAR_DETECTION_ROOT}/build/lidar_detection/segmentation_node" \
  --canonical-config \
    "${LIDAR_DETECTION_ROOT}/config/laguna_segmentation.yaml" \
  --temporal-contract scan-end-offset-v1 \
  --output stage_a_artifacts/stage_a_ground_pair_final_ab.json
```

The report must show `40/40` identical semantic stamps, bit-for-bit identical
threshold-zero PointCloud2 data, guarded-pair p95/maximum fractions no greater
than `1%/2%`, changed-XYZ p95/maximum fractions no greater than `1%/2%`, and
zero observed pixels without local SG support. The accepted final-binary run
measured guard p95/maximum `0.129585% / 0.256115%`, changed-XYZ p95/maximum
`0.027207% / 0.032533%`, and zero unsupported observed pixels.

### Three quality evaluators

Primary local normal/PCA plus KNN automated geometric proxy, inspired by the
Section V segmentation analysis but not a reproduction of Figure 9:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"

python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --output stage_a_artifacts/stage_a_final_normal_knn.json
```

This command returns success when it produced a valid report; it has no
built-in quality pass threshold. It is not human-labelled ground truth.
The final gate also requires five frozen sensitivity reports. Generate them
from the same broad bag:

```bash
python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --output stage_a_artifacts/stage_a_final_normal_sensitivity_default.json

python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --ground-minimum-abs-normal-z 0.85 \
  --ground-maximum-abs-normal-xy-component 0.45 \
  --non-ground-maximum-abs-normal-z 0.80 \
  --non-ground-minimum-abs-normal-xy-component 0.50 \
  --output stage_a_artifacts/stage_a_final_normal_sensitivity_looser.json

python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --ground-minimum-abs-normal-z 0.95 \
  --ground-maximum-abs-normal-xy-component 0.25 \
  --non-ground-maximum-abs-normal-z 0.50 \
  --non-ground-minimum-abs-normal-xy-component 0.75 \
  --output stage_a_artifacts/stage_a_final_normal_sensitivity_strict.json

python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --normal-neighbors 16 \
  --normal-max-radius-m 2.0 \
  --output stage_a_artifacts/stage_a_final_normal_sensitivity_n16_r2.json

python3 scripts/evaluate_stage_a_normal_knn.py \
  "${STAGE_A_QUALITY_BAG}" \
  --normal-neighbors 32 \
  --normal-max-radius-m 3.0 \
  --output stage_a_artifacts/stage_a_final_normal_sensitivity_n32_r3.json
```

Conservative anchor-connected local-plane advisory proxy:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"

python3 scripts/evaluate_stage_a_ground_quality.py \
  "${STAGE_A_QUALITY_BAG}" \
  --output stage_a_artifacts/stage_a_final_ground_advisory.json
```

Its project-specific `accepted` field is advisory and cannot independently
accept or reject Stage A.

Transponder-pose-aligned opponent clustering proxy:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${RACE_COMMON_ROOT}/install/setup.bash"

python3 scripts/evaluate_stage_a_opponent_proxy.py \
  "${STAGE_A_QUALITY_BAG}" \
  "${RAW_VEHICLE_BAG}" \
  --minimum-roi-points 100 \
  --json-out stage_a_artifacts/stage_a_final_opponent_proxy.json
```

The target and ego inputs are CG poses. The evaluator shifts both rearward by
the AV-24 planar CG offset of `1.248 m` before scoring. This is a cluster
compactness/spill proxy, not point-level vehicle or wall ground truth.
The final report must contain at least 50 Stage A frames; a short-window proxy
cannot satisfy the combined acceptance gate.

### Combined fail-closed Stage A gate

Run this only after the complete dual-dataset manifest and every referenced
report/capture artifact have been produced:

```bash
cd "${LIDAR_DETECTION_ROOT}"
source /opt/ros/jazzy/setup.bash
source "${PERCEPTION_WS_ROOT}/install/setup.bash"
source "${LIDAR_DETECTION_ROOT}/install/setup.bash"

python3 scripts/assess_stage_a_acceptance.py \
  --evidence-manifest docs/stage_a_acceptance_manifest.json \
  --output /tmp/stage_a_acceptance_recheck.json
```

This is the machine-readable combined Stage A verdict. The manifest uses
schema v3 and the cross-dataset acceptance report uses schema v4. The
hash-bound report consistency gate covers both datasets' raw/decoded/output bag
manifests, `600` replay frames and `120` scored frames per dataset, exact output
stamp cohorts, capture reports, the final-binary ground-pair A/B, normal+KNN
primary and five sensitivities, opponent proxy, and config/binary/tool hashes.
The tracked result is `accepted=true`, `831/831` checks passed, with no
failures. It remains engineering acceptance against automated proxies, not
accuracy against human-labelled point ground truth.

### Exit codes and interpretation

| Command | `0` | `1` | `2` |
|---|---|---|---|
| assumptions audit | audited contract passed | input/audit failure | not used |
| replay summary | performance/data-flow gates passed | invalid or unreadable input | a gate failed |
| paired ground observability audit | threshold-zero compatibility and guarded scope passed | invalid or unreadable input | a gate failed |
| normal+KNN proxy | valid report produced | evaluator/input failure | not used |
| ground advisory proxy | configured advisory gates passed | evaluator/input failure | an advisory gate failed |
| opponent pose proxy | configured proxy gates passed | evaluator/input failure | a proxy gate failed |
| combined Stage A gate | every frozen Stage A gate passed | invalid/missing report | one or more Stage A gates failed |

An exit code of zero from any one evaluator is never sufficient for Stage A
acceptance. The tracked acceptance record documents the exact combined verdict
used for the Stage A commit; reruns must satisfy the same fail-closed gate.
