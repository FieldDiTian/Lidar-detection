# Paper methodology and Laguna contract

Status: **the current run_2 + run_1 Stage A cycle is committed at `7103943`,
the corrective Stage B cycle is committed at `5f7e520`, and the fresh Stage C
motion-adaptive final-v4b cycle has passed its dual-record engineering gate with
`commit_allowed=true`.**
Values marked
“measured” below were read from the current local artifacts and must be
re-audited if the bag, `perception-ws`, `race_common`, map, tested binary, or
configuration changes. See
`docs/stage_a_acceptance.md`, `docs/stage_b_acceptance.md`, and
`docs/stage_c_acceptance.md` for the exact evidence and claim boundaries. The
paper Section V overall status is `NOT_OBSERVABLE`, with
`section_v_reproduced=false`; missing paper evidence is not renamed a pass, and
failures of local project gates do not turn it into a paper comparison
shortfall.

## Source

- Paper: `2501.14502v1.pdf`, 13 pages.
- Title: “LiDAR-Based Vehicle Detection and Tracking for Autonomous Racing.”
- SHA-256:
  `cb2ec16c3e0034865bca53a5dde0a5ef8b938be48bbbbb377cf751aaf6079bb3`.
- Relevant methodology: Section III, pages 4–8.
- Results: Section V, pages 8–11; parameters: Table I, page 12.

The paper contains two apparent formula/text inconsistencies. This
implementation follows the stated geometry and locks the choice with synthetic
tests:

1. Ground slope is the angle to the horizontal plane,
   `atan2(abs(delta_z), horizontal_distance)`. A flat plane must be ground and
   a vertical wall must be non-ground. The printed ratio in Equation (1)
   appears inverted.
2. Range-image neighbors are connected when the standard incidence angle
   `beta` is **greater** than `thseg`. Equal-range neighbors must connect and a
   large depth discontinuity must split. The prose on page 5 says “lower,”
   which conflicts with the standard geometry and the paper’s parameter trend.

These are testable implementation decisions, not claimed corrections to the
paper.

## Domain-assumption alignment

| Paper assumption | Laguna evidence and implementation contract |
|---|---|
| Unstructured, possibly non-uniform/time-varying scans | Measured PointCloud2 messages are unorganized (`height=1`) and carry per-point azimuth/elevation. The implementation must use the per-point values and must not use a fixed elevation table. |
| XYZ, intensity, and ring/layer for every point | The bag was produced by the sibling `perception-ws` Luminar decoder. Its exact fields use `x/y/z`, `reflectance`, and `line_index`; Stage A reuses that checkout's Luminar SDK layout and maps `reflectance` to paper intensity and `line_index` to paper layer. It is deliberately not a generic decoder or alias layer. |
| Input points represent sensor-accepted physical returns | `perception-ws` preserves the Iris SDK's `existence_probability_percent` (`uint8 0..255` representing `0..100%`). Laguna applies an inclusive `>=128` input gate before the paper range image. This is the sensor vendor's own return-authenticity metadata, not a learned detector, a vehicle-height/point-count rule, or a paper classifier parameter. All emitted-ray elevation metadata remains available for layer ordering even when a return is rejected. |
| Adjacent or overlapping multi-LiDAR FOV | Three decoded topics have front/left/right frames. Current race_common yaw placement creates front-to-side overlap and a narrow rear gap between the two side sensors. Cross-sensor merging occurs only after transforming to `base_link`, and all three neighboring seams (front-left, front-right, left-right rear) use the paper's `thmrg`. |
| Known target dimensions | Required by Stage B. The paper does not publish AV-21 target length/width, so those values must come from the Laguna vehicle metadata and remain configurable. |
| Precise EGO localization and a track map | The synchronized Laguna vehicle bag contains map-frame localization and track paths. Stage B must interpolate the EGO pose at the LiDAR header timestamp; using callback/processing time is forbidden. |
| Motion distortion is negligible because relative speed is small | Not supported on Laguna. The accepted Stage B audit measures about 99.1 ms scan spans, 6.16–8.41 m/s relative-speed P95, and 1.40–1.53 m uncompensated target-motion residual P95. Ego motion is deskewed; target motion is left to Stage C without online GT. |

## Measured decoded-bag contracts

Existing run_1 bag:

```text
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded
```

Current `ros2 bag info`:

- duration: `1647.280357143 s`;
- messages: `49,422`;
- exactly `16,474` PointCloud2 messages on each input:
  `/luminar_front/points`, `/luminar_left/points`,
  `/luminar_right/points`;
- each header stamp equals its MCAP log time; steady-state inter-sensor skew is
  below `0.2 ms`, so the Stage A synchronizer uses a `1 ms` gate;
- steady-state period measured from the opening frames: approximately `100 ms`
  (`10 Hz`), not the paper’s `50 ms` (`20 Hz`);
- steady-state scan: 64 `line_index` values (`0..63`) and about 65,130 points
  per sensor; the first bag-boundary frame is partial (52 lines);
- `line_index` is a scan-layer identifier, not a monotonic elevation bin. In
  the audited replay window, numeric ring order is interlaced and the largest
  adjacent ring-median elevation jump across the three sensors is about
  `0.143 rad`. For every frame, the adapter therefore computes the median
  elevation of each `line_index` from **all emitted rays**, including explicit
  depth-zero/no-return records, and orders layers from highest to lowest median
  elevation. The segmenter still uses every valid return's measured elevation
  in the Elevation Image. If all-ray metadata is unavailable for one layer,
  valid-return median elevation is only a fallback. Numeric `line_index` order
  and a fixed elevation table are both forbidden;
- frame IDs are `luminar_front`, `luminar_left`, and `luminar_right`;
- data is little-endian and includes explicit zero-depth/no-return samples.

The decoded point `timestamp` is a per-frame offset, not Unix time. Its measured
span is approximately `0..0.099 s`, which exposes the full scan duration.
Unlike the paper, the Laguna runtime applies ego-motion deskew because the
paper's small-relative-motion assumption is not supported by this dataset.
This is a disclosed Laguna input-domain adaptation: each accepted point is
transformed to the synchronized three-LiDAR scan end using only EGO odometry.
Target motion is not compensated, and a missing odometry bracket fails closed.
The `sensor_id` field is zero in all three topics and is not a valid source
identifier; topic/frame is the source authority.

Measured point fields:

```text
timestamp, x, y, z, reflectance,
return_index, last_return_index, sensor_id,
azimuth, elevation, depth, line_index, frame_index,
detector_site_id, scan_checkpoint, existence_probability_percent,
data_qualifier, blockage_level
```

The producing implementation is
`/home/roar/Documents/perception-ws/src/pcap/src/decoders/luminar_iris_decoder.cpp`
(audited SHA-256
`c6e814760bcdf8c6c190e36b7252db29a9f540e60456b9ed42ef60a69dff5666`).
It first encodes the Luminar SDK `UnstructuredCombinedLayer`, then deliberately
rewrites the SDK's `timestamp` metadata and bytes from `UINT8[8]` to one
`FLOAT64` relative time. The consumer validates all 18 fields and reuses the
SDK `CombinedData` raw-buffer layout while reading that one post-decode field
as `double`. It neither re-decodes PCAP nor links the SDK's old,
toolchain-incompatible static libraries.

The new usable Jul26 chasing run_2 contract is:

```text
decoded: /media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded
raw:     /media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap
```

Its finalized decoded bag has `16,327` equal-count, monotonic messages on each
front/left/right topic, the same 18-field schema and decoder implementation,
and sampled three-LiDAR skew below the `1 ms` Stage A gate. The final Stage A
cohort uses run_2 plus the existing run_1 with one shared binary and parameter
set. Parameter selection and final scoring used this same two-bag cohort, so it
is cross-record consistency evidence, **not held-out generalization**.

Jul26 chasing run_4 is excluded as `DATA_UNAVAILABLE`: its raw information
MCAP is corrupt at byte offset `799575`, and no independently validated decoded
front/left/right PointCloud2 rosbag is available. This is missing usable input
evidence, not an algorithm miss. A readable raw bag and validated decoded bag
are required before run_4 can enter the cohort.

The sibling SDK's structured-cloud row reordering helper cannot be called on
this bag because the decoder intentionally publishes an unstructured
`height=1` cloud. The local all-ray per-layer median aggregation above is the
minimum adaptation needed to reconstruct top-to-bottom 2.5D image rows; it is
not another LiDAR or PCAP decoder.

`azimuth` and `elevation` are radians. The valid horizontal span is roughly
120–126 degrees per sensor. Stage A parameters therefore adapt the paper’s
`n=32, m=857` experimental image to the measured 64-line Laguna scan while
preserving the paper thresholds.

Although each message says `is_dense=true`, sampled zero-depth fractions vary
from about `5.7%` to `58.5%`. A return is valid only when XYZ/depth are finite
and `depth>0`, and the configured Laguna adapter additionally requires the
SDK raw existence-probability value to be at least `128` (approximately
`50%`). A 20-frame diagnostic cohort found that this boundary rejected
`98.88%` of a front-sensor-fixed, approximately `2.05 m` low-reflectance
return surface while retaining `96.71%` of returns in the independently
transponder-aligned opponent ROI. `data_qualifier`, `blockage_level`, and
return index did not separate those cohorts and are therefore not used as
filters. These figures justify testing the input adapter; only a fresh full
Stage A acceptance replay can accept it. The final run_2 and run_1 evidence
contains `600` synchronized/processed sets and `120` scored visualization
frames per dataset, as documented in `stage_a_acceptance.md`. The current
run_1 `metadata.yaml` also
contains a known per-file count anomaly (`98,844` versus the
MCAP/topic-summary total `49,422`); acceptance uses the MCAP summary and equal
per-topic counts.

## Vehicle-fixed transforms

The transform authority is the current clean `race_common` checkout
`stable@9aa958ef0c059df366cda94876f94ad416faef64` and its AV-24 URDF, not copied
Putnam calibration. The Jul26 raw bag’s `/robot_description` independently
contains the same values:

```text
rear_axle_middle -> luminar_front:
  xyz = [2.222,  0.005, 0.448], yaw =    0 deg
rear_axle_middle -> luminar_left:
  xyz = [1.564,  0.149, 0.535], yaw = +112.5 deg
rear_axle_middle -> luminar_right:
  xyz = [1.574, -0.153, 0.535], yaw = -112.5 deg
base_link -> rear_axle_middle:
  identity
```

Equivalent front-referenced checks:

```text
luminar_front -> luminar_left:
  xyz = [-0.658,  0.144, 0.087], yaw = +112.5 deg
luminar_front -> luminar_right:
  xyz = [-0.648, -0.158, 0.087], yaw = -112.5 deg
```

The launch configuration records these values for reproducible playback, while
the audit test compares them against the named URDF source.

## Stage A: Point Cloud Segmentation

Per sensor, in parallel:

1. Adapt the already-decoded cloud through the exact `perception-ws` Luminar
   schema, preserve all-ray layer/elevation metadata and relative timestamp,
   reject zero-depth placeholders, then reject otherwise valid returns whose
   SDK `existence_probability_percent` is below the inclusive Laguna boundary
   `128`. Rejected returns still contribute their finite emitted-ray elevation
   to layer ordering. The four accounting classes (valid, non-finite,
   zero-depth, and SDK-probability rejected) must sum exactly to input points.
2. Order layers top-to-bottom by all-ray median elevation, then build an
   azimuth-layer Range Image and an Elevation Image using each valid point's
   real `line_index`, azimuth, elevation, and depth.
3. For collisions in one pixel, retain only the largest-reflectance point for
   segmentation and output, while accounting explicitly for every discarded
   collision return.
4. Fill missing pixels from non-empty neighbors in the same image column using
   an arithmetic mean. The paper does not publish a kernel size; this package
   therefore discloses and tests the minimal deterministic interpretation:
   use the nearest observed point above and below, or copy the sole available
   side at a column boundary. This interpretation is not claimed to be the
   authors' unique unpublished implementation.
5. Compute adjacent-layer ground slope from the 3D connecting vector and apply
   a column-wise Savitzky–Golay window. Laguna's 64-layer Iris stream can place
   two distinct observed returns only a few millimetres apart on the same
   surface; below the sensor's spatial precision the direction of that vector
   is not observable. For two **observed** returns only, a connecting-vector
   length strictly below `0.005 m` is therefore recorded as an unavailable
   Equation (1) sample. Mean-filled cells retain the paper path. This is a
   Laguna input-observability adapter, not a paper threshold. Setting it to
   zero disables the adapter. On the audited 40-frame cohort, two independent
   zero-threshold captures from the final binary have bit-for-bit identical
   clustered `PointCloud2.data` sequences.
6. Mark slopes above `thgnd` as non-ground; the final row is ground by default.
7. Apply Non-Ground Range Image Reparation (NGRIR) horizontally. For every
   candidate cell and every equal offset `k` in the half-window, accept only an
   **original** non-ground pair at `(j-k, j+k)` whose range difference is
   strictly below `thr`. Set the virtual range to the arithmetic mean of all
   accepted pair endpoints. Repaired cells never support later repairs, so
   reparation is non-cascading.
8. Run four-neighbor angle-based BFS clustering.
9. Recover an original observed return overwritten by the synthetic NGRIR
   mean only when its original resolved range differs from that mean by no
   more than `5.0 m` and its original XYZ lies within `1.0 m` of an
   **original** non-ground point in the same final single-sensor BFS label.
   Freeze this support set before recovery, so recovered points cannot support
   one another. Retain the original XYZ/range and publish class `3`
   (`kNgrirRecovered`), never the synthetic mean geometry.
10. Transform results into `base_link`.
11. Merge clusters across all three neighboring sensor seams using `thmrg`.
    This includes the left-right rear seam: the side FOVs have a narrow angular
    gap, but a nearby object can still occupy both edge columns and satisfy the
    paper's Euclidean merge test after both clouds are in `base_link`.
12. Apply the Laguna truth-free ground-semantic adapter to each already-merged
    non-ground cluster, before constructing Stage B's compact cloud. A cluster
    is reclassified as ground only when its `max(z)-min(z)` is **strictly below
    `0.03 m`** and at least one of these conditions holds: its output-frame
    `max(z)` is **strictly below `0.40 m`**, or the merged cluster has **strictly
    fewer than 3 measured returns**. Laguna's canonical output frame is
    `base_link`; the height guard preserves supported thin elevated vehicle
    surfaces such as wings and underbody returns, while the support guard
    rejects isolated one- or two-return splash/noise. Point support is counted
    after cross-sensor seam merging, so three returns split across sensors are
    treated identically to three returns from one sensor. `0.03 m` is three
    times the Luminar Iris `0.01 m` range precision. The `0.40 m` height was
    selected by offline ablation: `0.30`, `0.40`, and `0.45 m` retained the
    same GT-referenced target lineage on both frozen run_1/run_2 windows;
    `0.40 m` removed more low road clusters than `0.30 m` while retaining
    substantially more margin than `0.45 m` to the lowest observed elevated
    target surface. The support boundary was likewise selected offline:
    rejecting only one- and two-return fragments restored the frozen loose
    geometric-proxy precision boundary without deleting the smallest observed
    three-return elevated target cluster. GT is used only to evaluate the
    frozen ablation; neither runtime predicate consumes it. This policy
    is disabled by default for generic configurations and is applied on every
    synchronized set, including sets where full visualization data is not
    retained. It uses no transponder/GT, target direction, vehicle count, or
    track slot. It is a Stage A ground-semantic adapter after cross-sensor
    merging—not a Stage B vehicle-height gate, vehicle classifier threshold,
    or parameter published by the paper.

Paper parameters retained unless Laguna evidence requires a documented
override:

```text
Savitzky-Golay window: 5
ground threshold:      20 deg
cluster threshold:      2.5 deg
NGRIR window:           9
NGRIR depth threshold:  5.0 m
Laguna observed-return
recovery range delta:    5.0 m      (adapter, not paper)
Laguna same-label
support radius:           1.0 m      (adapter, not paper)
cross-sensor merge:      1.80 m
Laguna SDK existence
probability minimum:      128/255  (input adapter, not paper)
Laguna observed-pair
minimum 3D baseline:      0.005 m   (input adapter, not paper)
Laguna merged-cluster
minimum vertical span:     0.03 m    (ground adapter, not paper)
maximum ground height:     0.40 m    (`base_link`, ground adapter, not paper)
minimum elevated support:  3 points  (post-merge ground adapter, not paper)
```

For NGRIR, window `9` means offsets `k=1..4`, not a radius of nine.
At exactly `5.0 m` range difference the pair is rejected. A repaired cell is a
virtual BFS bridge. An observed return can inherit that final label only via
the frozen original-support policy above; when accepted it is emitted as class
`3` with its untouched measured geometry.

The frozen scope gates require the affected observed-pair fraction to remain
at or below `1%` p95 and `2%` maximum, with zero observed pixels losing all
local SG support. The final 40-frame run_1 A/B uses three independent captures
from the final binary: two zero-threshold repeatability runs and one `5 mm`
guarded run. The two zero runs are bit-for-bit identical. Guard fraction
p95/maximum is `0.129585% / 0.256115%`, changed-XYZ fraction p95/maximum is
`0.027207% / 0.032533%`, and unsupported observed pixels remain zero. Only
final-binary captures participate in this verdict.

### Stage A evaluation evidence and limits

No manually labelled Laguna point cloud is available in this repository.
Consequently, Stage A has **no human ground truth** and must never describe the
following evidence as such:

1. `evaluate_stage_a_normal_knn.py` is the primary local automated geometric
   proxy inspired by the Section V segmentation analysis, not a reproduction
   of Figure 9. It constructs labels from XYZ-only PCA plane normals and KNN
   ambiguity resolution before reading the prediction class.
2. `evaluate_stage_a_ground_quality.py` is a conservative anchor-connected
   local-plane advisory proxy. Its project thresholds are not paper thresholds
   and its `accepted` field is not, by itself, Stage A acceptance.
3. `evaluate_stage_a_opponent_proxy.py` uses transponder-derived opponent pose
   only to measure cluster compactness, dominance, extent, and spill around an
   inflated vehicle prism. It cannot produce point-level vehicle/wall labels,
   detection recall, or semantic proof of a mixed cluster.

The target reference is an **offline scoring input only** and is never
subscribed by the runtime segmentation node. It covers the instrumented id=10
racer; the Tesla Cybertruck has no ground truth/reference pose in these bags.
An unmatched cluster therefore cannot be called a false positive solely from
the transponder stream, and target count/direction must not be hard-coded.

The final shared-parameter run_2/run_1 primary results are:

| dataset | frames | coverage | TPR | PPV | F1 | minimum sensor F1 |
|---|---:|---:|---:|---:|---:|---:|
| run_2 | `120` | `0.959361` | `0.783974` | `0.921170` | `0.847052` | `0.814882` |
| run_1 | `120` | `0.960747` | `0.815880` | `0.953506` | `0.879341` | `0.864644` |

All five frozen normal/PCA+KNN sensitivities pass on both datasets. Their F1
spans are `0.006043` for run_2 and `0.004248` for run_1, below the `0.03`
gate. The opponent proxy also passes: run_2 has `29` usable frames,
`0.559524` median coverage, p90 `3` significant clusters, maximum dominant
extent `4.763 x 1.909 m`, maximum outside fraction `0.025806`, and zero
probable-mix frames; run_1 has `43`, `0.653409`, p90 `2`,
`4.447 x 2.576 m`, `0`, and zero respectively.

Each dataset's five 12-second windows produces `600/600` synchronized and
processed sets with zero error/drop. Stage A algorithm latency is
`25.772 / 36.602 ms` mean/p95 on run_2 and `24.726 / 34.451 ms` on run_1.
The paper Section V value of about `26 ms` is a descriptive mean for the
complete pipeline on a different hardware and scan regime. It is not a numeric
hard gate directly comparable to these Stage A-only values, which remain timing
context rather than a claim that A+B+C Section V latency has been reproduced.

The paper does not publish the normal-component, PCA-quality, or KNN thresholds
used by its offline labeller. The normal+KNN report must therefore include all
chosen parameters and sensitivity results. Horizontal obstacle surfaces such
as a roof may be labelled ground; normals are unreliable at boundaries,
degenerate scan lines, and sparse far range; unresolved points are excluded
from TPR/PPV/F1 and exposed through coverage; KNN can propagate a wrong local
seed; and the evaluated visualization cloud is temporally decimated and has
already been transformed and merged in `base_link`.

Stage A cannot pass until:

- schema/frame/time/FOV/extrinsic audits pass for all three topics;
- formula-level synthetic tests pass for ground, wall, gap repair, depth
  discontinuity, sub-precision observed pairs, the strict distance boundary,
  mean-filled-pair preservation, and cross-sensor seam merging;
- all three real inputs are received and accounted independently;
- output labels, non-ground points, clusters, latency, dropped frames, and
  synchronization skew are recorded;
- a representative Laguna playback produces readable output topics with no
  backlog and processing latency below the measured 100 ms input period;
- the automated normal+KNN proxy, its sensitivity runs, the conservative
  ground advisory proxy, and the transponder pose proxy are all reported with
  their coverage and limitations; none is presented as manual or independent
  semantic ground truth;
- the final broad-window proxy results and the final full `colcon` suite pass,
  and the tracked Stage A acceptance record contains the exact commands and
  artifact values;
- the paired observability audit proves a common semantic-stamp cohort,
  bit-for-bit threshold-zero compatibility, local guarded changes, the
  frozen `1%/2%` scope limits, and zero unsupported observed pixels;
- `scripts/assess_stage_a_acceptance.py` accepts the final assumption, replay,
  paired observability, primary normal+KNN, five frozen sensitivity, and broad
  opponent reports.
  Its manifest schema-v3 / cross-dataset schema-v4 hash-bound report
  consistency gate must bind both raw/decoded/
  output bag manifests, capture reports, output semantic-stamp cohorts,
  config/binary/tool hashes, and every numeric report aggregate. The final
  record has `accepted=true`, `831/831` checks passed, and no failures. This is
  the required combined engineering gate, while still not constituting
  evaluation against human ground truth.

Only then is the Stage A commit allowed.

## Later stage gates

The paper's dimensional contract is mixed rather than uniformly 2D or 3D:

- Stage A consumes and segments a 3D point cloud. Its range/elevation images
  are 2D indexing structures that retain a reversible mapping to 3D points.
- Stage B consumes those 3D cluster points, but its vehicle model and output
  are only the planar `{x, y, psi, W, L}` rectangle. Classification, rectangle
  fitting, evaluation, and this package's wire schema are planar. Input Z is
  retained at the Stage A/B boundary but is not serialized as an estimated
  height; detection Z is zero, and no vehicle-height gate is permitted.
- Stage C uses the paper's planar CVTR state
  `[x, y, v, course, yaw_rate]`.

Stage A's `/lidar_detection/cluster_markers` uses a 3D axis-aligned `CUBE`
only as a translucent segmentation-debug AABB (`segmentation_aabb`). It does
not participate in classification or pose estimation and must not be labelled
as a detected-vehicle box in Foxglove. Stage B vehicle markers must instead use
the paper-aligned planar fixed-`W/L` rectangle and heading arrow at `z=0`.

This is stated directly in the paper rather than inferred from our wire format:
the introduction calls the pipeline output the target's “2D pose”; Section
III-B asks for `{x, y, psi}` from the “3D scan points” and defines the fitted
rectangle by `{x, y, psi, W, L}`; Section III-C says CVTR describes a rigid
body “on a plane.” Figure 12 likewise reports map/vehicle-frame `x` and `y`,
heading `psi`, and tracked speed `V`, with no `z`, height, roll, pitch, or 3D
box error. Its distributions are visually cropped to the 95th percentile, but
the paper does not state a numeric p95 position-error acceptance threshold.
Project-created numeric gates must therefore be identified as engineering
checks or comparison aids and must not be attributed to the paper.

Stage B implements size and track-surface filtering, fixed-dimension rectangle
fitting, and the paper’s centerline-reference/variance-minimization dual
heading estimator. Its accepted report measures detection range and pose
errors against the eligible Laguna pose reference without calling the
transponder-derived stream independent perception ground truth.

The paper-aligned hard rectangle remains authoritative for REF/VAR selection,
Equation (5), and tie-to-REF behavior. Laguna adds three explicitly operational
adapters around that estimator:

- a symmetric 100 m radial operating envelope, computed from the original
  all-return cluster XY centroid before track/MBR/REF/VAR fitting;
- deterministic fixed-footprint oriented-IoU suppression at the frozen online
  threshold `0.01` removes overlapping hypotheses caused by
  cross-sensor/cluster fragmentation without imposing a target-count cap; and
- a soft boundary-evidence center plus frozen radial/tangential correction
  reduces the geometric-center bias observed on development windows.

The correction coefficients are fitted offline and frozen before sealed
validation. Runtime code consumes only the point-cloud-derived rectangle
evidence and EGO pose; it does not subscribe to `/transponder/in`,
`/perception/tracked_objects`, a target ID, or any association result. These
steps are Laguna engineering adaptations, not claims about the paper's
Algorithm 5.

Stage B has explicitly separate engineering, local-project, and paper-result
statuses. Its commit gate covers observable engineering evidence: complete
replay accounting, source/artifact integrity, id=10 target association, planar
pose estimation, and latency. The `0.70` all-`S_ref` recall, `0.75` near-field
recall, and `3 m` position-P95 thresholds are local project gates, not paper
Section V requirements. Stage B alone cannot reproduce Section V because it
lacks the final tracker, Figure 9's same-reference 2.5D benchmark, and Figure
10's closed-world point-semantic truth. Its paper status is therefore
`NOT_OBSERVABLE`, with `section_v_reproduced=false`; that status is never
renamed `PASS` and does not permanently block a Stage B engineering commit.

For the current dual-record checkpoint, all-`S_ref` recall is 44.56% on run_1
and 73.05% on run_2; near `abs(x)<=40 m` recall is 67.45% and 72.54%.
These values fail one or more local project gates and are reported as
`PROJECT_GATE_SHORTFALL`; they do not change the paper status from
`NOT_OBSERVABLE`. The engineering observability gate is reported separately:
among `S_ref` frames with at least three raw XYZ returns in the target-oriented
ROI, recall is 90.00% and 92.84%, above the project threshold of 80%. This
conditional denominator never replaces `S_ref` in the Figure 11 probability
report and is never an online GT feature.

An independent exact-label lineage audit also starts from point-time-complete
raw target visibility, joins the corresponding Stage A cluster label, and
checks whether Stage B retains that same target-family label. Retention is
249/258 = 96.51% on run_1 and 287/299 = 95.99% on run_2, above the frozen 95%
engineering threshold. The acceptance assessor recomputes this lineage and
the NMS selection witness directly from both result bags; neither denominator
is an online detector input.

Laguna is open-world for false-positive accounting. `/transponder/in` and its
`/perception/tracked_objects` conversion provide the id=10 racer reference,
but do not provide an exhaustive list of physical objects. In particular, a
Tesla Cybertruck observation vehicle can be present without its own pose
topic. Clusters outside the id=10 footprint are therefore `unresolved`, not
semantic false positives. The paper's single-opponent/no-other-obstacle
premise may be evaluated only as an explicitly requested closed-world
sensitivity, never inferred from the number of telemetry IDs.

The vehicle classifier must not add a configurable minimum-return threshold.
Paper Section III-B lists only a cluster's “longest dimension” and
track-surface membership, but it does not explicitly define that dimension as
XY or XYZ. Because its target model supplies `W/L` but no height and all later
pose equations are planar, this implementation uses the longest XY
minimum-bounding-rectangle edge. That is a disclosed operational
interpretation, not an ambiguity the paper itself resolves. The implementation
treats fewer than three non-collinear XY points as a degenerate pose-estimation
domain; this is not attributed to the paper or exposed as a tunable detection
gate.

For each REF or VAR heading hypothesis, the cluster XY points are projected
onto the two orthogonal rectangle axes. On each axis, this implementation
reuses the L2-nearest-boundary rule from Xiao et al. Algorithm 5: select the
minimum or maximum boundary whose full point-distance vector has the smaller
L2 norm. The main paper does not expand the subsequent fixed-`W/L`
translation. Intersecting the two selected edges as the observed corner `p_c`
and imposing known `L` and `W` once from that corner is therefore a disclosed
project interpretation, not a step attributed verbatim to Algorithm 5.
Rectangle translation must not enumerate all four corners or maximize the
later Equation (5) inlier count.

The variance search estimates an orthogonal axis pair. Its fitted projection
with the larger observed span determines the vehicle long axis and therefore
`psi_VAR`; `psi_REF` may only resolve that long axis's remaining pi-direction
ambiguity. It must not use the reference direction to replace the fitted long
axis with its perpendicular axis. Equation (5) then counts points inside the
two exact fixed-size rectangles with zero inlier margin: select `psi_REF` when
`|P_REF| >= |P_VAR|`, including an exact tie, and select `psi_VAR` otherwise.

Laguna path direction is defined by the order of the timestamp-paired `/bmp`
path points; their stored pose quaternions do not provide a heading. The
fixed-bag direction audit, restricted to ego samples within 5 m of the path,
measured a directed path-tangent versus odometry-yaw error of `0.41 deg`
median and `4.20 deg` p95. That measured ordering is the Laguna direction
contract. Reversing the path to reduce a particular target's heading error is
forbidden because it would hide a non-nominal target orientation and corrupt
the directed `psi_REF` assumption.

The configured `L` and `W` are the scaled raw `x`/`z` axis spans of the
`race_common` body mesh, interpreted as an operational planar width/length
prior. They are not surveyed body truth, collision geometry, a Laguna
measurement, or the transformed envelope produced by the current AV-24
`model_joint` (whose visual orientation would place the long mesh axis
vertically). The prior is therefore valid only for the paper's configurable
fixed rectangle; it cannot authorize a self mask. The Stage B report must
include a sensitivity analysis showing how plausible dimension changes affect
position, heading selection, and detection metrics.

### Stage C: Target Tracking

Stage C follows Equations (6) and (7) as a planar, variable-step CVTR EKF. Its
state is `[x, y, v, course, yaw_rate]`; its only measurement is the Stage B
map-frame centroid `[map_x, map_y]`. Stage B body heading, cluster label,
transponder pose, and any offline association result are excluded from the
online filter. In particular, `course` is not body yaw: the paper deliberately
omits measured heading so that sideslip or a spinning vehicle does not force
the course state to follow the body.

The retained paper parameters are:

```text
Qdiag = [0.005, 0.005, 0.5, 0.005, 0.0005]
Rdiag = [5.0, 5.0]
N = 20, Mc = 6, Me = 5
```

The paper omits the discrete transition/Jacobian, variable-step Q rule,
initial covariance and kinematics, Mahalanobis gate value, dummy assignment
costs, tie handling, track-ID reset behavior, and prediction-publication
horizon. The implementation discloses rather than hides those choices:

- exact coordinated-turn propagation is used away from zero yaw rate, with
  the straight-motion limit and its Jacobian near zero;
- Table I Q is treated as the 50 ms increment used in the paper's 20 Hz
  experiment and is scaled linearly with elapsed sensor time;
- the Laguna position gate is the development-selected chi-square(2) 95%
  squared Mahalanobis distance `5.991464547107979`. The library's conservative
  no-YAML default remains 99%; the accepted Laguna config is explicit;
- feasible normalized Mahalanobis costs plus explicit dummy rows/columns are
  solved globally by Hungarian/Munkres assignment;
- association, its Mahalanobis gate, and bootstrap residual checks always use
  the paper's fixed `Rdiag=[5,5]`. As a Laguna-only extension, an already
  associated sparse observation uses
  `R_update = R_paper * clamp(20 / point_count, 1.0, 4.0)`. Dense observations
  never receive less than the paper R, and every positive-count detection
  remains association eligible. This is update uncertainty weighting, not a
  point-count classifier;
- Laguna canonical publication requires consistent map-frame motion. The
  strong-geometry bypass is disabled in the accepted racing profile so a
  large stationary fragment cannot enter canonical output through geometry
  alone. A weak admitted track remains published through at most two
  consecutive misses and is hidden
  on the third; a mature track with at least 20 lifetime hits remains published
  through at most seven misses. This changes only canonical publication. The
  baseline audit finds the serialized lifecycle, association, state,
  covariance, and ID fields on `/tracked_vehicles_all` exactly unchanged; it
  makes no equality claim about unpublished private tracker variables;
- a guarded provisional pre-bootstrap association experiment is implemented
  but disabled in the accepted Laguna profile. Production association support
  is therefore `MAP_XY_ONLY`; no provisional edge can be selected in the
  accepted runtime, and the experimental path never publishes or serializes
  its fitted velocity/state;
- a new track obtains speed/course only after at least five contiguous
  position observations spanning at least `0.3 s`. A two-dimensional
  Theil-Sen fit is checked sample-by-sample with the same `Rdiag` and
  Mahalanobis gate. The paper's `310 km/h` vehicle envelope is only a
  truth-independent initialization sanity cap;
- confirmation requires both initialized kinematics and the paper's `Mc/N`
  hit condition. Death is evaluated only on a full `N`-frame history with
  fewer than `Me` hits;
- all timestamps are exact sensor-header nanoseconds. Backward time or a
  forward measurement gap greater than `0.5 s` starts a new epoch before the
  current measurement is processed. `(epoch, track_id)`, not bare `track_id`,
  is the replay-stable identity.

Canonical outputs are input-driven and retain the Stage B sensor stamp.
Confirmed-only and all-lifecycle PointCloud2 streams expose the complete CVTR
state, 5x5 covariance, M/N counters, association flag, initialization flag,
source index, and innovation distance. A separate ROS-time timer publishes
non-mutating prediction snapshots through at most `0.5 s`; after that horizon
it publishes one empty cleanup cloud and stays silent until another
measurement. Timer predictions never advance the filter, M/N history, or the
one-output-per-input acceptance count.

The paper-aligned confirmed stream necessarily pays the `Mc=6` birth delay.
For operator visualization, a separate truth-free UI stream publishes only
tracks associated in the current Stage B frame. It exposes a tentative
position from the first hit, prints `TENTATIVE speed=pending`, and draws no
velocity arrow until the five-position kinematic bootstrap succeeds. It
suppresses coasting ghosts but does not alter association, the EKF, the M/N
lifecycle, canonical outputs, or acceptance metrics.

Laguna remains open world in Stage C. `/transponder/in` and its one-for-one
`/perception/tracked_objects` conversion identify id=10 for offline Figure
11/12 association and a reference-only Foxglove overlay. They are never
tracker inputs. A confirmed track without an id=10 match may be a target
fragment, another racer, the uninstrumented Tesla Cybertruck, clutter, or a
false track; its semantic class is unresolved.

The paper publishes Figure 12 distributions but no `3 m` position-p95,
`3 m/s` velocity-p95, or global `P_confirmed >= P_detection` limit. It also
explicitly states that its EKF tuning sacrifices x/y precision for smooth
velocity. Those project p95 targets, the “tracking p95 no worse than raw
measurement” comparison, and raw tracking-versus-detection probability
therefore remain visible local project gates, not paper requirements and not
Stage C engineering blockers. Their failures are
`PROJECT_GATE_SHORTFALL`, not paper Section V comparison shortfalls.
Engineering acceptance still requires real-bag accounting, initialized
confirmed tracks, observed M/N persistence, ID continuity, median
position/velocity checks, latency, exact replay-rate equivalence, four replay
epochs, and source/binary/config/artifact binding. The 2x-versus-20x
replay-rate comparison is a determinism subcheck only; it is not paper Section
V and does not replace the final full 1x online replay.

The current evidence is split into five deliberately disjoint 12-second replay
windows, 600 Stage B frames per recording.
Each reset makes a confirmed-only stream pay the paper's first `Mc-1=5`
measurement hits again. The raw probability remains unmodified. An additional
offline diagnostic defines `W` as the first five Stage B target measurements
in each reset window and reports probabilities on `S_ref \ W`; it is labelled
post-sealed, comparison-only, and non-gating. It must not be substituted for a
preregistered engineering threshold.

The run_1/run_2 motion-adaptive final-v4b cycle uses one source/config/binary
identity. The same five-window cohort was used during development, so this is
a cross-record engineering regression rather than a held-out claim. Both
datasets pass all engineering checks, exact 2x/20x replay-rate equivalence as a
determinism subcheck, 37/37 replay-time checks, and four-epoch reset tests.
Final position median/P95 is
`0.325/0.959 m` on run_1 and `0.486/1.505 m` on run_2; absolute speed-error
median/P95 is `0.298/0.919 m/s` and `0.387/1.261 m/s`. Both have zero feasible
consecutive ID switches and zero canonical hide/reappear events. run_2 has one
fragmentation only after the previous ID died during a long Stage B dropout;
it is not a live feasible-ID switch.

A separate fail-closed baseline audit proves exact serialized equality on
`/tracked_vehicles_all` for all 600 frames on both datasets while requiring the
canonical output to change (30 run_1 frames and 21 run_2 frames). This binds
the claim to the published all-lifecycle payload; it does not claim equality
of every private tracker variable or recorder receive timestamp.

The paper Section V overall status is `NOT_OBSERVABLE`, not `PASS`:

- Figure 9 is `NOT_REPRODUCED` because the same-reference 2.5D benchmark was
  not run.
- Figure 10 is `NOT_FULLY_OBSERVABLE` because Laguna lacks closed-world
  vehicle/wall point-semantic and mixed-cluster truth.
- Figure 11 is `NOT_OBSERVABLE` for exhaustive semantic false-positive
  probability because the instrumented id=10 vehicle is not complete scene
  truth and the Cybertruck has no GT. The frozen five-window cohort has zero
  `S_ref` samples in the 75--85 m forward bin. The full 1x replays add 51
  run_1 and 287 run_2 id=10 samples there, but this recording-specific proxy
  does not supply exhaustive semantic truth.
- Figure 12 is `MEASURED_NO_NUMERIC_PAPER_GATE`: Laguna reports the position
  and velocity error distributions, while `3 m`, `3 m/s`, “tracking P95 no
  worse than raw,” and `P_confirmed >= P_detection` remain local project gates.

The measured all-`S_ref` tracking probabilities of 39.80%/48.98% and run_2's
paired-P95 relation are retained under those project gates; they do not create
a paper comparison-shortfall verdict.
See
`docs/stage_c_acceptance.md` for the exact per-window evidence and claim
boundary.

The following are paper-reported observations, not automatic Laguna claims or
numeric hard acceptance thresholds:

- average full-pipeline processing latency: approximately `26 ms` (about
  `38 Hz`) on the paper's hardware and scan regime;
- detection to `90 m` ahead and `85 m` behind;
- about 50% detection probability at `80 m` ahead, visually estimated from the
  reported curve;
- confirmed tracking to about `80 m` ahead, as a descriptive reach result;
- segmentation TPR/F1 better than the paper’s 2.5D benchmark;
- small acceptable vehicle over-segmentation with nearly zero
  vehicle/wall mixed clusters at `thseg=2.5 deg`.

The current Laguna pipeline means may be reported relative to approximately
`26 ms`, but the hardware and scan regimes are not directly comparable and the
paper does not define that mean as a hard gate. Where Laguna does not contain
the required distance, speed, semantic truth, or reference coverage, the final
report must say “not observable in this dataset,” not “passed” or
“comparison shortfall.”

## Laguna reference and map-frame limits for later stages

The Stage B map is fixed to the already-validated `perception-ws` artifact:

```text
/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd
```

Its audited contract is binary PCD `x/y/z` float32, `32,494,754` points,
`389,937,195` bytes, SHA-256
`6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`.
The file remains under the Laguna dataset root and is never copied into this
repository or another dataset. Stage B surface filtering and localization must
use that exact path unless a new map is explicitly selected and re-audited.
This map is not an input to Stage A and its presence or checksum must not decide
the Stage A verdict.

The synchronized raw vehicle bag is:

```text
/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/
rosbag2_2026_07_26-09_29_12_0.mcap
```

Its `/perception/tracked_objects` contains one object only:
`source=SOURCE_TRANSPONDER`, `id=10`, `frame_id=map`. It is timestamp-identical
to `/transponder/in` and is therefore a transponder-derived **reference**, not
independent LiDAR ground truth. The stored opponent position is derived from
the opponent `VehicleKinematicState.pose` at its center of gravity (CG).
`/localization/global/odom` likewise reports the ego `map -> cg` pose. Because
AV-24 `base_link` is the rear axle and `base_link -> cg` has planar offset
`[1.248, 0] m`, the Stage A opponent proxy shifts **both** ego and opponent CG
poses rearward by `1.248 m` along their respective body headings before
computing the relative rear-axle pose. Correcting only ego is forbidden.

Offline Stage A evaluation reads the raw reference topic directly and keeps
algorithm output under `/lidar_detection/*`. If a live replay remap is needed,
use a `/reference/*` name and label it transponder-derived; do not name or
describe it as human or independent ground truth.

The common scored window is
`[1785083375.421596, 1785085015.775020]` (about `1640.353 s`). Reference updates
average `7.48 Hz` but contain gaps up to `41.8 s`; scoring is eligible only when
the bracketing target samples are at most `0.25 s` apart, with a `0.5 s`
sensitivity result reported separately.

Use `/localization/global/odom` (`map -> cg`) for ego pose. Do not substitute
`/gps_p1/filtered_odom` for heading: a material subset has a roughly 141-degree
yaw disagreement even though position usually agrees.

The race-stack `map` is the Laguna TTL local ENU frame. The exact
`laguna26_master_consistent.pcd` named above was converted into that same
TTL/map-native frame when it was exported. Raw `/localization/global/odom`,
the timestamp-paired `/bmp` paths, the transponder-derived reference, and this
PCD can therefore be compared directly in XY. Applying the older GLIM-datum
re-anchor a second time is forbidden; the live identity check is the required
guard against that regression.

The XYZ PCD has no semantic road label. Stage B uses this TTL-native artifact
only as the fixed geometry and coordinate-frame authority, and audits every
accepted `/bmp` path against it. The timestamp-paired left/right `/bmp`
boundaries are the semantic track-surface source required by the paper. PCD
nearest distance is diagnostic, not an undocumented vehicle classifier, and
reports must preserve that distinction.

This recording covers candidate longitudinal positions from roughly `-113 m`
to `+94 m`, but only 41 reference samples lie ahead of `+75 m`. Results must
show each distance-bin denominator and confidence interval. Track curvature,
parallel track sections, walls, and elevation also require a same-segment/FOV/
line-of-sight eligibility mask before a transponder sample can count as a
visible detection opportunity.

Finally, this is not the paper’s high-speed regime: measured opponent and ego
maxima are about `61.1 km/h` and `81.3 km/h`. Laguna can validate geometry,
range coverage, state errors, continuity, and latency, but cannot prove
robustness at the paper’s 160–250 km/h opponent speeds or 278 km/h ego speed.
