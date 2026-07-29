# Stage A acceptance — Laguna decoded-input correction

Date: 2026-07-28
Verdict: **PASS**

This record accepts Stage A — Point Cloud Segmentation on the Laguna
three-LiDAR decoded bag. It is an engineering acceptance against independent
geometric and transponder-derived proxies, not a claim of accuracy against
human-labelled point ground truth.

The machine-readable record is
[`stage_a_acceptance.json`](stage_a_acceptance.json). Large MCAP evidence
remains under the ignored `stage_a_artifacts/` tree; the JSON record binds it
by SHA-256.

## Paper dimensional contract

The paper is not uniformly 2D or uniformly 3D:

- Stage A consumes and segments **3D LiDAR points**. Its 2D range, elevation,
  and label images are reversible indexing structures that preserve the
  original points in R3.
- Stage B consumes the 3D clusters but estimates only the planar rectangle
  `{x, y, psi, W, L}`. It does not estimate vehicle height, roll, pitch, or a
  3D vehicle box.
- Stage C uses the planar CVTR state
  `{x, y, v, course, yaw_rate}` with `{x, y}` measurements.

Stage A's 3D `CUBE` marker is only a segmentation-debug axis-aligned bounding
box. It must not be presented as a detected-vehicle box in Foxglove.

## Input contract

The accepted input is:

```text
/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_3lidar_decoded
```

It contains `16,474` messages on each of:

```text
/luminar_front/points
/luminar_left/points
/luminar_right/points
```

The audit verified the exact 18-field `PointCloud2` schema produced by the
sibling `perception-ws` Luminar Iris decoder, equal per-topic counts and
timestamps, and the current AV-24 LiDAR extrinsics from `race_common`. No
decoder was added to this repository. The Laguna map is not used to decide
Stage A.

## SDK existence-probability input adapter

`perception-ws` preserves the Luminar SDK field
`existence_probability_percent`. The SDK stores its `0..100%` range in a
`uint8` value `0..255`. Laguna now applies the inclusive boundary:

```text
existence_probability_percent >= 128
```

This happens before the paper range image. It is the sensor vendor's own
return-authenticity metadata, not a learned classifier, point-count gate,
height gate, or Stage B rule. Finite elevation from every emitted ray still
participates in row ordering, including depth-zero and SDK-rejected returns.

For every sensor and frame, diagnostics prove:

```text
input = valid + zero/negative-depth + non-finite + SDK-rejected
```

Across the final 500-frame broad replay, `2,210,572` returns were rejected and
all 500 per-frame accounting checks passed. A separate 20-frame diagnostic
cohort showed that the boundary removed `98.88%` of the approximately `2.05 m`
front-sensor-fixed low-reflectance hotspot while retaining `96.71%` of raw
returns in the transponder-aligned opponent ROI. `data_qualifier`,
`blockage_level`, and return index did not separate those cohorts and are not
used as filters.

## Equation (1) observability adapter

The paper has no minimum adjacent-point distance parameter. Laguna's
interlaced Iris scan can place two observed returns a few millimetres apart,
below the sensor's approximate `1 cm` spatial precision. The accepted adapter
marks an Equation (1) slope sample unavailable only when:

1. both cells are observed returns, not mean-filled cells; and
2. their full 3D connecting-vector length is strictly below `0.005 m`.

Equality at `0.005 m` remains on the paper path. Setting the value to zero
disables the adapter.

The candidates were selected from the predeclared input-only grid
`0/2.5/5/7.5/10/12.5/15/20 mm`, without consulting Stage B output. After the
SDK input filter changed the observed-pair cohort, the old `7.5 mm` candidate
narrowly failed the frozen p95 scope gate:

| Candidate | Frames | Guard p95 | Guard maximum | Zero SG support | Result |
|---|---:|---:|---:|---:|---|
| `7.5 mm` | 500 | `1.00487%` | `1.55257%` | `0` | FAIL |
| `5.0 mm` | 500 | `0.45719%` | `0.66135%` | `0` | PASS |

Choosing the predeclared `5 mm` value avoids tuning immediately against the
`1%` boundary and is closer to the paper's unguarded path.

The dedicated 40-frame A/B audit also passed:

- current zero-threshold output is bit-for-bit identical to the frozen
  pre-change SDK-128 zero-threshold reference;
- guard fraction p95/maximum: `0.12959% / 0.25611%`;
- changed-XYZ fraction p95/maximum: `0.14353% / 0.18631%`;
- zero unsupported observed pixels.

## Replay and performance

The final 100-frame formal replay used the repository YAML without parameter
overrides:

- `100/100` synchronized and processed sets;
- zero processing errors and queue drops;
- algorithm latency mean/p95/max:
  `30.648 / 35.328 / 36.664 ms`;
- `327,468` SDK-rejected returns;
- every policy and accounting diagnostic passed.

The final ten-window broad replay also used the repository YAML without
overrides:

- `500/500` synchronized and processed sets;
- zero processing errors and queue drops;
- `500` compact cluster outputs, diagnostics, and latency samples;
- `100` messages on each decimated visualization output;
- algorithm latency mean/p95/max:
  `42.061 / 73.345 / 78.243 ms`;
- all values remain below the measured Laguna `100 ms` frame period.

### Final optimization validation

After the original corrective acceptance, Stage A was optimized and
revalidated before any Stage B sealed-window result was read. The accepted
implementation is commit
`dc8ba5c850d0fb3516e1d9cce78f0ea18a17edb4`.

The final five-window replay produced `600/600` synchronized and processed
sets with no processing error, queue drop, or motion-compensation drop.
Algorithm latency was `18.800 ms` mean, `18.667 ms` median,
`23.050 ms` p95, and `40.007 ms` maximum.

Laguna does not satisfy the paper's blanket negligible-motion assumption, so
the accepted runtime applies EGO-only deskew as a disclosed dataset adapter.
Every accepted point is transformed to the integer midpoint of the global
three-LiDAR accepted-point capture interval. The odometry bucket is `5 ms`,
the maximum time quantization error is `2.5 ms`, and missing brackets fail
closed. Target motion is not compensated.

The replay used
`config/laguna_segmentation.yaml` SHA-256
`a3bbce01ea2422a0224ea310cba48128d56926e49393abf5f51fbf5d2e7968ce`.
Its capture report, summary, and canonical result manifest are retained under
`stage_b_artifacts/stage_a_fresh_validation5_v2*` and are bound in the
machine-readable acceptance record.

## Quality evidence

The paper-aligned normal/PCA plus KNN proxy passed:

| Metric | Default | Frozen gate |
|---|---:|---:|
| evaluated frames | `100` | `>=20` |
| coverage | `0.94828` | `>=0.90` |
| non-ground TPR | `0.79041` | `>=0.75` |
| non-ground PPV | `0.92904` | `>=0.90` |
| non-ground F1 | `0.85414` | `>=0.80` |
| minimum sensor F1 | `0.82218` | `>=0.80` |

Five independent parameter sensitivities passed. Their worst coverage,
TPR/PPV/F1, and sensor F1 were
`0.92919 / 0.78351 / 0.91295 / 0.84934 / 0.81931`; F1 span was
`0.00628 <= 0.03`.

The transponder-derived opponent clustering proxy passed all hard checks:

- `100` Stage A frames, `94` reference-aligned, `47` usable;
- median non-ground ROI coverage `0.56364`;
- significant cluster count p90 `3`;
- maximum dominant extent `5.1545 x 3.2089 m`;
- maximum outside-prism fraction `0.09677`;
- zero probable vehicle/environment mix frames.

The independent anchor-connected local-plane advisory measured coverage
`0.41815` and non-ground TPR/PPV/F1
`0.86827 / 0.72984 / 0.79306`; its project-specific advisory gate failed.
This was also advisory in the prior accepted Stage A record. It is not the
paper's normal/PCA plus KNN method and does not affect the combined verdict.
The failure remains recorded to prevent cherry-picking.

## Tests and combined verdict

The final optimized source/configuration built successfully. `colcon test`
reported:

```text
509 tests, 0 errors, 0 failures, 1 skipped
```

The single skipped test is the opt-in exact `32.5M`-point map runtime audit,
which belongs to Stage B and later. The combined fail-closed Stage A assessor
checked 11 source-bound reports and returned `accepted=true` with no failed
checks.

This PASS is bound to Stage A optimization commit `dc8ba5c`. Stage B may
resume only when that commit is an ancestor and this record's source/config
hashes match the tested Stage A files.
