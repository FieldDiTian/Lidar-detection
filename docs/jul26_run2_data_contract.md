# Laguna Jul26 chasing data contract

Date: 2026-08-01

This record separates the vehicle-information MCAP from the decoded LiDAR
MCAP and freezes the inputs used for cross-run development.  Transponder data
is offline evaluation evidence only; it is not an input to Stage A, B, or C.

## Run identification

The usable new dataset is:

- information MCAP:
  `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/rosbag2_2026_07_26-11_02_57_0.mcap`
- raw three-LiDAR PCAP:
  `/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/lidar_bridge_%Y%m%d_%H%M%S.pcap`
- decoded three-LiDAR MCAP:
  `/media/roar/data1/rosbags/Laguna/prep_bag/ls_jul_26_chasing_run_2_3lidar_decoded`
- verified map:
  `/media/roar/data1/rosbags/Laguna/maps/laguna26_master_consistent.pcd`
  (`sha256=6d038d9fe1e99c1ae1f838ce4f1811b6ea8545682c22e22a02c76b47ceac1ea9`).

The information MCAP is complete and contains 34,123,115 messages over
1550.039076930 s.  It includes 13,105 `/transponder/in` messages, 13,112
converted id=10 reference poses on `/perception/tracked_objects`, and 423,362
ego samples on `/localization/global/odom`.  It contains no PointCloud2 and
must not be treated as a LiDAR bag.

The raw PCAP contains all three Iris UDP streams.  It was decoded by the
existing `perception-ws/src/pcap/build/decode_pcap` binary using the configs in
this repository; no decoder was reimplemented.

## Decode audit

The 60 s probe passed before the full decode:

- 59.896249110 s, 1,800 messages;
- front/left/right: 600 PointCloud2 frames each;
- paired-header skew median 0.135998 ms, P95 0.138237 ms, maximum
  0.138601 ms; no pair exceeded the Stage-A 1 ms gate;
- each topic was monotonic and approximately 10 Hz.

The finalized full decoded bag passed the sampled
`audit_laguna_assumptions.py` preflight:

- start: `1785088901505710000` ns;
- duration: `1632596249067` ns;
- size: 90,729,937,546 bytes (84.5 GiB);
- front/left/right: 16,327 PointCloud2 frames each, 48,981 total;
- sampled median periods: 100.000010/99.999978/99.999994 ms;
- sampled maximum three-LiDAR skew: 0.138278 ms;
- PointCloud2 schema, frame IDs, per-point timing, race_common extrinsics, and
  map hash: PASS;
- Stage-A input gate and Stage-B-and-later map gate: PASS.

That sampled preflight is not the exact full-window synchronization verdict.
The later exhaustive MCAP-index audit found five real timestamp excursions
outside the 1 ms Stage A gate at per-topic indices
`2703, 2704, 3109, 3752, 3753`; the sample had not selected those frames. In
the formal overlap window (`88.8:1534.9`) each topic contributes `15,349`
source frames and the fixed synchronizer produces exactly `15,344` sets. See
[`stage_a_full_online_replay_acceptance_20260803.md`](stage_a_full_online_replay_acceptance_20260803.md)
for the exhaustive audit, raw-odom correlation, and full online replay result.

The decoder emitted packet-sequence/parse warnings also seen in the earlier
Jul26 workflow.  They are not used as proof of success; the finalized MCAP,
equal counts, monotonic timing, schema audit, exhaustive synchronization audit,
and full online accounting are the acceptance evidence.

## Correspondence result

`scripts/audit_gt_correspondence.py` aligns id=10 and ego by semantic header
stamp, transforms map poses into the ego frame with zero anchor correction,
and applies a 100 m range gate, 15 m lateral gate, 5 m longitudinal deadband,
and 1 s persistence.  The full report is
`docs/jul26_run2_gt_correspondence.json`.

All 13,112 target samples aligned.  After persistence, the target was in
front for 6,953 samples (53.028%), behind for 3,502 (26.708%), and ambiguous
for 2,657 (20.264%).  Therefore run_2 is not a single fixed-role recording:
it contains sustained ego-chasing, target-chasing, and pass/large-lateral-gap
segments.  Development windows must preserve these roles instead of assigning
one hard-coded direction to the run.

## Run 4 exclusion

`jul_26(chasing)/run_4` is not an algorithm failure cohort.  Its information
MCAP is not finalized and has no usable transponder-derived opponent stream.
Its 592,706-byte PCAP contains service-discovery traffic but zero packets on
the three LiDAR data flows.  It cannot produce PointCloud2 and is recorded as
`DATA_UNAVAILABLE`, not as a Stage A/B/C miss.  A complete run_4 LiDAR PCAP or
decoded bag is required before it can enter cross-dataset scoring.

## Replay contract

`scripts/run_stage_b_windows.py` now derives both bag epochs, overlap, raw
prefill/postroll offsets, and expected frame counts from finalized MCAP
metadata.  It rejects missing/wrong/empty LiDAR topics, unequal three-LiDAR
counts, non-overlapping or obviously mismatched bags, and windows without raw
coverage.  The old run_1 `526:60` schedule remains equivalent within 226 ns.

The frozen run_2 baseline uses five 12 s windows at decoded offsets
`380, 470, 720, 995, 1340` seconds.  These cover rear, front, sustained front,
pass/role-transition, and rear GT cohorts without using GT in the online
pipeline.
