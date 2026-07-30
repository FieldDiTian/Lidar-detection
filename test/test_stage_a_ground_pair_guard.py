import importlib.util
from collections import Counter
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    REPOSITORY_ROOT
    / "scripts"
    / "audit_stage_a_ground_pair_guard.py"
)
SPEC = importlib.util.spec_from_file_location(
    "stage_a_ground_pair_guard", SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
guard_audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = guard_audit
SPEC.loader.exec_module(guard_audit)


def namespace(**values):
    return SimpleNamespace(**values)


def clustered_cloud(
    temporal_contract=guard_audit.LEGACY_TEMPORAL_CONTRACT,
    *,
    relative_time_s=-0.05,
):
    if temporal_contract == guard_audit.SCAN_END_TEMPORAL_CONTRACT:
        point_step = guard_audit.SCAN_END_CLUSTER_POINT_STEP
        field_contract = guard_audit.SCAN_END_CLUSTER_FIELDS
    else:
        point_step = guard_audit.LEGACY_CLUSTER_POINT_STEP
        field_contract = guard_audit.LEGACY_CLUSTER_FIELDS
    data = bytearray(point_step)
    struct.pack_into("<fff", data, 0, 1.0, 2.0, 3.0)
    struct.pack_into("<i", data, 12, 7)
    if temporal_contract == guard_audit.SCAN_END_TEMPORAL_CONTRACT:
        struct.pack_into("<f", data, 16, relative_time_s)
    return namespace(
        height=1,
        width=1,
        fields=[
            namespace(
                name=name,
                offset=offset,
                datatype=datatype,
                count=count,
            )
            for name, offset, datatype, count in field_contract
        ],
        is_bigendian=False,
        point_step=point_step,
        row_step=point_step,
        data=data,
        is_dense=True,
    )


def diagnostic(distance, *, guarded=0, zero_support=0):
    values = {
        "ground_pair_observability_policy": (
            guard_audit.GROUND_PAIR_OBSERVABILITY_POLICY
        ),
        "minimum_ground_pair_distance_m": f"{distance:.6f}",
    }
    for sensor in guard_audit.SENSORS:
        values.update(
            {
                f"{sensor}.raw_slope_samples": str(1000 - guarded),
                (
                    f"{sensor}."
                    "observed_ground_pairs_below_minimum_distance"
                ): str(guarded),
                (
                    f"{sensor}."
                    "ground_guard_zero_support_observed_pixels"
                ): str(zero_support),
                f"{sensor}.smoothed_slope_samples": "1000",
                f"{sensor}.ground_points": str(600 + guarded),
                f"{sensor}.clustered_points": str(400 - guarded),
                f"{sensor}.clusters": "20",
            }
        )
    return values


def frame(distance, points, *, guarded=0, zero_support=0):
    payload = b"".join(points)
    return guard_audit.RunFrame(
        diagnostic(
            distance,
            guarded=guarded,
            zero_support=zero_support,
        ),
        xyz=Counter(points),
        cloud_width=len(points),
        cloud_data_sha256=guard_audit.hashlib.sha256(payload).hexdigest(),
    )


def test_pairwise_guard_audit_accepts_targeted_supported_change():
    points = [index.to_bytes(12, "little") for index in range(100)]
    baseline = {
        index: frame(0.0, points)
        for index in range(40)
    }
    guarded = {
        index: frame(0.005, points[:-1], guarded=1)
        for index in range(40)
    }

    report = guard_audit.analyze_runs(
        baseline,
        guarded,
        zero_threshold_reference=baseline,
    )

    assert report["accepted"] is True
    assert report["paired_frames"] == 40
    assert (
        report["zero_threshold_compatibility"][
            "bit_for_bit_cloud_data_identical"
        ]
        is True
    )
    assert report["metrics"]["zero_support_pixels"] == 0
    assert report["metrics"]["removed_xyz_points"] == 40


def test_pairwise_guard_audit_rejects_cohort_wide_and_unsupported_change():
    points = [index.to_bytes(12, "little") for index in range(100)]
    baseline = {
        index: frame(0.0, points)
        for index in range(40)
    }
    guarded = {
        index: frame(
            0.005,
            points[:80],
            guarded=100,
            zero_support=1,
        )
        for index in range(1, 41)
    }

    report = guard_audit.analyze_runs(
        baseline,
        guarded,
        zero_threshold_reference=baseline,
    )

    assert report["accepted"] is False
    assert report["checks"]["same_semantic_stamp_cohort"] is False
    assert report["checks"]["guard_maximum_fraction"] is False
    assert report["checks"]["zero_support_pixels"] is False


def test_pairwise_guard_audit_rejects_threshold_zero_output_drift():
    points = [index.to_bytes(12, "little") for index in range(100)]
    baseline = {
        index: frame(0.0, points)
        for index in range(40)
    }
    reference = {
        index: frame(0.0, points[:-1])
        for index in range(40)
    }
    guarded = {
        index: frame(0.005, points[:-1], guarded=1)
        for index in range(40)
    }

    report = guard_audit.analyze_runs(
        baseline,
        guarded,
        zero_threshold_reference=reference,
    )

    assert report["accepted"] is False
    assert (
        report["checks"]["zero_threshold_bit_for_bit_compatibility"]
        is False
    )
    assert (
        report["zero_threshold_compatibility"][
            "bit_for_bit_cloud_data_identical"
        ]
        is False
    )


def test_cluster_wire_supports_both_explicit_contracts() -> None:
    legacy_xyz, legacy_width, _ = guard_audit._cluster_cloud_evidence(
        clustered_cloud(),
        guard_audit.LEGACY_TEMPORAL_CONTRACT,
        "legacy",
    )
    scan_end_xyz, scan_end_width, _ = (
        guard_audit._cluster_cloud_evidence(
            clustered_cloud(guard_audit.SCAN_END_TEMPORAL_CONTRACT),
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
            "scan-end",
        )
    )

    assert legacy_width == scan_end_width == 1
    assert legacy_xyz == scan_end_xyz


@pytest.mark.parametrize(
    ("configured_contract", "cloud_contract"),
    (
        (
            guard_audit.LEGACY_TEMPORAL_CONTRACT,
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
        ),
        (
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
            guard_audit.LEGACY_TEMPORAL_CONTRACT,
        ),
    ),
)
def test_cluster_wire_contract_is_not_inferred_from_point_step(
    configured_contract,
    cloud_contract,
) -> None:
    with pytest.raises(ValueError, match="exact|point_step"):
        guard_audit._cluster_cloud_evidence(
            clustered_cloud(cloud_contract),
            configured_contract,
            "mismatch",
        )


def test_scan_end_relative_time_field_offset_is_exact() -> None:
    cloud = clustered_cloud(guard_audit.SCAN_END_TEMPORAL_CONTRACT)
    cloud.fields[-1].offset = 15

    with pytest.raises(ValueError, match="fields differ"):
        guard_audit._cluster_cloud_evidence(
            cloud,
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
            "bad-offset",
        )


@pytest.mark.parametrize(
    "relative_time_s",
    (float("nan"), 1.0e-6, -0.13),
)
def test_scan_end_relative_time_values_are_strict(relative_time_s) -> None:
    with pytest.raises(ValueError, match="relative_time_s"):
        guard_audit._cluster_cloud_evidence(
            clustered_cloud(
                guard_audit.SCAN_END_TEMPORAL_CONTRACT,
                relative_time_s=relative_time_s,
            ),
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
            "invalid-time",
        )


def test_ground_pair_cli_defaults_legacy_and_accepts_scan_end() -> None:
    required = [
        "baseline",
        "guarded",
        "--zero-threshold-reference",
        "reference",
        "--source-bag",
        "source",
        "--source-start-offset-s",
        "0",
        "--source-duration-s",
        "1",
        "--qos-profile",
        "qos.yaml",
    ]
    legacy = guard_audit.create_argument_parser().parse_args(required)
    scan_end = guard_audit.create_argument_parser().parse_args(
        [
            *required,
            "--temporal-contract",
            guard_audit.SCAN_END_TEMPORAL_CONTRACT,
        ]
    )

    assert (
        legacy.temporal_contract
        == guard_audit.LEGACY_TEMPORAL_CONTRACT
    )
    assert (
        scan_end.temporal_contract
        == guard_audit.SCAN_END_TEMPORAL_CONTRACT
    )
