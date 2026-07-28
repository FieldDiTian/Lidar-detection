import importlib.util
from collections import Counter
from pathlib import Path
import sys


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
        index: frame(0.0075, points[:-1], guarded=1)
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
            0.0075,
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
        index: frame(0.0075, points[:-1], guarded=1)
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
