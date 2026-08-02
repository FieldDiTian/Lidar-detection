import importlib.util
import json
from collections import Counter
from pathlib import Path
import hashlib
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
        report["zero_threshold_repeatability"][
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
        report["checks"]["zero_threshold_bit_for_bit_repeatability"]
        is False
    )
    assert (
        report["zero_threshold_repeatability"][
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
        "--zero-threshold-reference-capture-report",
        "reference-capture.json",
        "--baseline-capture-report",
        "baseline-capture.json",
        "--guarded-capture-report",
        "guarded-capture.json",
        "--source-bag",
        "source",
        "--source-start-offset-s",
        "0",
        "--source-duration-s",
        "1",
        "--qos-profile",
        "qos.yaml",
        "--segmentation-executable",
        "segmentation_node",
        "--canonical-config",
        "laguna_segmentation.yaml",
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


def _write_finalized_test_bag(root: Path, payload: bytes) -> Path:
    root.mkdir()
    (root / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
    (root / "data_0.mcap").write_bytes(payload)
    return root


def _write_capture_report(
    path: Path,
    *,
    output_bag: Path,
    raw_bag: Path,
    decoded_bag: Path,
    executable: Path,
    config: Path,
    override: float,
    offset_s: float = 214.0,
    duration_s: float = 4.0,
) -> Path:
    timing_contract, window = (
        guard_audit._recompute_capture_timing_contract(
            raw_bag,
            decoded_bag,
            offset_s,
            duration_s,
        )
    )
    report = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "accepted": True,
        "output_bag": str(output_bag.resolve()),
        "inputs": {
            "raw_bag": str(raw_bag.resolve()),
            "decoded_bag": str(decoded_bag.resolve()),
            "timing_contract": timing_contract,
        },
        "windows": [window],
        "runtime_binding": {
            "segmentation_config": {
                "selection": "explicit_override",
                "resolved_path": str(config.resolve()),
                "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            },
            "vehicle_detection_config": {
                "selection": "installed_launch_default",
                "resolved_path": None,
            },
            "stage_a_parameter_overrides": {
                guard_audit.GROUND_PAIR_DISTANCE_PARAMETER: override,
            },
            "runtime_package": {
                "executables": {
                    "segmentation_node": {
                        "resolved_path": str(executable.resolve()),
                        "sha256": hashlib.sha256(
                            executable.read_bytes()
                        ).hexdigest(),
                    }
                }
            },
            "launch_command": [
                "ros2",
                "launch",
                "lidar_detection",
                "laguna_detection.launch.py",
                "use_sim_time:=true",
                f"stage_a_params_file:={config.resolve()}",
                f"minimum_ground_pair_distance_m_override:={override!r}",
            ],
        },
    }
    path.write_text(json.dumps(report) + "\n", encoding="utf-8")
    return path


def _install_capture_metadata(monkeypatch) -> None:
    def summary(path: Path):
        resolved = path.resolve()
        if resolved.name == "raw.mcap":
            return guard_audit.BagTimingSummary(
                uri=str(resolved),
                storage_identifier="mcap",
                start_ns=0,
                duration_ns=1_000_000_000_000,
                message_count=40_000,
                topics={
                    topic: guard_audit.BagTopicTimingSummary(
                        message_type=message_type,
                        message_count=10_000,
                        serialization_format="cdr",
                    )
                    for topic, message_type in (
                        guard_audit.RAW_TOPIC_TYPES.items()
                    )
                },
            )
        if resolved.name == "decoded":
            return guard_audit.BagTimingSummary(
                uri=str(resolved),
                storage_identifier="mcap",
                start_ns=20_000_000_000,
                duration_ns=500_000_000_000,
                message_count=15_003,
                topics={
                    topic: guard_audit.BagTopicTimingSummary(
                        message_type=guard_audit.POINTCLOUD2_TYPE,
                        message_count=5_001,
                        serialization_format="cdr",
                    )
                    for topic in guard_audit.DECODED_TOPICS
                },
            )
        raise AssertionError(f"unexpected replay metadata path: {resolved}")

    monkeypatch.setattr(guard_audit, "_read_bag_timing_summary", summary)


def _capture_contract_fixture(tmp_path: Path, monkeypatch):
    _install_capture_metadata(monkeypatch)
    executable = tmp_path / "segmentation_node"
    executable.write_bytes(b"binary")
    config = tmp_path / "laguna_segmentation.yaml"
    config.write_text("laguna_segmentation: {}\n", encoding="utf-8")
    raw = tmp_path / "raw.mcap"
    raw.write_bytes(b"raw")
    decoded = _write_finalized_test_bag(tmp_path / "decoded", b"decoded")
    artifacts = {
        "zero_threshold_reference": _write_finalized_test_bag(
            tmp_path / "reference", b"reference"
        ),
        "baseline": _write_finalized_test_bag(
            tmp_path / "baseline", b"baseline"
        ),
        "guarded": _write_finalized_test_bag(
            tmp_path / "guarded", b"guarded"
        ),
    }
    captures = {
        role: _write_capture_report(
            tmp_path / f"{role}.json",
            output_bag=artifact,
            raw_bag=raw,
            decoded_bag=decoded,
            executable=executable,
            config=config,
            override=0.005 if role == "guarded" else 0.0,
        )
        for role, artifact in artifacts.items()
    }
    return executable, config, decoded, artifacts, captures


def test_capture_reports_bind_each_ground_pair_artifact_and_override(
    tmp_path: Path, monkeypatch,
) -> None:
    executable, config, decoded, artifacts, captures = (
        _capture_contract_fixture(tmp_path, monkeypatch)
    )

    provenance = guard_audit.capture_report_provenance_contract(
        captures["zero_threshold_reference"],
        captures["baseline"],
        captures["guarded"],
        artifacts["zero_threshold_reference"],
        artifacts["baseline"],
        artifacts["guarded"],
        decoded,
        214.0,
        4.0,
        executable,
        config,
    )

    assert len(provenance["cohort_sha256"]) == 64
    assert provenance["decoded_bag"] == str(decoded.resolve())
    assert provenance["reports"]["baseline"][
        "ground_pair_distance_m_override"
    ] == 0.0
    assert provenance["reports"]["guarded"][
        "ground_pair_distance_m_override"
    ] == pytest.approx(0.005)

    baseline_report = json.loads(
        captures["baseline"].read_text(encoding="utf-8")
    )
    assert baseline_report["windows"] == [
        {
            "decoded_offset_s": 214.0,
            "duration_s": 4.0,
            "raw_offset_s": pytest.approx(221.199588),
            "decoded_nominal_start_ns": 234_000_000_000,
            "pause_clock_ns": 234_125_000_000,
            "raw_duration_s": pytest.approx(19.0),
            "expected_frames": 40,
        }
    ]
    timing = baseline_report["inputs"]["timing_contract"]
    assert timing["source"] == "rosbag2 MCAP metadata"
    assert timing["raw"]["uri"].endswith("/raw.mcap")
    assert timing["decoded"]["uri"].endswith("/decoded")
    assert timing["overlap_fraction"] == pytest.approx(1.0)
    assert timing["decoded_frame_period_ns"] == pytest.approx(100_000_000.0)
    assert timing["expected_frames"] == 40


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda report: report["inputs"]["timing_contract"]["raw"].__setitem__(
                "uri", "/tmp/forged-raw.mcap"
            ),
            "timing contract",
        ),
        (
            lambda report: report["inputs"]["timing_contract"].__setitem__(
                "raw_prefill_s", 999.0
            ),
            "timing contract",
        ),
        (
            lambda report: report["windows"][0].__setitem__(
                "raw_offset_s", 999.0
            ),
            "metadata-derived window",
        ),
        (
            lambda report: report["windows"][0].__setitem__(
                "decoded_nominal_start_ns", -1
            ),
            "metadata-derived window",
        ),
        (
            lambda report: report["windows"][0].__setitem__(
                "pause_clock_ns", -1
            ),
            "metadata-derived window",
        ),
        (
            lambda report: report["windows"][0].__setitem__(
                "raw_duration_s", 999.0
            ),
            "metadata-derived window",
        ),
    ],
)
def test_capture_report_provenance_rejects_joint_timing_forgery(
    tmp_path: Path, monkeypatch, mutation, message
) -> None:
    executable, config, decoded, artifacts, captures = (
        _capture_contract_fixture(tmp_path, monkeypatch)
    )
    for capture_path in captures.values():
        report = json.loads(capture_path.read_text(encoding="utf-8"))
        mutation(report)
        capture_path.write_text(
            json.dumps(report) + "\n", encoding="utf-8"
        )

    with pytest.raises(ValueError, match=message):
        guard_audit.capture_report_provenance_contract(
            captures["zero_threshold_reference"],
            captures["baseline"],
            captures["guarded"],
            artifacts["zero_threshold_reference"],
            artifacts["baseline"],
            artifacts["guarded"],
            decoded,
            214.0,
            4.0,
            executable,
            config,
        )


@pytest.mark.parametrize(
    ("role", "mutation", "message"),
    [
        (
            "baseline",
            lambda report: report["runtime_binding"][
                "stage_a_parameter_overrides"
            ].__setitem__(guard_audit.GROUND_PAIR_DISTANCE_PARAMETER, 0.005),
            "override",
        ),
        (
            "guarded",
            lambda report: report["windows"][0].__setitem__(
                "decoded_offset_s", 215.0
            ),
            "window",
        ),
        (
            "zero_threshold_reference",
            lambda report: report.__setitem__("capture_completed", False),
            "accepted capture",
        ),
        (
            "baseline",
            lambda report: report["runtime_binding"][
                "launch_command"
            ].append("stage_a_params_file:=/tmp/evil.yaml"),
            "launch command",
        ),
        (
            "guarded",
            lambda report: report["windows"][0].__setitem__(
                "expected_frames", 1
            ),
            "window",
        ),
    ],
)
def test_capture_report_provenance_rejects_tampering(
    tmp_path: Path, monkeypatch, role, mutation, message
) -> None:
    executable, config, decoded, artifacts, captures = (
        _capture_contract_fixture(tmp_path, monkeypatch)
    )
    report = json.loads(captures[role].read_text(encoding="utf-8"))
    mutation(report)
    captures[role].write_text(json.dumps(report) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        guard_audit.capture_report_provenance_contract(
            captures["zero_threshold_reference"],
            captures["baseline"],
            captures["guarded"],
            artifacts["zero_threshold_reference"],
            artifacts["baseline"],
            artifacts["guarded"],
            decoded,
            214.0,
            4.0,
            executable,
            config,
        )


def test_runtime_provenance_binds_binary_config_and_artifact_contents(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "segmentation_node"
    executable.write_bytes(b"binary")
    config = tmp_path / "laguna_segmentation.yaml"
    config.write_text("laguna_segmentation: {}\n")
    reference = _write_finalized_test_bag(tmp_path / "reference", b"r")
    baseline = _write_finalized_test_bag(tmp_path / "baseline", b"b")
    guarded = _write_finalized_test_bag(tmp_path / "guarded", b"g")

    report = guard_audit.runtime_provenance_contract(
        executable, config, reference, baseline, guarded
    )

    assert report["segmentation_executable"]["sha256"] == hashlib.sha256(
        b"binary"
    ).hexdigest()
    assert report["canonical_config"]["sha256"] == hashlib.sha256(
        b"laguna_segmentation: {}\n"
    ).hexdigest()
    assert set(report["artifacts"]) == {
        "zero_threshold_reference",
        "baseline",
        "guarded",
    }
    assert all(
        len(reference["manifest_sha256"]) == 64
        for reference in report["artifacts"].values()
    )
    assert report["artifacts"]["zero_threshold_reference"][
        "ground_pair_distance_m_override"
    ] == 0.0
    assert report["artifacts"]["baseline"][
        "ground_pair_distance_m_override"
    ] == 0.0
    assert report["artifacts"]["guarded"][
        "ground_pair_distance_m_override"
    ] == pytest.approx(0.005)


def test_artifact_manifest_digest_changes_with_mcap_payload(
    tmp_path: Path,
) -> None:
    bag = _write_finalized_test_bag(tmp_path / "bag", b"before")
    before = guard_audit._artifact_directory_reference(bag, 0.0)
    (bag / "data_0.mcap").write_bytes(b"after")
    after = guard_audit._artifact_directory_reference(bag, 0.0)

    assert before["path"] == after["path"]
    assert before["manifest_sha256"] != after["manifest_sha256"]


def test_runtime_provenance_rejects_reused_artifact_directory(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "segmentation_node"
    executable.write_bytes(b"binary")
    config = tmp_path / "laguna_segmentation.yaml"
    config.write_text("laguna_segmentation: {}\n")
    bag = _write_finalized_test_bag(tmp_path / "bag", b"payload")

    with pytest.raises(ValueError, match="distinct"):
        guard_audit.runtime_provenance_contract(
            executable, config, bag, bag, bag
        )
