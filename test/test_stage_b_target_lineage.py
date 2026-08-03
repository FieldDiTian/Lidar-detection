from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_stage_b_target_lineage as lineage
from audit_stage_b_target_lineage import (
    ClusteredPoints,
    LineageConfig,
    TruthContext,
    analyze_cloud_frame,
    argument_parser,
    cluster_geometry,
    clustered_points_from_cloud,
    interpolate_pose_arrays,
    load_bound_runtime_config,
    load_fp_evidence,
    load_raw_observability,
    minimum_bounding_rectangle,
    recompute_canonical_result_binding,
    validate_raw_truth_authority,
    validate_runtime_diagnostics,
)
from evaluate_stage_a_opponent_proxy import Pose2, PoseSample


def test_consumed_json_identity_comes_from_parsed_bytes(tmp_path: Path) -> None:
    artifact = tmp_path / "evidence.json"
    artifact.write_text('{"accepted":true}\n', encoding="utf-8")

    report, identity = lineage._load_json_artifact(
        artifact, "test evidence"
    )

    assert report == {"accepted": True}
    assert identity == {
        "path": str(artifact.resolve()),
        "size_bytes": artifact.stat().st_size,
        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    assert lineage.SCHEMA_VERSION == 2

    artifact.write_text('{"accepted":false}\n', encoding="utf-8")
    assert lineage._regular_file_identity(
        artifact, "test evidence"
    )["sha256"] != identity["sha256"]


def test_run_binds_four_preloaded_json_snapshots_across_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result_bag = tmp_path / "result_bag"
    result_bag.mkdir()
    raw_bag = tmp_path / "raw.mcap"
    raw_bag.write_bytes(b"raw truth")
    output = tmp_path / "target_lineage.json"
    json_paths = {
        "capture_report": tmp_path / "capture.json",
        "stage_b_fp_evidence": tmp_path / "fp.json",
        "raw_observability_report": tmp_path / "raw.json",
        "result_manifest": tmp_path / "manifest.json",
    }
    initial_payloads: dict[str, bytes] = {}
    for name, path in json_paths.items():
        payload = json.dumps(
            {"name": name, "version": 1}, sort_keys=True
        ).encode("utf-8")
        path.write_bytes(payload)
        initial_payloads[name] = payload

    estimator = {
        "ego_rear_to_cg_x_m": 1.248,
        "vehicle_length_m": 4.8666334,
        "vehicle_width_m": 2.0241857,
        "maximum_operating_range_m": 100.0,
        "robust_size_gate_enabled": True,
        "robust_size_trim_fraction": 0.02,
        "robust_size_hard_cap_scale": 1.12,
    }

    def fake_capture_loader(
        _path: Path,
        _result_bag: Path,
        _raw_bag: Path,
        *,
        preloaded_report=None,
    ):
        assert preloaded_report == {
            "name": "capture_report",
            "version": 1,
        }
        return dict(preloaded_report), {
            "vehicle_detection_config": {"estimator": estimator}
        }

    def fake_fp_loader(
        _path: Path,
        _result_bag: Path,
        *,
        preloaded_report=None,
    ):
        assert preloaded_report == {
            "name": "stage_b_fp_evidence",
            "version": 1,
        }
        return {}, dict(preloaded_report)

    def fake_raw_loader(
        _path: Path,
        *,
        capture_path: Path,
        capture_report,
        capture_artifact_identity,
        result_bag: Path,
        raw_bag: Path,
        config: LineageConfig,
        preloaded_report=None,
    ):
        del result_bag, raw_bag, config
        assert capture_path == json_paths["capture_report"]
        assert capture_report["version"] == 1
        assert capture_artifact_identity["sha256"] == hashlib.sha256(
            initial_payloads["capture_report"]
        ).hexdigest()
        assert preloaded_report == {
            "name": "raw_observability_report",
            "version": 1,
        }
        return {}, dict(preloaded_report)

    def fake_audit(
        _result_bag: Path,
        _fp_labels,
        _raw_frames,
        _truth,
        config: LineageConfig,
    ):
        json_paths["stage_b_fp_evidence"].write_text(
            json.dumps(
                {"name": "stage_b_fp_evidence", "version": 2},
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return [], {}, config

    def fake_manifest_binding(
        _manifest_path: Path,
        _result_bag: Path,
        _semantic_stamps,
        _upstream_reports,
        *,
        preloaded_manifest=None,
    ):
        assert preloaded_manifest == {
            "name": "result_manifest",
            "version": 1,
        }
        return {
            "aggregate_sha256": "a" * 64,
            "semantic_stamp_sha256": "b" * 64,
        }, {}

    monkeypatch.setattr(
        lineage, "load_bound_runtime_config", fake_capture_loader
    )
    monkeypatch.setattr(lineage, "load_fp_evidence", fake_fp_loader)
    monkeypatch.setattr(lineage, "load_raw_observability", fake_raw_loader)
    monkeypatch.setattr(
        lineage,
        "validate_raw_truth_authority",
        lambda *_args: {},
    )
    monkeypatch.setattr(
        lineage,
        "load_raw_truth",
        lambda *_args: SimpleNamespace(source="synthetic"),
    )
    monkeypatch.setattr(lineage, "audit_result_bag", fake_audit)
    monkeypatch.setattr(
        lineage,
        "recompute_canonical_result_binding",
        fake_manifest_binding,
    )
    monkeypatch.setattr(
        lineage,
        "validate_capture_semantic_cohort",
        lambda *_args: {},
    )

    snapshots = {
        name: lineage._load_json_artifact(path, name)
        for name, path in json_paths.items()
    }
    helper_report = lineage.recompute_lineage_evidence(
        stage_b_result_bag=result_bag,
        raw_reference_bag=raw_bag,
        stage_b_fp_evidence=snapshots["stage_b_fp_evidence"][0],
        stage_b_fp_evidence_identity=(
            snapshots["stage_b_fp_evidence"][1]
        ),
        raw_observability_report=(
            snapshots["raw_observability_report"][0]
        ),
        raw_observability_report_identity=(
            snapshots["raw_observability_report"][1]
        ),
        result_manifest=snapshots["result_manifest"][0],
        result_manifest_identity=snapshots["result_manifest"][1],
        capture_report=snapshots["capture_report"][0],
        capture_report_identity=snapshots["capture_report"][1],
    )
    assert not output.exists()
    json_paths["stage_b_fp_evidence"].write_bytes(
        initial_payloads["stage_b_fp_evidence"]
    )

    arguments = argument_parser().parse_args(
        [
            "--stage-b-result-bag",
            str(result_bag),
            "--stage-b-fp-evidence",
            str(json_paths["stage_b_fp_evidence"]),
            "--raw-observability-report",
            str(json_paths["raw_observability_report"]),
            "--result-manifest",
            str(json_paths["result_manifest"]),
            "--capture-report",
            str(json_paths["capture_report"]),
            "--raw-reference-bag",
            str(raw_bag),
            "--output",
            str(output),
        ]
    )
    report = lineage.run(arguments)

    assert report == helper_report
    assert report["schema_version"] == 2
    identities = report["input_artifact_identities"]
    assert set(identities) == set(json_paths)
    for name, path in json_paths.items():
        payload = initial_payloads[name]
        assert identities[name] == {
            "path": str(path.resolve()),
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    assert identities["stage_b_fp_evidence"]["sha256"] != hashlib.sha256(
        json_paths["stage_b_fp_evidence"].read_bytes()
    ).hexdigest()
    assert json.loads(output.read_text(encoding="utf-8")) == report


def compact_cloud(
    rows: list[tuple[float, float, float, int, float]],
    *,
    stamp_ns: int = 1_000_000_000,
):
    data = bytearray(20 * len(rows))
    for index, (x, y, z, label, relative_time_s) in enumerate(rows):
        offset = index * 20
        struct.pack_into("<fffif", data, offset, x, y, z, label, relative_time_s)
    seconds, nanoseconds = divmod(stamp_ns, 1_000_000_000)
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7, count=1),
        SimpleNamespace(name="y", offset=4, datatype=7, count=1),
        SimpleNamespace(name="z", offset=8, datatype=7, count=1),
        SimpleNamespace(name="label", offset=12, datatype=5, count=1),
        SimpleNamespace(
            name="relative_time_s", offset=16, datatype=7, count=1
        ),
    ]
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds),
            frame_id="base_link",
        ),
        fields=fields,
        height=1,
        width=len(rows),
        point_step=20,
        row_step=20 * len(rows),
        is_bigendian=False,
        data=bytes(data),
    )


def test_compact_cloud_requires_and_decodes_relative_point_time() -> None:
    cloud = compact_cloud(
        [(1.0, 2.0, 0.5, 7, -0.1), (3.0, 4.0, 0.6, 8, 0.0)]
    )
    points = clustered_points_from_cloud(cloud)
    assert points.x.tolist() == [1.0, 3.0]
    assert points.label.tolist() == [7, 8]
    assert points.relative_time_s.tolist() == pytest.approx([-0.1, 0.0])

    cloud.fields = [field for field in cloud.fields if field.name != "relative_time_s"]
    with pytest.raises(RuntimeError, match="relative_time_s"):
        clustered_points_from_cloud(cloud)


def test_vectorized_interpolation_uses_shortest_yaw_and_side_gate() -> None:
    samples = (
        PoseSample(0, Pose2(0.0, 0.0, math.radians(179.0))),
        PoseSample(1_000_000_000, Pose2(2.0, 4.0, math.radians(-179.0))),
    )
    result = interpolate_pose_arrays(
        samples,
        np.asarray([500_000_000, 2_000_000_000], dtype=np.int64),
        0.6,
    )
    assert result.valid.tolist() == [True, False]
    assert result.x[0] == pytest.approx(1.0)
    assert result.y[0] == pytest.approx(2.0)
    assert abs(abs(result.yaw[0]) - math.pi) < 1.0e-9


def test_frame_lineage_uses_capture_time_target_and_exact_label() -> None:
    stamp = 1_000_000_000
    truth = TruthContext(
        source="synthetic",
        target_samples=(
            PoseSample(800_000_000, Pose2(9.8, 0.0, 0.0)),
            PoseSample(1_000_000_000, Pose2(10.0, 0.0, 0.0)),
        ),
        ego_by_header_stamp={stamp: Pose2(0.0, 0.0, 0.0)},
    )
    points = ClusteredPoints(
        x=np.asarray([10.9, 11.0, 11.1, 30.0]),
        y=np.asarray([0.0, 0.2, -0.2, 0.0]),
        z=np.asarray([1.0, 1.0, 1.0, 1.0]),
        label=np.asarray([7, 7, 7, 9], dtype=np.int32),
        relative_time_s=np.asarray([-0.1, 0.0, 0.0, 0.0]),
    )
    raw = {
        "S_ref": True,
        "S_decoded_complete": True,
        "raw_roi_points": 8,
        "source_authentic_roi_points": 8,
        "source_authentic_complete": True,
        "source_authentic_visible": True,
    }
    report = analyze_cloud_frame(stamp, points, [7], raw, truth, LineageConfig())
    assert report["stage_a_clustered_visibility"]["target_footprint_points"] == 3
    assert report["stage_a_target_family_labels"][0]["cluster_label"] == 7
    assert report["target_family_any_label_emitted"] is True
    assert report["dominant_same_label_emitted"] is True
    assert report["lineage_category"] == "lineage_visible_a_label_b_same_label"

    dropped = analyze_cloud_frame(stamp, points, [9], raw, truth, LineageConfig())
    assert dropped["target_family_any_label_emitted"] is False
    assert dropped["dominant_same_label_emitted"] is False
    assert dropped["lineage_category"] == "lineage_visible_a_label_b_drop"


def test_target_family_fragment_is_not_counted_as_physical_b_drop() -> None:
    stamp = 1_000_000_000
    truth = TruthContext(
        source="synthetic",
        target_samples=(
            PoseSample(900_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(stamp, Pose2(10.0, 0.0, 0.0)),
        ),
        ego_by_header_stamp={stamp: Pose2(0.0, 0.0, 0.0)},
    )
    points = ClusteredPoints(
        x=np.asarray([11.0, 11.1, 11.2, 10.0, 10.1, 10.2]),
        y=np.asarray([0.0, 0.1, -0.1, 0.5, 0.6, 0.4]),
        z=np.ones(6),
        label=np.asarray([7, 7, 7, 8, 8, 8], dtype=np.int32),
        relative_time_s=np.zeros(6),
    )
    raw = {
        "S_ref": True,
        "S_decoded_complete": True,
        "raw_roi_points": 10,
        "source_authentic_roi_points": 10,
        "source_authentic_complete": True,
        "source_authentic_visible": True,
    }
    report = analyze_cloud_frame(stamp, points, [8], raw, truth, LineageConfig())
    assert report["dominant_target_label"] == 7
    assert report["dominant_same_label_emitted"] is False
    assert report["target_family_any_label_emitted"] is True
    assert report["lineage_category"] == "lineage_visible_a_label_b_same_label"


def test_planar_overlap_is_reported_separately_from_height_consistency() -> None:
    stamp = 1_000_000_000
    truth = TruthContext(
        source="synthetic",
        target_samples=(
            PoseSample(900_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(stamp, Pose2(10.0, 0.0, 0.0)),
        ),
        ego_by_header_stamp={stamp: Pose2(0.0, 0.0, 0.0)},
    )
    points = ClusteredPoints(
        x=np.asarray([10.0, 10.1, 10.2, 10.0, 10.1, 10.2]),
        y=np.asarray([0.0, 0.1, -0.1, 0.2, 0.3, 0.1]),
        z=np.asarray([1.0, 1.0, 1.0, 5.0, 5.0, 5.0]),
        label=np.asarray([7, 7, 7, 8, 8, 8], dtype=np.int32),
        relative_time_s=np.zeros(6),
    )
    raw = {
        "S_ref": True,
        "S_decoded_complete": True,
        "raw_roi_points": 10,
        "source_authentic_roi_points": 10,
        "source_authentic_complete": True,
        "source_authentic_visible": True,
    }
    report = analyze_cloud_frame(stamp, points, [8], raw, truth, LineageConfig())
    assert report["target_family_any_label_emitted"] is True
    assert (
        report[
            "height_consistent_sensitivity_target_family_any_label_emitted"
        ]
        is False
    )
    assert report["lineage_category"] == "lineage_visible_a_label_b_same_label"


def test_authentic_visibility_replaces_legacy_raw_denominator() -> None:
    stamp = 1_000_000_000
    truth = TruthContext(
        source="synthetic",
        target_samples=(
            PoseSample(900_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(stamp, Pose2(10.0, 0.0, 0.0)),
        ),
        ego_by_header_stamp={stamp: Pose2(0.0, 0.0, 0.0)},
    )
    points = ClusteredPoints(
        x=np.asarray([10.0, 10.1, 10.2]),
        y=np.asarray([0.0, 0.1, -0.1]),
        z=np.ones(3),
        label=np.asarray([7, 7, 7], dtype=np.int32),
        relative_time_s=np.zeros(3),
    )
    raw = {
        "S_ref": True,
        "S_decoded_complete": True,
        "raw_roi_points": 10,
        "source_authentic_roi_points": 10,
        "source_authentic_complete": True,
        "source_authentic_visible": False,
    }
    report = analyze_cloud_frame(stamp, points, [7], raw, truth, LineageConfig())
    assert report["raw_visibility"]["visible"] is True
    assert report["lineage_visibility"] == {
        "denominator_source": "stage_a_authentic_S_visible",
        "resolved": True,
        "visible": False,
    }
    assert report["lineage_category"] == "lineage_not_visible"


def test_partial_point_time_truth_never_becomes_an_a_or_b_miss() -> None:
    stamp = 1_000_000_000
    truth = TruthContext(
        source="synthetic",
        target_samples=(
            PoseSample(900_000_000, Pose2(10.0, 0.0, 0.0)),
            PoseSample(stamp, Pose2(10.0, 0.0, 0.0)),
        ),
        ego_by_header_stamp={stamp: Pose2(0.0, 0.0, 0.0)},
    )
    points = ClusteredPoints(
        x=np.asarray([10.0, 10.1, 10.2]),
        y=np.asarray([0.0, 0.1, -0.1]),
        z=np.ones(3),
        label=np.asarray([7, 7, 7], dtype=np.int32),
        relative_time_s=np.asarray([-0.08, 0.0, 0.0]),
    )
    report = analyze_cloud_frame(
        stamp,
        points,
        [7],
        {
            "S_ref": True,
            "S_decoded_complete": True,
            "raw_roi_points": 10,
            "source_authentic_roi_points": 10,
            "source_authentic_complete": True,
            "source_authentic_visible": True,
        },
        truth,
        LineageConfig(target_maximum_side_gap_s=0.05),
    )
    assert report["stage_a_clustered_visibility"][
        "point_time_truth_complete"
    ] is False
    assert report["lineage_category"] == (
        "lineage_visible_point_time_truth_incomplete"
    )


def test_basic_geometry_distinguishes_degenerate_and_long_rectangle() -> None:
    degenerate = minimum_bounding_rectangle(
        np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    )
    assert degenerate.valid is False

    rectangle = minimum_bounding_rectangle(
        np.asarray([[0.0, 0.0], [6.0, 0.0], [6.0, 2.0], [0.0, 2.0]])
    )
    assert rectangle.valid is True
    assert rectangle.length_m == pytest.approx(6.0)
    assert rectangle.width_m == pytest.approx(2.0)


def test_paper_primary_padding_is_exactly_zero() -> None:
    config = LineageConfig()
    config.validate()
    assert config.longitudinal_padding_m == 0.0
    assert config.lateral_padding_m == 0.0
    with pytest.raises(ValueError, match="exactly zero"):
        LineageConfig(longitudinal_padding_m=0.01).validate()
    with pytest.raises(ValueError, match="exactly zero"):
        LineageConfig(lateral_padding_m=0.01).validate()
    with pytest.raises(ValueError, match="minimum_noncollinear"):
        LineageConfig(
            minimum_noncollinear_transverse_rms_m=0.0
        ).validate()


def test_geometry_reason_requires_capture_bound_runtime_config() -> None:
    points = ClusteredPoints(
        x=np.asarray([0.0, 6.0, 6.0, 0.0]),
        y=np.asarray([0.0, 0.0, 2.0, 2.0]),
        z=np.ones(4),
        label=np.asarray([5, 5, 5, 5], dtype=np.int32),
        relative_time_s=np.zeros(4),
    )
    mask = np.ones(4, dtype=np.bool_)
    unbound = cluster_geometry(points, 5, mask, LineageConfig())
    bound = cluster_geometry(
        points,
        5,
        mask,
        LineageConfig(
            runtime_geometry_config_bound=True,
            runtime_binary_identity_bound=True,
            runtime_diagnostics_bound=True,
        ),
    )
    expected = (
        "robust_size_hard_cap_would_reject_but_preceding_"
        "track_gate_unresolved"
    )
    assert unbound["inferred_drop_reason"] == expected
    assert unbound["reason_is_proven"] is False
    assert bound["inferred_drop_reason"] == expected
    assert bound["reason_is_proven"] is False

    range_points = ClusteredPoints(
        x=np.asarray([101.0, 101.1, 101.0]),
        y=np.asarray([0.0, 0.1, -0.1]),
        z=np.ones(3),
        label=np.asarray([6, 6, 6], dtype=np.int32),
        relative_time_s=np.zeros(3),
    )
    range_gate = cluster_geometry(
        range_points,
        6,
        np.ones(3, dtype=np.bool_),
        LineageConfig(
            runtime_geometry_config_bound=True,
            runtime_binary_identity_bound=True,
            runtime_diagnostics_bound=True,
        ),
    )
    assert range_gate["inferred_drop_reason"] == (
        "runtime_operating_range_gate_would_reject"
    )
    assert range_gate["reason_is_proven"] is True


def _raw_authority_fixture(tmp_path: Path):
    raw_bag = tmp_path / "run_2.mcap"
    raw_bag.write_bytes(b"authentic raw truth bytes")
    result_bag = tmp_path / "result"
    result_bag.mkdir()
    decoded_bag = tmp_path / "decoded"
    decoded_bag.mkdir()
    digest = hashlib.sha256(raw_bag.read_bytes()).hexdigest()
    size = raw_bag.stat().st_size
    aggregate = hashlib.sha256(
        f"{raw_bag.name}\0{size}\0{digest}\n".encode()
    ).hexdigest()
    fp_report = {
        "inputs": {
            "raw_reference_bag": {
                "path": str(raw_bag),
                "hash_kind": "full-file SHA-256 manifest",
                "file_count": 1,
                "total_size_bytes": size,
                "aggregate_sha256": aggregate,
                "files": [
                    {
                        "path": str(raw_bag),
                        "relative_path": raw_bag.name,
                        "size_bytes": size,
                        "sha256": digest,
                    }
                ],
            }
        },
        "configuration": {"target_id": 10},
    }
    raw_report = {
        "inputs": {
            "raw_reference_bag": str(raw_bag),
            "decoded_perception_ws_bag": str(decoded_bag),
            "stamp_source": str(result_bag),
            "target_id": 10,
            "target_topic": "/perception/tracked_objects",
            "ego_topic": "/localization/global/odom",
        }
    }
    capture_report = {
        "inputs": {
            "raw_bag": str(raw_bag),
            "decoded_bag": str(decoded_bag),
        }
    }
    return raw_bag, result_bag, fp_report, raw_report, capture_report


def test_raw_authority_rejects_fake_content_hash(tmp_path: Path) -> None:
    raw_bag, result_bag, fp_report, raw_report, capture_report = (
        _raw_authority_fixture(tmp_path)
    )
    fp_report["inputs"]["raw_reference_bag"]["files"][0]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(RuntimeError, match="bytes differ"):
        validate_raw_truth_authority(
            raw_bag,
            result_bag,
            fp_report,
            raw_report,
            capture_report,
            10,
        )


def test_raw_authority_rejects_cross_run_capture(tmp_path: Path) -> None:
    raw_bag, result_bag, fp_report, raw_report, capture_report = (
        _raw_authority_fixture(tmp_path)
    )
    other = tmp_path / "run_4.mcap"
    other.write_bytes(b"other run")
    capture_report["inputs"]["raw_bag"] = str(other)
    with pytest.raises(RuntimeError, match="raw truth sources differ"):
        validate_raw_truth_authority(
            raw_bag,
            result_bag,
            fp_report,
            raw_report,
            capture_report,
            10,
        )


def _config_identity(
    path: Path, *, invoked_path: bool = False
) -> dict[str, object]:
    identity: dict[str, object] = {
        "resolved_path": str(path),
        "hash_kind": "full-file SHA-256",
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selection": "explicit_override",
    }
    if invoked_path:
        identity["invoked_path"] = str(path)
    return identity


def _capture_fixture(tmp_path: Path):
    result_bag = tmp_path / "result"
    result_bag.mkdir()
    raw_bag = tmp_path / "raw.mcap"
    raw_bag.write_bytes(b"raw")
    decoded_bag = tmp_path / "decoded"
    decoded_bag.mkdir()
    segmentation = tmp_path / "segmentation.yaml"
    segmentation.write_text("stage_a: baseline\n", encoding="utf-8")
    vehicle = tmp_path / "vehicle.yaml"
    vehicle.write_text(
        """laguna_vehicle_detection:
  ros__parameters:
    estimator:
      vehicle_length_m: 4.8666334
      vehicle_width_m: 2.0241857
      ego_rear_to_cg_x_m: 1.248
      maximum_operating_range_m: 100.0
      robust_size_gate_enabled: true
      robust_size_trim_fraction: 0.02
      robust_size_hard_cap_scale: 1.12
""",
        encoding="utf-8",
    )
    segmentation_executable = tmp_path / "segmentation_node"
    segmentation_executable.write_bytes(b"stage-a executable")
    vehicle_executable = tmp_path / "vehicle_detection_node"
    vehicle_executable.write_bytes(b"stage-b executable")
    capture = {
        "schema_version": 1,
        "artifact_kind": "stage_b_window_replay_capture_report",
        "pipeline": "stage-b",
        "execution_mode": "standalone",
        "accepted": True,
        "capture_completed": True,
        "execution_status": "CAPTURE_COMPLETE",
        "output_bag": str(result_bag),
        "inputs": {
            "raw_bag": str(raw_bag),
            "decoded_bag": str(decoded_bag),
        },
        "runtime_binding": {
            "segmentation_config": _config_identity(segmentation),
            "vehicle_detection_config": _config_identity(vehicle),
            "runtime_package": {
                "executables": {
                    "segmentation_node": _config_identity(
                        segmentation_executable, invoked_path=True
                    ),
                    "vehicle_detection_node": _config_identity(
                        vehicle_executable, invoked_path=True
                    ),
                }
            },
        },
    }
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(json.dumps(capture), encoding="utf-8")
    return {
        "result_bag": result_bag,
        "raw_bag": raw_bag,
        "decoded_bag": decoded_bag,
        "segmentation": segmentation,
        "vehicle": vehicle,
        "segmentation_executable": segmentation_executable,
        "vehicle_executable": vehicle_executable,
        "capture": capture,
        "capture_path": capture_path,
    }


def test_capture_binding_rejects_config_drift(tmp_path: Path) -> None:
    fixture = _capture_fixture(tmp_path)
    _, binding = load_bound_runtime_config(
        fixture["capture_path"], fixture["result_bag"], fixture["raw_bag"]
    )
    assert binding["vehicle_detection_config"]["estimator"][
        "robust_size_gate_enabled"
    ] is True

    fixture["segmentation"].write_text(
        "stage_a: drifted\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="differs from capture identity"):
        load_bound_runtime_config(
            fixture["capture_path"],
            fixture["result_bag"],
            fixture["raw_bag"],
        )


def test_capture_binding_rejects_contract_and_binary_drift(
    tmp_path: Path,
) -> None:
    fixture = _capture_fixture(tmp_path)
    mutated = deepcopy(fixture["capture"])
    mutated["execution_mode"] = "composed"
    fixture["capture_path"].write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="execution_mode"):
        load_bound_runtime_config(
            fixture["capture_path"],
            fixture["result_bag"],
            fixture["raw_bag"],
        )

    fixture["capture_path"].write_text(
        json.dumps(fixture["capture"]), encoding="utf-8"
    )
    fixture["vehicle_executable"].write_bytes(b"mutated binary")
    with pytest.raises(RuntimeError, match="executable differs"):
        load_bound_runtime_config(
            fixture["capture_path"],
            fixture["result_bag"],
            fixture["raw_bag"],
        )


def _authority_identity(path: Path) -> dict[str, object]:
    return {
        "resolved_path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _authentic_raw_report(fixture: dict[str, object]) -> dict[str, object]:
    capture = fixture["capture"]
    runtime = capture["runtime_binding"]
    executables = runtime["runtime_package"]["executables"]
    return {
        "schema_version": 3,
        "visibility_qualification": {"mode": "stage-a-authentic"},
        "inputs": {
            "decoded_perception_ws_bag": str(fixture["decoded_bag"]),
            "raw_reference_bag": str(fixture["raw_bag"]),
            "stamp_source": str(fixture["result_bag"]),
            "target_id": 10,
            "target_topic": "/perception/tracked_objects",
            "ego_topic": "/localization/global/odom",
        },
        "configuration": {
            "ego_rear_to_cg_x_m": 1.248,
            "target_max_side_gap_s": 0.25,
            "ego_max_side_gap_s": 0.020,
            "timestamp_alignment": {
                "stage_a_header_sync_tolerance_ns": 1_000_000,
                "stage_a_sync_queue_size": 64,
                "minimum_existence_probability_uint8": 128,
                "maximum_capture_span_ns": 120_000_000,
                "resolved_stage_a_stamp_mode": "scan_end",
            },
            "roi": {
                "vehicle_length_m": 4.8666334,
                "vehicle_width_m": 2.0241857,
                "visibility_longitudinal_padding_m": 0.0,
                "visibility_lateral_padding_m": 0.0,
                "minimum_visibility_points": 3,
                "minimum_noncollinear_transverse_rms_m": 0.01,
            },
            "stage_a_authentic_visibility": {
                "mode": "stage-a-authentic",
                "deskew_reference": "scan_end",
                "motion_bucket_width_ns": 5_000_000,
                "range_image_rows": 64,
                "range_image_columns": 1100,
                "range_image_minimum_azimuth_rad": -1.11,
                "range_image_maximum_azimuth_rad": 1.11,
            },
        },
        "stage_a_capture_authority": {
            "binding_kind": "accepted_stage_b_window_capture_report",
            "capture_report_path": str(fixture["capture_path"]),
            "capture_report_sha256": hashlib.sha256(
                fixture["capture_path"].read_bytes()
            ).hexdigest(),
            "schema_version": 1,
            "artifact_kind": "stage_b_window_replay_capture_report",
            "execution_status": "CAPTURE_COMPLETE",
            "accepted": True,
            "output_bag": str(fixture["result_bag"]),
            "raw_bag": str(fixture["raw_bag"]),
            "decoded_bag": str(fixture["decoded_bag"]),
            "stage_a_runtime_authority": {
                "authoritative": True,
                "authority_scope": "capture-bound Stage-A runtime",
                "configured_reconstruction": {
                    "stage_a_header_sync_tolerance_ns": 1_000_000,
                    "stage_a_sync_queue_size": 64,
                    "minimum_existence_probability_uint8": 128,
                    "maximum_capture_span_ns": 120_000_000,
                    "stage_a_stamp_mode": "scan_end",
                    "motion_bucket_width_ns": 5_000_000,
                    "ego_maximum_side_gap_ns": 20_000_000,
                    "ego_rear_to_cg_x_m": 1.248,
                    "range_image_rows": 64,
                    "range_image_columns": 1100,
                    "range_image_minimum_azimuth_rad": -1.11,
                    "range_image_maximum_azimuth_rad": 1.11,
                    "range_image_wrap_azimuth": False,
                    "motion_compensation_enabled": True,
                },
                "segmentation_config": _authority_identity(
                    fixture["segmentation"]
                ),
                "segmentation_executable": _authority_identity(
                    fixture["segmentation_executable"]
                ),
                "stage_a_parameter_overrides": {
                    "raw_authentic_boundary_affected": False,
                    "effective_values": {
                        "segmentation.minimum_ground_pair_distance_m": 0.0
                    },
                    "explicit_overrides": {},
                },
            },
        },
        "frames": [
            {
                "stamp_ns": 1_000_000_000,
                "S_ref": True,
                "S_decoded_complete": True,
                "S_authentic_complete": True,
                "S_visible": True,
                "raw_roi_points": 4,
                "stage_a_authentic_roi_points": 4,
                "noncollinear_transverse_rms_m": 0.1,
            }
        ],
    }


def test_raw_observability_requires_current_authentic_capture_authority(
    tmp_path: Path,
) -> None:
    fixture = _capture_fixture(tmp_path)
    report = _authentic_raw_report(fixture)
    report_path = tmp_path / "raw_observability.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    frames, _ = load_raw_observability(
        report_path,
        capture_path=fixture["capture_path"],
        capture_report=fixture["capture"],
        result_bag=fixture["result_bag"],
        raw_bag=fixture["raw_bag"],
        config=LineageConfig(),
    )
    assert frames[1_000_000_000]["source_authentic_visible"] is True

    mutated = deepcopy(report)
    mutated["visibility_qualification"]["mode"] = "legacy-raw"
    report_path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="stage-a-authentic"):
        load_raw_observability(
            report_path,
            capture_path=fixture["capture_path"],
            capture_report=fixture["capture"],
            result_bag=fixture["result_bag"],
            raw_bag=fixture["raw_bag"],
            config=LineageConfig(),
        )

    mutated = deepcopy(report)
    mutated["configuration"]["roi"][
        "visibility_longitudinal_padding_m"
    ] = 0.1
    report_path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ROI"):
        load_raw_observability(
            report_path,
            capture_path=fixture["capture_path"],
            capture_report=fixture["capture"],
            result_bag=fixture["result_bag"],
            raw_bag=fixture["raw_bag"],
            config=LineageConfig(),
        )

    mutated = deepcopy(report)
    mutated["stage_a_capture_authority"]["stage_a_runtime_authority"][
        "authoritative"
    ] = False
    report_path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="runtime authority"):
        load_raw_observability(
            report_path,
            capture_path=fixture["capture_path"],
            capture_report=fixture["capture"],
            result_bag=fixture["result_bag"],
            raw_bag=fixture["raw_bag"],
            config=LineageConfig(),
        )

    report_path.write_text(json.dumps(report), encoding="utf-8")
    fixture["capture_path"].write_text(
        json.dumps(fixture["capture"]) + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="path/SHA differs"):
        load_raw_observability(
            report_path,
            capture_path=fixture["capture_path"],
            capture_report=fixture["capture"],
            result_bag=fixture["result_bag"],
            raw_bag=fixture["raw_bag"],
            config=LineageConfig(),
        )


def test_raw_observability_recomputes_authentic_visibility_formula(
    tmp_path: Path,
) -> None:
    fixture = _capture_fixture(tmp_path)
    report = _authentic_raw_report(fixture)
    report_path = tmp_path / "raw_observability_formula.json"

    def load(candidate: dict[str, object]) -> dict[int, dict[str, object]]:
        report_path.write_text(json.dumps(candidate), encoding="utf-8")
        frames, _ = load_raw_observability(
            report_path,
            capture_path=fixture["capture_path"],
            capture_report=fixture["capture"],
            result_bag=fixture["result_bag"],
            raw_bag=fixture["raw_bag"],
            config=LineageConfig(),
        )
        return frames

    assert load(report)[1_000_000_000]["source_authentic_visible"] is True

    wrong_threshold = deepcopy(report)
    wrong_threshold["configuration"]["roi"][
        "minimum_noncollinear_transverse_rms_m"
    ] = 999.0
    with pytest.raises(RuntimeError, match="ROI"):
        load(wrong_threshold)

    impossible_visible = deepcopy(report)
    impossible_frame = impossible_visible["frames"][0]
    impossible_frame["stage_a_authentic_roi_points"] = 0
    impossible_frame["noncollinear_transverse_rms_m"] = 0.0
    impossible_frame["S_visible"] = True
    with pytest.raises(RuntimeError, match="S_visible formula differs"):
        load(impossible_visible)

    boundary = deepcopy(report)
    boundary_frame = boundary["frames"][0]
    boundary_frame["stage_a_authentic_roi_points"] = 3
    boundary_frame["noncollinear_transverse_rms_m"] = 0.01
    boundary_frame["S_visible"] = True
    assert load(boundary)[1_000_000_000][
        "source_authentic_transverse_rms_m"
    ] == 0.01

    below_boundary = deepcopy(boundary)
    below_frame = below_boundary["frames"][0]
    below_frame["noncollinear_transverse_rms_m"] = 0.009
    below_frame["S_visible"] = False
    assert load(below_boundary)[1_000_000_000][
        "source_authentic_visible"
    ] is False

    fractional_count = deepcopy(report)
    fractional_count["frames"][0]["stage_a_authentic_roi_points"] = 3.0
    with pytest.raises(RuntimeError, match="non-negative integer"):
        load(fractional_count)

    invalid_rms = deepcopy(report)
    invalid_rms["frames"][0]["noncollinear_transverse_rms_m"] = math.nan
    with pytest.raises(RuntimeError, match="invalid noncollinear"):
        load(invalid_rms)

    incomplete = deepcopy(report)
    incomplete_frame = incomplete["frames"][0]
    incomplete_frame["S_authentic_complete"] = False
    incomplete_frame["S_visible"] = False
    incomplete_frame["stage_a_authentic_roi_points"] = None
    incomplete_frame["noncollinear_transverse_rms_m"] = None
    assert load(incomplete)[1_000_000_000][
        "source_authentic_roi_points"
    ] is None

    for invalid_count in (3.5, -1, True):
        invalid_incomplete = deepcopy(incomplete)
        invalid_incomplete["frames"][0][
            "stage_a_authentic_roi_points"
        ] = invalid_count
        with pytest.raises(RuntimeError, match="non-negative integer"):
            load(invalid_incomplete)

    impossible_incomplete = deepcopy(incomplete)
    impossible_incomplete["frames"][0]["S_visible"] = True
    with pytest.raises(RuntimeError, match="S_visible formula differs"):
        load(impossible_incomplete)


def _full_artifact_identity(path: Path) -> dict[str, object]:
    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    entries = []
    for item in files:
        digest = hashlib.sha256(item.read_bytes()).hexdigest()
        entries.append(
            {
                "path": str(item),
                "relative_path": (
                    item.name if path.is_file() else str(item.relative_to(path))
                ),
                "size_bytes": item.stat().st_size,
                "sha256": digest,
            }
        )
    payload = "".join(
        f"{item['relative_path']}\0{item['size_bytes']}\0"
        f"{item['sha256']}\n"
        for item in entries
    ).encode()
    return {
        "path": str(path),
        "hash_kind": "full-file SHA-256 manifest",
        "file_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "aggregate_sha256": hashlib.sha256(payload).hexdigest(),
        "files": entries,
    }


def _fp_report(result_bag: Path, raw_bag: Path) -> dict[str, object]:
    return {
        "schema_version": 2,
        "artifact_kind": "stage_b_false_positive_proxy_audit",
        "accepted": True,
        "failures": [],
        "verdict_scope": "OPEN_WORLD_TARGET_ASSOCIATION_AUDIT",
        "contract": {"temporal_contract": "scan-end-offset-v1"},
        "configuration": {
            "target_id": 10,
            "assume_single_opponent_no_other_on_track_obstacle": False,
            "known_untracked_observation_vehicle_present": True,
            "outside_id10_classification": "unresolved",
            "unresolved_reason": "known_untracked_observation_vehicle_present",
        },
        "source_binding": {"all_verified": True},
        "result_integrity": {
            "exact_stamp_multiset_join": True,
            "temporal_contract": "scan-end-offset-v1",
        },
        "inputs": {
            "stage_b_result_bag": _full_artifact_identity(result_bag),
            "raw_reference_bag": _full_artifact_identity(raw_bag),
        },
        "nominal": {
            "frames": [
                {"stamp_ns": 1_000_000_000, "classifications": []}
            ]
        },
    }


def test_fp_evidence_rejects_mutated_acceptance_and_policy(
    tmp_path: Path,
) -> None:
    result_bag = tmp_path / "result"
    result_bag.mkdir()
    (result_bag / "result.mcap").write_bytes(b"result")
    raw_bag = tmp_path / "raw.mcap"
    raw_bag.write_bytes(b"raw")
    report = _fp_report(result_bag, raw_bag)
    path = tmp_path / "fp.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    labels, _ = load_fp_evidence(path, result_bag)
    assert labels == {1_000_000_000: ()}

    mutated = deepcopy(report)
    mutated["accepted"] = False
    path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="accepted"):
        load_fp_evidence(path, result_bag)
    mutated = deepcopy(report)
    mutated["configuration"][
        "known_untracked_observation_vehicle_present"
    ] = False
    path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="open-world"):
        load_fp_evidence(path, result_bag)
    mutated = deepcopy(report)
    mutated["contract"]["temporal_contract"] = "legacy-header"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(RuntimeError, match="scan-end"):
        load_fp_evidence(path, result_bag)


def test_recomputed_manifest_rejects_mutated_result_bag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result_bag = tmp_path / "result"
    result_bag.mkdir()
    payload = result_bag / "result.mcap"
    payload.write_bytes(b"sealed")
    stamp = 1_000_000_000
    semantic = hashlib.sha256(f"{stamp}\n".encode()).hexdigest()
    contract = {
        "expected_frame_count": 1,
        "expected_window_count": 1,
        "expected_frames_per_window": 1,
        "frame_count": 1,
        "semantic_stamp_sha256": semantic,
        "topic_semantic_stamp_sha256": {
            lineage.CLUSTER_TOPIC: semantic,
            lineage.DETECTION_TOPIC: semantic,
            lineage.DIAGNOSTIC_TOPIC: semantic,
        },
        "accepted": True,
        "failures": [],
    }

    def current_manifest(*_args, **_kwargs):
        identity = _full_artifact_identity(result_bag)
        identity["files"] = [
            {
                key: value
                for key, value in entry.items()
                if key != "path"
            }
            for entry in identity["files"]
        ]
        return {
            "schema_version": 1,
            "artifact_kind": "stage_b_canonical_result_manifest",
            "result_bag": identity,
            "rosbag": {"message_count": 1},
            "semantic_contract": deepcopy(contract),
            "result_binding": {
                "aggregate_sha256": identity["aggregate_sha256"],
                "semantic_stamp_sha256": semantic,
            },
            "accepted": True,
            "failures": [],
        }

    stored = current_manifest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(stored), encoding="utf-8")
    monkeypatch.setattr(lineage, "build_result_manifest", current_manifest)
    canonical, _ = recompute_canonical_result_binding(
        manifest_path, result_bag, [stamp], ()
    )
    assert canonical["aggregate_sha256"] == stored["result_binding"][
        "aggregate_sha256"
    ]

    payload.write_bytes(b"mutated")
    with pytest.raises(RuntimeError, match="bytes differ"):
        recompute_canonical_result_binding(
            manifest_path, result_bag, [stamp], ()
        )


def test_truth_context_rejects_nonfinite_truth() -> None:
    with pytest.raises(RuntimeError, match="invalid sample"):
        TruthContext(
            source="synthetic",
            target_samples=(PoseSample(1, Pose2(math.nan, 0.0, 0.0)),),
        )


def test_runtime_diagnostics_must_match_capture_bound_config() -> None:
    config = LineageConfig(runtime_geometry_config_bound=True)
    values = {
        "robust_size_gate_enabled": "true",
        "robust_size_quantile_method": "linear",
        "robust_size_trim_fraction": "0.02",
        "robust_size_hard_cap_scale": "1.12",
        "maximum_operating_range_m": "100.0",
    }

    def message(entries: dict[str, str]):
        return SimpleNamespace(
            header=SimpleNamespace(frame_id="base_link"),
            status=[
                SimpleNamespace(
                    name="lidar_detection/vehicle_detection",
                    values=[
                        SimpleNamespace(key=key, value=value)
                        for key, value in entries.items()
                    ],
                )
            ],
        )

    assert validate_runtime_diagnostics(message(values), config)[
        "robust_size_quantile_method"
    ] == "linear"
    drifted = dict(values)
    drifted["robust_size_trim_fraction"] = "0.03"
    with pytest.raises(RuntimeError, match="differs from bound config"):
        validate_runtime_diagnostics(message(drifted), config)


def test_production_cli_requires_manifest_capture_and_raw_truth() -> None:
    parser = argument_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--result-manifest" in option_strings
    assert "--capture-report" in option_strings
    assert "--raw-reference-bag" in option_strings
    assert "--evaluation-report" not in option_strings
