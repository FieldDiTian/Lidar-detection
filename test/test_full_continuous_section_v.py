from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_full_continuous_section_v as evaluator
from evaluate_stage_b_pose import Pose2, PoseSample, wilson_interval


def compact_sequences(
    stage_b_frames: list[list[object]],
    stage_c_frames: list[list[object]],
    gt_samples: list[list[object]],
) -> dict[str, object]:
    return {
        "gt_sample_fields": list(evaluator.GT_SAMPLE_FIELDS),
        "gt_samples": gt_samples,
        "stage_b_frame_fields": list(evaluator.STAGE_B_FRAME_FIELDS),
        "stage_b_frames": stage_b_frames,
        "stage_c_frame_fields": list(evaluator.STAGE_C_FRAME_FIELDS),
        "stage_c_confirmed_frames": stage_c_frames,
    }


def detection(
    header_ns: int,
    *,
    map_x: float,
    map_y: float,
    base_x: float,
    base_y: float,
    measurement_ns: int | None = None,
    measurement_offset_s: float = 0.0,
) -> list[object]:
    return [
        header_ns if measurement_ns is None else measurement_ns,
        map_x,
        map_y,
        0.0,
        base_x,
        base_y,
        0.0,
        measurement_offset_s,
        7,
        20,
    ]


def confirmed_track(
    *,
    epoch: int,
    track_id: int,
    map_x: float,
    map_y: float,
    speed: float,
) -> list[object]:
    return [
        epoch,
        track_id,
        map_x,
        map_y,
        speed,
        0.0,
        0.0,
        1,
        1,
        1,
        0,
        0,
        6,
        6,
    ]


def test_full_continuous_bins_wilson_and_figure_12_signed_errors() -> None:
    first_ns = 1_000_000_000
    second_ns = 2_000_000_000
    # target_cg_in_base adds the frozen 1.248 m ego rear-axle offset.
    first_target_x = 8.752
    second_target_x = -11.248
    compact = compact_sequences(
        [
            [
                first_ns,
                [
                    detection(
                        first_ns,
                        map_x=first_target_x + 0.5,
                        map_y=-0.25,
                        base_x=10.5,
                        base_y=-0.25,
                    )
                ],
            ],
            [second_ns, []],
        ],
        [
            [
                first_ns,
                [
                    confirmed_track(
                        epoch=0,
                        track_id=4,
                        map_x=first_target_x + 1.0,
                        map_y=-0.5,
                        speed=11.0,
                    )
                ],
            ],
            [
                second_ns,
                [
                    confirmed_track(
                        epoch=0,
                        track_id=4,
                        map_x=second_target_x - 0.5,
                        map_y=0.25,
                        speed=10.0,
                    )
                ],
            ],
        ],
        [
            [first_ns, first_target_x, 0.0, 0.0, 10.0],
            [second_ns, second_target_x, 0.0, 0.0, 12.0],
        ],
    )
    ego = [
        PoseSample(first_ns, Pose2(0.0, 0.0, 0.0)),
        PoseSample(second_ns, Pose2(0.0, 0.0, 0.0)),
    ]

    report = evaluator.evaluate_compact_sequences(compact, ego)

    assert report["scan_sets"] == {
        "S_all": 2,
        "S_ref": 2,
        "S_meas": 1,
        "S_track": 2,
        "S_pair": 1,
        "definitions": report["scan_sets"]["definitions"],
    }
    forward = report["figure_11"]["signed_longitudinal_x_bins_m"][
        "[10,20)"
    ]
    rear = report["figure_11"]["signed_longitudinal_x_bins_m"][
        "[-10,0)"
    ]
    assert forward["status"] == "OBSERVED"
    assert forward["S_ref"] == 1
    assert forward["stage_b_detected"] == 1
    assert forward["stage_b_detection_probability"] == 1.0
    assert forward["stage_c_confirmed_tracking_probability"] == 1.0
    assert forward["stage_b_detection_wilson_95"] == pytest.approx(
        wilson_interval(1, 1)
    )
    assert rear["S_ref"] == 1
    assert rear["stage_b_detected"] == 0
    assert rear["stage_b_detection_probability"] == 0.0
    assert rear["stage_c_confirmed"] == 1

    figure_12 = report["figure_12"]
    assert figure_12["position_selection"].startswith("S_pair")
    stage_b = figure_12["stage_b_detection"]
    stage_c = figure_12["stage_c_confirmed_tracking"]
    assert stage_b["samples"] == 1
    assert stage_b["local_samples"] == 1
    assert stage_b["signed_map_position_error_m"]["x"]["mean"] == pytest.approx(
        0.5
    )
    assert stage_b["signed_local_position_error_m"]["y"]["mean"] == pytest.approx(
        -0.25
    )
    assert stage_c["signed_map_position_error_m"]["x"]["mean"] == pytest.approx(
        1.0
    )
    assert stage_c["signed_local_position_error_m"]["y"]["mean"] == pytest.approx(
        -0.5
    )
    speed = figure_12["stage_c_speed"]
    assert speed["samples"] == 2
    assert speed["signed_error_mps"]["minimum"] == pytest.approx(-2.0)
    assert speed["signed_error_mps"]["maximum"] == pytest.approx(1.0)
    assert speed["absolute_error_mps"]["mean"] == pytest.approx(1.5)

    assert report["classification"]["project_gate"] == {
        "metric_family": "PROJECT_GATE",
        "status": "NOT_EVALUATED",
        "passed": None,
        "reason": report["classification"]["project_gate"]["reason"],
    }
    paper = report["classification"]["paper_section_v"]
    assert paper["hard_pass_claimed"] is False
    assert paper["status"] == "DESCRIPTIVE_METRICS_REPORTED"
    assert (
        report["figure_11"]["forward_75_to_85_m"]["status"]
        == "NOT_OBSERVABLE"
    )


def test_uncovered_reference_is_not_observable_never_a_paper_pass() -> None:
    stamp_ns = 1_000_000_000
    compact = compact_sequences(
        [[stamp_ns, []]],
        [[stamp_ns, []]],
        [[stamp_ns, 10.0, 0.0, 0.0, 5.0]],
    )
    # Both brackets violate the independent 20 ms per-side ego gate.
    ego = [
        PoseSample(stamp_ns - 100_000_000, Pose2(0.0, 0.0, 0.0)),
        PoseSample(stamp_ns + 100_000_000, Pose2(0.0, 0.0, 0.0)),
    ]

    report = evaluator.evaluate_compact_sequences(compact, ego)

    assert report["scan_sets"]["S_ref"] == 0
    assert report["reference_coverage"]["status"] == "NOT_OBSERVABLE"
    assert report["classification"]["paper_section_v"]["status"] == (
        "NOT_OBSERVABLE"
    )
    assert report["classification"]["paper_section_v"]["hard_pass_claimed"] is False
    assert report["figure_12"]["status"] == "NOT_OBSERVABLE"
    assert all(
        value["status"] == "NOT_OBSERVABLE"
        and value["stage_b_detection_wilson_95"] == [None, None]
        and value["stage_c_tracking_wilson_95"] == [None, None]
        for value in report["figure_11"][
            "signed_longitudinal_x_bins_m"
        ].values()
    )
    assert "ego_side_gap" in report["reference_coverage"][
        "unresolved_by_reason"
    ]


def test_stage_b_local_error_uses_measurement_target_in_header_ego_frame() -> None:
    first_header_ns = 1_000_000_000
    first_measurement_ns = 900_000_000
    second_header_ns = 2_000_000_000
    second_measurement_ns = 1_900_000_000
    target_x = 10.0
    compact = compact_sequences(
        [
            [
                first_header_ns,
                [
                    detection(
                        first_header_ns,
                        measurement_ns=first_measurement_ns,
                        measurement_offset_s=-0.1,
                        map_x=target_x + 0.5,
                        map_y=0.0,
                        # Stage-B points are deskewed into header base_link:
                        # 10 - ego_header(0) + 1.248 = 11.248 m.
                        base_x=11.748,
                        base_y=0.0,
                    )
                ],
            ],
            [
                second_header_ns,
                [
                    detection(
                        second_header_ns,
                        measurement_ns=second_measurement_ns,
                        measurement_offset_s=-0.1,
                        map_x=target_x - 0.25,
                        map_y=0.0,
                        base_x=10.998,
                        base_y=0.0,
                    )
                ],
            ],
        ],
        [[first_header_ns, []], [second_header_ns, []]],
        [
            [first_measurement_ns, target_x, 0.0, 0.0, 4.0],
            [first_header_ns, target_x, 0.0, 0.0, 4.0],
            [second_measurement_ns, target_x, 0.0, 0.0, 4.0],
            [second_header_ns, target_x, 0.0, 0.0, 4.0],
        ],
    )
    ego = [
        PoseSample(first_measurement_ns, Pose2(2.0, 0.0, 0.0)),
        PoseSample(first_header_ns, Pose2(0.0, 0.0, 0.0)),
        # There is no ego bracket at the second measurement stamp.  That is
        # deliberate: base coordinates use the header ego frame.
        PoseSample(second_header_ns, Pose2(0.0, 0.0, 0.0)),
    ]

    report = evaluator.evaluate_compact_sequences(compact, ego)

    assert report["scan_sets"]["S_meas"] == 2
    advisory = report["figure_12"]["all_matched_advisory"][
        "stage_b_detection"
    ]
    assert advisory["map_samples"] == 2
    assert advisory["local_samples"] == 2
    assert advisory["signed_local_position_error_m"]["x"]["mean"] == (
        pytest.approx(0.125)
    )
    local_contract = report["reference_coverage"][
        "stage_b_local_reference"
    ]
    assert local_contract == {
        "coordinate_frame": "scan_end_header_base_link",
        "target_sample_time": "measurement_stamp",
        "ego_sample_time": "header_stamp",
        "matched_map_samples": 2,
        "matched_local_samples": 2,
    }


def test_compact_contract_rejects_non_confirmed_or_misaligned_stream() -> None:
    stamp_ns = 1_000_000_000
    raw_track = confirmed_track(
        epoch=0,
        track_id=1,
        map_x=0.0,
        map_y=0.0,
        speed=0.0,
    )
    raw_track[7] = 0
    compact = compact_sequences(
        [[stamp_ns, []]],
        [[stamp_ns, [raw_track]]],
        [[stamp_ns, 0.0, 0.0, 0.0, 0.0]],
    )

    with pytest.raises(evaluator.ContractError, match="non-confirmed"):
        evaluator.evaluate_compact_sequences(
            compact,
            [PoseSample(stamp_ns, Pose2(0.0, 0.0, 0.0))],
        )

    raw_track[7] = 1
    compact["stage_c_confirmed_frames"] = [[stamp_ns + 1, [raw_track]]]
    with pytest.raises(evaluator.ContractError, match="not identical"):
        evaluator.evaluate_compact_sequences(
            compact,
            [PoseSample(stamp_ns, Pose2(0.0, 0.0, 0.0))],
        )


def test_read_ego_odom_samples_reads_only_original_odom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stamp_ns = 2_000_000_003
    orientation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
    odometry = SimpleNamespace(
        header=SimpleNamespace(
            frame_id="map",
            stamp=SimpleNamespace(sec=2, nanosec=3),
        ),
        child_frame_id="cg",
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=3.0, y=-4.0),
                orientation=orientation,
            )
        ),
    )

    class Reader:
        def __init__(self) -> None:
            self.rows = [(evaluator.EGO_ODOM_TOPIC, odometry, stamp_ns)]
            self.filters: list[object] = []
            self.seeks: list[int] = []

        def set_filter(self, value: object) -> None:
            self.filters.append(value)

        def seek(self, value: int) -> None:
            self.seeks.append(value)

        def has_next(self) -> bool:
            return bool(self.rows)

        def read_next(self) -> tuple[str, object, int]:
            return self.rows.pop(0)

    reader = Reader()
    monkeypatch.setattr(
        evaluator,
        "_open_reader",
        lambda _: (
            reader,
            {evaluator.EGO_ODOM_TOPIC: "nav_msgs/msg/Odometry"},
            lambda serialized, _: serialized,
            lambda _: object,
        ),
    )
    monkeypatch.setattr(
        evaluator,
        "_ros_imports",
        lambda: (
            SimpleNamespace(
                StorageFilter=lambda **kwargs: SimpleNamespace(**kwargs)
            ),
            None,
            None,
        ),
    )

    samples = evaluator.read_ego_odom_samples(
        Path("raw.mcap"), stamp_ns, stamp_ns
    )

    assert samples == [PoseSample(stamp_ns, Pose2(3.0, -4.0, 0.0))]
    assert reader.filters[0].topics == [evaluator.EGO_ODOM_TOPIC]
    assert reader.seeks == [3]


def full_monitor_document(
    raw_bag: Path, compact: dict[str, object]
) -> dict[str, object]:
    stat = raw_bag.stat()
    files = [
        {
            "relative_path": raw_bag.name,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    ]
    inventory_sha256 = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    repository = {
        "path": str(ROOT),
        "head": "a" * 40,
        "worktree_clean": True,
    }
    return {
        "schema_version": 3,
        "artifact_kind": "lidar_detection_full_live_online_evidence",
        "completion_classification": "SOURCE_LIMITED_COMPLETE",
        "accepted_complete_online_evidence": True,
        "strict_complete_online_evidence": False,
        "source_limited_complete_online_evidence": True,
        "result_bag_created": False,
        "monitor_contract_errors": [],
        "compact_sequences": compact,
        "bindings": {
            "raw_bag_inventory_unchanged": True,
            "inputs": {
                "raw_bag": {
                    "path": str(raw_bag.resolve()),
                    "identity_scope": (
                        "resolved path plus recursive file size/mtime inventory"
                    ),
                    "file_count": 1,
                    "total_size_bytes": stat.st_size,
                    "inventory_sha256": inventory_sha256,
                    "files": files,
                }
            },
            "repository_start": dict(repository),
            "repository_end": dict(repository),
        },
    }


def test_evaluate_files_binds_monitor_raw_inventory_and_repository_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamp_ns = 1_000_000_000
    raw_bag = tmp_path / "raw.mcap"
    raw_bag.write_bytes(b"bound raw bag")
    compact = compact_sequences(
        [[stamp_ns, []]],
        [[stamp_ns, []]],
        [[stamp_ns, 10.0, 0.0, 0.0, 0.0]],
    )
    monitor_path = tmp_path / "monitor.json"
    monitor_path.write_text(
        json.dumps(full_monitor_document(raw_bag, compact)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        evaluator,
        "read_ego_odom_samples",
        lambda *_args, **_kwargs: [
            PoseSample(stamp_ns, Pose2(0.0, 0.0, 0.0))
        ],
    )

    report = evaluator.evaluate_files(monitor_path, raw_bag)

    binding = report["evidence_binding"]
    assert binding["raw_bag"]["path"] == str(raw_bag.resolve())
    assert binding["monitor_repository"]["head"] == "a" * 40
    assert binding["monitor_completion_classification"] == (
        "SOURCE_LIMITED_COMPLETE"
    )
    assert len(binding["full_monitor_json"]["sha256"]) == 64
    assert binding["evaluator"]["path"] == str(
        Path(evaluator.__file__).resolve()
    )
    assert len(binding["evaluator"]["sha256"]) == 64


def test_evaluate_files_rejects_wrong_raw_path_and_changed_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamp_ns = 1_000_000_000
    bound_raw = tmp_path / "bound.mcap"
    wrong_raw = tmp_path / "wrong.mcap"
    bound_raw.write_bytes(b"original")
    wrong_raw.write_bytes(b"original")
    compact = compact_sequences(
        [[stamp_ns, []]],
        [[stamp_ns, []]],
        [[stamp_ns, 0.0, 0.0, 0.0, 0.0]],
    )
    monitor_path = tmp_path / "monitor.json"
    monitor_path.write_text(
        json.dumps(full_monitor_document(bound_raw, compact)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        evaluator,
        "read_ego_odom_samples",
        lambda *_args, **_kwargs: [
            PoseSample(stamp_ns, Pose2(0.0, 0.0, 0.0))
        ],
    )

    with pytest.raises(evaluator.ContractError, match="resolved path differs"):
        evaluator.evaluate_files(monitor_path, wrong_raw)

    bound_raw.write_bytes(b"mutated identity")
    with pytest.raises(evaluator.ContractError, match="differs from current"):
        evaluator.evaluate_files(monitor_path, bound_raw)
