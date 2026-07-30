import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPTS = REPOSITORY / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "audit_laguna_scene_consistency",
    SCRIPTS / "audit_laguna_scene_consistency.py",
)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def target(x, y, uid=None):
    return AUDIT.OutputTarget(
        x_relative_m=x,
        y_relative_m=y,
        map_x_m=x,
        map_y_m=y,
        uid=uid,
    )


def reference(
    stamp,
    *,
    resolved=True,
    x=10.0,
    y=0.0,
    gate=1,
    matched=True,
    uid=None,
):
    return AUDIT.ReferenceFrame(
        stamp_ns=stamp,
        resolved=resolved,
        target_x_relative_m=x if resolved else None,
        target_y_relative_m=y if resolved else None,
        gate_target_count=gate if resolved else None,
        matched=matched if resolved else False,
        matched_distance_m=0.5 if matched and resolved else None,
        matched_uid=uid,
        evaluator_gate_target_count=gate if resolved else None,
        evaluator_matched=matched if resolved else None,
    )


def test_scene_audit_reports_counts_sides_continuity_and_open_world_policy():
    stamps = [
        1_000_000_000,
        1_100_000_000,
        1_200_000_000,
        5_000_000_000,
        5_100_000_000,
    ]
    frames = [
        AUDIT.SceneFrame(stamps[0], (target(10.0, 0.0),)),
        AUDIT.SceneFrame(
            stamps[1],
            (target(10.0, 0.0), target(15.0, 1.0), target(-12.0, 0.0)),
        ),
        AUDIT.SceneFrame(
            stamps[2], (target(-10.0, 0.0), target(-20.0, 1.0))
        ),
        AUDIT.SceneFrame(
            stamps[3],
            (
                target(8.0, 0.0, "0:1"),
                target(18.0, 0.0, "0:2"),
                target(-8.0, 0.0, "0:3"),
                target(-18.0, 0.0, "0:4"),
            ),
        ),
        AUDIT.SceneFrame(stamps[4], ()),
    ]
    references = [
        reference(stamps[0], uid="0:1"),
        reference(stamps[1], gate=2, uid="0:1"),
        reference(stamps[2], gate=0, matched=False),
        reference(stamps[3], uid="0:1"),
        reference(stamps[4], resolved=False, matched=False),
    ]

    report = AUDIT.audit_scene_consistency(
        AUDIT.STAGE_C, frames, references
    )

    assert report["target_count"]["histogram"] == {
        "0": 1,
        "1": 1,
        "2": 1,
        "3": 1,
        "4": 1,
    }
    assert report["target_count"]["frames_over_scene_prior"] == 2
    assert report["target_count"]["excess_instances_over_scene_prior"] == 3
    side = report["front_rear_scene_diagnostic"]
    assert side["frames_with_multiple_front_targets"] == 2
    assert side["frames_with_multiple_rear_targets"] == 2
    assert report["timing"]["segments"] == [
        {"first_ordinal": 0, "last_ordinal": 2, "frames": 3},
        {"first_ordinal": 3, "last_ordinal": 4, "frames": 2},
    ]
    id10 = report["id10_reference"]
    assert id10["frames_with_multiple_gate_hypotheses"] == 1
    assert id10["extra_gate_hypotheses"] == 1
    unresolved = report["open_world_unresolved"]
    assert unresolved["outside_id10_gate_instances"] == 6
    assert unresolved["semantic_false_positive_rate_available"] is False
    assert unresolved["cybertruck_ground_truth_available"] is False
    assert report["scope"]["online_target_cap_applied"] is False
    assert report["scope"]["algorithm_output_modified"] is False


def test_stage_b_normalizer_recomputes_five_metre_id10_family():
    detection = SimpleNamespace(
        x=10.5,
        y=0.0,
        map_x=110.5,
        map_y=200.0,
    )
    source = SimpleNamespace(
        stamp_ns=123,
        detections=(detection,),
    )
    evaluation = {
        "frames": [
            {
                "stamp_ns": 123,
                "detection_count": 1,
                "reference_resolved": True,
                "target": {"x_m": 10.0, "y_m": 0.0},
                "association": {
                    "matched": True,
                    "target_family_count": 1,
                },
            }
        ]
    }

    frames, references = AUDIT.normalize_stage_b_records(
        [source], evaluation
    )

    assert len(frames[0].targets) == 1
    assert references[0].gate_target_count == 1
    assert references[0].matched is True
    assert references[0].matched_distance_m == pytest.approx(0.5)


def test_stage_b_normalizer_fails_on_artifact_evaluator_count_difference():
    source = SimpleNamespace(stamp_ns=123, detections=())
    evaluation = {
        "frames": [
            {
                "stamp_ns": 123,
                "detection_count": 1,
                "reference_resolved": False,
            }
        ]
    }

    with pytest.raises(AUDIT.AuditError, match="detection count mismatch"):
        AUDIT.normalize_stage_b_records([source], evaluation)


def test_stage_c_normalizer_uses_raw_reference_only_for_offline_join():
    from evaluate_stage_a_opponent_proxy import Pose2, PoseSample

    stamp = 2_000_000_000
    capture = {
        "frames": [
            {
                "stamp_ns": stamp,
                "tracks": [
                    {
                        "map_x_m": 10.0,
                        "map_y_m": 0.0,
                        "track_uid": "0:1",
                    }
                ],
            }
        ]
    }
    evaluation = {
        "frames": [
            {
                "stamp_ns": stamp,
                "confirmed_tracks": 1,
                "S_track": True,
                "target_gate_track_count": 1,
                "matched_track_uid": "0:1",
                "matched_distance_m": 0.0,
            }
        ]
    }
    target_samples = [PoseSample(stamp, Pose2(10.0, 0.0, 0.0))]
    ego_samples = [PoseSample(stamp, Pose2(0.0, 0.0, 0.0))]

    frames, references = AUDIT.normalize_stage_c_records(
        capture, evaluation, target_samples, ego_samples
    )

    assert frames[0].targets[0].x_relative_m == pytest.approx(11.248)
    assert references[0].target_x_relative_m == pytest.approx(11.248)
    assert references[0].gate_target_count == 1
    assert references[0].matched is True
    report = AUDIT.audit_scene_consistency(
        AUDIT.STAGE_C, frames, references
    )
    assert report["id10_reference"][
        "artifact_evaluator_gate_count_mismatches"
    ] == 0
    assert report["id10_reference"][
        "artifact_evaluator_match_mismatches"
    ] == 0


def test_stage_c_cli_requires_original_reference_bag(tmp_path, capsys):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text("{}\n", encoding="utf-8")

    result = AUDIT.main(
        ["stage_c", str(artifact), str(evaluation)]
    )

    assert result == 1
    assert "--reference-bag is required for stage_c" in capsys.readouterr().err
