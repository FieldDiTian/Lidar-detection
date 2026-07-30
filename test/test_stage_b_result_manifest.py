from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_stage_b_result_manifest import (
    ALLOWED_AUXILIARY_TOPICS,
    EXPECTED_FRAMES_PER_WINDOW,
    EXPECTED_TOPICS,
    HEADERLESS_TOPICS,
    STAGE_C_AUXILIARY_TOPICS,
    canonical_result_binding,
    directory_identity,
    load_canonical_result_binding,
    semantic_contract,
)


def fixture_records(window_count=8):
    records = []
    stamps = []
    for window in range(window_count):
        base = 1_000_000_000_000 + window * 20_000_000_000
        stamps.extend(
            base + frame * 100_000_000
            for frame in range(EXPECTED_FRAMES_PER_WINDOW)
        )
    for topic in EXPECTED_TOPICS:
        for stamp in stamps:
            records.append(
                (topic, None if topic in HEADERLESS_TOPICS else stamp)
            )
    return records, dict(EXPECTED_TOPICS), stamps


def digest(stamps):
    return hashlib.sha256(
        "".join(f"{stamp}\n" for stamp in stamps).encode()
    ).hexdigest()


def fixture_manifest(result_bag: Path):
    records, types, stamps = fixture_records()
    contract = semantic_contract(records, types)
    aggregate = "a" * 64
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_canonical_result_manifest",
        "result_bag": {
            "path": str(result_bag.resolve()),
            "aggregate_sha256": aggregate,
        },
        "semantic_contract": contract,
        "result_binding": {
            "aggregate_sha256": aggregate,
            "semantic_stamp_sha256": digest(stamps),
        },
        "accepted": True,
        "failures": [],
    }, stamps


def test_semantic_contract_binds_nine_topics_and_eight_windows() -> None:
    records, types, stamps = fixture_records()
    report = semantic_contract(records, types)

    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["frame_count"] == 960
    assert len(report["windows"]) == 8
    assert {
        window["frame_count"] for window in report["windows"]
    } == {120}
    assert report["semantic_stamp_sha256"] == digest(stamps)
    assert set(report["topic_semantic_stamp_sha256"].values()) == {
        digest(stamps)
    }
    assert "ordinal" in report["headerless_association"]


def test_semantic_contract_supports_explicit_five_window_validation_layout():
    records, types, stamps = fixture_records(window_count=5)
    report = semantic_contract(
        records,
        types,
        expected_frames=600,
        expected_windows=5,
        expected_frames_per_window=120,
    )

    assert report["accepted"] is True
    assert report["expected_frame_count"] == 600
    assert report["expected_window_count"] == 5
    assert report["expected_frames_per_window"] == 120
    assert report["frame_count"] == 600
    assert len(report["windows"]) == 5
    assert report["semantic_stamp_sha256"] == digest(stamps)


def test_semantic_contract_rejects_inconsistent_expected_layout():
    records, types, _ = fixture_records(window_count=5)
    with pytest.raises(ValueError, match="must equal"):
        semantic_contract(
            records,
            types,
            expected_frames=600,
            expected_windows=4,
            expected_frames_per_window=120,
        )


def test_semantic_contract_rejects_one_shifted_stamped_topic() -> None:
    records, types, _ = fixture_records()
    topic = "/lidar_detection/vehicle_detections"
    index = next(
        index
        for index, item in enumerate(records)
        if item[0] == topic
    )
    records[index] = (topic, records[index][1] + 1)

    report = semantic_contract(records, types)

    assert report["accepted"] is False
    assert any(topic in failure for failure in report["failures"])


def test_semantic_contract_rejects_headerless_count_mismatch() -> None:
    records, types, _ = fixture_records()
    topic = "/lidar_detection/segmentation_latency_ms"
    records.remove(next(item for item in records if item[0] == topic))

    report = semantic_contract(records, types)

    assert report["accepted"] is False
    assert report["topic_counts"][topic] == 959
    assert report["topic_semantic_stamp_sha256"][topic] is None


def test_semantic_contract_rejects_unexpected_detection_topic() -> None:
    records, types, _ = fixture_records()
    types["/lidar_detection/unreviewed_output"] = "std_msgs/msg/String"

    report = semantic_contract(records, types)

    assert report["accepted"] is False
    assert any("unexpected" in failure for failure in report["failures"])


def test_semantic_contract_allows_known_decimated_visualization_topics():
    records, types, _ = fixture_records()
    types.update(ALLOWED_AUXILIARY_TOPICS)

    report = semantic_contract(records, types)

    assert report["accepted"] is True
    assert report["observed_auxiliary_topics"] == (
        ALLOWED_AUXILIARY_TOPICS
    )


def test_semantic_contract_allows_only_reviewed_combined_stage_c_topics():
    records, types, _ = fixture_records()
    types.update(STAGE_C_AUXILIARY_TOPICS)

    report = semantic_contract(records, types)

    assert report["accepted"] is True
    assert set(report["observed_auxiliary_topics"]) == set(
        STAGE_C_AUXILIARY_TOPICS
    )

    wrong_types = dict(types)
    wrong_types["/lidar_detection/tracked_vehicles"] = (
        "geometry_msgs/msg/PoseArray"
    )
    rejected = semantic_contract(records, wrong_types)
    assert rejected["accepted"] is False
    assert any(
        "/lidar_detection/tracked_vehicles" in failure
        and "expected auxiliary type" in failure
        for failure in rejected["failures"]
    )


def test_directory_identity_is_relative_and_content_addressed(
    tmp_path: Path,
) -> None:
    (tmp_path / "metadata.yaml").write_text("metadata\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "result.mcap").write_bytes(b"bag")

    first = directory_identity(tmp_path)
    second = directory_identity(tmp_path)
    (tmp_path / "nested" / "result.mcap").write_bytes(b"baG")
    changed = directory_identity(tmp_path)

    assert first == second
    assert [item["relative_path"] for item in first["files"]] == [
        "metadata.yaml",
        "nested/result.mcap",
    ]
    assert first["aggregate_sha256"] != changed["aggregate_sha256"]


def test_canonical_binding_closes_bag_stamps_and_upstream(
    tmp_path: Path,
) -> None:
    result_bag = tmp_path / "result"
    manifest, stamps = fixture_manifest(result_bag)
    expected = dict(manifest["result_binding"])
    upstream = {"result_binding": dict(expected)}

    binding = canonical_result_binding(
        manifest,
        result_bag=result_bag,
        semantic_stamps=stamps,
        upstream_reports=(("evaluation", upstream),),
    )

    assert binding == expected
    assert binding is not manifest["result_binding"]


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda manifest: manifest["result_binding"].update(
                aggregate_sha256="b" * 64
            ),
            "aggregate differs",
        ),
        (
            lambda manifest: manifest["semantic_contract"].update(
                accepted=False
            ),
            "semantic contract is not accepted",
        ),
        (
            lambda manifest: manifest.update(accepted=False),
            "manifest is not accepted",
        ),
    ],
)
def test_canonical_binding_rejects_invalid_manifest(
    tmp_path: Path,
    mutation,
    match: str,
) -> None:
    manifest, _ = fixture_manifest(tmp_path / "result")
    mutation(manifest)

    with pytest.raises(ValueError, match=match):
        canonical_result_binding(manifest)


def test_canonical_binding_rejects_cross_result_inputs(
    tmp_path: Path,
) -> None:
    result_bag = tmp_path / "result"
    manifest, stamps = fixture_manifest(result_bag)

    with pytest.raises(ValueError, match="result bag differs"):
        canonical_result_binding(
            manifest,
            result_bag=tmp_path / "other",
        )
    with pytest.raises(ValueError, match="semantic stamps differ"):
        canonical_result_binding(
            manifest,
            semantic_stamps=[*stamps[:-1], stamps[-1] + 1],
        )
    with pytest.raises(ValueError, match="evaluation has no"):
        canonical_result_binding(
            manifest,
            upstream_reports=(("evaluation", {}),),
        )


def test_load_canonical_result_binding_reads_json(
    tmp_path: Path,
) -> None:
    result_bag = tmp_path / "result"
    manifest, stamps = fixture_manifest(result_bag)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    assert load_canonical_result_binding(
        manifest_path,
        result_bag=result_bag,
        semantic_stamps=stamps,
    ) == manifest["result_binding"]
