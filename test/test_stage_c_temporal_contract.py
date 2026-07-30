from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_stage_c_tracking as stage_c
from evaluate_stage_c_tracking import (
    LEGACY_STAGE_B_TEMPORAL_CONTRACT,
    SCAN_END_STAGE_B_TEMPORAL_CONTRACT,
    ContractError,
    stage_b_target_at_output_time,
    stage_b_temporal_contract_name,
    verify_scan_end_track_bag_binding,
)


def scan_end_contract() -> dict[str, object]:
    return {
        "temporal_contract": {
            "name": SCAN_END_STAGE_B_TEMPORAL_CONTRACT,
            "frame_header_reference": "scan_end",
            "stage_b_truth_time": "header_plus_per_detection_offset",
            "stage_b_base_frame_ego_time": "frame_header",
            "stage_c_truth_time": "frame_header_scan_end",
        }
    }


def test_legacy_report_retains_header_target_compatibility() -> None:
    report: dict[str, object] = {}
    assert (
        stage_b_temporal_contract_name(report)
        == LEGACY_STAGE_B_TEMPORAL_CONTRACT
    )
    target = {"map_x_m": 1.0, "map_y_m": 2.0}
    frame = {
        "stamp_ns": 100,
        "reference_resolved": True,
        "target": target,
    }
    assert (
        stage_b_target_at_output_time(
            frame, LEGACY_STAGE_B_TEMPORAL_CONTRACT
        )
        is target
    )


def test_scan_end_contract_requires_target_at_header() -> None:
    contract = stage_b_temporal_contract_name(scan_end_contract())
    target_at_header = {
        "stamp_ns": 100,
        "map_x_m": 1.0,
        "map_y_m": 2.0,
    }
    measurement_target = {
        "stamp_ns": 50,
        "map_x_m": -99.0,
        "map_y_m": -99.0,
    }
    frame = {
        "stamp_ns": 100,
        "reference_resolved": True,
        "target": dict(target_at_header),
        "target_at_header": target_at_header,
        "association": {
            "target_at_measurement": measurement_target,
        },
    }

    assert (
        stage_b_target_at_output_time(frame, contract)
        is target_at_header
    )

    missing = dict(frame)
    missing.pop("target_at_header")
    with pytest.raises(ContractError, match="target_at_header"):
        stage_b_target_at_output_time(missing, contract)

    wrong_stamp = dict(frame)
    wrong_stamp["target_at_header"] = {
        **target_at_header,
        "stamp_ns": 99,
    }
    with pytest.raises(ContractError, match="stamp differs"):
        stage_b_target_at_output_time(wrong_stamp, contract)

    wrong_alias = dict(frame)
    wrong_alias["target"] = measurement_target
    with pytest.raises(ContractError, match="alias differs"):
        stage_b_target_at_output_time(wrong_alias, contract)


def test_scan_end_contract_metadata_fails_closed() -> None:
    report = scan_end_contract()
    report["temporal_contract"]["stage_c_truth_time"] = "measurement_time"
    with pytest.raises(ContractError, match="fields differ"):
        stage_b_temporal_contract_name(report)


def test_scan_end_track_bag_is_bound_to_combined_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    combined = tmp_path / "combined"
    manifest = {"result_bag": {"path": str(combined.resolve())}}
    calls: list[tuple[Path, object]] = []

    def verified(path: Path, identity: object) -> dict[str, bool]:
        calls.append((path, identity))
        return {"matches_accepted_manifest": True}

    monkeypatch.setattr(stage_c, "verify_bag_identity", verified)
    result = verify_scan_end_track_bag_binding(
        combined,
        manifest,
        SCAN_END_STAGE_B_TEMPORAL_CONTRACT,
    )
    assert result == {"matches_accepted_manifest": True}
    assert calls == [(combined, manifest["result_bag"])]

    with pytest.raises(ContractError, match="differs"):
        verify_scan_end_track_bag_binding(
            tmp_path / "other",
            manifest,
            SCAN_END_STAGE_B_TEMPORAL_CONTRACT,
        )

    calls.clear()
    assert (
        verify_scan_end_track_bag_binding(
            tmp_path / "legacy",
            manifest,
            LEGACY_STAGE_B_TEMPORAL_CONTRACT,
        )
        is None
    )
    assert calls == []
