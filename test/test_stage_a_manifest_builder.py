from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_stage_a_acceptance_manifest as builder  # noqa: E402


def _write_evidence_prefix(tmp_path: Path, name: str) -> Path:
    prefix = tmp_path / name
    prefix.mkdir()
    for suffix in (
        "_assumptions.json",
        "_capture.json",
        "_summary.json",
        "_normal_primary.json",
        "_opponent.json",
        *(
            f"_normal_sensitivity_{variant}.json"
            for variant in builder.SENSITIVITY_VARIANTS
        ),
    ):
        Path(str(prefix) + suffix).write_text("{}\n", encoding="utf-8")
    return prefix


def test_manifest_builder_binds_exact_dual_dataset_cohort(tmp_path: Path):
    run2_prefix = _write_evidence_prefix(tmp_path, "run2")
    run1_prefix = _write_evidence_prefix(tmp_path, "run1")
    run2_raw = tmp_path / "run2-raw.mcap"
    run1_raw = tmp_path / "run1-raw.mcap"
    run2_raw.write_bytes(b"run2")
    run1_raw.write_bytes(b"run1")
    run2_decoded = tmp_path / "run2-decoded"
    run1_decoded = tmp_path / "run1-decoded"
    run2_decoded.mkdir()
    run1_decoded.mkdir()
    ground_audit = tmp_path / "ground.json"
    ground_audit.write_text("{}\n", encoding="utf-8")
    arguments = argparse.Namespace(
        run2_prefix=run2_prefix,
        run2_raw_bag=run2_raw,
        run2_decoded_bag=run2_decoded,
        run1_prefix=run1_prefix,
        run1_raw_bag=run1_raw,
        run1_decoded_bag=run1_decoded,
        ground_pair_audit=ground_audit,
        ground_pair_dataset_id="laguna_jul26_run1",
        canonical_config=ROOT / "config" / "laguna_segmentation.yaml",
    )

    manifest = builder.build_manifest(
        arguments,
        bag_hasher=lambda path: hashlib.sha256(
            str(path.resolve()).encode("utf-8")
        ).hexdigest(),
    )

    assert manifest["cohort"]["replay_frames_per_dataset"] == 600
    assert manifest["ngrir_observed_recovery"] == {
        "enabled": True,
        "max_range_delta_m": 5.0,
        "max_same_label_3d_distance_m": 1.0,
    }
    assert manifest["vertical_ground_cleanup"] == {
        "enabled": True,
        "minimum_vertical_span_m": 0.03,
        "maximum_ground_height_m": 0.40,
        "minimum_elevated_cluster_points": 3,
    }
    assert manifest["schema_version"] == 3
    assert manifest["shared_evidence"]["ground_pair_dataset_id"] == (
        "laguna_jul26_run1"
    )
    assert [entry["dataset_id"] for entry in manifest["datasets"]] == [
        "laguna_jul26_run2",
        "laguna_jul26_run1",
    ]
    assert [
        Path(reference["path"])
        .name.removeprefix("run2_sensitivity_")
        .removeprefix("run2_normal_sensitivity_")
        .removesuffix(".json")
        for reference in manifest["datasets"][0]["normal_sensitivity"]
    ] == list(builder.SENSITIVITY_VARIANTS)
    assert "acceptance_manifest_builder" in manifest["tooling"]
