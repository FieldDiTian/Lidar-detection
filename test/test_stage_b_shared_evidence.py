import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))

import generate_stage_b_shared_evidence as generator  # noqa: E402

from generate_stage_b_shared_evidence import (  # noqa: E402
    _audit_external_sources_without_legacy_dataset,
    _pcd_point_count,
    _rosbag_directory_identity,
    _write_new_json,
    acceptance,
)


def test_rosbag_directory_identity_hashes_metadata_and_all_mcaps(
    tmp_path: Path,
) -> None:
    (tmp_path / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
    (tmp_path / "part_0.mcap").write_bytes(b"first")
    (tmp_path / "part_1.mcap").write_bytes(b"second")

    identity = _rosbag_directory_identity(tmp_path)

    assert identity["path"] == str(tmp_path.resolve())
    assert identity["primary_mcap_count"] == 2
    assert len(identity["primary_mcap_sha256"]) == 2
    assert [item["path"] for item in identity["files"]] == [
        "metadata.yaml",
        "part_0.mcap",
        "part_1.mcap",
    ]


def test_rosbag_directory_identity_rejects_incomplete_or_ambiguous_bag(
    tmp_path: Path,
) -> None:
    (tmp_path / "metadata.yaml").write_text("metadata\n")
    with pytest.raises(ValueError, match="must contain"):
        _rosbag_directory_identity(tmp_path)
    (tmp_path / "part.mcap").write_bytes(b"mcap")
    (tmp_path / "untracked.bin").write_bytes(b"surprise")
    with pytest.raises(ValueError, match="unexpected"):
        _rosbag_directory_identity(tmp_path)


def test_pcd_point_count_stops_at_binary_payload(tmp_path: Path) -> None:
    pcd = tmp_path / "map.pcd"
    pcd.write_bytes(b"# PCD\nPOINTS 42\nDATA binary\n\xff\x00")
    assert _pcd_point_count(pcd) == 42


def test_writer_refuses_to_overwrite_evidence(tmp_path: Path) -> None:
    output = tmp_path / "evidence.json"
    _write_new_json(output, {"accepted": True})
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _write_new_json(output, {"accepted": False})


def test_source_audit_temporarily_excludes_and_restores_legacy_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = acceptance.EXTERNAL_PROVENANCE_CONTRACT["data_artifacts"]

    def fake_audit():
        assert acceptance.EXTERNAL_PROVENANCE_CONTRACT["data_artifacts"] == {}
        return {"verification": {}, "all_verified": True}

    monkeypatch.setattr(acceptance, "audit_external_provenance", fake_audit)
    assert _audit_external_sources_without_legacy_dataset()["all_verified"]
    assert acceptance.EXTERNAL_PROVENANCE_CONTRACT["data_artifacts"] is original


def test_cli_requires_at_least_one_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="provide --external-output"):
        generator.main(["--repository", str(tmp_path)])


def test_tested_source_only_never_audits_external_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "tested-source.json"

    def fail_external(**_kwargs):
        raise AssertionError("external data must not be read")

    monkeypatch.setattr(
        generator, "build_current_external_provenance", fail_external
    )
    monkeypatch.setattr(
        generator,
        "audit_tested_source",
        lambda repository: {
            "accepted": True,
            "repository": str(repository),
        },
    )

    assert generator.main(
        [
            "--repository",
            str(tmp_path),
            "--tested-source-output",
            str(output),
        ]
    ) == 0
    assert output.is_file()
    assert json.loads(output.read_text(encoding="utf-8"))["accepted"] is True


def test_external_only_never_audits_tested_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "external.json"

    monkeypatch.setattr(
        generator,
        "build_current_external_provenance",
        lambda **_kwargs: {"accepted": True},
    )

    def fail_tested_source(_repository):
        raise AssertionError("tested source must not be audited")

    monkeypatch.setattr(generator, "audit_tested_source", fail_tested_source)

    assert generator.main(["--external-output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "accepted": True
    }


def test_dual_output_preserves_both_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    external_output = tmp_path / "external.json"
    tested_output = tmp_path / "tested.json"
    calls = []

    def external(**_kwargs):
        calls.append("external")
        return {"accepted": True}

    def tested(_repository):
        calls.append("tested")
        return {"accepted": True}

    monkeypatch.setattr(
        generator, "build_current_external_provenance", external
    )
    monkeypatch.setattr(generator, "audit_tested_source", tested)

    assert generator.main(
        [
            "--repository",
            str(tmp_path),
            "--external-output",
            str(external_output),
            "--tested-source-output",
            str(tested_output),
        ]
    ) == 0
    assert calls == ["external", "tested"]
    assert external_output.is_file()
    assert tested_output.is_file()
