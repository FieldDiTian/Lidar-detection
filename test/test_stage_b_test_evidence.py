from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_stage_b_test_evidence import REAL_MAP_TEST, assess, main


def write_junit(
    path: Path,
    cases: list[tuple[str, str]],
    *,
    declared_tests: int | None = None,
    disabled: int = 0,
    skip_message: str = "set LIDAR_DETECTION_REAL_MAP",
    skip_messages: dict[str, str] | None = None,
) -> None:
    failures = sum(status == "failed" for _, status in cases)
    errors = sum(status == "error" for _, status in cases)
    skipped = sum(status == "skipped" for _, status in cases)
    tests = len(cases) if declared_tests is None else declared_tests
    rows = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<testsuites tests="{tests}" failures="{failures}" '
            f'errors="{errors}" skipped="{skipped}" '
            f'disabled="{disabled}">'
        ),
        (
            f'<testsuite name="fixture" tests="{tests}" '
            f'failures="{failures}" errors="{errors}" '
            f'skipped="{skipped}" disabled="{disabled}">'
        ),
    ]
    for fully_qualified_name, status in cases:
        classname, name = fully_qualified_name.rsplit(".", 1)
        if status == "passed":
            rows.append(
                f'<testcase classname="{classname}" name="{name}" '
                'status="run" result="completed" />'
            )
        elif status == "skipped":
            case_skip_message = (
                skip_messages.get(fully_qualified_name, skip_message)
                if skip_messages is not None
                else skip_message
            )
            rows.append(
                f'<testcase classname="{classname}" name="{name}" '
                'status="run" result="skipped">'
                f'<skipped message="{case_skip_message}" />'
                "</testcase>"
            )
        else:
            element_name = "failure" if status == "failed" else status
            rows.append(
                f'<testcase classname="{classname}" name="{name}" '
                'status="run" result="completed">'
                f"<{element_name}>fixture</{element_name}>"
                "</testcase>"
            )
    rows.extend(("</testsuite>", "</testsuites>"))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def set_mtime(path: Path, stamp: datetime) -> None:
    os.utime(path, (stamp.timestamp(), stamp.timestamp()))


def fixture(tmp_path: Path) -> dict:
    now = datetime.now(timezone.utc)
    source_time = now - timedelta(minutes=10)
    build_start = now - timedelta(minutes=8)
    build_artifact_time = now - timedelta(minutes=7)
    build_completion = now - timedelta(minutes=6)
    default_start = now - timedelta(minutes=5)
    default_result_time = now - timedelta(minutes=4)
    opt_in_start = now - timedelta(minutes=3)
    opt_in_result_time = now - timedelta(minutes=2)

    source_paths = [
        tmp_path / "CMakeLists.txt",
        tmp_path / "src" / "vehicle_pose_estimator.cpp",
    ]
    source_paths[1].parent.mkdir()
    source_paths[0].write_text("project(fixture)\n", encoding="utf-8")
    source_paths[1].write_text("// fixture\n", encoding="utf-8")
    for path in source_paths:
        set_mtime(path, source_time)

    junit_dir = tmp_path / "default"
    junit_dir.mkdir()
    ordinary = junit_dir / "test_ordinary.xunit.xml"
    default_map = junit_dir / "test_map_surface_index.gtest.xml"
    write_junit(
        ordinary,
        [("lidar_detection.Fixture.Passes", "passed")],
    )
    write_junit(default_map, [(REAL_MAP_TEST, "skipped")])
    set_mtime(ordinary, default_result_time)
    set_mtime(default_map, default_result_time)

    map_test_binary = tmp_path / "test_map_surface_index"
    map_test_binary.write_bytes(b"map-test-binary")
    set_mtime(map_test_binary, build_artifact_time)
    ctest_file = tmp_path / "CTestTestfile.cmake"
    ctest_file.write_text(
        "\n".join(
            (
                (
                    'add_test(test_ordinary "/usr/bin/python3" '
                    f'"{ordinary}")'
                ),
                (
                    'add_test(test_map_surface_index "/usr/bin/python3" '
                    f'"{default_map}" "--command" "{map_test_binary}" '
                    f'"--gtest_output=xml:{default_map}")'
                ),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    set_mtime(ctest_file, build_artifact_time)

    opt_in_junit = tmp_path / "real_map_opt_in.gtest.xml"
    write_junit(opt_in_junit, [(REAL_MAP_TEST, "passed")])
    set_mtime(opt_in_junit, opt_in_result_time)
    map_path = tmp_path / "laguna26_master_consistent.pcd"
    map_path.write_bytes(b"fixed-map-fixture")
    expected_map_sha256 = hashlib.sha256(map_path.read_bytes()).hexdigest()

    install_prefix = tmp_path / "install" / "lidar_detection"
    binary_paths = [
        tmp_path / "segmentation_node",
        tmp_path / "vehicle_detection_node",
        install_prefix / "lib/lidar_detection/segmentation_node",
        install_prefix / "lib/lidar_detection/vehicle_detection_node",
    ]
    for path in binary_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"binary:{path.name}".encode())
        set_mtime(path, build_artifact_time)

    manifest_files = []
    for path in source_paths:
        manifest_files.append(
            {
                "path": str(path.relative_to(tmp_path)),
                "size_bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest_payload = "".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}\n"
        for item in sorted(manifest_files, key=lambda value: value["path"])
    ).encode()
    tested_source_manifest = tmp_path / "tested_source.json"
    tested_source_manifest.write_text(
        json.dumps(
            {
                "files": manifest_files,
                "manifest_sha256": hashlib.sha256(
                    manifest_payload
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    return {
        "ctest_file": ctest_file,
        "junit_dir": junit_dir,
        "opt_in_junit": opt_in_junit,
        "tested_source_manifest": tested_source_manifest,
        "repository_root": tmp_path,
        "install_prefix": install_prefix,
        "build_start": build_start,
        "build_completion": build_completion,
        "default_run_start": default_start,
        "opt_in_run_start": opt_in_start,
        "build_command": (
            "colcon build --packages-select lidar_detection "
            "--cmake-clean-first"
        ),
        "default_command": "colcon test --packages-select lidar_detection",
        "opt_in_command": (
            f"LIDAR_DETECTION_REAL_MAP={map_path} "
            "test_map_surface_index "
            "--gtest_filter=*OptInExactLagunaMasterRuntimeAudit"
        ),
        "map_path": map_path,
        "expected_map_sha256": expected_map_sha256,
    }


def add_default_suite(
    arguments: dict,
    suite_name: str,
    cases: list[tuple[str, str]],
    *,
    skip_message: str = "set LIDAR_DETECTION_REAL_MAP",
    skip_messages: dict[str, str] | None = None,
) -> Path:
    junit = arguments["junit_dir"] / f"{suite_name}.xunit.xml"
    write_junit(
        junit,
        cases,
        skip_message=skip_message,
        skip_messages=skip_messages,
    )
    set_mtime(junit, datetime.now(timezone.utc) - timedelta(minutes=4))
    ctest_mtime_ns = arguments["ctest_file"].stat().st_mtime_ns
    with arguments["ctest_file"].open("a", encoding="utf-8") as stream:
        stream.write(
            f'add_test({suite_name} "/usr/bin/python3" '
            f'"{junit}" "--junit-xml={junit}")\n'
        )
    os.utime(
        arguments["ctest_file"],
        ns=(ctest_mtime_ns, ctest_mtime_ns),
    )
    return junit


def test_accepts_exact_full_suite_and_dedicated_real_map_pass(
    tmp_path: Path,
) -> None:
    report = assess(**fixture(tmp_path))

    assert report["accepted"] is True
    assert report["failures"] == []
    assert report["counts"]["default"] == {
        "registered_suites": 2,
        "result_files": 2,
        "tests": 2,
        "passed": 1,
        "failures": 0,
        "errors": 0,
        "skipped": 1,
        "disabled": 0,
    }
    assert report["counts"]["opt_in"]["passed"] == 1
    assert report["real_map_opt_in"]["default_status"] == "skipped"
    assert report["real_map_opt_in"]["dedicated_status"] == "passed"
    assert report["tested_source"]["files_verified"] is True
    assert report["tested_source"]["file_count"] == 2
    assert report["build_evidence"]["compiled_gtest_binary_count"] == 1
    assert report["build_evidence"]["all_binaries_exist"] is True
    assert (
        report["build_evidence"]["all_binaries_fresh_vs_source"] is True
    )


def test_fails_closed_for_missing_and_unexpected_default_results(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    (arguments["junit_dir"] / "test_ordinary.xunit.xml").unlink()
    unexpected = (
        arguments["junit_dir"] / "stale_removed_suite.xunit.xml"
    )
    write_junit(
        unexpected,
        [("lidar_detection.Stale.Passes", "passed")],
    )

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "missing_default_result:test_ordinary" in report["failures"]
    assert (
        "unexpected_default_result:stale_removed_suite.xunit.xml"
        in report["failures"]
    )


def test_fails_closed_for_any_failure_or_additional_skip(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    ordinary = arguments["junit_dir"] / "test_ordinary.xunit.xml"
    write_junit(
        ordinary,
        [
            ("lidar_detection.Fixture.Fails", "failed"),
            ("lidar_detection.Fixture.AlsoSkipped", "skipped"),
        ],
    )

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "default_failures_nonzero" in report["failures"]
    assert "default_unexpected_skip_set_nonempty" in report["failures"]


def test_allows_mixed_pass_and_exact_optional_stage_c_case_skips(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    runner_prefix = "lidar_detection.test.test_stage_c_runner."
    evaluator_prefix = "lidar_detection.test.test_stage_c_evaluator."
    runner_recorded = (
        "optional recorded Stage-B replay artifacts are absent; "
        "provenance/contract tests remain covered by self-contained fixtures"
    )
    evaluator_recorded = (
        "optional recorded Stage-B evaluator artifacts are absent; "
        "recorded-data regression tests are opt-in"
    )
    runner_frozen = runner_prefix + "test_frozen_stage_b_contract_is_exact"
    runner_safe = (
        runner_prefix
        + "test_safe_sealed_stage_b_contract_is_formal_and_exact"
    )
    runner_development = (
        runner_prefix
        + "test_allowlisted_development_contracts_are_exact_and_never_formal"
        + "[development-formal8-v2]"
    )
    evaluator_recorded_case = (
        evaluator_prefix
        + "test_ideal_real_capture_passes_engineering_but_carries_shortfall"
    )
    evaluator_development = (
        evaluator_prefix
        + "test_development_evaluation_is_marked_and_never_formally_accepted"
        + "[development-fresh5-v3]"
    )
    evaluator_development_cli = (
        evaluator_prefix
        + "test_development_cli_emits_only_development_evidence"
        + "[development-formal8-v2]"
    )
    motion_optional = (
        "lidar_detection.test.test_stage_c_motion_guard_acceptance."
        "test_optional_live_artifacts_match_every_bound_hash_and_metric"
    )
    add_default_suite(
        arguments,
        "test_stage_c_runner",
        [
            (runner_prefix + "test_profiles_explicitly_bind_their_temporal_wire", "passed"),
            (runner_frozen, "skipped"),
            (runner_safe, "skipped"),
            (runner_development, "skipped"),
        ],
        skip_messages={
            runner_frozen: runner_recorded,
            runner_safe: "optional safe-sealed Stage-B artifacts are absent",
            runner_development: (
                "optional development-formal8-v2 Stage-B artifacts are absent"
            ),
        },
    )
    add_default_suite(
        arguments,
        "test_stage_c_evaluator",
        [
            (
                evaluator_prefix
                + "test_direct_speed_alignment_is_linear_and_never_extrapolates",
                "passed",
            ),
            (evaluator_recorded_case, "skipped"),
            (evaluator_development, "skipped"),
            (evaluator_development_cli, "skipped"),
        ],
        skip_messages={
            evaluator_recorded_case: evaluator_recorded,
            evaluator_development: (
                "optional development-fresh5-v3 evaluator artifact is absent"
            ),
            evaluator_development_cli: (
                "optional development-formal8-v2 evaluator artifacts are absent"
            ),
        },
    )
    add_default_suite(
        arguments,
        "test_stage_c_motion_guard_acceptance",
        [
            (
                "lidar_detection.test.test_stage_c_motion_guard_acceptance."
                "test_self_contained_contract",
                "passed",
            ),
            (motion_optional, "skipped"),
        ],
        skip_messages={
            motion_optional: "optional ignored live replay artifacts are absent"
        },
    )

    report = assess(**arguments)

    assert report["accepted"] is True
    default_suite = report["default_suite"]
    assert default_suite["stage_b_skip_contract_passed"] is True
    assert default_suite["unexpected_skipped_test_names"] == []
    assert default_suite["invalid_stage_c_optional_skip_suites"] == []
    assert set(
        default_suite["allowed_out_of_scope_stage_c_optional_skips"]
    ) == {
        runner_frozen,
        runner_safe,
        runner_development,
        evaluator_recorded_case,
        evaluator_development,
        evaluator_development_cli,
        motion_optional,
    }
    assert default_suite["only_expected_real_map_skip"] is False


@pytest.mark.parametrize(
    ("suite_name", "case_name", "skip_reason"),
    (
        (
            "test_stage_c_runner",
            "lidar_detection.test.test_stage_c_runner.test_unknown_case",
            (
                "optional recorded Stage-B replay artifacts are absent; "
                "provenance/contract tests remain covered by self-contained "
                "fixtures"
            ),
        ),
        (
            "test_stage_c_runner",
            (
                "lidar_detection.test.test_stage_c_runner."
                "test_frozen_stage_b_contract_is_exact"
            ),
            "temporary skip",
        ),
        (
            "test_unknown_stage_c_suite",
            "lidar_detection.test.test_unknown_stage_c_suite.test_optional",
            "optional recorded Stage-B replay artifacts are absent",
        ),
    ),
)
def test_rejects_unknown_optional_case_reason_or_suite(
    tmp_path: Path,
    suite_name: str,
    case_name: str,
    skip_reason: str,
) -> None:
    arguments = fixture(tmp_path)
    add_default_suite(
        arguments,
        suite_name,
        [
            (
                f"lidar_detection.test.{suite_name}.test_nonoptional_pass",
                "passed",
            ),
            (case_name, "skipped"),
        ],
        skip_message=skip_reason,
    )

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "default_unexpected_skip_set_nonempty" in report["failures"]
    assert case_name in report["default_suite"][
        "unexpected_skipped_test_names"
    ]


def test_rejects_entire_optional_suite_hidden_behind_legal_skips(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    prefix = "lidar_detection.test.test_stage_c_runner."
    frozen = prefix + "test_frozen_stage_b_contract_is_exact"
    safe = prefix + "test_safe_sealed_stage_b_contract_is_formal_and_exact"
    add_default_suite(
        arguments,
        "test_stage_c_runner",
        [(frozen, "skipped"), (safe, "skipped")],
        skip_messages={
            frozen: (
                "optional recorded Stage-B replay artifacts are absent; "
                "provenance/contract tests remain covered by self-contained "
                "fixtures"
            ),
            safe: "optional safe-sealed Stage-B artifacts are absent",
        },
    )

    report = assess(**arguments)

    assert report["accepted"] is False
    assert (
        "default_stage_c_optional_skip_suite_contract_mismatch"
        in report["failures"]
    )
    assert report["default_suite"][
        "invalid_stage_c_optional_skip_suites"
    ] == ["test_stage_c_runner"]


def test_fails_closed_for_declared_count_mismatch_and_disabled_test(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    ordinary = arguments["junit_dir"] / "test_ordinary.xunit.xml"
    write_junit(
        ordinary,
        [("lidar_detection.Fixture.Passes", "passed")],
        declared_tests=2,
        disabled=1,
    )

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "default_declared_count_mismatch:test_ordinary" in report[
        "failures"
    ]
    assert "default_disabled_nonzero" in report["failures"]


def test_fails_closed_for_zero_test_junit_result(tmp_path: Path) -> None:
    arguments = fixture(tmp_path)
    ordinary = arguments["junit_dir"] / "test_ordinary.xunit.xml"
    write_junit(ordinary, [])

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "default_empty_result:test_ordinary" in report["failures"]


def test_fails_closed_when_default_result_predates_claimed_run(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    arguments["default_run_start"] = datetime.now(
        timezone.utc
    ) + timedelta(seconds=1)

    report = assess(**arguments)

    assert report["accepted"] is False
    assert any(
        failure.startswith("stale_default_result:")
        for failure in report["failures"]
    )


def test_fails_closed_when_opt_in_is_not_one_fresh_exact_pass(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    write_junit(
        arguments["opt_in_junit"],
        [
            (REAL_MAP_TEST, "skipped"),
            ("lidar_detection.Other.Unrelated", "passed"),
        ],
    )
    arguments["opt_in_run_start"] = datetime.now(
        timezone.utc
    ) + timedelta(seconds=1)

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "stale_opt_in_result" in report["failures"]
    assert "opt_in_test_set_not_exact" in report["failures"]
    assert "opt_in_skipped_nonzero" in report["failures"]
    assert "opt_in_real_map_test_not_passed" in report["failures"]
    assert "opt_in_real_map_test_not_completed" in report["failures"]


def test_fails_closed_for_wrong_map_or_command_binding(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    arguments["expected_map_sha256"] = "0" * 64
    arguments["opt_in_command"] = "test_map_surface_index"

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "fixed_map_sha256_mismatch" in report["failures"]
    assert "opt_in_command_missing_map_environment" in report["failures"]
    assert "opt_in_command_missing_fixed_map_path" in report["failures"]
    assert "opt_in_command_missing_exact_filter" in report["failures"]


def test_rejects_manifest_when_a_scoped_source_changes(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    (tmp_path / "src" / "vehicle_pose_estimator.cpp").write_text(
        "// changed after manifest\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="tested-source (size|mtime|SHA-256)"):
        assess(**arguments)


@pytest.mark.parametrize("invalid_mtime_ns", (None, True, -1, "123"))
def test_rejects_manifest_without_integer_mtime_contract(
    tmp_path: Path, invalid_mtime_ns: object
) -> None:
    arguments = fixture(tmp_path)
    manifest_path = arguments["tested_source_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["mtime_ns"] = invalid_mtime_ns
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        ValueError, match="tested-source mtime_ns is invalid"
    ):
        assess(**arguments)


def test_fails_closed_for_stale_ctest_and_binary(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    old = datetime.fromtimestamp(
        (tmp_path / "CMakeLists.txt").stat().st_mtime, timezone.utc
    ) - timedelta(seconds=1)
    set_mtime(arguments["ctest_file"], old)
    set_mtime(tmp_path / "test_map_surface_index", old)

    report = assess(**arguments)

    assert report["accepted"] is False
    assert "ctest_manifest_older_than_tested_source" in report["failures"]
    assert "ctest_manifest_predates_build_start" in report["failures"]
    assert any(
        failure.startswith("tested_binary_older_than_source:")
        for failure in report["failures"]
    )


def test_main_cli_path_writes_machine_readable_report(
    tmp_path: Path,
) -> None:
    arguments = fixture(tmp_path)
    output = tmp_path / "evidence.json"
    cli = [
        "--ctest-file",
        str(arguments["ctest_file"]),
        "--junit-dir",
        str(arguments["junit_dir"]),
        "--opt-in-junit",
        str(arguments["opt_in_junit"]),
        "--tested-source-manifest",
        str(arguments["tested_source_manifest"]),
        "--repository-root",
        str(arguments["repository_root"]),
        "--install-prefix",
        str(arguments["install_prefix"]),
        "--build-start-utc",
        arguments["build_start"].isoformat(),
        "--build-completion-utc",
        arguments["build_completion"].isoformat(),
        "--default-run-start-utc",
        arguments["default_run_start"].isoformat(),
        "--opt-in-run-start-utc",
        arguments["opt_in_run_start"].isoformat(),
        "--build-command",
        arguments["build_command"],
        "--default-command",
        arguments["default_command"],
        "--opt-in-command",
        arguments["opt_in_command"],
        "--output",
        str(output),
    ]

    return_code = main(
        cli,
        map_path=arguments["map_path"],
        expected_map_sha256=arguments["expected_map_sha256"],
    )

    assert return_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["artifact_kind"] == "stage_b_test_evidence"
    assert report["accepted"] is True
