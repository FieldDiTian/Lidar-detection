#!/usr/bin/env python3
"""Create fail-closed, machine-readable Stage B test evidence.

The normal full-suite run intentionally skips the large Laguna map audit.  A
valid report therefore requires two independent JUnit evidence sets:

* every test registered in this package's generated ``CTestTestfile.cmake``;
  the exact real-map test must be skipped, while skips from not-yet-accepted
  Stage C suites are allowed only for their explicit optional-recording
  contracts; and
* a dedicated one-test GTest XML in which that real-map test completed.

Exit status 0 means accepted, 2 means complete but rejected evidence, and 1
means the command line or an input file could not be interpreted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = 1
ARTIFACT_KIND = "stage_b_test_evidence"
EXPECTED_MAP_PATH = Path(
    "/media/roar/data1/rosbags/Laguna/maps/"
    "laguna26_master_consistent.pcd"
)
EXPECTED_MAP_SHA256 = (
    "6d038d9fe1e99c1ae1f838ce4f1811b6"
    "ea8545682c22e22a02c76b47ceac1ea9"
)
REAL_MAP_TEST = (
    "lidar_detection.MapSurfaceIndexTest."
    "OptInExactLagunaMasterRuntimeAudit"
)
_STAGE_C_RUNNER_PREFIX = "lidar_detection.test.test_stage_c_runner."
_STAGE_C_EVALUATOR_PREFIX = "lidar_detection.test.test_stage_c_evaluator."
_STAGE_C_RUNNER_RECORDED_REASON = (
    "optional recorded Stage-B replay artifacts are absent; "
    "provenance/contract tests remain covered by self-contained fixtures"
)
_STAGE_C_EVALUATOR_RECORDED_REASON = (
    "optional recorded Stage-B evaluator artifacts are absent; "
    "recorded-data regression tests are opt-in"
)
_STAGE_C_DEVELOPMENT_PROFILES = (
    "development-formal8-v2",
    "development-fresh5-v3",
)

# Stage C is not yet the accepted stage, so a default Stage B test run may
# legitimately lack a small number of optional recorded-data artifacts.  The
# exception is deliberately case-specific: a registered suite name, complete
# pytest case id (including parameter id), and exact skip reason must all
# match.  A new/renamed case or reason therefore fails closed until reviewed.
STAGE_C_OPTIONAL_SKIP_CASES = {
    **{
        ("test_stage_c_runner", _STAGE_C_RUNNER_PREFIX + case):
        _STAGE_C_RUNNER_RECORDED_REASON
        for case in (
            "test_frozen_stage_b_contract_is_exact",
            "test_contract_tampering_fails_closed[<lambda>-binding differs]",
            (
                "test_contract_tampering_fails_closed"
                "[<lambda>-frozen Stage-B sets differ]"
            ),
            (
                "test_contract_tampering_fails_closed"
                "[<lambda>-semantic stamps are stale]"
            ),
            "test_plan_is_explicitly_not_acceptance",
            "test_plan_only_cli_writes_not_run_artifact",
            "test_execution_requires_explicit_tracker_and_output",
        )
    },
    (
        "test_stage_c_runner",
        _STAGE_C_RUNNER_PREFIX
        + "test_safe_sealed_stage_b_contract_is_formal_and_exact",
    ): "optional safe-sealed Stage-B artifacts are absent",
    **{
        (
            "test_stage_c_runner",
            _STAGE_C_RUNNER_PREFIX
            + "test_allowlisted_development_contracts_are_exact_and_never_formal"
            + f"[{profile}]",
        ): f"optional {profile} Stage-B artifacts are absent"
        for profile in _STAGE_C_DEVELOPMENT_PROFILES
    },
    **{
        (
            "test_stage_c_runner",
            _STAGE_C_RUNNER_PREFIX
            + "test_development_plan_cli_is_permanently_non_formal"
            + f"[{profile}]",
        ): f"optional {profile} Stage-B artifacts are absent"
        for profile in _STAGE_C_DEVELOPMENT_PROFILES
    },
    **{
        ("test_stage_c_evaluator", _STAGE_C_EVALUATOR_PREFIX + case):
        _STAGE_C_EVALUATOR_RECORDED_REASON
        for case in (
            "test_ideal_real_capture_passes_engineering_but_carries_shortfall",
            "test_update_state_diagnostics_stratify_coasting_miss_age",
            "test_moving_speed_diagnostics_use_direct_offline_gt_thresholds",
            "test_confirmation_age_reports_null_for_unconfirmed_window",
            "test_missing_direct_truth_fails_closed",
            "test_reference_fixture_cannot_produce_accepted_evaluation",
            "test_fixture_can_never_be_accepted",
            "test_unpublished_tail_targets_are_comparison_not_engineering_gates",
            "test_open_world_extra_track_is_unresolved_not_false_positive",
            "test_track_association_is_independent_fixed_5m_gate",
            "test_lost_previous_id_is_fragmentation_not_unexpected_switch",
            "test_nearer_newcomer_does_not_steal_feasible_previous_id",
            "test_capture_stamp_or_duplicate_id_tamper_fails_closed",
            "test_validate_capture_preserves_track_management_fields",
            "test_json_loader_forces_fixture_even_if_claimed_rosbag",
            "test_cli_fixture_emits_report_but_returns_not_accepted",
        )
    },
    **{
        (
            "test_stage_c_evaluator",
            _STAGE_C_EVALUATOR_PREFIX
            + "test_development_evaluation_is_marked_and_never_formally_accepted"
            + f"[{profile}]",
        ): f"optional {profile} evaluator artifact is absent"
        for profile in _STAGE_C_DEVELOPMENT_PROFILES
    },
    **{
        (
            "test_stage_c_evaluator",
            _STAGE_C_EVALUATOR_PREFIX
            + "test_development_cli_emits_only_development_evidence"
            + f"[{profile}]",
        ): f"optional {profile} evaluator artifacts are absent"
        for profile in _STAGE_C_DEVELOPMENT_PROFILES
    },
    (
        "test_stage_c_motion_guard_acceptance",
        "lidar_detection.test.test_stage_c_motion_guard_acceptance."
        "test_optional_live_artifacts_match_every_bound_hash_and_metric",
    ): "optional ignored live replay artifacts are absent",
}
STAGE_C_OPTIONAL_SKIP_SUITES = frozenset(
    suite for suite, _case in STAGE_C_OPTIONAL_SKIP_CASES
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class RegisteredTest:
    name: str
    junit_path: Path
    binary_path: Path | None


@dataclass(frozen=True)
class TestCaseResult:
    fully_qualified_name: str
    status: str
    skip_message: str | None
    execution_status: str | None
    execution_result: str | None


@dataclass(frozen=True)
class JUnitResult:
    path: Path
    tests: int
    failures: int
    errors: int
    skipped: int
    disabled: int
    cases: tuple[TestCaseResult, ...]
    declared_counts_match: bool

    @property
    def passed(self) -> int:
        return max(
            0,
            self.tests
            - self.failures
            - self.errors
            - self.skipped
            - self.disabled,
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_string(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def parse_utc(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a UTC offset or Z")
    return parsed.astimezone(timezone.utc)


def _int_attribute(element: ET.Element, name: str) -> int | None:
    value = element.get(name)
    if value is None:
        return None
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"negative JUnit {name} count")
    return parsed


def _declared_count(root: ET.Element, name: str) -> int | None:
    root_value = _int_attribute(root, name)
    if root_value is not None:
        return root_value
    direct_suites = root.findall("./testsuite")
    values = [_int_attribute(suite, name) for suite in direct_suites]
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present)


def _case_name(case: ET.Element) -> str:
    name = case.get("name", "")
    classname = case.get("classname", "")
    return f"{classname}.{name}" if classname else name


def parse_junit(path: Path) -> JUnitResult:
    root = ET.parse(path).getroot()
    if root.tag not in {"testsuite", "testsuites"}:
        raise ValueError(f"unsupported JUnit root element: {root.tag}")

    cases: list[TestCaseResult] = []
    failures = 0
    errors = 0
    skipped = 0
    for case in root.findall(".//testcase"):
        failure_nodes = case.findall("./failure")
        error_nodes = case.findall("./error")
        skip_nodes = case.findall("./skipped")
        failures += bool(failure_nodes)
        errors += bool(error_nodes)
        is_skipped = bool(skip_nodes) or case.get("result") == "skipped"
        skipped += is_skipped
        status = "passed"
        if failure_nodes:
            status = "failed"
        elif error_nodes:
            status = "error"
        elif is_skipped:
            status = "skipped"
        skip_message = None
        if skip_nodes:
            skip_message = skip_nodes[0].get("message")
            if not skip_message and skip_nodes[0].text:
                skip_message = skip_nodes[0].text.strip()
        cases.append(
            TestCaseResult(
                fully_qualified_name=_case_name(case),
                status=status,
                skip_message=skip_message,
                execution_status=case.get("status"),
                execution_result=case.get("result"),
            )
        )

    declared_tests = _declared_count(root, "tests")
    declared_failures = _declared_count(root, "failures")
    declared_errors = _declared_count(root, "errors")
    declared_skipped = _declared_count(root, "skipped")
    declared_disabled = _declared_count(root, "disabled")
    disabled = declared_disabled or 0
    declared_counts_match = all(
        declared is None or declared == observed
        for declared, observed in (
            (declared_tests, len(cases)),
            (declared_failures, failures),
            (declared_errors, errors),
            (declared_skipped, skipped),
        )
    )
    if declared_tests is None:
        raise ValueError("JUnit result has no declared tests count")
    return JUnitResult(
        path=path,
        tests=len(cases),
        failures=failures,
        errors=errors,
        skipped=skipped,
        disabled=disabled,
        cases=tuple(cases),
        declared_counts_match=declared_counts_match,
    )


def parse_ctest_manifest(path: Path) -> tuple[RegisteredTest, ...]:
    registered: list[RegisteredTest] = []
    names: set[str] = set()
    junit_paths: set[Path] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line.startswith("add_test("):
            continue
        if not line.endswith(")"):
            raise ValueError(
                f"multiline/invalid add_test at {path}:{line_number}"
            )
        fields = shlex.split(line[len("add_test(") : -1])
        if not fields:
            raise ValueError(f"empty add_test at {path}:{line_number}")
        if fields[0] == "NAME":
            if len(fields) < 4 or fields[2] != "COMMAND":
                raise ValueError(
                    f"unsupported add_test syntax at {path}:{line_number}"
                )
            name = fields[1]
        else:
            name = fields[0]
        binary_path = None
        if "--command" in fields:
            command_index = fields.index("--command")
            if command_index + 1 >= len(fields):
                raise ValueError(
                    f"{name} has an empty --command in {path}:{line_number}"
                )
            command_path = Path(fields[command_index + 1])
            if command_path.name.startswith("test_"):
                binary_path = command_path
        xml_candidates: list[Path] = []
        for field in fields:
            candidate = field
            for prefix in ("--gtest_output=xml:", "--junit-xml="):
                if candidate.startswith(prefix):
                    candidate = candidate[len(prefix) :]
                    break
            if candidate.endswith((".gtest.xml", ".xunit.xml")):
                xml_candidates.append(Path(candidate))
        unique_candidates = tuple(dict.fromkeys(xml_candidates))
        if len(unique_candidates) != 1:
            raise ValueError(
                f"{name} has {len(unique_candidates)} JUnit paths"
            )
        junit_path = unique_candidates[0]
        if name in names:
            raise ValueError(f"duplicate CTest name: {name}")
        if junit_path in junit_paths:
            raise ValueError(f"duplicate CTest JUnit path: {junit_path}")
        names.add(name)
        junit_paths.add(junit_path)
        registered.append(
            RegisteredTest(
                name=name,
                junit_path=junit_path,
                binary_path=binary_path,
            )
        )
    if not registered:
        raise ValueError(f"no tests registered in {path}")
    return tuple(registered)


def _totals(results: Iterable[JUnitResult]) -> dict[str, int]:
    values = tuple(results)
    return {
        "result_files": len(values),
        "tests": sum(item.tests for item in values),
        "passed": sum(item.passed for item in values),
        "failures": sum(item.failures for item in values),
        "errors": sum(item.errors for item in values),
        "skipped": sum(item.skipped for item in values),
        "disabled": sum(item.disabled for item in values),
    }


def _find_cases(
    results: Iterable[JUnitResult], fully_qualified_name: str
) -> list[TestCaseResult]:
    return [
        case
        for result in results
        for case in result.cases
        if case.fully_qualified_name == fully_qualified_name
    ]


def _append_if(failures: list[str], condition: bool, message: str) -> None:
    if condition:
        failures.append(message)


def load_and_verify_tested_source(
    manifest_path: Path, repository_root: Path
) -> dict[str, Any]:
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("tested-source manifest must be a JSON object")
    if "tested_source" in loaded:
        loaded = loaded["tested_source"]
    if not isinstance(loaded, dict):
        raise ValueError("tested_source must be a JSON object")
    files = loaded.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("tested-source manifest has no files")

    verified_files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("tested-source file entry is not an object")
        relative = item.get("path")
        if not isinstance(relative, str) or not relative:
            raise ValueError("tested-source file path is invalid")
        if relative in seen:
            raise ValueError(f"duplicate tested-source file: {relative}")
        seen.add(relative)
        path = (repository_root / relative).resolve()
        try:
            path.relative_to(repository_root.resolve())
        except ValueError as error:
            raise ValueError(
                f"tested-source path escapes repository: {relative}"
            ) from error
        if not path.is_file():
            raise ValueError(f"tested-source file is missing: {relative}")
        file_stat = path.stat()
        actual_size = file_stat.st_size
        actual_mtime_ns = file_stat.st_mtime_ns
        actual_sha256 = sha256(path)
        if item.get("size_bytes") != actual_size:
            raise ValueError(f"tested-source size changed: {relative}")
        declared_mtime_ns = item.get("mtime_ns")
        if (
            isinstance(declared_mtime_ns, bool)
            or not isinstance(declared_mtime_ns, int)
            or declared_mtime_ns < 0
        ):
            raise ValueError(
                f"tested-source mtime_ns is invalid: {relative}"
            )
        if declared_mtime_ns != actual_mtime_ns:
            raise ValueError(f"tested-source mtime changed: {relative}")
        if item.get("sha256") != actual_sha256:
            raise ValueError(f"tested-source SHA-256 changed: {relative}")
        verified_files.append(
            {
                "path": relative,
                "size_bytes": actual_size,
                "mtime_ns": actual_mtime_ns,
                "sha256": actual_sha256,
            }
        )

    if "CMakeLists.txt" not in seen:
        raise ValueError("tested-source manifest does not include CMakeLists.txt")
    payload = "".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}\n"
        for item in sorted(verified_files, key=lambda value: value["path"])
    ).encode("utf-8")
    recomputed_sha256 = hashlib.sha256(payload).hexdigest()
    declared_sha256 = str(loaded.get("manifest_sha256", "")).lower()
    if SHA256_RE.fullmatch(declared_sha256) is None:
        raise ValueError("tested-source manifest_sha256 is invalid")
    if declared_sha256 != recomputed_sha256:
        raise ValueError("tested-source manifest_sha256 does not match files")

    latest_mtime_ns = max(item["mtime_ns"] for item in verified_files)
    latest_paths = sorted(
        item["path"]
        for item in verified_files
        if item["mtime_ns"] == latest_mtime_ns
    )
    return {
        "manifest_artifact_path": str(manifest_path),
        "manifest_artifact_sha256": sha256(manifest_path),
        "manifest_sha256": recomputed_sha256,
        "file_count": len(verified_files),
        "files_verified": True,
        "latest_scoped_source_mtime_ns": latest_mtime_ns,
        "latest_scoped_source_mtime_utc": utc_string(
            latest_mtime_ns / 1_000_000_000
        ),
        "latest_scoped_source_paths": latest_paths,
    }


def assess(
    *,
    ctest_file: Path,
    junit_dir: Path,
    opt_in_junit: Path,
    tested_source_manifest: Path,
    repository_root: Path,
    install_prefix: Path,
    build_start: datetime,
    build_completion: datetime,
    default_run_start: datetime,
    opt_in_run_start: datetime,
    build_command: str,
    default_command: str,
    opt_in_command: str,
    map_path: Path = EXPECTED_MAP_PATH,
    expected_map_sha256: str = EXPECTED_MAP_SHA256,
) -> dict[str, Any]:
    failures: list[str] = []
    registered = parse_ctest_manifest(ctest_file)
    tested_source = load_and_verify_tested_source(
        tested_source_manifest, repository_root
    )
    latest_source_mtime_ns = tested_source[
        "latest_scoped_source_mtime_ns"
    ]
    latest_source_mtime = datetime.fromtimestamp(
        latest_source_mtime_ns / 1_000_000_000, timezone.utc
    )

    _append_if(
        failures,
        build_start > build_completion,
        "build_timestamp_order_invalid",
    )
    _append_if(
        failures,
        build_completion > default_run_start,
        "default_test_started_before_build_completion",
    )
    _append_if(
        failures,
        build_completion > opt_in_run_start,
        "opt_in_test_started_before_build_completion",
    )
    _append_if(
        failures,
        latest_source_mtime > build_completion,
        "tested_source_newer_than_build_completion",
    )
    _append_if(
        failures,
        not build_command.strip(),
        "build_command_missing",
    )

    expected_by_file: dict[Path, RegisteredTest] = {}
    for item in registered:
        resolved = item.junit_path.resolve()
        _append_if(
            failures,
            resolved.parent != junit_dir.resolve(),
            f"ctest_junit_outside_expected_directory:{item.name}",
        )
        expected_by_file[resolved] = item

    found_paths = {
        path.resolve()
        for path in junit_dir.glob("*.xml")
        if path.is_file()
    }
    expected_paths = set(expected_by_file)
    missing_paths = sorted(expected_paths - found_paths)
    unexpected_paths = sorted(found_paths - expected_paths)
    failures.extend(
        f"missing_default_result:{expected_by_file[path].name}"
        for path in missing_paths
    )
    failures.extend(
        f"unexpected_default_result:{path.name}" for path in unexpected_paths
    )

    default_results: list[JUnitResult] = []
    result_parse_errors: dict[str, str] = {}
    for path in sorted(expected_paths & found_paths):
        try:
            result = parse_junit(path)
        except (ET.ParseError, OSError, ValueError) as error:
            name = expected_by_file[path].name
            result_parse_errors[name] = str(error)
            failures.append(f"default_result_parse_error:{name}")
            continue
        default_results.append(result)
        _append_if(
            failures,
            not result.declared_counts_match,
            f"default_declared_count_mismatch:{expected_by_file[path].name}",
        )
        _append_if(
            failures,
            result.tests == 0,
            f"default_empty_result:{expected_by_file[path].name}",
        )
        _append_if(
            failures,
            datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            )
            < default_run_start,
            f"stale_default_result:{expected_by_file[path].name}",
        )
        _append_if(
            failures,
            datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            )
            < build_completion,
            f"default_result_predates_build_completion:"
            f"{expected_by_file[path].name}",
        )

    default_counts = _totals(default_results)
    default_counts["registered_suites"] = len(registered)
    _append_if(
        failures,
        default_counts["failures"] != 0,
        "default_failures_nonzero",
    )
    _append_if(
        failures,
        default_counts["errors"] != 0,
        "default_errors_nonzero",
    )
    _append_if(
        failures,
        default_counts["disabled"] != 0,
        "default_disabled_nonzero",
    )

    default_real_map_cases = _find_cases(default_results, REAL_MAP_TEST)
    _append_if(
        failures,
        len(default_real_map_cases) != 1,
        "default_real_map_test_not_exactly_once",
    )
    default_real_map_status = (
        default_real_map_cases[0].status
        if len(default_real_map_cases) == 1
        else "missing_or_duplicated"
    )
    default_real_map_skip_message = (
        default_real_map_cases[0].skip_message
        if len(default_real_map_cases) == 1
        else None
    )
    _append_if(
        failures,
        default_real_map_status != "skipped",
        "default_real_map_test_not_skipped",
    )
    skipped_names: list[str] = []
    allowed_stage_c_optional_skips: list[str] = []
    unexpected_skipped_names: list[str] = []
    invalid_stage_c_optional_skip_suites: list[str] = []
    for result in default_results:
        registered_test = expected_by_file[result.path.resolve()]
        skipped_cases = [
            case for case in result.cases if case.status == "skipped"
        ]
        skipped_names.extend(
            case.fully_qualified_name for case in skipped_cases
        )

        for case in skipped_cases:
            if case.fully_qualified_name == REAL_MAP_TEST:
                continue
            expected_reason = STAGE_C_OPTIONAL_SKIP_CASES.get(
                (registered_test.name, case.fully_qualified_name)
            )
            if expected_reason is not None and (
                case.skip_message == expected_reason
            ):
                allowed_stage_c_optional_skips.append(
                    case.fully_qualified_name
                )
            else:
                unexpected_skipped_names.append(
                    case.fully_qualified_name
                )
        if (
            skipped_cases
            and registered_test.name in STAGE_C_OPTIONAL_SKIP_SUITES
            and not any(case.status == "passed" for case in result.cases)
        ):
            # A case-specific artifact exception may coexist with passing
            # self-contained tests.  It must never turn into permission for
            # an entire Stage C suite to disappear behind skips.
            invalid_stage_c_optional_skip_suites.append(
                registered_test.name
            )
    skipped_names.sort()
    allowed_stage_c_optional_skips.sort()
    unexpected_skipped_names.sort()
    invalid_stage_c_optional_skip_suites.sort()
    _append_if(
        failures,
        bool(invalid_stage_c_optional_skip_suites),
        "default_stage_c_optional_skip_suite_contract_mismatch",
    )
    _append_if(
        failures,
        bool(unexpected_skipped_names),
        "default_unexpected_skip_set_nonempty",
    )

    opt_in_result: JUnitResult | None = None
    opt_in_parse_error = None
    try:
        opt_in_result = parse_junit(opt_in_junit)
    except (ET.ParseError, OSError, ValueError) as error:
        opt_in_parse_error = str(error)
        failures.append("opt_in_result_parse_error")

    if opt_in_result is None:
        opt_in_counts = {
            "result_files": 0,
            "tests": 0,
            "passed": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "disabled": 0,
        }
        opt_in_status = "missing_or_invalid"
        opt_in_case_names: list[str] = []
    else:
        opt_in_counts = _totals((opt_in_result,))
        opt_in_case_names = [
            case.fully_qualified_name for case in opt_in_result.cases
        ]
        cases = _find_cases((opt_in_result,), REAL_MAP_TEST)
        opt_in_status = (
            cases[0].status if len(cases) == 1 else "missing_or_duplicated"
        )
        opt_in_execution_completed = (
            len(cases) == 1
            and cases[0].execution_status == "run"
            and cases[0].execution_result == "completed"
        )
        _append_if(
            failures,
            not opt_in_result.declared_counts_match,
            "opt_in_declared_count_mismatch",
        )
        _append_if(
            failures,
            datetime.fromtimestamp(
                opt_in_junit.stat().st_mtime, timezone.utc
            )
            < opt_in_run_start,
            "stale_opt_in_result",
        )
        _append_if(
            failures,
            datetime.fromtimestamp(
                opt_in_junit.stat().st_mtime, timezone.utc
            )
            < build_completion,
            "opt_in_result_predates_build_completion",
        )
        _append_if(
            failures,
            opt_in_case_names != [REAL_MAP_TEST],
            "opt_in_test_set_not_exact",
        )
        _append_if(
            failures,
            opt_in_result.failures != 0,
            "opt_in_failures_nonzero",
        )
        _append_if(
            failures,
            opt_in_result.errors != 0,
            "opt_in_errors_nonzero",
        )
        _append_if(
            failures,
            opt_in_result.skipped != 0,
            "opt_in_skipped_nonzero",
        )
        _append_if(
            failures,
            opt_in_result.disabled != 0,
            "opt_in_disabled_nonzero",
        )
        _append_if(
            failures,
            opt_in_status != "passed",
            "opt_in_real_map_test_not_passed",
        )
        _append_if(
            failures,
            not opt_in_execution_completed,
            "opt_in_real_map_test_not_completed",
        )

    actual_map_sha256 = None
    if not map_path.is_file():
        failures.append("fixed_map_missing")
    else:
        actual_map_sha256 = sha256(map_path)
        _append_if(
            failures,
            actual_map_sha256 != expected_map_sha256,
            "fixed_map_sha256_mismatch",
        )

    _append_if(
        failures,
        not default_command.strip(),
        "default_command_missing",
    )
    _append_if(
        failures,
        not opt_in_command.strip(),
        "opt_in_command_missing",
    )
    _append_if(
        failures,
        "LIDAR_DETECTION_REAL_MAP" not in opt_in_command,
        "opt_in_command_missing_map_environment",
    )
    _append_if(
        failures,
        str(map_path) not in opt_in_command,
        "opt_in_command_missing_fixed_map_path",
    )
    _append_if(
        failures,
        "OptInExactLagunaMasterRuntimeAudit" not in opt_in_command,
        "opt_in_command_missing_exact_filter",
    )

    ctest_mtime_ns = ctest_file.stat().st_mtime_ns
    _append_if(
        failures,
        ctest_mtime_ns < latest_source_mtime_ns,
        "ctest_manifest_older_than_tested_source",
    )
    _append_if(
        failures,
        datetime.fromtimestamp(
            ctest_mtime_ns / 1_000_000_000, timezone.utc
        )
        < build_start,
        "ctest_manifest_predates_build_start",
    )
    _append_if(
        failures,
        datetime.fromtimestamp(
            ctest_mtime_ns / 1_000_000_000, timezone.utc
        )
        > build_completion,
        "ctest_manifest_newer_than_build_completion",
    )

    compiled_test_binaries = sorted(
        {
            item.binary_path.resolve()
            for item in registered
            if item.binary_path is not None
        }
    )
    expected_gtest_suites = sorted(
        item.name
        for item in registered
        if item.junit_path.name.endswith(".gtest.xml")
    )
    actual_gtest_binaries = sorted(path.name for path in compiled_test_binaries)
    _append_if(
        failures,
        actual_gtest_binaries != expected_gtest_suites,
        "compiled_gtest_binary_set_not_exact",
    )
    runtime_binaries = [
        ctest_file.parent / "segmentation_node",
        ctest_file.parent / "vehicle_detection_node",
        install_prefix / "lib/lidar_detection/segmentation_node",
        install_prefix / "lib/lidar_detection/vehicle_detection_node",
    ]
    binary_paths = sorted(set(compiled_test_binaries + runtime_binaries))
    binary_evidence: list[dict[str, Any]] = []
    for path in binary_paths:
        role = (
            "compiled_gtest"
            if path in compiled_test_binaries
            else (
                "installed_runtime"
                if path.is_relative_to(install_prefix)
                else "build_runtime"
            )
        )
        if not path.is_file():
            failures.append(f"tested_binary_missing:{path}")
            binary_evidence.append(
                {
                    "path": str(path),
                    "role": role,
                    "exists": False,
                    "sha256": None,
                    "mtime_ns": None,
                    "mtime_utc": None,
                    "fresh_vs_source": False,
                }
            )
            continue
        mtime_ns = path.stat().st_mtime_ns
        fresh_vs_source = mtime_ns >= latest_source_mtime_ns
        _append_if(
            failures,
            not fresh_vs_source,
            f"tested_binary_older_than_source:{path}",
        )
        mtime = datetime.fromtimestamp(
            mtime_ns / 1_000_000_000, timezone.utc
        )
        _append_if(
            failures,
            mtime < build_start,
            f"tested_binary_predates_build_start:{path}",
        )
        _append_if(
            failures,
            mtime > build_completion,
            f"tested_binary_newer_than_build_completion:{path}",
        )
        binary_evidence.append(
            {
                "path": str(path),
                "role": role,
                "exists": True,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "mtime_ns": mtime_ns,
                "mtime_utc": utc_string(mtime_ns / 1_000_000_000),
                "fresh_vs_source": fresh_vs_source,
            }
        )

    default_mtimes = [
        path.stat().st_mtime
        for path in expected_paths & found_paths
        if path.is_file()
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ARTIFACT_KIND,
        "accepted": not failures,
        "failures": failures,
        "counts": {
            "default": default_counts,
            "opt_in": opt_in_counts,
        },
        "commands": {
            "build": build_command,
            "default_full_suite": default_command,
            "opt_in_real_map": opt_in_command,
        },
        "timestamps": {
            "generated_utc": utc_string(
                datetime.now(timezone.utc).timestamp()
            ),
            "build_start_utc": build_start.isoformat().replace(
                "+00:00", "Z"
            ),
            "build_completion_utc": build_completion.isoformat().replace(
                "+00:00", "Z"
            ),
            "default_run_start_utc": default_run_start.isoformat().replace(
                "+00:00", "Z"
            ),
            "opt_in_run_start_utc": opt_in_run_start.isoformat().replace(
                "+00:00", "Z"
            ),
            "ctest_manifest_mtime_utc": utc_string(
                ctest_file.stat().st_mtime
            ),
            "default_results_earliest_mtime_utc": (
                utc_string(min(default_mtimes)) if default_mtimes else None
            ),
            "default_results_latest_mtime_utc": (
                utc_string(max(default_mtimes)) if default_mtimes else None
            ),
            "opt_in_result_mtime_utc": (
                utc_string(opt_in_junit.stat().st_mtime)
                if opt_in_junit.is_file()
                else None
            ),
        },
        "tested_source": tested_source,
        "build_evidence": {
            "install_prefix": str(install_prefix),
            "compiled_gtest_binary_count": len(compiled_test_binaries),
            "runtime_binary_count": len(runtime_binaries),
            "binary_count": len(binary_evidence),
            "all_binaries_exist": all(
                item["exists"] for item in binary_evidence
            ),
            "all_binaries_fresh_vs_source": all(
                item["fresh_vs_source"] for item in binary_evidence
            ),
            "binaries": binary_evidence,
        },
        "map": {
            "path": str(map_path),
            "expected_sha256": expected_map_sha256,
            "actual_sha256": actual_map_sha256,
            "sha256_matches": actual_map_sha256 == expected_map_sha256,
        },
        "default_suite": {
            "ctest_file": str(ctest_file),
            "junit_dir": str(junit_dir),
            "expected_suites": [item.name for item in registered],
            "found_suites": sorted(
                expected_by_file[path].name
                for path in expected_paths & found_paths
            ),
            "missing_suites": [
                expected_by_file[path].name for path in missing_paths
            ],
            "unexpected_result_files": [
                str(path) for path in unexpected_paths
            ],
            "result_parse_errors": result_parse_errors,
            "skipped_test_names": skipped_names,
            "allowed_out_of_scope_stage_c_optional_skips": (
                allowed_stage_c_optional_skips
            ),
            "unexpected_skipped_test_names": unexpected_skipped_names,
            "invalid_stage_c_optional_skip_suites": (
                invalid_stage_c_optional_skip_suites
            ),
            "stage_b_skip_contract_passed": (
                default_real_map_status == "skipped"
                and not unexpected_skipped_names
                and not invalid_stage_c_optional_skip_suites
            ),
            "only_expected_real_map_skip": skipped_names == [REAL_MAP_TEST],
        },
        "real_map_opt_in": {
            "test_fully_qualified_name": REAL_MAP_TEST,
            "default_status": default_real_map_status,
            "default_skip_message": default_real_map_skip_message,
            "dedicated_status": opt_in_status,
            "dedicated_execution_completed": (
                opt_in_execution_completed
                if opt_in_result is not None
                else False
            ),
            "junit_path": str(opt_in_junit),
            "case_names": opt_in_case_names,
            "parse_error": opt_in_parse_error,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctest-file", type=Path, required=True)
    parser.add_argument("--junit-dir", type=Path, required=True)
    parser.add_argument("--opt-in-junit", type=Path, required=True)
    parser.add_argument(
        "--tested-source-manifest",
        type=Path,
        required=True,
        help="current audit_tested_source() JSON, verified file by file",
    )
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--install-prefix", type=Path, required=True)
    parser.add_argument("--build-start-utc", required=True)
    parser.add_argument("--build-completion-utc", required=True)
    parser.add_argument("--default-run-start-utc", required=True)
    parser.add_argument("--opt-in-run-start-utc", required=True)
    parser.add_argument("--build-command", required=True)
    parser.add_argument("--default-command", required=True)
    parser.add_argument("--opt-in-command", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    map_path: Path = EXPECTED_MAP_PATH,
    expected_map_sha256: str = EXPECTED_MAP_SHA256,
) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        report = assess(
            ctest_file=arguments.ctest_file.resolve(),
            junit_dir=arguments.junit_dir.resolve(),
            opt_in_junit=arguments.opt_in_junit.resolve(),
            tested_source_manifest=(
                arguments.tested_source_manifest.resolve()
            ),
            repository_root=arguments.repository_root.resolve(),
            install_prefix=arguments.install_prefix.resolve(),
            build_start=parse_utc(arguments.build_start_utc),
            build_completion=parse_utc(arguments.build_completion_utc),
            default_run_start=parse_utc(arguments.default_run_start_utc),
            opt_in_run_start=parse_utc(arguments.opt_in_run_start_utc),
            build_command=arguments.build_command,
            default_command=arguments.default_command,
            opt_in_command=arguments.opt_in_command,
            map_path=map_path,
            expected_map_sha256=expected_map_sha256,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, ET.ParseError, ValueError) as error:
        print(f"stage_b_test_evidence: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
