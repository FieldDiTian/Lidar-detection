#!/usr/bin/env python3
"""Generate live-bound Stage-B dual-dataset provenance and source manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import assess_stage_b_acceptance as acceptance


EXPECTED_MAP_PATH = acceptance.EXPECTED_MAP_PATH
EXPECTED_MAP_POINT_COUNT = acceptance.EXPECTED_MAP_POINT_COUNT
EXPECTED_MAP_SHA256 = acceptance.EXPECTED_MAP_SHA256
audit_tested_source = acceptance.audit_tested_source
sha256 = acceptance.sha256


DEFAULT_RUN1_RAW = Path(
    "/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_1/"
    "rosbag2_2026_07_26-09_29_12_0.mcap"
)
DEFAULT_RUN1_DECODED = Path(
    "/media/roar/data1/rosbags/Laguna/prep_bag/"
    "ls_jul_26_3lidar_decoded"
)
DEFAULT_RUN2_RAW = Path(
    "/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_2/"
    "rosbag2_2026_07_26-11_02_57_0.mcap"
)
DEFAULT_RUN2_DECODED = Path(
    "/media/roar/data1/rosbags/Laguna/prep_bag/"
    "ls_jul_26_chasing_run_2_3lidar_decoded"
)
DEFAULT_RUN4_RAW = Path(
    "/media/roar/data1/rosbags/Laguna/jul_26(chasing)/run_4/"
    "rosbag2_2026_07_26-15_33_07_0.mcap"
)


def _file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"expected a regular file: {resolved}")
    status = resolved.stat()
    return {
        "path": str(resolved),
        "identity_kind": "full_file_sha256",
        "size_bytes": status.st_size,
        "mtime_ns": status.st_mtime_ns,
        "sha256": sha256(resolved),
    }


def _rosbag_directory_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"expected a rosbag directory: {resolved}")
    metadata = resolved / "metadata.yaml"
    mcap_files = sorted(resolved.glob("*.mcap"))
    if not metadata.is_file() or not mcap_files:
        raise ValueError(
            f"decoded rosbag must contain metadata.yaml and MCAP: {resolved}"
        )
    unexpected = sorted(
        item.name
        for item in resolved.iterdir()
        if item.is_file() and item != metadata and item.suffix != ".mcap"
    )
    if unexpected:
        raise ValueError(
            f"decoded rosbag has unexpected regular files: {unexpected}"
        )
    files = [_file_identity(metadata), *(_file_identity(item) for item in mcap_files)]
    for item in files:
        item["path"] = Path(item["path"]).relative_to(resolved).as_posix()
    payload = "".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}\n"
        for item in files
    ).encode("utf-8")
    return {
        "path": str(resolved),
        "identity_kind": "rosbag_directory_manifest_sha256",
        "size_bytes": sum(int(item["size_bytes"]) for item in files),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "primary_mcap_count": len(mcap_files),
        "primary_mcap_sha256": [
            item["sha256"] for item in files if str(item["path"]).endswith(".mcap")
        ],
        "files": files,
    }


def _pcd_point_count(path: Path) -> int:
    with path.open("rb") as stream:
        for raw_line in stream:
            try:
                line = raw_line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError(f"PCD DATA appeared before POINTS in {path}") from error
            if line.startswith("POINTS "):
                fields = line.split()
                if len(fields) != 2:
                    break
                return int(fields[1])
            if line.startswith("DATA "):
                break
    raise ValueError(f"PCD header has no valid POINTS value: {path}")


def _failed_verifications(
    verification: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    return sorted(
        name
        for name, item in verification.items()
        if item.get("passed") is not True
    )


def _audit_external_sources_without_legacy_dataset() -> dict[str, Any]:
    """Reuse the source audit while excluding its obsolete single-run pair.

    The assessor's no-argument producer is retained for legacy reports.  Its
    frozen ``data_artifacts`` paths predate the explicit chasing/run1+run2
    contract.  This single-threaded generator temporarily presents an empty
    legacy data set, restores the module constant in ``finally``, and audits
    the two current bags independently below.
    """

    contract = acceptance.EXTERNAL_PROVENANCE_CONTRACT
    legacy_data = contract.get("data_artifacts")
    contract["data_artifacts"] = {}
    try:
        return acceptance.audit_external_provenance()
    finally:
        if legacy_data is None:
            contract.pop("data_artifacts", None)
        else:
            contract["data_artifacts"] = legacy_data


def build_current_external_provenance(
    *,
    run1_raw: Path,
    run1_decoded: Path,
    run2_raw: Path,
    run2_decoded: Path,
    fixed_map: Path,
    run4_raw: Path,
) -> dict[str, Any]:
    sibling = _audit_external_sources_without_legacy_dataset()
    map_identity = _file_identity(fixed_map)
    map_identity["point_count"] = _pcd_point_count(fixed_map)
    failures = _failed_verifications(sibling["verification"])
    if map_identity["path"] != EXPECTED_MAP_PATH:
        failures.append("fixed_map_path")
    if map_identity["sha256"] != EXPECTED_MAP_SHA256:
        failures.append("fixed_map_sha256")
    if map_identity["point_count"] != EXPECTED_MAP_POINT_COUNT:
        failures.append("fixed_map_point_count")

    run4 = _file_identity(run4_raw)
    return {
        "schema_version": 1,
        "artifact_kind": "stage_b_dual_dataset_external_provenance",
        "accepted": not failures,
        "failures": sorted(set(failures)),
        "datasets": {
            "laguna_jul26_run1": {
                "availability": "AVAILABLE",
                "raw_bag": _file_identity(run1_raw),
                "decoded_bag": _rosbag_directory_identity(run1_decoded),
            },
            "laguna_jul26_run2": {
                "availability": "AVAILABLE",
                "raw_bag": _file_identity(run2_raw),
                "decoded_bag": _rosbag_directory_identity(run2_decoded),
            },
        },
        "fixed_map": map_identity,
        "data_availability": {
            "laguna_jul26_run4": {
                "status": "DATA_UNAVAILABLE",
                "acceptance_role": "INFORMATIONAL_ONLY",
                "algorithm_verdict_contribution": False,
                "reason": (
                    "raw MCAP exists but no independently validated decoded "
                    "front/left/right PointCloud2 rosbag is available"
                ),
                "raw_file_observed": run4,
                "decoded_three_lidar_bag_observed": False,
            }
        },
        "external_sources": sibling,
    }


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def argument_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=repository)
    parser.add_argument("--run1-raw", type=Path, default=DEFAULT_RUN1_RAW)
    parser.add_argument(
        "--run1-decoded", type=Path, default=DEFAULT_RUN1_DECODED
    )
    parser.add_argument("--run2-raw", type=Path, default=DEFAULT_RUN2_RAW)
    parser.add_argument(
        "--run2-decoded", type=Path, default=DEFAULT_RUN2_DECODED
    )
    parser.add_argument("--fixed-map", type=Path, default=Path(EXPECTED_MAP_PATH))
    parser.add_argument("--run4-raw", type=Path, default=DEFAULT_RUN4_RAW)
    parser.add_argument("--external-output", type=Path)
    parser.add_argument("--tested-source-output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    if (
        arguments.external_output is None
        and arguments.tested_source_output is None
    ):
        raise ValueError(
            "provide --external-output, --tested-source-output, or both"
        )
    if (
        arguments.external_output is not None
        and arguments.tested_source_output is not None
        and arguments.external_output == arguments.tested_source_output
    ):
        raise ValueError("external and tested-source outputs must differ")

    external: Mapping[str, Any] | None = None
    tested_source: Mapping[str, Any] | None = None
    outputs: list[str] = []
    if arguments.external_output is not None:
        external = build_current_external_provenance(
            run1_raw=arguments.run1_raw,
            run1_decoded=arguments.run1_decoded,
            run2_raw=arguments.run2_raw,
            run2_decoded=arguments.run2_decoded,
            fixed_map=arguments.fixed_map,
            run4_raw=arguments.run4_raw,
        )
    if arguments.tested_source_output is not None:
        tested_source = audit_tested_source(
            arguments.repository.resolve(strict=True)
        )

    if arguments.external_output is not None and external is not None:
        _write_new_json(arguments.external_output, external)
        outputs.append(f"external={arguments.external_output.resolve()}")
    if (
        arguments.tested_source_output is not None
        and tested_source is not None
    ):
        _write_new_json(arguments.tested_source_output, tested_source)
        outputs.append(
            "tested_source="
            f"{arguments.tested_source_output.resolve()}"
        )

    accepted = external is None or bool(external["accepted"])
    print(
        "Stage-B shared evidence: "
        f"accepted={str(accepted).lower()} "
        + " ".join(outputs)
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
