#!/usr/bin/env python3
"""Build the hash-bound Laguna Stage-A run2+run1 evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import yaml

from assess_stage_a_acceptance import (
    ACCEPTANCE_COHORT_VERSION,
    ACCEPTANCE_MANIFEST_ARTIFACT_KIND,
    ACCEPTANCE_MANIFEST_SCHEMA_VERSION,
    REQUIRED_TOOLING_PATHS,
    _bag_manifest_sha256,
)


SENSITIVITY_VARIANTS = ("default", "looser", "strict", "n16_r2", "n32_r3")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference(path: Path) -> dict[str, str]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"evidence reference is not a file: {resolved}")
    return {"path": str(resolved), "sha256": _sha256(resolved)}


def _prefixed(prefix: Path, suffix: str) -> Path:
    return Path(str(prefix.resolve()) + suffix)


def _dataset_entry(
    dataset_id: str,
    prefix: Path,
    raw_bag: Path,
    decoded_bag: Path,
    bag_hasher: Callable[[Path], str],
) -> dict[str, Any]:
    resolved_prefix = prefix.resolve(strict=True)
    raw = raw_bag.resolve(strict=True)
    decoded = decoded_bag.resolve(strict=True)
    return {
        "dataset_id": dataset_id,
        "expected_raw_bag": str(raw),
        "expected_decoded_bag": str(decoded),
        "bag_artifacts": {
            role: {
                "path": str(path),
                "manifest_sha256": bag_hasher(path),
            }
            for role, path in (
                ("raw", raw),
                ("decoded", decoded),
                ("output", resolved_prefix),
            )
        },
        "assumptions": _reference(_prefixed(prefix, "_assumptions.json")),
        "capture_report": _reference(_prefixed(prefix, "_capture.json")),
        "summary": _reference(_prefixed(prefix, "_summary.json")),
        "normal_primary": _reference(
            _prefixed(prefix, "_normal_primary.json")
        ),
        "normal_sensitivity": [
            _reference(
                _prefixed(prefix, f"_normal_sensitivity_{variant}.json")
            )
            for variant in SENSITIVITY_VARIANTS
        ],
        "opponent": _reference(_prefixed(prefix, "_opponent.json")),
    }


def build_manifest(
    arguments: argparse.Namespace,
    *,
    bag_hasher: Callable[[Path], str] = _bag_manifest_sha256,
) -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[1]
    config_path = arguments.canonical_config.resolve(strict=True)
    config_document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parameters = config_document["laguna_segmentation"]["ros__parameters"]
    recovery = parameters["segmentation"]["ngrir_observed_recovery"]
    cleanup = parameters["merge"]["vertical_ground_cleanup"]
    return {
        "schema_version": ACCEPTANCE_MANIFEST_SCHEMA_VERSION,
        "artifact_kind": ACCEPTANCE_MANIFEST_ARTIFACT_KIND,
        "cohort": {
            "version": ACCEPTANCE_COHORT_VERSION,
            "replay_frames_per_dataset": 600,
            "visualization_frames_per_dataset": 120,
            "windows_per_dataset": 5,
            "frames_per_window": 120,
            "window_duration_s": 12.0,
        },
        "canonical_config": _reference(config_path),
        "ngrir_observed_recovery": {
            key: recovery[key]
            for key in (
                "enabled",
                "max_range_delta_m",
                "max_same_label_3d_distance_m",
            )
        },
        "vertical_ground_cleanup": {
            key: cleanup[key]
            for key in (
                "enabled",
                "minimum_vertical_span_m",
                "maximum_ground_height_m",
                "minimum_elevated_cluster_points",
            )
        },
        "tooling": {
            name: _reference(repository / relative_path)
            for name, relative_path in REQUIRED_TOOLING_PATHS.items()
        },
        "shared_evidence": {
            "ground_pair_audit": _reference(arguments.ground_pair_audit),
            "ground_pair_dataset_id": arguments.ground_pair_dataset_id,
        },
        "datasets": [
            _dataset_entry(
                "laguna_jul26_run2",
                arguments.run2_prefix,
                arguments.run2_raw_bag,
                arguments.run2_decoded_bag,
                bag_hasher,
            ),
            _dataset_entry(
                "laguna_jul26_run1",
                arguments.run1_prefix,
                arguments.run1_raw_bag,
                arguments.run1_decoded_bag,
                bag_hasher,
            ),
        ],
    }


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run2-prefix", type=Path, required=True)
    parser.add_argument("--run2-raw-bag", type=Path, required=True)
    parser.add_argument("--run2-decoded-bag", type=Path, required=True)
    parser.add_argument("--run1-prefix", type=Path, required=True)
    parser.add_argument("--run1-raw-bag", type=Path, required=True)
    parser.add_argument("--run1-decoded-bag", type=Path, required=True)
    parser.add_argument("--ground-pair-audit", type=Path, required=True)
    parser.add_argument(
        "--ground-pair-dataset-id",
        choices=("laguna_jul26_run2", "laguna_jul26_run1"),
        required=True,
    )
    parser.add_argument(
        "--canonical-config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "config"
        / "laguna_segmentation.yaml",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = argument_parser().parse_args(argv)
    output = arguments.output.resolve()
    if output.exists():
        print(f"refusing to overwrite manifest: {output}", file=sys.stderr)
        return 1
    try:
        manifest = build_manifest(arguments)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"Stage A manifest error: {error}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
