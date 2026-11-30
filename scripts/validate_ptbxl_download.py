import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_trustworthy_ai.data.labels import generate_multilabel_targets, load_diagnostic_mapping
from ecg_trustworthy_ai.data.metadata import load_ptbxl_metadata
from ecg_trustworthy_ai.data.splits import patient_level_partition
from ecg_trustworthy_ai.data.validation import validate_dataset_files, validate_metadata

EXPECTED_LEADS = [
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]


def load_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            checksum, name = parts
            name = name.strip().lstrip("*").lstrip("./").replace("\\", "/")
            checksums[name] = checksum.lower()
    return checksums


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate PTB-XL 1.0.3 metadata, 100 Hz paths, checksums, and sample signals."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dataset_validation_report.json",
    )
    parser.add_argument("--sample-count", type=int, default=20)
    args = parser.parse_args()
    root = args.root.resolve()
    report: dict[str, object] = {
        "release": "1.0.3",
        "source": "https://physionet.org/content/ptb-xl/1.0.3/",
        "data_root": "data/raw/ptbxl",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "waveform_sampling_hz": 100,
        "waveform_format": "WFDB 100 Hz (.dat/.hea), unmodified source files",
        "license": "CC BY 4.0",
        "records500_downloaded_by_this_procedure": False,
        "metadata_rows": 0,
        "unique_ecg_ids": 0,
        "unique_patient_ids": 0,
        "expected_recordings": 0,
        "valid_recordings": 0,
        "records100_dat_files": 0,
        "records100_header_files": 0,
        "total_records100_bytes": 0,
        "missing_data_files": [],
        "missing_header_files": [],
        "empty_files": [],
        "checksum_mismatches": [],
        "missing_checksum_entries": [],
        "unexpected_recording_files": [],
        "invalid_sample_records": [],
        "sample_records_checked": [],
        "dataset_metadata_problems": [],
        "split_counts": {},
        "label_positive_counts": {},
        "unresolved_issues": [],
    }

    required = validate_dataset_files(root)
    if required:
        report["unresolved_issues"] = [f"Missing required path: {path}" for path in required]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    metadata, _ = load_ptbxl_metadata(root)
    metadata_reset = metadata.reset_index()
    report["metadata_rows"] = int(len(metadata))
    report["unique_ecg_ids"] = int(metadata.index.nunique())
    report["unique_patient_ids"] = int(metadata["patient_id"].nunique())
    report["expected_recordings"] = int(len(metadata))
    report["dataset_metadata_problems"] = validate_metadata(metadata_reset)

    issues: list[str] = []
    try:
        mapping = load_diagnostic_mapping(root / "scp_statements.csv")
        targets = generate_multilabel_targets(
            metadata["scp_codes"],
            mapping,
            confidence_threshold=50.0,
        )
        report["label_positive_counts"] = {
            label: int(sum(target[label] for target in targets))
            for label in ("NORM", "MI", "STTC", "CD", "HYP")
        }
    except (ValueError, KeyError) as exc:
        issues.append(f"Label mapping validation failed: {exc}")

    try:
        partitions = patient_level_partition(metadata_reset)
        report["split_counts"] = {
            "train_folds_1_8": int(len(partitions.train)),
            "validation_fold_9": int(len(partitions.calibration)),
            "test_fold_10": int(len(partitions.test)),
            "patient_leakage": False,
        }
    except (TypeError, ValueError, KeyError) as exc:
        issues.append(f"Patient-level split validation failed: {exc}")

    manifest_path = root / "SHA256SUMS.txt"
    checksums = load_checksums(manifest_path)
    expected_names: set[str] = set()
    missing_data: list[dict[str, object]] = []
    missing_headers: list[dict[str, object]] = []
    empty_files: list[str] = []
    checksum_mismatches: list[str] = []
    missing_checksum_entries: list[str] = []
    valid_recordings = 0
    expected_bytes = 0

    for row_number, (ecg_id, row) in enumerate(metadata.iterrows(), start=1):
        relative_stem = PurePosixPath(str(row["filename_lr"]))
        if relative_stem.is_absolute() or ".." in relative_stem.parts:
            issues.append(f"Unsafe filename_lr for ecg_id {ecg_id}")
            continue
        data_name = f"{relative_stem.as_posix()}.dat"
        header_name = f"{relative_stem.as_posix()}.hea"
        expected_names.update((data_name, header_name))
        data_path = root.joinpath(*PurePosixPath(data_name).parts)
        header_path = root.joinpath(*PurePosixPath(header_name).parts)
        pair_valid = True

        for relative_name, path, missing_report in (
            (data_name, data_path, missing_data),
            (header_name, header_path, missing_headers),
        ):
            if not path.is_file():
                missing_report.append({"ecg_id": int(ecg_id), "path": relative_name})
                pair_valid = False
                continue
            size = path.stat().st_size
            expected_bytes += size
            if size == 0:
                empty_files.append(relative_name)
                pair_valid = False
            expected_hash = checksums.get(relative_name)
            if expected_hash is None:
                missing_checksum_entries.append(relative_name)
                pair_valid = False
            elif file_sha256(path) != expected_hash:
                checksum_mismatches.append(relative_name)
                pair_valid = False

        if pair_valid:
            valid_recordings += 1
        if row_number % 2000 == 0:
            print(f"Checked metadata paths and checksums for {row_number}/{len(metadata)} recordings.")

    records100 = root / "records100"
    actual_recording_files = {
        path.relative_to(root).as_posix()
        for path in records100.rglob("*")
        if path.is_file() and path.suffix.lower() in {".dat", ".hea"}
    }
    report["records100_dat_files"] = sum(name.endswith(".dat") for name in actual_recording_files)
    report["records100_header_files"] = sum(name.endswith(".hea") for name in actual_recording_files)
    report["total_records100_bytes"] = int(
        sum(path.stat().st_size for path in records100.rglob("*") if path.is_file())
    )
    report["missing_data_files"] = missing_data
    report["missing_header_files"] = missing_headers
    report["empty_files"] = empty_files
    report["checksum_mismatches"] = checksum_mismatches
    report["missing_checksum_entries"] = missing_checksum_entries
    report["unexpected_recording_files"] = sorted(actual_recording_files - expected_names)
    report["valid_recordings"] = valid_recordings

    try:
        import wfdb

        indices = sorted(set(
            np.linspace(0, max(0, len(metadata) - 1), num=min(args.sample_count, len(metadata)), dtype=int).tolist()
        ))
        sample_errors: list[dict[str, object]] = []
        for index in indices:
            ecg_id = metadata.index[index]
            row = metadata.iloc[index]
            record_path = root / str(row["filename_lr"])
            try:
                record = wfdb.rdrecord(str(record_path))
                signal = np.asarray(record.p_signal)
                errors = []
                if float(record.fs) != 100.0:
                    errors.append(f"sampling_frequency={record.fs}")
                if signal.shape != (1000, 12):
                    errors.append(f"shape={signal.shape}")
                if list(record.sig_name) != EXPECTED_LEADS:
                    errors.append(f"lead_order={record.sig_name}")
                if list(record.units) != ["mV"] * 12:
                    errors.append(f"units={record.units}")
                if not np.isfinite(signal).all():
                    errors.append("signal contains non-finite values")
                if errors:
                    sample_errors.append({"ecg_id": int(ecg_id), "errors": errors})
                else:
                    report["sample_records_checked"].append(int(ecg_id))
            except Exception as exc:
                sample_errors.append({"ecg_id": int(ecg_id), "errors": [str(exc)]})
        report["invalid_sample_records"] = sample_errors
    except ImportError as exc:
        issues.append(f"WFDB is unavailable: {exc}")

    core_checksums = ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "RECORDS")
    core_checksum_results = {}
    for name in core_checksums:
        path = root / name
        expected_hash = checksums.get(name)
        core_checksum_results[name] = bool(
            path.is_file() and expected_hash and file_sha256(path) == expected_hash
        )
        if not core_checksum_results[name]:
            issues.append(f"Required file missing or checksum mismatch: {name}")
    report["core_file_checksum_status"] = core_checksum_results

    if report["dataset_metadata_problems"]:
        issues.extend(report["dataset_metadata_problems"])
    if missing_data or missing_headers or empty_files or checksum_mismatches or missing_checksum_entries:
        issues.append("One or more expected 100 Hz files are missing, empty, unverified, or corrupted.")
    if report["unexpected_recording_files"]:
        issues.append("Unexpected .dat/.hea files exist under records100.")
    if report["invalid_sample_records"]:
        issues.append("One or more representative WFDB recordings failed validation.")
    report["unresolved_issues"] = issues
    report["status"] = "passed" if not issues and valid_recordings == len(metadata) else "failed"

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validation status: {report['status']}")
    print(f"Report: {args.report}")
    print(
        f"Valid recordings: {valid_recordings}/{len(metadata)}; "
        f"missing data: {len(missing_data)}; missing headers: {len(missing_headers)}; "
        f"checksum mismatches: {len(checksum_mismatches)}; "
        f"sample WFDB loads: {len(report['sample_records_checked'])}/{args.sample_count}"
    )
    if issues:
        for issue in issues:
            print("ISSUE:", issue)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
