import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_trustworthy_ai.data.labels import SUPERCLASSES, generate_multilabel_targets, load_diagnostic_mapping
from ecg_trustworthy_ai.data.metadata import load_ptbxl_metadata
from ecg_trustworthy_ai.data.validation import validate_dataset_files, validate_metadata
from ecg_trustworthy_ai.data.splits import patient_level_partition, save_split_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    missing = validate_dataset_files(args.root)
    if missing:
        print("Dataset validation gate FAILED:")
        for path in missing:
            print(f"- missing: {path}")
        raise SystemExit(2)

    try:
        metadata, statements = load_ptbxl_metadata(args.root)
    except (FileNotFoundError, OSError) as exc:
        raise SystemExit(f"Dataset validation gate FAILED: {exc}") from exc
    errors = validate_metadata(metadata.reset_index())
    if errors:
        raise SystemExit("\n".join(errors))
    mapping = load_diagnostic_mapping(args.root / "scp_statements.csv")
    targets = generate_multilabel_targets(
        metadata["scp_codes"],
        mapping,
        confidence_threshold=50.0,
    )
    partition = patient_level_partition(metadata.reset_index())
    save_split_manifest(partition, PROJECT_ROOT / "data" / "splits")

    dat100 = list((args.root / "records100").glob("*/*.dat")) if (args.root / "records100").is_dir() else []
    dat500 = list((args.root / "records500").glob("*/*.dat")) if (args.root / "records500").is_dir() else []
    problems = []
    for _, row in metadata.iterrows():
        if not (args.root / f"{row['filename_lr']}.dat").is_file():
            problems.append({"ecg_id": int(row.name), "reason": "missing 100 Hz .dat"})
        if not (args.root / f"{row['filename_lr']}.hea").is_file():
            problems.append({"ecg_id": int(row.name), "reason": "missing 100 Hz .hea"})

    report = {
        "release": "1.0.3",
        "root": "data/raw/ptbxl",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_rows": int(len(metadata)),
        "patient_count": int(metadata["patient_id"].nunique()),
        "records100_dat_count": len(dat100),
        "records500_dat_count": len(dat500),
        "problems": problems[:100],
        "problem_count": len(problems),
        "partitions": {
            "train": len(partition.train),
            "calibration": len(partition.calibration),
            "test": len(partition.test),
        },
    }
    report_path = Path("data/processed/dataset_validation_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validation report: {report_path}")

    print(f"Records: {len(metadata)}")
    print(f"Patients: {metadata['patient_id'].nunique()}")
    print(f"Superclasses: {SUPERCLASSES}")
    print(f"Train: {len(partition.train)}; calibration: {len(partition.calibration)}; test: {len(partition.test)}")
    print(f"Target rows: {len(targets)}")


if __name__ == "__main__":
    main()
