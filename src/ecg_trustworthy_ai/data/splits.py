from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(frozen=True)
class Partition:
    train: Any
    calibration: Any
    test: Any


def patient_level_partition(metadata: object) -> Partition:
    # Import lazily to keep module data dependencies explicit.
    import pandas as pd

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame")
    required = {"patient_id", "strat_fold"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata lacks required columns: {sorted(missing)}")
    if metadata["patient_id"].isna().any():
        raise ValueError("metadata contains missing patient_id values")

    folds = pd.to_numeric(metadata["strat_fold"], errors="raise")
    observed_folds = set(folds.dropna().astype(int).tolist())
    if observed_folds != set(range(1, 11)):
        raise ValueError(
            "metadata must contain exactly the official folds 1 through 10"
        )
    train = metadata[folds.isin(range(1, 9)).to_numpy()].copy()
    calibration = metadata[folds.eq(9).to_numpy()].copy()
    test = metadata[folds.eq(10).to_numpy()].copy()

    validate_partitions(train, calibration, test)
    return Partition(train=train, calibration=calibration, test=test)


def validate_partitions(train: object, calibration: object, test: object) -> None:
    import pandas as pd

    frames = (train, calibration, test)
    if any(not isinstance(frame, pd.DataFrame) for frame in frames):
        raise TypeError("partition members must be pandas DataFrames")
    ids = [set(frame["patient_id"].dropna()) for frame in frames]
    for left in range(3):
        for right in range(left + 1, 3):
            overlap = ids[left].intersection(ids[right])
            if overlap:
                raise ValueError(
                    f"patient leakage between partitions: {len(overlap)} patient_ids"
                )


def save_split_manifest(partition: Partition, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "train": sorted(str(value) for value in partition.train["ecg_id"].tolist()),
        "calibration": sorted(str(value) for value in partition.calibration["ecg_id"].tolist()),
        "test": sorted(str(value) for value in partition.test["ecg_id"].tolist()),
    }
    with (output / "patient_level_split.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
