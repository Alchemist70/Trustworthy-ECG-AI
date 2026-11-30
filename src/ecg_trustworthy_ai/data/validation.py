from pathlib import Path
import pandas as pd

REQUIRED_METADATA_COLUMNS = {
    "ecg_id",
    "patient_id",
    "strat_fold",
    "scp_codes",
}


def validate_dataset_files(root: Path) -> list[str]:
    required = [
        root / "ptbxl_database.csv",
        root / "scp_statements.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    records100 = root / "records100"
    if not records100.is_dir():
        missing.append(str(records100))
    if missing:
        return missing
    return []


def validate_metadata(metadata: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_METADATA_COLUMNS - set(metadata.columns)
    if missing:
        errors.append(f"missing metadata columns: {sorted(missing)}")
    if "ecg_id" in metadata and metadata["ecg_id"].duplicated().any():
        errors.append("duplicate ecg_id values")
    if "patient_id" in metadata and metadata["patient_id"].isna().any():
        errors.append("missing patient_id values")
    if "strat_fold" in metadata:
        folds = set(pd.to_numeric(metadata["strat_fold"], errors="coerce").dropna())
        if not set(range(1, 11)).issubset(folds):
            errors.append("metadata does not contain all official folds 1 through 10")
    return errors
