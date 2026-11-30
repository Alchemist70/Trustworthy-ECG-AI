import pandas as pd

from ecg_trustworthy_ai.data.validation import validate_metadata


def test_validate_metadata_detects_missing_columns() -> None:
    errors = validate_metadata(pd.DataFrame({"ecg_id": [1]}))
    assert errors


def test_100_hz_dataset_does_not_require_500_hz_directory(tmp_path) -> None:
    from ecg_trustworthy_ai.data.validation import validate_dataset_files

    (tmp_path / "records100").mkdir()
    (tmp_path / "ptbxl_database.csv").write_text("ecg_id\n", encoding="utf-8")
    (tmp_path / "scp_statements.csv").write_text("code\n", encoding="utf-8")
    assert validate_dataset_files(tmp_path) == []
