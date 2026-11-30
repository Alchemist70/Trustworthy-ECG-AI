from pathlib import Path

import pandas as pd


def load_ptbxl_metadata(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = root.resolve()
    database_path = root / "ptbxl_database.csv"
    statements_path = root / "scp_statements.csv"
    if not database_path.is_file():
        raise FileNotFoundError(database_path)
    if not statements_path.is_file():
        raise FileNotFoundError(statements_path)

    metadata = pd.read_csv(database_path, index_col="ecg_id")
    statements = pd.read_csv(statements_path, index_col=0)
    return metadata, statements
