# Data

External data is not committed. The local baseline acquisition contains only
the 100 Hz PTB-XL v1.0.3 waveforms; the source dataset also offers 500 Hz
recordings, which this procedure intentionally does not download.

## Acquisition

The acquisition helper is dry-run by default:

```powershell
.\.venv\Scripts\python.exe scripts/download_ptbxl.py --destination data/raw/ptbxl --release 1.0.3
```

Install the optional AWS CLI dependency and review the dry-run commands:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[data-download]"
.\.venv\Scripts\python.exe scripts/download_ptbxl.py --destination data/raw/ptbxl --release 1.0.3 --execute
```

The helper uses anonymous AWS CLI sync from PhysioNet's documented public S3
bucket. It does not delete destination files. It fetches metadata, release
support files, and `records100/` only.

After transfer, validate every expected header/data pair and official SHA-256:

```powershell
.\.venv\Scripts\python.exe scripts/validate_ptbxl_download.py --root data/raw/ptbxl
```

The full validation report is written to
`data/processed/dataset_validation_report.json`. Raw data and generated
validation/split files are excluded from Git.

Expected layout:

```text
data/raw/ptbxl/
  ptbxl_database.csv
  scp_statements.csv
  records100/
  LICENSE.txt
  RECORDS
  SHA256SUMS.txt
data/interim/
data/processed/
data/splits/
```

Do not copy identifiable or sensitive metadata outside the local project.
