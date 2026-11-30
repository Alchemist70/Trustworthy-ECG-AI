# Trustworthy ECG AI

Reproducible research pipeline for multilabel 12-lead ECG classification on PTB-XL.
The project studies discrimination, probability calibration, selective prediction,
robustness, and subgroup behaviour. It does not establish clinical safety or
deployment readiness.

## Status

The repository is in active research development. PTB-XL raw data are stored
locally and excluded from Git. The Conv1D baseline trainer uses the official
100 Hz records with folds 1-8 for training and fold 9 for validation; fold 10
remains sealed.

## Setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,analysis]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\train_baseline.py --config configs\baseline.yaml
```

The full configured run trains for 30 epochs on CPU. It writes its checkpoint,
epoch log, fold-9 predictions and metrics, normalization statistics, and
configuration under a new `runs\ptbxl_conv1d_*` directory. A short run can be
requested explicitly with `--epochs N`; such a run is not the configured
baseline experiment.

Run the validation-only trustworthiness analysis on the frozen baseline:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --partition validation
```

This command accepts no test partition. It produces fold-9 calibration,
selective prediction, robustness, subgroup, error-analysis, and patient-cluster
bootstrap artifacts under a new `runs\trustworthiness_eval_*` directory. See
`docs\validation_evaluation_protocol.md` for the fixed methods and the explicit
approval gate required before any future fold-10 evaluation.

## Structure

- `src/ecg_trustworthy_ai/`: reusable package code
- `scripts/`: command-line workflows
- `configs/`: experiment definitions
- `docs/`: protocol, data documentation, and reporting records
- `tests/`: deterministic unit and integration tests
- `data/`: local data only; external datasets are not committed

## Primary endpoint

Macro-averaged area under the receiver-operating-characteristic curve (AUROC)
across NORM, MI, STTC, CD, and HYP on test fold 10, with patient-level
bootstrap confidence intervals and no patient leakage.
