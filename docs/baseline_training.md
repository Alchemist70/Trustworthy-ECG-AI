# Conv1D Baseline Training

Run the full configured experiment from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py --config configs\baseline.yaml
```

The trainer uses PTB-XL 1.0.3 `filename_lr` recordings at 100 Hz, with targets
in the order NORM, MI, STTC, CD, HYP and the prespecified 50% SCP-likelihood
threshold. Folds 1-8 are training data and fold 9 is validation data. Train and
validation patient IDs must be disjoint. The trainer does not load fold-10
waveforms or generate fold-10 targets or metrics.
It uses the released waveform processing as provided and applies no additional
filtering.

Per-lead population means and standard deviations are fit from training-fold
waveforms only. Persistent memory-mapped waveform caches avoid repeated WFDB reads and resume
at the last flushed cache batch if acquisition is interrupted. Normalization
is applied in memory as batches are read; cached source recordings remain
unmodified. The default cache is `data/interim/ptbxl_baseline_cache` and can be
overridden with `--cache-dir`. Imbalance is handled with
`BCEWithLogitsLoss(pos_weight=negative_count/positive_count)`, computed from
training targets only. Checkpoint selection uses fold-9 macro AUROC, averaging
only labels for which AUROC is defined. The fixed 0.5 sigmoid threshold is used
for threshold-dependent validation metrics; it is not tuned on fold 9.

Each run gets a new directory under `runs/` (Git-ignored) with:

- `config.yaml`, `run_metadata.json`, and train/validation-only
  `split_manifest.json`;
- `normalization_stats.json` and `class_balance.json`;
- `training_log.jsonl`, `checkpoint_best.pt`, and `checkpoint_last.pt`;
- `validation_metrics.json` and `validation_predictions.csv`.

The positive-weighted objective is intended to address class imbalance; its
sigmoid outputs are not claimed to be calibrated probabilities. Calibration,
robustness experiments, and test-fold evaluation are outside this baseline
milestone.
