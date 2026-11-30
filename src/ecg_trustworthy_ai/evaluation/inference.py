from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.special import expit

from ecg_trustworthy_ai.data.dataset import PTBXL_LEAD_NAMES
from ecg_trustworthy_ai.data.labels import (
    SUPERCLASSES,
    generate_multilabel_targets,
    load_diagnostic_mapping,
)
from ecg_trustworthy_ai.data.preprocessing_standardizer import LeadwiseStandardizer
from ecg_trustworthy_ai.models.baseline import ECGConvBaseline


@dataclass(frozen=True)
class BaselineBundle:
    run_directory: Path
    model: ECGConvBaseline
    config: dict[str, Any]
    run_metadata: dict[str, Any]
    normalization_stats: dict[str, Any]
    standardizer: LeadwiseStandardizer
    checkpoint_sha256: str


@dataclass(frozen=True)
class ValidationPredictions:
    ecg_ids: np.ndarray
    patient_ids: np.ndarray
    ages: np.ndarray
    sex_codes: np.ndarray
    targets: np.ndarray
    logits: np.ndarray
    scores: np.ndarray


def _read_validation_metadata(dataset_root: Path) -> pd.DataFrame:
    selected_columns = (
        "ecg_id",
        "patient_id",
        "strat_fold",
        "scp_codes",
        "filename_lr",
        "age",
        "sex",
    )
    rows: list[dict[str, str]] = []
    with (dataset_root / "ptbxl_database.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as source:
        reader = csv.reader(source)
        header = next(reader)
        positions = {name: header.index(name) for name in selected_columns}
        fold_index = positions["strat_fold"]
        for row in reader:
            if row[fold_index] == "9":
                rows.append({name: row[positions[name]] for name in selected_columns})
    if not rows:
        raise ValueError("no fold-9 metadata rows were found")
    validation = pd.DataFrame.from_records(rows, columns=selected_columns)
    for column in ("ecg_id", "patient_id", "age", "sex"):
        validation[column] = pd.to_numeric(validation[column], errors="raise")
    return validation.set_index("ecg_id")


def load_baseline_bundle(
    baseline_run: Path,
    expected_checkpoint_sha256: str | None = None,
) -> BaselineBundle:
    run_metadata = json.loads((baseline_run / "run_metadata.json").read_text(encoding="utf-8"))
    if run_metadata.get("status") != "completed":
        raise ValueError("baseline run is not marked completed")
    if run_metadata.get("test_fold_used_for_training_or_model_selection") is not False:
        raise ValueError("baseline metadata does not establish a validation-only selection run")
    config_path = baseline_run / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if config_hash != run_metadata.get("config_sha256"):
        raise ValueError("baseline config hash does not match run metadata")
    if config["model"]["name"] != "ecg_conv_baseline" or config["model"]["num_labels"] != 5:
        raise ValueError("unsupported baseline architecture or label count")
    if int(config["dataset"]["sampling_rate"]) != 100:
        raise ValueError("baseline evaluation requires the 100 Hz input configuration")

    normalization_stats = json.loads(
        (baseline_run / "normalization_stats.json").read_text(encoding="utf-8")
    )
    if normalization_stats.get("fit_partition") != "training folds 1-8 only":
        raise ValueError("normalization statistics were not fit on training folds only")
    if int(normalization_stats.get("fit_ecg_records", -1)) != int(
        run_metadata["training_records"]
    ):
        raise ValueError("normalization training-record count disagrees with run metadata")
    if tuple(normalization_stats.get("lead_order", ())) != PTBXL_LEAD_NAMES:
        raise ValueError("normalization lead order does not match PTB-XL")
    standardizer = LeadwiseStandardizer(
        np.asarray(
            [normalization_stats["mean_mV"][lead] for lead in PTBXL_LEAD_NAMES],
            dtype=np.float32,
        ),
        np.asarray(
            [normalization_stats["std_mV"][lead] for lead in PTBXL_LEAD_NAMES],
            dtype=np.float32,
        ),
    )

    checkpoint_path = baseline_run / "checkpoint_best.pt"
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if expected_checkpoint_sha256 and checkpoint_hash != expected_checkpoint_sha256:
        raise ValueError("baseline checkpoint hash does not match the audit report")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("epoch") != run_metadata.get("best_epoch"):
        raise ValueError("checkpoint epoch does not match selected epoch in run metadata")
    if tuple(checkpoint.get("label_order", ())) != SUPERCLASSES:
        raise ValueError("checkpoint label order does not match the project target order")
    if checkpoint.get("config") != config:
        raise ValueError("checkpoint configuration does not match saved baseline config")
    class_balance = json.loads(
        (baseline_run / "class_balance.json").read_text(encoding="utf-8")
    )
    expected_weights = [
        float(class_balance["positive_weight"][label])
        for label in SUPERCLASSES
    ]
    checkpoint_weights = np.asarray(
        checkpoint.get("training_positive_weight", []), dtype=np.float64
    )
    if checkpoint_weights.shape != (len(SUPERCLASSES),) or not np.allclose(
        checkpoint_weights, expected_weights, rtol=0.0, atol=1e-6
    ):
        raise ValueError("checkpoint class weights disagree with the saved class balance")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not all(
        torch.isfinite(value).all().item()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ):
        raise ValueError("checkpoint parameters are absent or non-finite")
    model = ECGConvBaseline(num_labels=len(SUPERCLASSES))
    model.load_state_dict(state, strict=True)
    model.eval()
    return BaselineBundle(
        run_directory=baseline_run.resolve(),
        model=model,
        config=config,
        run_metadata=run_metadata,
        normalization_stats=normalization_stats,
        standardizer=standardizer,
        checkpoint_sha256=checkpoint_hash,
    )


def _validation_cache_identity_hashes(
    metadata: pd.DataFrame,
    dataset_root: Path,
) -> tuple[str, str]:
    ids = metadata.index.to_numpy(dtype=np.int64)
    legacy_identity = hashlib.sha256(
        json.dumps(ids.tolist(), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    identity_data: dict[str, Any] = {
        "record_ids": [int(value) for value in ids],
        "waveform_paths": metadata["filename_lr"].astype(str).tolist(),
    }
    manifest_path = dataset_root / "SHA256SUMS.txt"
    if manifest_path.is_file():
        identity_data["checksum_manifest_sha256"] = hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest()
    full_identity = hashlib.sha256(
        json.dumps(identity_data, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return legacy_identity, full_identity


def _verify_validation_cache(
    metadata: pd.DataFrame,
    cache_path: Path,
    progress_path: Path,
    dataset_root: Path,
) -> np.ndarray:
    ids = metadata.index.to_numpy(dtype=np.int64)
    if not cache_path.is_file() or not progress_path.is_file():
        raise FileNotFoundError("complete raw validation waveform cache is required")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if int(progress.get("completed_records", -1)) != len(ids) or int(
        progress.get("total_records", -1)
    ) != len(ids):
        raise ValueError("validation cache is incomplete or has a different record count")
    legacy_identity, full_identity = _validation_cache_identity_hashes(
        metadata,
        dataset_root,
    )
    cache_identity = progress.get("record_ids_sha256")
    if cache_identity not in {legacy_identity, full_identity}:
        raise ValueError("validation cache record order does not match the partition")
    signals = np.load(cache_path, mmap_mode="r")
    if signals.shape != (len(ids), 12, 1000) or signals.dtype != np.float32:
        signals._mmap.close()
        raise ValueError(f"validation cache has invalid shape or dtype: {signals.shape}")
    sample_indices = sorted(set((0, len(ids) // 2, len(ids) - 1)))
    try:
        import wfdb

        for index in sample_indices:
            row = metadata.iloc[index]
            record = wfdb.rdrecord(str(dataset_root / str(row["filename_lr"])))
            signal = np.asarray(record.p_signal, dtype=np.float32)
            if (
                float(record.fs) != 100.0
                or tuple(record.sig_name) != PTBXL_LEAD_NAMES
                or list(record.units) != ["mV"] * 12
                or signal.shape != (1000, 12)
                or not np.isfinite(signal).all()
                or not np.array_equal(signals[index], signal.T)
            ):
                raise ValueError(
                    f"cached record disagrees with validated WFDB source at ECG ID {ids[index]}"
                )
    except Exception:
        signals._mmap.close()
        raise
    return signals


def predict_partition(
    bundle: BaselineBundle,
    dataset_root: Path,
    cache_dir: Path,
    partition: str,
    batch_size: int = 32,
) -> ValidationPredictions:
    if partition != "validation":
        raise ValueError(
            "this evaluation entry point only permits validation fold 9; "
            "test fold 10 remains sealed pending explicit authorization"
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dataset_root = dataset_root.resolve()
    checksum_manifest = dataset_root / "SHA256SUMS.txt"
    if not checksum_manifest.is_file():
        raise FileNotFoundError(f"PTB-XL checksum manifest is missing: {checksum_manifest}")
    checksum_hash = hashlib.sha256(checksum_manifest.read_bytes()).hexdigest()
    if checksum_hash != bundle.run_metadata.get("checksum_manifest_sha256"):
        raise ValueError("PTB-XL checksum manifest differs from the baseline training run")
    validation = _read_validation_metadata(dataset_root)
    split_manifest = json.loads(
        (bundle.run_directory / "split_manifest.json").read_text(encoding="utf-8")
    )
    expected_ids = np.asarray(split_manifest["validation_ecg_ids"], dtype=np.int64)
    if not np.array_equal(validation.index.to_numpy(dtype=np.int64), expected_ids):
        raise ValueError("fold-9 metadata identifiers differ from the saved baseline split")
    targets_by_row = generate_multilabel_targets(
        validation["scp_codes"],
        load_diagnostic_mapping(dataset_root / "scp_statements.csv"),
        confidence_threshold=50.0,
    )
    targets = np.asarray(
        [[target[label] for label in SUPERCLASSES] for target in targets_by_row],
        dtype=np.float32,
    )
    cache_path = cache_dir / "validation.npy"
    progress_path = cache_dir / "validation.progress.json"
    cached_signals = _verify_validation_cache(
        validation,
        cache_path,
        progress_path,
        dataset_root,
    )
    logits_batches: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(validation), batch_size):
                end = min(start + batch_size, len(validation))
                batch = np.array(cached_signals[start:end], dtype=np.float32, copy=True)
                standardized = (
                    batch - bundle.standardizer.mean[None, :, None]
                ) / bundle.standardizer.std[None, :, None]
                logits = bundle.model(torch.from_numpy(standardized))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"non-finite logits in validation batch {start}:{end}")
                logits_batches.append(logits.cpu().numpy())
    finally:
        cached_signals._mmap.close()
    logits_array = np.concatenate(logits_batches)
    scores = expit(logits_array)
    return ValidationPredictions(
        ecg_ids=validation.index.to_numpy(dtype=np.int64),
        patient_ids=validation["patient_id"].to_numpy(),
        ages=pd.to_numeric(validation["age"], errors="coerce").to_numpy(dtype=np.float64),
        sex_codes=pd.to_numeric(validation["sex"], errors="coerce").to_numpy(dtype=np.float64),
        targets=targets,
        logits=logits_array,
        scores=scores,
    )
