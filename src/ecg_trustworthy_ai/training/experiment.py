from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ecg_trustworthy_ai.data.dataset import PTBXLDataset, PTBXL_LEAD_NAMES
from ecg_trustworthy_ai.data.labels import (
    SUPERCLASSES,
    generate_multilabel_targets,
    load_diagnostic_mapping,
)
from ecg_trustworthy_ai.data.metadata import load_ptbxl_metadata
from ecg_trustworthy_ai.data.preprocessing_standardizer import LeadwiseStandardizer
from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics
from ecg_trustworthy_ai.models.baseline import ECGConvBaseline
from ecg_trustworthy_ai.reproducibility import seed_everything
from ecg_trustworthy_ai.training.train import train_one_epoch


class _CachedECGDataset(Dataset):
    def __init__(
        self,
        signals_path: Path,
        targets: np.ndarray,
        standardizer: LeadwiseStandardizer,
    ) -> None:
        self.signals = np.load(signals_path, mmap_mode="r")
        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32).copy())
        self.mean = standardizer.mean
        self.std = standardizer.std
        if self.signals.shape != (len(self.targets), 12, 1000):
            raise ValueError(f"invalid cached signal shape: {self.signals.shape}")

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = np.array(self.signals[index], dtype=np.float32, copy=True)
        signal = (signal - self.mean[:, None]) / self.std[:, None]
        return torch.from_numpy(signal), self.targets[index]

    def close(self) -> None:
        self.signals._mmap.close()


class _PersistentCacheDirectory:
    def __init__(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.name = str(path)

    def cleanup(self) -> None:
        # Keep the cache available for interruption recovery and reproducible reruns.
        pass


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    _write_json(temporary_path, value)
    os.replace(temporary_path, path)


def _targets_for(metadata: pd.DataFrame, mapping: dict[str, str]) -> np.ndarray:
    mapped = generate_multilabel_targets(
        metadata["scp_codes"],
        mapping,
        confidence_threshold=50.0,
    )
    targets = np.asarray(
        [[row[label] for label in SUPERCLASSES] for row in mapped],
        dtype=np.float32,
    )
    if targets.shape != (len(metadata), len(SUPERCLASSES)):
        raise ValueError("generated targets have an unexpected shape")
    return targets


def _cache_recordings(
    source: PTBXLDataset,
    output_path: Path,
    workers: int,
) -> None:
    progress_path = output_path.with_suffix(".progress.json")
    record_ids = (
        [int(value) for value in source.metadata.index]
        if hasattr(source, "metadata")
        else list(range(len(source)))
    )
    legacy_identity = hashlib.sha256(
        json.dumps(record_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    identity_data: dict[str, Any] = {"record_ids": record_ids}
    if hasattr(source, "metadata"):
        identity_data["waveform_paths"] = source.metadata[
            "filename_lr" if source.sampling_rate == 100 else "filename_hr"
        ].astype(str).tolist()
    checksum_path = source.root / "SHA256SUMS.txt" if hasattr(source, "root") else None
    if checksum_path is not None and checksum_path.is_file():
        identity_data["checksum_manifest_sha256"] = hashlib.sha256(
            checksum_path.read_bytes()
        ).hexdigest()
    identity = hashlib.sha256(
        json.dumps(identity_data, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected_shape = (len(source), 12, 1000)
    if output_path.exists():
        cached = np.load(output_path, mmap_mode="r+")
        if cached.shape != expected_shape or cached.dtype != np.float32:
            cached._mmap.close()
            raise ValueError(f"invalid waveform cache at {output_path}")
    else:
        cached = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.float32,
            shape=expected_shape,
        )
        cached.flush()
    legacy_progress_identity = False
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        completed = int(progress["completed_records"])
        if not 0 <= completed <= len(source):
            cached._mmap.close()
            raise ValueError(f"invalid cache progress marker at {progress_path}")
        progress_identity = progress.get("record_ids_sha256")
        if progress_identity == legacy_identity:
            legacy_progress_identity = True
        elif progress_identity != identity:
            cached._mmap.close()
            raise ValueError(f"cache record IDs do not match {progress_path}")
    else:
        populated = np.any(cached != 0, axis=(1, 2))
        empty = np.flatnonzero(~populated)
        completed = int(empty[0]) if len(empty) else len(source)
        if np.any(populated[completed:]):
            cached._mmap.close()
            raise ValueError("legacy waveform cache has a non-contiguous populated region")
        if completed:
            for index in sorted(set((0, completed // 2, completed - 1))):
                signal, _ = source[index]
                if not np.array_equal(cached[index], signal.numpy()):
                    cached._mmap.close()
                    raise ValueError(
                        f"legacy waveform cache mismatch at record index {index}"
                    )
        _write_json_atomic(
            progress_path,
            {
                "completed_records": completed,
                "total_records": len(source),
                "record_ids_sha256": identity,
            },
        )

    if completed:
        for index in sorted(set((0, completed // 2, completed - 1))):
            signal, _ = source[index]
            if not np.array_equal(cached[index], signal.numpy()):
                cached._mmap.close()
                raise ValueError(f"cached waveform mismatch at record index {index}")
    if legacy_progress_identity:
        _write_json_atomic(
            progress_path,
            {
                "completed_records": completed,
                "total_records": len(source),
                "record_ids_sha256": identity,
            },
        )

    def load_signal(index: int) -> tuple[int, np.ndarray]:
        signal, _ = source[index]
        return index, signal.numpy()

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(completed, len(source), 64):
                end = min(start + 64, len(source))
                for index, signal in executor.map(load_signal, range(start, end)):
                    cached[index] = signal
                completed = end
                cached.flush()
                _write_json_atomic(
                    progress_path,
                    {
                        "completed_records": completed,
                        "total_records": len(source),
                        "record_ids_sha256": identity,
                    },
                )
                if completed % 1024 < (end - start) or completed == len(source):
                    print(f"Loaded {completed}/{len(source)} recordings into cache.")
        cached.flush()
    finally:
        cached._mmap.close()


def _fit_standardizer(training_cache_path: Path) -> LeadwiseStandardizer:
    signals = np.load(training_cache_path, mmap_mode="r")
    try:
        return LeadwiseStandardizer.fit_from_records(
            signals[index] for index in range(len(signals))
        )
    finally:
        signals._mmap.close()


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    count = 0
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for signals, targets in loader:
            signals = signals.to(device)
            targets = targets.to(device)
            logits = model(signals)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("validation loss became non-finite")
            batch_size = len(targets)
            total_loss += float(loss.item()) * batch_size
            count += batch_size
            all_targets.append(targets.cpu().numpy())
            all_probabilities.append(torch.sigmoid(logits).cpu().numpy())
    if not count:
        raise ValueError("validation loader contains no records")
    return (
        total_loss / count,
        np.concatenate(all_targets),
        np.concatenate(all_probabilities),
    )


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def _environment_versions() -> dict[str, str]:
    import importlib.metadata

    packages = ("numpy", "pandas", "scikit-learn", "torch", "wfdb", "PyYAML")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def run_baseline(
    config: dict[str, Any],
    config_path: Path,
    project_root: Path,
    output_dir: Path,
    epochs_override: int | None = None,
    cache_directory: Path | None = None,
) -> Path:
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    if int(dataset_config.get("sampling_rate", 0)) != 100:
        raise ValueError("the baseline requires the configured 100 Hz recordings")
    if dataset_config.get("standardize") is not True:
        raise ValueError("training-only standardization must be enabled")
    if tuple(SUPERCLASSES) != ("NORM", "MI", "STTC", "CD", "HYP"):
        raise ValueError("unexpected diagnostic superclass ordering")
    if int(config.get("model", {}).get("num_labels", 0)) != len(SUPERCLASSES):
        raise ValueError("model.num_labels must be five")

    epochs = int(epochs_override if epochs_override is not None else training_config["epochs"])
    batch_size = int(training_config["batch_size"])
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(training_config.get("weight_decay", 0.0))
    cpu_threads = int(training_config.get("cpu_threads", 2))
    cache_workers = int(training_config.get("cache_workers", 4))
    num_workers = int(training_config.get("num_workers", 0))
    threshold = float(training_config.get("threshold", 0.5))
    seed = int(config["seed"])
    if epochs <= 0 or batch_size <= 0 or cpu_threads <= 0 or cache_workers <= 0:
        raise ValueError(
            "epochs, batch_size, cpu_threads, and cache_workers must be positive"
        )
    if num_workers != 0:
        raise ValueError("the memory-mapped CPU data loader requires num_workers=0")
    if learning_rate <= 0.0 or weight_decay < 0.0:
        raise ValueError("invalid optimizer configuration")
    if threshold != 0.5:
        raise ValueError("the baseline threshold is prespecified as 0.5")
    if cache_directory is None:
        cache_directory = project_root / "data" / "interim" / "ptbxl_baseline_cache"
    elif not cache_directory.is_absolute():
        cache_directory = project_root / cache_directory
    cache_directory = cache_directory.resolve()

    root_value = Path(dataset_config["root"])
    dataset_root = root_value if root_value.is_absolute() else project_root / root_value
    database_path = dataset_root / "ptbxl_database.csv"
    statements_path = dataset_root / "scp_statements.csv"
    for required in (database_path, statements_path, dataset_root / "records100"):
        if not required.exists():
            raise FileNotFoundError(
                f"PTB-XL training preflight failed; missing required path: {required}"
            )

    metadata, _ = load_ptbxl_metadata(dataset_root)
    folds = pd.to_numeric(metadata["strat_fold"], errors="raise")
    train_metadata = metadata.loc[folds.isin(range(1, 9))].copy()
    validation_metadata = metadata.loc[folds.eq(9)].copy()
    if train_metadata.empty or validation_metadata.empty:
        raise ValueError("folds 1-8 and fold 9 must both contain records")
    if train_metadata["patient_id"].isna().any() or validation_metadata["patient_id"].isna().any():
        raise ValueError("training or validation metadata contains missing patient IDs")
    overlap = set(train_metadata["patient_id"]) & set(validation_metadata["patient_id"])
    if overlap:
        raise ValueError(f"patient leakage between train and validation: {len(overlap)} patients")

    mapping = load_diagnostic_mapping(statements_path)
    train_targets = _targets_for(train_metadata, mapping)
    validation_targets = _targets_for(validation_metadata, mapping)
    positive_counts = train_targets.sum(axis=0).astype(np.int64)
    negative_counts = len(train_targets) - positive_counts
    if np.any(positive_counts == 0):
        missing_labels = [
            SUPERCLASSES[index]
            for index in np.flatnonzero(positive_counts == 0)
        ]
        raise ValueError(f"training folds have no positive examples for: {missing_labels}")
    pos_weight = negative_counts.astype(np.float32) / positive_counts.astype(np.float32)

    train_source = PTBXLDataset(train_metadata, dataset_root, train_targets, sampling_rate=100)
    validation_source = PTBXLDataset(
        validation_metadata, dataset_root, validation_targets, sampling_rate=100
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    effective_config = dict(config)
    effective_config["training"] = dict(training_config)
    effective_config["training"]["epochs"] = epochs
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    split_manifest = {
        "dataset_release": "1.0.3",
        "sampling_rate_hz": 100,
        "training_folds": list(range(1, 9)),
        "validation_fold": 9,
        "training_ecg_ids": sorted(int(value) for value in train_metadata.index),
        "validation_ecg_ids": sorted(int(value) for value in validation_metadata.index),
        "fold_10": "sealed; not used for training, selection, or metrics",
    }
    _write_json(output_dir / "split_manifest.json", split_manifest)
    _write_json(
        output_dir / "class_balance.json",
        {
            "label_order": list(SUPERCLASSES),
            "training_positive": {
                name: int(positive_counts[index])
                for index, name in enumerate(SUPERCLASSES)
            },
            "training_negative": {
                name: int(negative_counts[index])
                for index, name in enumerate(SUPERCLASSES)
            },
            "validation_positive": {
                name: int(validation_targets[:, index].sum())
                for index, name in enumerate(SUPERCLASSES)
            },
            "positive_weight": {
                name: float(pos_weight[index])
                for index, name in enumerate(SUPERCLASSES)
            },
            "loss": "BCEWithLogitsLoss with training-fold negative/positive weights",
            "metric_threshold": threshold,
        },
    )

    started_at = datetime.now(timezone.utc)
    run_metadata: dict[str, Any] = {
        "run_id": output_dir.name,
        "status": "preparing",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": None,
        "dataset_release": "1.0.3",
        "dataset_root": root_value.as_posix(),
        "input_sampling_rate_hz": 100,
        "signal_shape": [12, 1000],
        "labels": list(SUPERCLASSES),
        "training_folds": list(range(1, 9)),
        "validation_fold": 9,
        "test_fold_used_for_training_or_model_selection": False,
        "training_records": len(train_metadata),
        "validation_records": len(validation_metadata),
        "patient_overlap_train_validation": 0,
        "seed": seed,
        "deterministic_algorithms": True,
        "device": "cpu",
        "cpu_threads": cpu_threads,
        "cache_workers": cache_workers,
        "epochs_requested": epochs,
        "epochs_completed": 0,
        "optimizer_steps": 0,
        "best_epoch": None,
        "best_validation_macro_auroc": None,
        "selection_metric": "fold-9 macro AUROC; undefined labels omitted from macro",
        "threshold": threshold,
        "normalization_fit_partition": "training folds 1-8 only",
        "config_file": config_path.name,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "cache_directory": (
            cache_directory.relative_to(project_root).as_posix()
            if cache_directory.is_relative_to(project_root)
            else "data/interim/ptbxl_baseline_cache"
        ),
        "checksum_manifest_sha256": (
            hashlib.sha256((dataset_root / "SHA256SUMS.txt").read_bytes()).hexdigest()
            if (dataset_root / "SHA256SUMS.txt").is_file()
            else None
        ),
        "software_versions": _environment_versions(),
        "python_version": platform.python_version(),
    }
    _write_json(output_dir / "run_metadata.json", run_metadata)

    train_loader_dataset: _CachedECGDataset | None = None
    validation_loader_dataset: _CachedECGDataset | None = None
    best_score = -float("inf")
    best_epoch = 0
    optimizer_steps = 0
    try:
        seed_everything(seed, deterministic=True)
        torch.set_num_threads(cpu_threads)
        device = torch.device("cpu")
        cache_manager = _PersistentCacheDirectory(cache_directory)
        try:
            cache_dir = Path(cache_manager.name)
            train_cache_path = cache_dir / "train.npy"
            validation_cache_path = cache_dir / "validation.npy"
            print(f"Caching {len(train_source)} training-fold waveforms.")
            _cache_recordings(train_source, train_cache_path, cache_workers)
            print(f"Caching {len(validation_source)} fold-9 waveforms.")
            _cache_recordings(validation_source, validation_cache_path, cache_workers)

            standardizer = _fit_standardizer(train_cache_path)
            normalization_stats = {
                "method": "per-lead population mean and standard deviation",
                "fit_partition": "training folds 1-8 only",
                "fit_ecg_records": len(train_metadata),
                "fit_samples_per_lead": int(len(train_metadata) * 1000),
                "lead_order": list(PTBXL_LEAD_NAMES),
                "mean_mV": {
                    name: float(standardizer.mean[index])
                    for index, name in enumerate(PTBXL_LEAD_NAMES)
                },
                "std_mV": {
                    name: float(standardizer.std[index])
                    for index, name in enumerate(PTBXL_LEAD_NAMES)
                },
            }
            _write_json(output_dir / "normalization_stats.json", normalization_stats)

            train_loader_dataset = _CachedECGDataset(
                train_cache_path, train_targets, standardizer
            )
            validation_loader_dataset = _CachedECGDataset(
                validation_cache_path, validation_targets, standardizer
            )
            generator = torch.Generator()
            generator.manual_seed(seed)
            train_loader = DataLoader(
                train_loader_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                generator=generator,
            )
            validation_loader = DataLoader(
                validation_loader_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            model = ECGConvBaseline(num_labels=len(SUPERCLASSES)).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.from_numpy(pos_weight).to(device)
            )
            best_checkpoint_path = output_dir / "checkpoint_best.pt"
            last_checkpoint_path = output_dir / "checkpoint_last.pt"
            log_path = output_dir / "training_log.jsonl"

            for epoch in range(1, epochs + 1):
                epoch_started = time.perf_counter()

                def count_optimizer_step() -> None:
                    nonlocal optimizer_steps
                    optimizer_steps += 1

                training_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    pos_weight=criterion.pos_weight,
                    on_optimizer_step=count_optimizer_step,
                )
                validation_loss, validation_y, validation_probabilities = _evaluate(
                    model, validation_loader, criterion, device
                )
                metrics = multilabel_metrics(
                    validation_y,
                    validation_probabilities,
                    list(SUPERCLASSES),
                    threshold=threshold,
                )
                score = metrics.macro_auroc
                if score is None:
                    raise ValueError(
                        "fold-9 AUROC is undefined for every label; checkpoint selection is impossible"
                    )
                epoch_record = {
                    "epoch": epoch,
                    "training_loss": training_loss,
                    "validation_loss": validation_loss,
                    "validation_metrics": asdict(metrics),
                    "optimizer_steps": optimizer_steps,
                    "epoch_duration_seconds": time.perf_counter() - epoch_started,
                }
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(epoch_record, allow_nan=False) + "\n")
                    log.flush()
                print(
                    f"Epoch {epoch}/{epochs}: train_loss={training_loss:.6f}, "
                    f"validation_loss={validation_loss:.6f}, "
                    f"validation_macro_auroc={score:.6f}"
                )

                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_validation_macro_auroc": max(best_score, score),
                    "config": effective_config,
                    "label_order": list(SUPERCLASSES),
                    "normalization_stats": normalization_stats,
                    "training_positive_weight": pos_weight.tolist(),
                    "seed": seed,
                }
                _atomic_torch_save(checkpoint, last_checkpoint_path)
                if score > best_score:
                    best_score = score
                    best_epoch = epoch
                    _atomic_torch_save(checkpoint, best_checkpoint_path)

                run_metadata["status"] = "training"
                run_metadata["epochs_completed"] = epoch
                run_metadata["optimizer_steps"] = optimizer_steps
                run_metadata["best_epoch"] = best_epoch
                run_metadata["best_validation_macro_auroc"] = best_score
                _write_json(output_dir / "run_metadata.json", run_metadata)

            best_checkpoint = torch.load(
                best_checkpoint_path, map_location=device, weights_only=False
            )
            model.load_state_dict(best_checkpoint["model_state_dict"])
            validation_loss, validation_y, validation_probabilities = _evaluate(
                model, validation_loader, criterion, device
            )
            final_metrics = multilabel_metrics(
                validation_y,
                validation_probabilities,
                list(SUPERCLASSES),
                threshold=threshold,
            )
            _write_json(
                output_dir / "validation_metrics.json",
                {
                    "checkpoint": "checkpoint_best.pt",
                    "selected_epoch": best_epoch,
                    "validation_loss": validation_loss,
                    "metrics": asdict(final_metrics),
                },
            )
            prediction_frame = pd.DataFrame(
                {"ecg_id": validation_metadata.index.to_numpy(dtype=np.int64)}
            )
            for index, label in enumerate(SUPERCLASSES):
                prediction_frame[f"y_true_{label}"] = validation_y[:, index].astype(np.int8)
                prediction_frame[f"probability_{label}"] = validation_probabilities[:, index]
            prediction_frame.to_csv(
                output_dir / "validation_predictions.csv", index=False
            )
        finally:
            if train_loader_dataset is not None:
                train_loader_dataset.close()
                train_loader_dataset = None
            if validation_loader_dataset is not None:
                validation_loader_dataset.close()
                validation_loader_dataset = None
            cache_manager.cleanup()

        run_metadata["status"] = "completed"
        run_metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        run_metadata["epochs_completed"] = epochs
        run_metadata["optimizer_steps"] = optimizer_steps
        run_metadata["best_epoch"] = best_epoch
        run_metadata["best_validation_macro_auroc"] = best_score
        run_metadata["normalization_statistics_file"] = "normalization_stats.json"
        run_metadata["checkpoint_files"] = [
            "checkpoint_best.pt",
            "checkpoint_last.pt",
        ]
        _write_json(output_dir / "run_metadata.json", run_metadata)
        return output_dir
    except Exception as exc:
        run_metadata["status"] = "failed"
        run_metadata["failure"] = f"{type(exc).__name__}: {exc}"
        run_metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        log_path = output_dir / "training_log.jsonl"
        if log_path.is_file():
            with log_path.open(encoding="utf-8") as log:
                run_metadata["epochs_completed"] = sum(1 for _ in log)
        run_metadata["optimizer_steps"] = optimizer_steps
        _write_json(output_dir / "run_metadata.json", run_metadata)
        raise
    finally:
        if train_loader_dataset is not None:
            train_loader_dataset.close()
        if validation_loader_dataset is not None:
            validation_loader_dataset.close()
