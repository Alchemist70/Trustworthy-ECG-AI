from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_curve, roc_auc_score
from scipy.special import expit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_trustworthy_ai.data.labels import SUPERCLASSES
from ecg_trustworthy_ai.evaluation.bootstrap import (
    paired_patient_cluster_bootstrap_difference,
    patient_cluster_bootstrap,
)
from ecg_trustworthy_ai.evaluation.calibration import (
    PlattMultilabelCalibration,
    TemperatureScaler,
    calibration_metrics,
)
from ecg_trustworthy_ai.evaluation.error_analysis import (
    top_prediction_shifts,
    validation_error_analysis,
)
from ecg_trustworthy_ai.evaluation.inference import (
    load_baseline_bundle,
    predict_partition,
)
from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics
from ecg_trustworthy_ai.evaluation.robustness import (
    add_baseline_wander,
    add_gaussian_noise,
    add_powerline_interference,
    scale_amplitude,
)
from ecg_trustworthy_ai.evaluation.selective import (
    recording_uncertainty,
    risk_coverage_curve,
)
from ecg_trustworthy_ai.evaluation.subgroups import subgroup_metrics
from ecg_trustworthy_ai.evaluation.thresholds import (
    compare_threshold_metrics,
    select_f1_thresholds,
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _format_optional_metric(value: Any, precision: int = 4) -> str:
    if value is None:
        return "NA"
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"report metric must be finite numeric or None, got {value!r}")
    return f"{value:.{precision}f}"


def _format_interval(interval: Any) -> str:
    if interval is None:
        return "NA"
    if (
        not isinstance(interval, (list, tuple))
        or len(interval) != 2
        or any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in interval)
    ):
        raise ValueError(f"report confidence interval must contain two finite numbers, got {interval!r}")
    return f"[{interval[0]:.4f}, {interval[1]:.4f}]"


def _calibrator_payload(name: str, calibrator: Any) -> dict[str, object]:
    if name == "temperature_shared" or name == "temperature_per_label":
        return {
            "method": "temperature_scaling",
            "mode": calibrator.mode,
            "temperatures": list(calibrator.temperatures),
            "success": calibrator.success,
            "optimizer_messages": list(calibrator.messages),
        }
    if name == "platt_per_label":
        return {
            "method": "per-label Platt sigmoid calibration",
            "slopes": list(calibrator.slopes),
            "intercepts": list(calibrator.intercepts),
            "success": calibrator.success,
            "optimizer_messages": list(calibrator.messages),
            "l2": 1e-4,
        }
    return {"method": "none"}


def _fit_fold_calibrator(name: str, logits: np.ndarray, targets: np.ndarray) -> Any:
    if name == "temperature_shared":
        return TemperatureScaler.fit(logits, targets, mode="shared")
    if name == "temperature_per_label":
        return TemperatureScaler.fit(logits, targets, mode="per_label")
    if name == "platt_per_label":
        return PlattMultilabelCalibration.fit(logits, targets, l2=1e-4)
    raise ValueError(f"unknown calibration method: {name}")


def cross_validated_calibration(
    logits: np.ndarray,
    targets: np.ndarray,
    scores: np.ndarray,
    patient_ids: np.ndarray,
    ecg_ids: np.ndarray,
    n_splits: int = 5,
) -> tuple[dict[str, np.ndarray], dict[str, object], dict[str, object]]:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    scores = np.asarray(scores, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)
    ecg_ids = np.asarray(ecg_ids)
    if (
        logits.ndim != 2
        or logits.shape != targets.shape
        or logits.shape != scores.shape
        or logits.shape[0] == 0
    ):
        raise ValueError("logits, targets, and scores must have matching non-empty 2D shapes")
    if not np.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must contain only finite probabilities in [0, 1]")
    if patient_ids.shape != (len(logits),) or pd.isna(patient_ids).any():
        raise ValueError("patient_ids must contain one non-missing value per record")
    if ecg_ids.shape != (len(logits),) or len(np.unique(ecg_ids)) != len(ecg_ids):
        raise ValueError("ecg_ids must be unique and match the prediction rows")
    if n_splits < 2 or n_splits > len(np.unique(patient_ids)):
        raise ValueError("n_splits must be between 2 and the number of patients")
    if not np.allclose(scores, expit(logits), rtol=1e-6, atol=1e-7):
        raise ValueError("uncalibrated scores must be sigmoid probabilities of logits")

    methods = (
        "uncalibrated",
        "temperature_shared",
        "temperature_per_label",
        "platt_per_label",
    )
    oof: dict[str, np.ndarray] = {"uncalibrated": scores.copy()}
    fold_details: dict[str, object] = {}
    failures: dict[str, str] = {}
    splitter = GroupKFold(n_splits=n_splits)
    cv_splits = list(splitter.split(logits, targets, groups=patient_ids))
    cv_fold_ids = np.zeros(len(logits), dtype=np.int16)
    for fold, (fit_indices, holdout_indices) in enumerate(cv_splits, start=1):
        if set(patient_ids[fit_indices]) & set(patient_ids[holdout_indices]):
            raise ValueError(f"patient overlap in calibration CV fold {fold}")
        if np.any(cv_fold_ids[holdout_indices] != 0):
            raise ValueError("a record was assigned to multiple calibration holdout folds")
        cv_fold_ids[holdout_indices] = fold
    if np.any(cv_fold_ids == 0):
        raise ValueError("some records have no calibration out-of-fold assignment")
    for method in methods[1:]:
        calibrated = np.full_like(scores, np.nan, dtype=np.float64)
        details: list[dict[str, object]] = []
        try:
            for fold, (fit_indices, holdout_indices) in enumerate(cv_splits, start=1):
                calibrator = _fit_fold_calibrator(
                    method,
                    logits[fit_indices],
                    targets[fit_indices],
                )
                if not calibrator.success:
                    raise RuntimeError(
                        f"{method} failed to converge in calibration CV fold {fold}"
                    )
                calibrated[holdout_indices] = calibrator.predict_proba(
                    logits[holdout_indices]
                )
                details.append(
                    {
                        "fold": fold,
                        "fit_records": int(len(fit_indices)),
                        "holdout_records": int(len(holdout_indices)),
                        "fit_patients": int(len(np.unique(patient_ids[fit_indices]))),
                        "holdout_patients": int(len(np.unique(patient_ids[holdout_indices]))),
                        "parameters": _calibrator_payload(method, calibrator),
                    }
                )
            if not np.isfinite(calibrated).all():
                raise FloatingPointError(f"{method} produced incomplete or non-finite OOF scores")
            oof[method] = calibrated
            fold_details[method] = details
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            failures[method] = f"{type(exc).__name__}: {exc}"
            fold_details[method] = {"status": "failed", "reason": failures[method]}

    calibration_summaries = {
        method: asdict(calibration_metrics(targets, oof[method], list(SUPERCLASSES), n_bins=15))
        for method in oof
    }
    available = list(oof)
    selected_method = min(
        available,
        key=lambda method: (
            float(calibration_summaries[method]["macro_log_loss"]),
            methods.index(method),
        ),
    )
    selection = {
        "selection_rule": (
            "minimum patient-grouped 5-fold out-of-fold macro binary log loss; "
            "macro is the unweighted mean of five per-label log losses; "
            "ties prefer uncalibrated, then shared temperature, per-label temperature, Platt"
        ),
        "selected_method": selected_method,
        "selected_oof_macro_log_loss": calibration_summaries[selected_method]["macro_log_loss"],
        "folds": fold_details,
        "failed_methods": failures,
        "assessment": "Out-of-fold validation estimates; calibration parameters use validation fold 9 only.",
    }
    final_parameters: dict[str, object]
    if selected_method == "uncalibrated":
        final_parameters = {"method": "none", "reason": "uncalibrated OOF log loss was lowest"}
    else:
        final_calibrator = _fit_fold_calibrator(selected_method, logits, targets)
        if not final_calibrator.success:
            raise RuntimeError(f"selected calibration method did not converge: {selected_method}")
        final_parameters = _calibrator_payload(selected_method, final_calibrator)
        final_parameters["fit_records"] = int(len(targets))
        final_parameters["fit_patients"] = int(len(np.unique(patient_ids)))
    selection["full_validation_fit_parameters"] = final_parameters
    selection["full_validation_fit_is_not_an_independent_calibration_assessment"] = True
    oof_predictions = pd.DataFrame(
        {"ecg_id": ecg_ids, "calibration_cv_fold": cv_fold_ids}
    )
    for index, label in enumerate(SUPERCLASSES):
        oof_predictions[f"y_true_{label}"] = targets[:, index].astype(np.int8)
        for method, values in oof.items():
            oof_predictions[f"probability_{method}_{label}"] = values[:, index]
    return oof, calibration_summaries, {
        "selection": selection,
        "metrics": calibration_summaries,
        "oof_predictions": oof_predictions,
    }


def _predict_raw_signals(
    model: torch.nn.Module,
    standardizer_mean: np.ndarray,
    standardizer_std: np.ndarray,
    raw_signals: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    results: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(raw_signals), batch_size):
            batch = np.array(raw_signals[start : start + batch_size], dtype=np.float32, copy=True)
            standardized = (batch - standardizer_mean[None, :, None]) / standardizer_std[None, :, None]
            logits = model(torch.from_numpy(standardized))
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"non-finite logits in robustness batch {start}")
            results.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(results)


def run_robustness(
    bundle: Any,
    validation: Any,
    cache_dir: Path,
    batch_size: int,
    bootstrap_resamples: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame, list[dict[str, object]]]:
    cache = np.load(cache_dir / "validation.npy", mmap_mode="r")
    clean = validation.scores
    targets = validation.targets
    settings: list[tuple[str, float, str, Callable[[np.ndarray], np.ndarray]]] = []
    for amplitude in (0.05, 0.1):
        settings.append(
            (
                f"baseline_wander_{amplitude:.2f}mV",
                amplitude,
                "baseline_wander",
                lambda signal, a=amplitude: add_baseline_wander(
                    signal, amplitude=a, frequency_hz=0.33, sampling_hz=100.0
                ),
            )
        )
    for sigma in (0.01, 0.05):
        condition_seed = seed + len(settings) + 1
        generator = np.random.default_rng(condition_seed)
        settings.append(
            (
                f"gaussian_noise_{sigma:.2f}mV",
                sigma,
                "gaussian_noise",
                lambda signal, s=sigma, rng=generator: add_gaussian_noise(signal, s, rng),
            )
        )
    for amplitude in (0.01, 0.03):
        settings.append(
            (
                f"powerline_50Hz_{amplitude:.2f}mV",
                amplitude,
                "powerline_interference",
                lambda signal, a=amplitude: add_powerline_interference(
                    signal, a, frequency_hz=50.0, sampling_hz=100.0, phase=0.0
                ),
            )
        )
    for factor in (0.9, 1.1):
        settings.append(
            (
                f"amplitude_scale_{factor:.1f}",
                factor,
                "amplitude_scale",
                lambda signal, f=factor: scale_amplitude(signal, f),
            )
        )

    records: dict[str, object] = {}
    prediction_columns: dict[str, np.ndarray] = {
        f"y_true_{label}": targets[:, index].astype(np.int8)
        for index, label in enumerate(SUPERCLASSES)
    }
    for index, label in enumerate(SUPERCLASSES):
        prediction_columns[f"probability_clean_{label}"] = clean[:, index]
    clean_metrics = multilabel_metrics(targets, clean, list(SUPERCLASSES))
    for name, value, kind, transform in settings:
        perturb_rng_seed = seed + len(records) + 1
        if kind == "gaussian_noise":
            perturbed = np.empty((len(cache), 12, 1000), dtype=np.float32)
            for start in range(0, len(cache), batch_size):
                end = min(start + batch_size, len(cache))
                perturbed[start:end] = transform(np.array(cache[start:end], copy=True))
        else:
            perturbed = np.empty((len(cache), 12, 1000), dtype=np.float32)
            for start in range(0, len(cache), batch_size):
                end = min(start + batch_size, len(cache))
                perturbed[start:end] = transform(np.array(cache[start:end], copy=True))
        if not np.isfinite(perturbed).all():
            raise FloatingPointError(f"{name} produced non-finite signals")
        probabilities = _predict_raw_signals(
            bundle.model,
            bundle.standardizer.mean,
            bundle.standardizer.std,
            perturbed,
            batch_size,
        )
        metrics = multilabel_metrics(targets, probabilities, list(SUPERCLASSES))
        difference = {
            "macro_auroc": (
                metrics.macro_auroc - clean_metrics.macro_auroc
                if metrics.macro_auroc is not None and clean_metrics.macro_auroc is not None
                else None
            ),
            "macro_average_precision": (
                metrics.macro_average_precision - clean_metrics.macro_average_precision
                if metrics.macro_average_precision is not None
                and clean_metrics.macro_average_precision is not None
                else None
            ),
            "macro_f1_at_0_5": (
                metrics.macro_threshold_metrics["f1"]
                - clean_metrics.macro_threshold_metrics["f1"]
                if metrics.macro_threshold_metrics["f1"] is not None
                and clean_metrics.macro_threshold_metrics["f1"] is not None
                else None
            ),
        }
        paired = paired_patient_cluster_bootstrap_difference(
            targets,
            clean,
            probabilities,
            validation.patient_ids,
            n_resamples=bootstrap_resamples,
            seed=seed + len(records) + 100,
        )
        records[name] = {
            "kind": kind,
            "parameter": value,
            "parameter_unit": "mV" if "mV" in name else ("unitless amplitude ratio" if kind == "amplitude_scale" else None),
            "records": len(targets),
            "sampling_rate_hz": 100,
            "signal_shape": [12, 1000],
            "metrics": asdict(metrics),
            "difference_from_clean": difference,
            "paired_patient_bootstrap_difference": paired,
            "random_seed": perturb_rng_seed if kind == "gaussian_noise" else None,
            "phase_radians": 0.0 if kind == "powerline_interference" else None,
            "frequency_hz": 0.33 if kind == "baseline_wander" else (50.0 if kind == "powerline_interference" else None),
        }
        for index, label in enumerate(SUPERCLASSES):
            prediction_columns[f"probability_{name}_{label}"] = probabilities[:, index]
        if name == "baseline_wander_0.05mV":
            shifts = top_prediction_shifts(
                validation.ecg_ids,
                clean,
                probabilities,
                list(SUPERCLASSES),
                limit=100,
            )
        del perturbed
    cache._mmap.close()
    summary = {
        "partition": "validation fold 9 only",
        "input_units": "mV",
        "transformation_scope": "independent synthetic signal perturbations; original cached signals are never modified",
        "settings": {
            "baseline_wander": "sinusoid, 0.33 Hz, amplitudes 0.05 and 0.10 mV",
            "gaussian_noise": "zero-mean additive samplewise noise, sigma 0.01 and 0.05 mV",
            "powerline_interference": "50 Hz cosine at 100 Hz sample rate, phase 0, amplitudes 0.01 and 0.03 mV; Nyquist limitation applies",
            "amplitude_scale": "multiplicative gains 0.9 and 1.1",
        },
        "limitations": [
            "These controlled synthetic corruptions do not establish robustness to real devices, sites, patients, or clinical distribution shift.",
            "50 Hz interference is at the 100 Hz Nyquist frequency; phase and anti-aliasing behavior in real acquisition chains are not modeled.",
            "Amplitude changes may affect diagnostic interpretation and should not be treated as universally label-preserving.",
            "Paired bootstrap intervals are descriptive validation estimates, not external generalization guarantees.",
        ],
        "conditions": records,
    }
    return summary, pd.DataFrame({"ecg_id": validation.ecg_ids, **prediction_columns}), shifts


def _plot_reliability(
    output_path: Path,
    targets: np.ndarray,
    predictions: dict[str, np.ndarray],
    selected_method: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["uncalibrated"]
    if selected_method != "uncalibrated":
        methods.append(selected_method)
    fig, axes = plt.subplots(1, len(SUPERCLASSES), figsize=(18, 3.8), constrained_layout=True)
    for index, (axis, label) in enumerate(zip(axes, SUPERCLASSES)):
        for method in methods:
            p = predictions[method][:, index]
            y = targets[:, index]
            bins = np.linspace(0.0, 1.0, 16)
            ids = np.minimum(np.digitize(p, bins, right=False) - 1, 14)
            xs: list[float] = []
            ys: list[float] = []
            for bin_index in range(15):
                mask = ids == bin_index
                if mask.any():
                    xs.append(float(p[mask].mean()))
                    ys.append(float(y[mask].mean()))
            axis.plot(xs, ys, marker="o", label=method)
        axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        axis.set_title(label)
        axis.set_xlabel("Mean predicted probability")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        if index == 0:
            axis.set_ylabel("Observed frequency")
        axis.grid(alpha=0.2)
    axes[-1].legend(loc="best", fontsize=7)
    fig.suptitle("Fold-9 reliability (15 equal-width bins; selected method OOF)")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_risk_coverage(output_path: Path, result: dict[str, object]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = result["curves"]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        [row["actual_coverage"] for row in curves],
        [row["hamming_error_risk"] for row in curves],
        marker="o",
        label="Hamming error",
    )
    axis.plot(
        [row["actual_coverage"] for row in curves],
        [row["exact_match_error_risk"] for row in curves],
        marker="s",
        label="Exact-match error",
    )
    axis.set_xlabel("Recording coverage retained")
    axis.set_ylabel("Risk on retained predictions")
    axis.set_title("Validation risk–coverage")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_robustness(output_path: Path, clean: dict[str, Any], conditions: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(conditions)
    values = [
        conditions[name]["metrics"]["macro_auroc"]
        for name in names
    ]
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.axhline(clean["macro_auroc"], linestyle="--", color="black", label="clean")
    axis.plot(range(len(names)), values, marker="o")
    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.set_ylabel("Macro-AUROC")
    axis.set_title("Validation results under synthetic corruptions")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "torch",
        "wfdb",
        "matplotlib",
        "PyYAML",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _write_research_report(
    path: Path,
    baseline_metrics: dict[str, Any],
    calibration: dict[str, Any],
    thresholds: dict[str, Any],
    uncertainty: dict[str, Any],
    robustness: dict[str, Any],
    subgroups: dict[str, Any],
    bootstrap: dict[str, Any],
    audit: dict[str, Any],
    selected_method: str,
) -> None:
    required_keys = {
        "baseline_metrics": (
            baseline_metrics,
            ("macro_auroc", "macro_average_precision", "macro_brier",
             "per_label_auroc", "per_label_average_precision",
             "per_label_brier", "macro_threshold_metrics"),
        ),
        "calibration": (calibration, ("metrics",)),
        "thresholds": (thresholds, ("selected_threshold_metrics",)),
        "uncertainty": (uncertainty, ("recording_error_auroc", "risk_coverage")),
        "robustness": (robustness, ("conditions",)),
        "subgroups": (subgroups, ("groups", "patient_cluster_bootstrap")),
        "bootstrap": (bootstrap, ("metrics", "n_resamples")),
        "audit": (audit, ("checkpoint_sha256", "historical_test_fold_access")),
    }
    for name, (payload, keys) in required_keys.items():
        missing = [key for key in keys if key not in payload]
        if missing:
            raise ValueError(
                f"cannot render research report: {name} is missing required fields {missing}"
            )
    if selected_method not in calibration["metrics"]:
        raise ValueError(
            "cannot render research report: selected calibration method has no metrics"
        )
    if not thresholds["selected_threshold_metrics"].get("per_label"):
        raise ValueError(
            "cannot render research report: per-label threshold metrics are missing"
        )
    if not robustness["conditions"]:
        raise ValueError("cannot render research report: robustness conditions are missing")
    if not bootstrap["metrics"]:
        raise ValueError("cannot render research report: bootstrap metrics are missing")
    for label in SUPERCLASSES:
        for field in ("per_label_auroc", "per_label_average_precision", "per_label_brier"):
            if label not in baseline_metrics[field]:
                raise ValueError(
                    f"cannot render research report: baseline_metrics.{field} lacks {label}"
                )
    for label in SUPERCLASSES:
        if label not in thresholds["selected_threshold_metrics"]["per_label"]:
            raise ValueError(
                f"cannot render research report: threshold metrics lack {label}"
            )

    lines = [
        "# PTB-XL Baseline Trustworthiness Evaluation",
        "",
        "## Executive summary",
        "",
        "Validation-only analysis of the frozen Conv1D baseline. Results are retrospective and do not establish clinical utility, safety, prospective performance, or external generalization.",
        "",
        f"- Baseline fold-9 macro-AUROC: {_format_optional_metric(baseline_metrics['macro_auroc'])}; macro average precision: {_format_optional_metric(baseline_metrics['macro_average_precision'])}; macro Brier: {_format_optional_metric(baseline_metrics['macro_brier'])}.",
        f"- Patient-grouped 5-fold OOF macro-log-loss comparison selected `{selected_method}`; the winner is selected and assessed on the same OOF results, so its reported score is subject to selection optimism.",
        f"- No fold-10 inference or metrics were produced by this evaluation run. Historically, the dataset validator loaded WFDB sample ECG 4609 (fold 10) and hashed the full records100 set; all-fold metadata and prevalence were also inspected. Fold 10 is not strictly untouched; see the scientific audit.",
        "",
        "## Objectives and dataset",
        "",
        "The task is five-label PTB-XL 1.0.3 classification (NORM, MI, STTC, CD, HYP) from 100 Hz, 12-lead, 10-second recordings. Training used official folds 1–8; validation used fold 9 (2,183 recordings). This evaluation filtered the metadata to fold 9 and loaded only fold-9 waveforms for spot validation. Patient-disjoint train/validation status is recorded in baseline run metadata.",
        "",
        "## Baseline and preprocessing",
        "",
        "The checkpoint is the trained ECGConvBaseline Conv1D model. Inputs are in mV, shape (12, 1000), ordered I, II, III, AVR, AVL, AVF, V1–V6. Saved per-lead population normalization statistics were fit on training folds 1–8 only. The baseline uses class-weighted BCEWithLogitsLoss; sigmoid outputs are therefore not assumed calibrated.",
        "",
        f"Checkpoint SHA-256: `{audit['checkpoint_sha256']}`.",
        "",
        "## Baseline validation results",
        "",
        "| Label | AUROC | Average precision | Brier |",
        "|---|---:|---:|---:|",
    ]
    for label in SUPERCLASSES:
        lines.append(
            f"| {label} | {_format_optional_metric(baseline_metrics['per_label_auroc'][label])} | "
            f"{_format_optional_metric(baseline_metrics['per_label_average_precision'][label])} | "
            f"{_format_optional_metric(baseline_metrics['per_label_brier'][label])} |"
        )
    lines += [
        f"| Macro | {_format_optional_metric(baseline_metrics['macro_auroc'])} | {_format_optional_metric(baseline_metrics['macro_average_precision'])} | {_format_optional_metric(baseline_metrics['macro_brier'])} |",
        "",
        "At the unchanged threshold 0.50, macro F1 was "
        f"{_format_optional_metric(baseline_metrics['macro_threshold_metrics']['f1'])}.",
        "",
        "## Calibration",
        "",
        "Uncalibrated scores, shared temperature, per-label temperature, and per-label Platt sigmoid calibration were compared using patient-grouped five-fold out-of-fold predictions on fold 9. Methods were selected by minimum unweighted macro binary log loss; ties prefer the simpler/un-calibrated ordering recorded in the parameter file. ECE uses 15 equal-width bins; ECE depends on binning and is not universally comparable.",
        "",
        "| Method | Macro Brier | Macro log loss | Macro ECE |",
        "|---|---:|---:|---:|",
    ]
    for method, values in calibration["metrics"].items():
        lines.append(
            f"| {method} | {_format_optional_metric(values['macro_brier'])} | "
            f"{_format_optional_metric(values['macro_log_loss'])} | {_format_optional_metric(values['macro_ece'])} |"
        )
    lines += [
        "",
        "Calibration scores in the table are out-of-fold with respect to the calibration map, but the winning method was selected using the same OOF results shown here; its winning log loss and ECE are therefore optimistically selected and are not an unbiased estimate of calibration performance. In addition, the underlying checkpoint/epoch was selected using fold-9 AUROC, so fold-9 calibration CV is conditional on a model already selected using these labels. A nested patient-grouped validation design or a new independent calibration cohort is needed for selection-adjusted estimation. The selected final calibrator is refit on all fold-9 data only to save candidate parameters for a future, explicitly authorized test evaluation; those full-fold fitted predictions are not independent. Temperature scaling changes logit scale only and cannot correct arbitrary class-specific offsets induced by weighted training. Isotonic calibration was not used because rare-label calibration with this validation size could overfit.",
        "",
        "## Uncertainty and selective prediction",
        "",
        "Per-record uncertainty is the mean of the five binary entropies normalized by ln(2). It captures output ambiguity, not epistemic uncertainty or out-of-distribution detection. Records are ranked by ascending entropy; risk is multilabel Hamming error and exact-match error at fixed 0.50.",
        "",
        "| Coverage | Retained records | Hamming risk | Exact-match risk |",
        "|---:|---:|---:|---:|",
    ]
    for row in uncertainty["risk_coverage"]["curves"]:
        lines.append(
            f"| {_format_optional_metric(row['actual_coverage'], 3)} | {row['retained_recordings']} | "
            f"{_format_optional_metric(row['hamming_error_risk'])} | {_format_optional_metric(row['exact_match_error_risk'])} |"
        )
    lines += [
        "",
        f"AUROC of recording uncertainty for flagging any thresholded label error: {_format_optional_metric(uncertainty['recording_error_auroc'])}. This is validation-only and does not imply that uncertainty identifies all errors.",
        "",
        "## Threshold analysis",
        "",
        "Per-label thresholds maximize F1 on fold 9; ties choose the highest threshold. Results at these selected thresholds are resubstitution estimates and likely optimistic. The fixed-0.50 reference and all confusion counts are in `threshold_metrics.json`. The thresholds are not clinical decision thresholds.",
        "",
        "| Label | Selected threshold | F1 | Precision | Recall | Specificity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in thresholds["selected_threshold_metrics"]["per_label"].items():
        lines.append(
            f"| {label} | {_format_optional_metric(row['threshold'])} | {_format_optional_metric(row['f1'])} | "
            f"{_format_optional_metric(row['precision'])} | {_format_optional_metric(row['recall'])} | {_format_optional_metric(row['specificity'])} |"
        )
    lines += [
        "",
        "## Signal-corruption robustness",
        "",
        "Validation signals were independently perturbed in physical mV units; raw cached ECGs remain unchanged. The configured conditions and paired patient-bootstrap differences are in `robustness_metrics.json`. These synthetic perturbations do not establish robustness to real devices/sites or actual distribution shift. The 50 Hz tone is at the 100 Hz Nyquist frequency; phase/anti-aliasing behavior is not modeled. A gain change may also change diagnostic interpretation.",
        "",
        "| Condition | Macro-AUROC | Δ AUROC (95% paired CI) | Macro AP | Δ AP (95% paired CI) | Macro F1@0.5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in robustness["conditions"].items():
        delta = row["difference_from_clean"]
        metrics = row["metrics"]
        paired = row["paired_patient_bootstrap_difference"]["metrics"]
        auc_interval = paired["macro_auroc"]["ci_95_percentile"]
        ap_interval = paired["macro_average_precision"]["ci_95_percentile"]
        lines.append(
            f"| {name} | {_format_optional_metric(metrics['macro_auroc'])} | "
            f"{_format_optional_metric(delta['macro_auroc'], 4)} {_format_interval(auc_interval)} | "
            f"{_format_optional_metric(metrics['macro_average_precision'])} | "
            f"{_format_optional_metric(delta['macro_average_precision'], 4)} {_format_interval(ap_interval)} | "
            f"{_format_optional_metric(metrics['macro_threshold_metrics']['f1'])} |"
        )
    lines += [
        "",
        "## Subgroups and error analysis",
        "",
        "Age groups use ages 0–120 years; the value 300 is treated as an out-of-range sentinel. Sex is summarized by raw codes only; no code-to-category interpretation is assumed. These are exploratory fold-9 summaries; groups below 50 distinct patients are flagged underpowered. No fairness claim is made. ECG IDs only are used in error exports; no patient identifiers are written.",
        "",
        "| Group | Status | Recordings | Patients | Macro-AUROC (95% CI) | Macro AP (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for group_name, group in subgroups["groups"].items():
        auc = group.get("macro_auroc")
        average_precision = group.get("macro_average_precision")
        bootstrap_group = subgroups["patient_cluster_bootstrap"].get(group_name, {})
        auc_ci = bootstrap_group.get("metrics", {}).get("macro_auroc", {}).get("ci_95_percentile")
        ap_ci = bootstrap_group.get("metrics", {}).get("macro_average_precision", {}).get("ci_95_percentile")
        auc_text = (
            f"{auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]"
            if auc is not None and auc_ci is not None
            else "NA"
        )
        average_precision_text = (
            f"{average_precision:.4f} [{ap_ci[0]:.4f}, {ap_ci[1]:.4f}]"
            if average_precision is not None and ap_ci is not None
            else "NA"
        )
        lines.append(
            f"| {group_name} | {group['status']} | {group['recordings']} | "
            f"{group['distinct_patients']} | {auc_text} | {average_precision_text} |"
        )
    lines += [
        "",
        f"Out-of-range or missing age records: {subgroups['age_missing_or_out_of_range_records']}; "
        f"missing sex-code records: {subgroups['sex_missing_records']}.",
        "",
        "Label-specific false positives/negatives, high-confidence errors, and frequent label combinations are in `error_analysis.json` and `error_records.csv`. Error confidence is the score in the wrong thresholded direction, not calibrated or epistemic confidence.",
        "",
        "## Statistical uncertainty",
        "",
        "Baseline confidence intervals use patient-cluster bootstrap resampling (2,000 replicates, seed 2026, 95% percentile intervals). All recordings for a sampled patient are kept together. Replicates with an undefined label AUROC/AP are handled by averaging only defined labels and counted in the report. These validation intervals are not external generalization guarantees.",
        "",
        "| Metric | Estimate | 95% patient-bootstrap interval | Valid / requested |",
        "|---|---:|---:|---:|",
    ]
    for name, row in bootstrap["metrics"].items():
        interval = row["ci_95_percentile"]
        lines.append(
            f"| {name} | {_format_optional_metric(row['estimate'])} | "
            f"{_format_interval(interval)} | "
            f"{row['valid_replicates']} / {bootstrap['n_resamples']} |"
        )
    lines += [
        "",
        "## Reproducibility and limitations",
        "",
        "Run `scripts/evaluate_baseline.py --partition validation` with the recorded baseline run, dataset, and waveform cache. The evaluation config, package versions, hashes, seeds, fold-9 predictions, calibration OOF predictions, and plots are saved with this report. All method selection and fitted settings use fold 9 only.",
        "",
        "The checkpoint was trained using weighted BCE, so the baseline sigmoid scores may be miscalibrated. Calibration methods and F1 thresholds are developed from one validation fold and must not be interpreted as clinical decision settings. Calibration and threshold selection have finite-sample uncertainty. Synthetic perturbations are narrow and not equivalent to real-world shift. Subgroup summaries are confounded exploratory comparisons. No prospective, external, clinical safety, or clinical utility evidence is provided.",
        "",
        "## Test-fold status and proposed evaluation",
        "",
        "This milestone generated no fold-10 predictions or metrics. Strict historical isolation is not possible: prior dataset inspection computed all-fold prevalence, stored fold-10 ECG IDs, and checksum-validated all waveform files. No prior fold-10 model score/evaluation artifact was found in the baseline run. The audit report records this distinction.",
        "",
        "A future one-time test evaluation should use only the frozen best checkpoint SHA-256, current configuration hash, full-fold-9 selected calibrator parameters, fold-9 F1 thresholds plus the fixed 0.50 reference, the listed robustness transforms, metrics, and patient-cluster analysis. Record code revision/worktree state and a timestamp; do not make further choices after seeing test results. This implementation stops here and requires explicit user approval before any fold-10 prediction or metric is run.",
        "",
        "## Completed and pending",
        "",
        "- Completed on validation: checkpoint inference reproduction, calibration comparison, entropy selective analysis, F1 threshold analysis, synthetic signal corruptions, subgroup summaries, error analysis, patient-cluster bootstrap, tests and report.",
        "- Pending: external validation, prospective validation, clinical decision analysis, calibration/threshold assessment on an independent cohort, and any final fold-10 evaluation (requires explicit approval).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("[evaluation] initializing validation-only run", flush=True)
    parser = argparse.ArgumentParser(
        description="Validation-only trustworthiness analysis for the frozen PTB-XL baseline."
    )
    parser.add_argument("--partition", choices=("validation",), required=True)
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=PROJECT_ROOT / "runs" / "ptbxl_conv1d_20261123T123237387840Z_seed2026",
    )
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "raw" / "ptbxl")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "interim" / "ptbxl_baseline_cache",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "runs"
        / f"trustworthiness_eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--paired-bootstrap-resamples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.bootstrap_resamples <= 0 or args.paired_bootstrap_resamples <= 0:
        raise SystemExit("bootstrap replicate counts must be positive")
    if args.batch_size <= 0:
        raise SystemExit("batch size must be positive")

    baseline_run = args.baseline_run.resolve()
    dataset_root = args.dataset_root.resolve()
    cache_dir = args.cache_dir.resolve()
    output_dir = args.output_dir.resolve()
    audit_path = output_dir / "baseline_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(
            f"baseline audit report is required before evaluation: {audit_path}"
        )
    if any(
        (output_dir / name).exists()
        for name in (
            "evaluation_metadata.json",
            "validation_predictions.csv",
            "analysis_report.md",
        )
    ):
        raise FileExistsError(f"evaluation outputs already exist in {output_dir}; refusing to overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    print("[evaluation] loading and verifying frozen checkpoint", flush=True)
    bundle = load_baseline_bundle(
        baseline_run,
        expected_checkpoint_sha256=audit["checkpoint_sha256"],
    )
    validation = predict_partition(
        bundle,
        dataset_root,
        cache_dir,
        partition=args.partition,
        batch_size=args.batch_size,
    )
    print(
        f"[evaluation] fold-9 inference complete: {len(validation.ecg_ids)} records",
        flush=True,
    )
    baseline_predictions_path = baseline_run / "validation_predictions.csv"
    saved_baseline = pd.read_csv(baseline_predictions_path)
    if not np.array_equal(
        validation.ecg_ids,
        saved_baseline["ecg_id"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("inference ECG IDs differ from saved baseline validation predictions")
    saved_scores = saved_baseline[
        [f"probability_{label}" for label in SUPERCLASSES]
    ].to_numpy(dtype=np.float64)
    max_prediction_difference = float(np.max(np.abs(validation.scores - saved_scores)))

    baseline_metrics_object = multilabel_metrics(
        validation.targets,
        validation.scores,
        list(SUPERCLASSES),
    )
    baseline_metrics = asdict(baseline_metrics_object)
    oof, calibration_summaries, calibration_bundle = cross_validated_calibration(
        validation.logits,
        validation.targets,
        validation.scores,
        validation.patient_ids,
        validation.ecg_ids,
        n_splits=5,
    )
    print("[evaluation] patient-grouped calibration comparison complete", flush=True)
    selection = calibration_bundle["selection"]
    selected_method = str(selection["selected_method"])

    selected_thresholds = select_f1_thresholds(
        validation.targets,
        validation.scores,
        list(SUPERCLASSES),
    )
    threshold_summary = compare_threshold_metrics(
        validation.targets,
        validation.scores,
        list(SUPERCLASSES),
        selected_thresholds,
    )
    precision_recall: dict[str, object] = {}
    for index, label in enumerate(SUPERCLASSES):
        precision, recall, thresholds = precision_recall_curve(
            validation.targets[:, index],
            validation.scores[:, index],
        )
        precision_recall[label] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": thresholds.tolist(),
        }
    threshold_output = {
        "selected_thresholds": selected_thresholds,
        "selected_threshold_metrics": threshold_summary,
        "precision_recall_curves": precision_recall,
    }

    uncertainty = recording_uncertainty(validation.scores)
    risk_curve = risk_coverage_curve(
        validation.targets,
        validation.scores,
        ecg_ids=validation.ecg_ids,
        threshold=0.5,
    )
    thresholded = validation.scores >= 0.5
    record_error = np.any(thresholded != validation.targets.astype(bool), axis=1)
    uncertainty_error_auc = (
        float(roc_auc_score(record_error, uncertainty))
        if len(np.unique(record_error)) == 2
        else None
    )
    uncertainty_by_label: dict[str, float | None] = {}
    entropy_by_label = -(np.clip(validation.scores, 1e-7, 1 - 1e-7) * np.log(np.clip(validation.scores, 1e-7, 1 - 1e-7)) + (1 - np.clip(validation.scores, 1e-7, 1 - 1e-7)) * np.log1p(-np.clip(validation.scores, 1e-7, 1 - 1e-7))) / np.log(2.0)
    for index, label in enumerate(SUPERCLASSES):
        label_error = thresholded[:, index] != validation.targets[:, index].astype(bool)
        uncertainty_by_label[label] = (
            float(roc_auc_score(label_error, entropy_by_label[:, index]))
            if len(np.unique(label_error)) == 2
            else None
        )
    uncertainty_summary = {
        "partition": "validation fold 9",
        "unit": "recording",
        "per_record_uncertainty": "mean five-label normalized Bernoulli entropy; value range [0,1]",
        "per_label_uncertainty": "normalized Bernoulli entropy of each sigmoid score",
        "recording_error_auroc": uncertainty_error_auc,
        "per_label_uncertainty_error_auroc": uncertainty_by_label,
        "risk_coverage": risk_curve,
        "limitations": [
            "Entropy measures output ambiguity, not epistemic uncertainty or OOD detection.",
            "Risk-coverage estimates are evaluated on the same validation fold used for model selection.",
        ],
    }

    print("[evaluation] running signal-corruption robustness analyses", flush=True)
    robustness, robustness_predictions, shifts = run_robustness(
        bundle,
        validation,
        cache_dir,
        batch_size=args.batch_size,
        bootstrap_resamples=args.paired_bootstrap_resamples,
        seed=args.seed,
    )
    robustness["largest_score_shifts_under_mild_baseline_wander"] = shifts
    subgroups = subgroup_metrics(
        validation.targets,
        validation.scores,
        validation.patient_ids,
        validation.ages,
        validation.sex_codes,
        list(SUPERCLASSES),
    )
    subgroup_bootstrap: dict[str, object] = {}
    age_valid = np.isfinite(validation.ages) & (validation.ages >= 0) & (validation.ages <= 120)
    subgroup_masks = {
        "age_under_40": age_valid & (validation.ages < 40),
        "age_40_to_59": age_valid & (validation.ages >= 40) & (validation.ages < 60),
        "age_60_to_79": age_valid & (validation.ages >= 60) & (validation.ages < 80),
        "age_80_plus": age_valid & (validation.ages >= 80),
    }
    for code in sorted(np.unique(validation.sex_codes[np.isfinite(validation.sex_codes)])):
        subgroup_masks[f"sex_code_{int(code)}"] = validation.sex_codes == code
    for index, (name, mask) in enumerate(subgroup_masks.items()):
        patients = validation.patient_ids[mask]
        if len(patients) < 50 or len(np.unique(patients)) < 50:
            subgroup_bootstrap[name] = {
                "status": "not_computed_fewer_than_50_patients",
                "records": int(mask.sum()),
                "patients": int(len(np.unique(patients))),
            }
        else:
            subgroup_bootstrap[name] = patient_cluster_bootstrap(
                validation.targets[mask],
                validation.scores[mask],
                patients,
                n_resamples=min(args.bootstrap_resamples, 1000),
                seed=args.seed + index + 10,
            )
    subgroups["patient_cluster_bootstrap"] = subgroup_bootstrap
    print("[evaluation] subgroup analysis complete", flush=True)

    errors, error_summary = validation_error_analysis(
        validation.ecg_ids,
        validation.targets,
        validation.scores,
        list(SUPERCLASSES),
        threshold=0.5,
    )
    bootstrap = patient_cluster_bootstrap(
        validation.targets,
        validation.scores,
        validation.patient_ids,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    print("[evaluation] patient-cluster bootstrap complete", flush=True)

    run_config = {
        "partition": "validation_fold_9_only",
        "baseline_run": baseline_run.relative_to(PROJECT_ROOT).as_posix(),
        "dataset_release": "PTB-XL 1.0.3",
        "sampling_rate_hz": 100,
        "labels": list(SUPERCLASSES),
        "batch_size": args.batch_size,
        "calibration": {
            "cross_validation": "5-fold GroupKFold grouped by patient_id",
            "selection": "minimum OOF macro binary log loss",
            "ece_bins": 15,
        },
        "threshold_selection": "per-label fold-9 F1 maximum; highest threshold for ties",
        "uncertainty": "mean normalized binary entropy per recording",
        "robustness_seed": args.seed,
        "bootstrap": {
            "baseline_resamples": args.bootstrap_resamples,
            "paired_robustness_resamples": args.paired_bootstrap_resamples,
            "seed": args.seed,
        },
        "test_fold": "not used by evaluation script; command only accepts --partition validation",
    }
    (output_dir / "evaluation_config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False),
        encoding="utf-8",
    )
    validation_frame = pd.DataFrame({"ecg_id": validation.ecg_ids})
    for index, label in enumerate(SUPERCLASSES):
        validation_frame[f"y_true_{label}"] = validation.targets[:, index].astype(np.int8)
        validation_frame[f"logit_{label}"] = validation.logits[:, index]
        validation_frame[f"score_{label}"] = validation.scores[:, index]
    validation_frame.to_csv(output_dir / "validation_predictions.csv", index=False)
    calibration_bundle["oof_predictions"].to_csv(
        output_dir / "calibration_oof_predictions.csv",
        index=False,
    )
    robustness_predictions.to_csv(
        output_dir / "robustness_predictions.csv",
        index=False,
    )
    errors_frame = pd.DataFrame(errors)
    errors_frame.to_csv(output_dir / "error_records.csv", index=False)
    write_json(output_dir / "calibration_metrics.json", calibration_summaries)
    write_json(
        output_dir / "calibration_parameters.json",
        {
            **selection,
            "method_metrics": calibration_summaries,
            "ece_definition": "15 equal-width bins on [0,1], weighted by bin sample fraction; macro is unweighted mean of per-label ECE.",
            "log_loss_aggregation": "mean of five per-label binary log losses",
            "brier_aggregation": "mean of five per-label Brier scores",
        },
    )
    write_json(output_dir / "threshold_metrics.json", threshold_output)
    write_json(output_dir / "uncertainty_metrics.json", uncertainty_summary)
    write_json(output_dir / "robustness_metrics.json", robustness)
    write_json(output_dir / "subgroup_metrics.json", subgroups)
    write_json(output_dir / "error_analysis.json", error_summary)
    write_json(output_dir / "bootstrap_confidence_intervals.json", bootstrap)
    write_json(
        output_dir / "uncalibrated_validation_metrics.json",
        baseline_metrics,
    )

    print("[evaluation] writing plots and report", flush=True)
    selected_oof_predictions = oof[selected_method]
    _plot_reliability(
        output_dir / "reliability_diagram.png",
        validation.targets,
        {
            "uncalibrated": validation.scores,
            selected_method: selected_oof_predictions,
        },
        selected_method,
    )
    _plot_risk_coverage(output_dir / "risk_coverage.png", risk_curve)
    _plot_robustness(
        output_dir / "robustness_performance.png",
        baseline_metrics,
        robustness["conditions"],
    )

    git_commit = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    evaluation_metadata = {
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "validation fold 9 only",
        "test_fold_predictions_or_metrics_generated": False,
        "historical_test_fold_metadata_and_integrity_access": True,
        "baseline_run": baseline_run.relative_to(PROJECT_ROOT).as_posix(),
        "baseline_checkpoint_sha256": bundle.checkpoint_sha256,
        "baseline_config_sha256": hashlib.sha256(
            (baseline_run / "config.yaml").read_bytes()
        ).hexdigest(),
        "dataset_checksum_manifest_sha256": hashlib.sha256(
            (dataset_root / "SHA256SUMS.txt").read_bytes()
        ).hexdigest(),
        "records_evaluated": int(len(validation.ecg_ids)),
        "patient_count": int(len(np.unique(validation.patient_ids))),
        "checkpoint_reproduction_max_abs_probability_difference": max_prediction_difference,
        "seed": args.seed,
        "software_versions": _package_versions(),
        "git_commit": git_commit.stdout.strip() if git_commit.returncode == 0 else None,
        "git_worktree_contains_uncommitted_or_untracked_files": True,
        "calibration_method_selected": selected_method,
        "calibration_parameters_file": "calibration_parameters.json",
        "threshold_selection_rule": "fold-9 per-label F1 maximum",
        "bootstrap_resamples": args.bootstrap_resamples,
        "output_directory": output_dir.relative_to(PROJECT_ROOT).as_posix(),
    }
    write_json(output_dir / "evaluation_metadata.json", evaluation_metadata)
    _write_research_report(
        output_dir / "analysis_report.md",
        baseline_metrics,
        calibration_bundle,
        threshold_output,
        uncertainty_summary,
        robustness,
        subgroups,
        bootstrap,
        audit,
        selected_method,
    )
    print(f"Validation evaluation completed: {output_dir}")
    print(f"Calibration selected by grouped OOF log loss: {selected_method}")
    print(f"Baseline fold-9 macro-AUROC: {baseline_metrics['macro_auroc']:.6f}")
    print(f"Checkpoint reproduction max |delta score|: {max_prediction_difference:.3g}")
    print("Fold 10 was not used by this evaluation run.")


if __name__ == "__main__":
    main()
