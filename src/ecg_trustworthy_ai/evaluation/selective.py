from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from ecg_trustworthy_ai.evaluation.calibration import binary_entropy


def recording_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or not len(probabilities):
        raise ValueError("probabilities must be a non-empty 2D array")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    return binary_entropy(probabilities).mean(axis=1) / np.log(2.0)


def retained_mask(
    probabilities: np.ndarray,
    abstention_fraction: float,
) -> np.ndarray:
    if not 0.0 <= abstention_fraction < 1.0:
        raise ValueError("abstention_fraction must be in [0, 1)")
    uncertainty = recording_uncertainty(probabilities)
    keep_count = max(1, int(np.ceil((1.0 - abstention_fraction) * len(uncertainty))))
    order = np.argsort(uncertainty, kind="stable")
    mask = np.zeros(len(uncertainty), dtype=bool)
    mask[order[:keep_count]] = True
    return mask


def risk_coverage_curve(
    targets: np.ndarray,
    probabilities: np.ndarray,
    ecg_ids: np.ndarray | None = None,
    coverages: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
    threshold: float = 0.5,
) -> dict[str, object]:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not len(targets):
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must be finite binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if any(not 0.0 < coverage <= 1.0 for coverage in coverages):
        raise ValueError("coverages must be in (0, 1]")
    ids = (
        np.arange(len(targets)).astype(str)
        if ecg_ids is None
        else np.asarray(ecg_ids).astype(str)
    )
    if ids.shape != (len(targets),):
        raise ValueError("ecg_ids must have one value per recording")

    uncertainty = recording_uncertainty(probabilities)
    order = np.lexsort((ids, uncertainty))
    predictions = probabilities >= threshold
    rows: list[dict[str, float | int]] = []
    for coverage in coverages:
        count = max(1, int(np.ceil(coverage * len(targets))))
        selected = order[:count]
        selected_targets = targets[selected].astype(bool)
        selected_predictions = predictions[selected]
        hamming_risk = float(np.mean(selected_predictions != selected_targets))
        exact_match_risk = float(
            np.mean(np.any(selected_predictions != selected_targets, axis=1))
        )
        try:
            label_aucs = [
                float(roc_auc_score(selected_targets[:, i], probabilities[selected, i]))
                for i in range(targets.shape[1])
                if len(np.unique(selected_targets[:, i])) == 2
            ]
        except ValueError:
            label_aucs = []
        rows.append(
            {
                "requested_coverage": float(coverage),
                "actual_coverage": count / len(targets),
                "retained_recordings": count,
                "hamming_error_risk": hamming_risk,
                "exact_match_error_risk": exact_match_risk,
                "macro_auroc_defined_labels": (
                    float(np.mean(label_aucs)) if label_aucs else None
                ),
            }
        )
    return {
        "uncertainty": "recording mean normalized binary entropy across five labels",
        "entropy_formula": "mean_j[-p_j*ln(p_j)-(1-p_j)*ln(1-p_j)]/ln(2)",
        "retention_order": "ascending uncertainty; ties by ECG ID",
        "decision_threshold": float(threshold),
        "curves": rows,
    }
