from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def patient_cluster_bootstrap(
    targets: np.ndarray,
    probabilities: np.ndarray,
    patient_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, object]:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not len(targets):
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if patient_ids.shape != (len(targets),):
        raise ValueError("patient_ids must contain one identifier per record")
    if pd_is_missing(patient_ids):
        raise ValueError("patient_ids must not contain missing values")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    grouped_record_indices = [
        np.flatnonzero(patient_index == index)
        for index in range(len(unique_patients))
    ]
    rng = np.random.default_rng(seed)
    metric_names = ("macro_auroc", "macro_average_precision", "macro_brier")
    draws: dict[str, list[float]] = {name: [] for name in metric_names}
    undefined_label_counts: dict[str, int] = {}
    point_undefined_label_counts: dict[str, int] = {}
    point_aucs: list[float] = []
    point_aps: list[float] = []
    point_briers: list[float] = []
    for label_index in range(targets.shape[1]):
        column = targets[:, label_index]
        if len(np.unique(column)) == 2:
            point_aucs.append(float(roc_auc_score(column, probabilities[:, label_index])))
        else:
            point_undefined_label_counts["auroc"] = (
                point_undefined_label_counts.get("auroc", 0) + 1
            )
        if np.any(column == 1):
            point_aps.append(
                float(average_precision_score(column, probabilities[:, label_index]))
            )
        else:
            point_undefined_label_counts["average_precision"] = (
                point_undefined_label_counts.get("average_precision", 0) + 1
            )
        point_briers.append(
            float(brier_score_loss(column, probabilities[:, label_index]))
        )
    point_estimates = {
        "macro_auroc": float(np.mean(point_aucs)) if point_aucs else None,
        "macro_average_precision": float(np.mean(point_aps)) if point_aps else None,
        "macro_brier": float(np.mean(point_briers)),
    }
    for _ in range(n_resamples):
        sampled_patients = rng.integers(0, len(unique_patients), size=len(unique_patients))
        indices = np.concatenate([grouped_record_indices[index] for index in sampled_patients])
        y = targets[indices]
        p = probabilities[indices]
        aucs: list[float] = []
        aps: list[float] = []
        briers: list[float] = []
        for label_index in range(y.shape[1]):
            column = y[:, label_index]
            if len(np.unique(column)) == 2:
                aucs.append(float(roc_auc_score(column, p[:, label_index])))
            else:
                undefined_label_counts["auroc"] = undefined_label_counts.get("auroc", 0) + 1
            if np.any(column == 1):
                aps.append(float(average_precision_score(column, p[:, label_index])))
            else:
                undefined_label_counts["average_precision"] = (
                    undefined_label_counts.get("average_precision", 0) + 1
                )
            briers.append(float(brier_score_loss(column, p[:, label_index])))
        if aucs:
            draws["macro_auroc"].append(float(np.mean(aucs)))
        if aps:
            draws["macro_average_precision"].append(float(np.mean(aps)))
        draws["macro_brier"].append(float(np.mean(briers)))

    summaries: dict[str, dict[str, float | int | None]] = {}
    for name in metric_names:
        values = np.asarray(draws[name], dtype=np.float64)
        summaries[name] = {
            "estimate": point_estimates[name],
            "ci_95_percentile": (
                [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
                if len(values)
                else None
            ),
            "valid_replicates": int(len(values)),
            "undefined_replicates": int(n_resamples - len(values)),
        }
    return {
        "resampling_unit": "patient_id clusters; all recordings for each sampled patient are retained together",
        "n_patients": int(len(unique_patients)),
        "n_records": int(len(targets)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "interval": "95% percentile interval",
        "undefined_label_occurrences_across_replicates": undefined_label_counts,
        "undefined_point_estimate_labels": point_undefined_label_counts,
        "metrics": summaries,
    }


def paired_patient_cluster_bootstrap_difference(
    targets: np.ndarray,
    reference_probabilities: np.ndarray,
    comparison_probabilities: np.ndarray,
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> dict[str, object]:
    targets = np.asarray(targets)
    reference_probabilities = np.asarray(reference_probabilities, dtype=np.float64)
    comparison_probabilities = np.asarray(comparison_probabilities, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)
    if (
        targets.ndim != 2
        or targets.shape != reference_probabilities.shape
        or targets.shape != comparison_probabilities.shape
        or not len(targets)
    ):
        raise ValueError("targets and both probability arrays must have matching shapes")
    if patient_ids.shape != (len(targets),) or pd_is_missing(patient_ids):
        raise ValueError("patient_ids must contain a non-missing value per record")
    if (
        not np.isfinite(targets).all()
        or not np.isin(targets, (0, 1)).all()
        or not np.isfinite(reference_probabilities).all()
        or not np.isfinite(comparison_probabilities).all()
        or np.any((reference_probabilities < 0) | (reference_probabilities > 1))
        or np.any((comparison_probabilities < 0) | (comparison_probabilities > 1))
    ):
        raise ValueError("targets and probabilities must be finite and in their valid ranges")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    unique_patients, patient_index = np.unique(patient_ids, return_inverse=True)
    grouped_record_indices = [
        np.flatnonzero(patient_index == index)
        for index in range(len(unique_patients))
    ]
    rng = np.random.default_rng(seed)
    metrics = ("macro_auroc", "macro_average_precision", "macro_brier")
    differences: dict[str, list[float]] = {metric: [] for metric in metrics}
    point_differences: dict[str, float | None] = {}
    point_comparison: dict[str, list[float]] = {metric: [] for metric in metrics}
    point_reference: dict[str, list[float]] = {metric: [] for metric in metrics}
    for column in range(targets.shape[1]):
        target = targets[:, column]
        if len(np.unique(target)) == 2:
            point_comparison["macro_auroc"].append(
                float(roc_auc_score(target, comparison_probabilities[:, column]))
            )
            point_reference["macro_auroc"].append(
                float(roc_auc_score(target, reference_probabilities[:, column]))
            )
        if np.any(target == 1):
            point_comparison["macro_average_precision"].append(
                float(average_precision_score(target, comparison_probabilities[:, column]))
            )
            point_reference["macro_average_precision"].append(
                float(average_precision_score(target, reference_probabilities[:, column]))
            )
        point_comparison["macro_brier"].append(
            float(brier_score_loss(target, comparison_probabilities[:, column]))
        )
        point_reference["macro_brier"].append(
            float(brier_score_loss(target, reference_probabilities[:, column]))
        )
    for name in metrics:
        point_differences[name] = (
            float(np.mean(point_comparison[name]) - np.mean(point_reference[name]))
            if point_comparison[name]
            else None
        )
    for _ in range(n_resamples):
        sampled = rng.integers(0, len(unique_patients), size=len(unique_patients))
        indices = np.concatenate([grouped_record_indices[index] for index in sampled])
        y = targets[indices]
        reference = reference_probabilities[indices]
        comparison = comparison_probabilities[indices]
        per_metric: dict[str, tuple[list[float], list[float]]] = {
            metric: ([], []) for metric in metrics
        }
        for column in range(y.shape[1]):
            target = y[:, column]
            if len(np.unique(target)) == 2:
                per_metric["macro_auroc"][0].append(
                    float(roc_auc_score(target, comparison[:, column]))
                )
                per_metric["macro_auroc"][1].append(
                    float(roc_auc_score(target, reference[:, column]))
                )
            if np.any(target == 1):
                per_metric["macro_average_precision"][0].append(
                    float(average_precision_score(target, comparison[:, column]))
                )
                per_metric["macro_average_precision"][1].append(
                    float(average_precision_score(target, reference[:, column]))
                )
            per_metric["macro_brier"][0].append(
                float(brier_score_loss(target, comparison[:, column]))
            )
            per_metric["macro_brier"][1].append(
                float(brier_score_loss(target, reference[:, column]))
            )
        for name, (new_values, reference_values) in per_metric.items():
            if new_values:
                differences[name].append(
                    float(np.mean(new_values) - np.mean(reference_values))
                )

    summaries: dict[str, dict[str, float | int | None]] = {}
    for name in metrics:
        values = np.asarray(differences[name], dtype=np.float64)
        summaries[name] = {
            "point_difference_comparison_minus_reference": point_differences[name],
            "bootstrap_mean_difference_comparison_minus_reference": (
                float(values.mean()) if len(values) else None
            ),
            "ci_95_percentile": (
                [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
                if len(values)
                else None
            ),
            "valid_replicates": int(len(values)),
            "undefined_replicates": int(n_resamples - len(values)),
        }
    return {
        "resampling_unit": "paired patient_id clusters; same resampled patients for both conditions",
        "n_patients": int(len(unique_patients)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "interval": "95% percentile interval",
        "difference_direction": "comparison minus reference; negative brier difference favors comparison",
        "metrics": summaries,
    }


def pd_is_missing(values: np.ndarray) -> bool:
    return bool(pd.isna(values).any())
