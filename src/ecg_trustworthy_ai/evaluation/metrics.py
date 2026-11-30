from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class MultilabelMetrics:
    macro_auroc: Optional[float]
    macro_average_precision: Optional[float]
    macro_brier: float
    per_label_auroc: dict[str, Optional[float]]
    per_label_average_precision: dict[str, Optional[float]]
    per_label_brier: dict[str, float]
    per_label_threshold_metrics: dict[str, dict[str, Optional[float]]]
    macro_threshold_metrics: dict[str, Optional[float]]


def multilabel_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
    threshold: float = 0.5,
) -> MultilabelMetrics:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    if targets.shape != probabilities.shape:
        raise ValueError("targets and probabilities must have matching shapes")
    if targets.ndim != 2 or targets.shape[0] == 0:
        raise ValueError("targets and probabilities must be non-empty 2D arrays")
    if not label_names or len(set(label_names)) != len(label_names):
        raise ValueError("label_names must be non-empty and unique")
    if targets.shape[1] != len(label_names):
        raise ValueError("label_names must match target columns")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values between 0 and 1")

    per_auroc: dict[str, Optional[float]] = {}
    per_ap: dict[str, Optional[float]] = {}
    per_brier: dict[str, float] = {}
    per_threshold: dict[str, dict[str, Optional[float]]] = {}
    for index, name in enumerate(label_names):
        y_true = targets[:, index]
        y_prob = probabilities[:, index]
        positives = int(np.sum(y_true == 1))
        negatives = int(np.sum(y_true == 0))
        per_auroc[name] = None
        per_ap[name] = None
        if positives and negatives:
            per_auroc[name] = float(roc_auc_score(y_true, y_prob))
        if positives:
            per_ap[name] = float(average_precision_score(y_true, y_prob))
        per_brier[name] = float(brier_score_loss(y_true, y_prob))

        predicted = y_prob >= threshold
        true_positive = int(np.sum(predicted & (y_true == 1)))
        false_positive = int(np.sum(predicted & (y_true == 0)))
        false_negative = int(np.sum(~predicted & (y_true == 1)))
        true_negative = int(np.sum(~predicted & (y_true == 0)))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else None
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else None
        )
        specificity = (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive
            else None
        )
        f1_denominator = 2 * true_positive + false_positive + false_negative
        f1 = (
            2 * true_positive / f1_denominator
            if f1_denominator
            else None
        )
        per_threshold[name] = {
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "accuracy": (true_positive + true_negative) / len(y_true),
            "balanced_accuracy": (
                (recall + specificity) / 2.0
                if recall is not None and specificity is not None
                else None
            ),
            "true_positive": float(true_positive),
            "false_positive": float(false_positive),
            "false_negative": float(false_negative),
            "true_negative": float(true_negative),
            "positive_support": float(positives),
            "negative_support": float(negatives),
        }

    valid_auroc = [value for value in per_auroc.values() if value is not None]
    valid_ap = [value for value in per_ap.values() if value is not None]
    threshold_names = ("precision", "recall", "f1", "specificity", "accuracy", "balanced_accuracy")
    macro_threshold: dict[str, Optional[float]] = {}
    for metric_name in threshold_names:
        values = [
            metrics[metric_name]
            for metrics in per_threshold.values()
            if metrics[metric_name] is not None
        ]
        macro_threshold[metric_name] = (
            float(np.mean(values)) if values else None
        )
    return MultilabelMetrics(
        macro_auroc=float(np.mean(valid_auroc)) if valid_auroc else None,
        macro_average_precision=float(np.mean(valid_ap)) if valid_ap else None,
        macro_brier=float(np.mean(list(per_brier.values()))),
        per_label_auroc=per_auroc,
        per_label_average_precision=per_ap,
        per_label_brier=per_brier,
        per_label_threshold_metrics=per_threshold,
        macro_threshold_metrics=macro_threshold,
    )
