from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics


def select_f1_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
) -> dict[str, dict[str, float | str | int]]:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not len(targets):
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if targets.shape[1] != len(label_names):
        raise ValueError("label names do not match target columns")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    results: dict[str, dict[str, float | str | int]] = {}
    for index, name in enumerate(label_names):
        y = targets[:, index].astype(np.int8)
        p = probabilities[:, index]
        positives = int(y.sum())
        negatives = len(y) - positives
        if positives == 0:
            results[name] = {
                "status": "undefined_no_positive_examples",
                "threshold": 0.5,
                "positive_support": positives,
                "negative_support": negatives,
            }
            continue
        precision, recall, thresholds = precision_recall_curve(y, p)
        if not len(thresholds):
            results[name] = {
                "status": "undefined_no_candidate_threshold",
                "threshold": 0.5,
                "positive_support": positives,
                "negative_support": negatives,
            }
            continue
        f1 = (
            2.0 * precision[:-1] * recall[:-1]
            / np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
        )
        maximum = float(np.max(f1))
        tied = np.flatnonzero(np.isclose(f1, maximum, rtol=0.0, atol=1e-12))
        selected = int(tied[-1])
        threshold = float(thresholds[selected])
        results[name] = {
            "status": "selected",
            "selection_objective": "maximize fold-9 F1; highest threshold selected for exact ties",
            "threshold": threshold,
            "selection_f1": maximum,
            "positive_support": positives,
            "negative_support": negatives,
        }
    return results


def compare_threshold_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
    thresholds: dict[str, dict[str, float | str | int]],
) -> dict[str, object]:
    fixed = multilabel_metrics(targets, probabilities, label_names, threshold=0.5)
    threshold_array = np.array(
        [
            float(thresholds[name].get("threshold", 0.5))
            for name in label_names
        ],
        dtype=np.float64,
    )
    targets = np.asarray(targets, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    per_label: dict[str, dict[str, float | int | None]] = {}
    for index, name in enumerate(label_names):
        y = targets[:, index].astype(bool)
        predicted = probabilities[:, index] >= threshold_array[index]
        tp = int(np.sum(y & predicted))
        fp = int(np.sum(~y & predicted))
        fn = int(np.sum(y & ~predicted))
        tn = int(np.sum(~y & ~predicted))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        specificity = tn / (tn + fp) if tn + fp else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        per_label[name] = {
            "threshold": float(threshold_array[index]),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "balanced_accuracy": (
                (recall + specificity) / 2
                if recall is not None and specificity is not None
                else None
            ),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "positive_support": int(y.sum()),
            "negative_support": int((~y).sum()),
        }
    return {
        "threshold_selection": "fold-9 per-label F1 maximization; exploratory resubstitution metrics",
        "fixed_0_5_macro_metrics": {
            "precision": fixed.macro_threshold_metrics["precision"],
            "recall": fixed.macro_threshold_metrics["recall"],
            "f1": fixed.macro_threshold_metrics["f1"],
            "specificity": fixed.macro_threshold_metrics["specificity"],
            "balanced_accuracy": fixed.macro_threshold_metrics["balanced_accuracy"],
        },
        "per_label": per_label,
    }
