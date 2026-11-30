from __future__ import annotations

from collections import Counter

import numpy as np

from ecg_trustworthy_ai.evaluation.calibration import binary_entropy


def validation_error_analysis(
    ecg_ids: np.ndarray,
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
    threshold: float = 0.5,
    top_n: int = 100,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    ecg_ids = np.asarray(ecg_ids)
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not len(targets):
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if ecg_ids.shape != (len(targets),) or targets.shape[1] != len(label_names):
        raise ValueError("ECG IDs or label names do not match prediction arrays")
    if not 0 < threshold < 1 or top_n <= 0:
        raise ValueError("threshold must be in (0,1) and top_n must be positive")
    prediction = probabilities >= threshold
    entropy = binary_entropy(probabilities) / np.log(2.0)
    errors: list[dict[str, object]] = []
    high_confidence_errors: list[dict[str, object]] = []
    per_label: dict[str, dict[str, int]] = {}
    for index, label in enumerate(label_names):
        y = targets[:, index].astype(bool)
        pred = prediction[:, index]
        fp = np.flatnonzero(~y & pred)
        fn = np.flatnonzero(y & ~pred)
        per_label[label] = {
            "false_positives": int(len(fp)),
            "false_negatives": int(len(fn)),
            "true_positives": int(np.sum(y & pred)),
            "true_negatives": int(np.sum(~y & ~pred)),
        }
        for error_type, indices in (("false_positive", fp), ("false_negative", fn)):
            for record_index in indices:
                score = float(probabilities[record_index, index])
                confidence = score if error_type == "false_positive" else 1.0 - score
                item = {
                    "ecg_id": int(ecg_ids[record_index]),
                    "label": label,
                    "error_type": error_type,
                    "score": score,
                    "confidence_in_wrong_decision": confidence,
                    "normalized_binary_entropy": float(entropy[record_index, index]),
                }
                errors.append(item)
                if confidence >= 0.9:
                    high_confidence_errors.append(item)
    true_combinations = Counter(
        tuple(label_names[index] for index in np.flatnonzero(row))
        for row in targets.astype(bool)
    )
    predicted_combinations = Counter(
        tuple(label_names[index] for index in np.flatnonzero(row))
        for row in prediction
    )
    ranking = sorted(
        errors,
        key=lambda item: (-float(item["confidence_in_wrong_decision"]), int(item["ecg_id"])),
    )
    return (
        errors,
        {
            "threshold": threshold,
            "per_label_confusion_counts": per_label,
            "error_records": len({int(item["ecg_id"]) for item in errors}),
            "label_error_count": len(errors),
            "high_confidence_error_threshold": 0.9,
            "high_confidence_error_count": len(high_confidence_errors),
            "highest_confidence_errors": ranking[:top_n],
            "frequent_true_label_combinations": [
                {"labels": list(labels), "count": count}
                for labels, count in true_combinations.most_common(20)
            ],
            "frequent_predicted_label_combinations": [
                {"labels": list(labels), "count": count}
                for labels, count in predicted_combinations.most_common(20)
            ],
            "definition": "False-positive/false-negative errors are based on sigmoid score >= fixed threshold 0.5.",
            "limitations": [
                "High confidence is score confidence in a thresholded decision, not epistemic certainty.",
                "Dataset annotations are not adjudicated prospective clinical outcomes.",
            ],
        },
    )


def top_prediction_shifts(
    ecg_ids: np.ndarray,
    clean_probabilities: np.ndarray,
    perturbed_probabilities: np.ndarray,
    label_names: list[str],
    limit: int = 100,
) -> list[dict[str, object]]:
    difference = np.abs(
        np.asarray(perturbed_probabilities, dtype=np.float64)
        - np.asarray(clean_probabilities, dtype=np.float64)
    )
    if (
        difference.ndim != 2
        or difference.shape[0] != len(ecg_ids)
        or difference.shape[1] != len(label_names)
        or limit <= 0
    ):
        raise ValueError("invalid probability arrays, labels, or limit")
    flattened = np.argsort(difference.max(axis=1))[::-1][:limit]
    return [
        {
            "ecg_id": int(ecg_ids[index]),
            "maximum_absolute_score_change": float(difference[index].max()),
            "label": label_names[int(np.argmax(difference[index]))],
        }
        for index in flattened
    ]
