from __future__ import annotations

import numpy as np

from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics


def subgroup_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    patient_ids: np.ndarray,
    ages: np.ndarray,
    sex_codes: np.ndarray,
    label_names: list[str],
    minimum_patients: int = 50,
) -> dict[str, object]:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)
    ages = np.asarray(ages, dtype=np.float64)
    sex_codes = np.asarray(sex_codes, dtype=np.float64)
    n = len(targets)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not n:
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if any(values.shape != (n,) for values in (patient_ids, ages, sex_codes)):
        raise ValueError("subgroup fields must contain one value per recording")
    if minimum_patients <= 0:
        raise ValueError("minimum_patients must be positive")

    definitions: dict[str, np.ndarray] = {}
    valid_age = np.isfinite(ages) & (ages >= 0) & (ages <= 120)
    definitions["age_under_40"] = valid_age & (ages < 40)
    definitions["age_40_to_59"] = valid_age & (ages >= 40) & (ages < 60)
    definitions["age_60_to_79"] = valid_age & (ages >= 60) & (ages < 80)
    definitions["age_80_plus"] = valid_age & (ages >= 80)
    for code in sorted(np.unique(sex_codes[np.isfinite(sex_codes)])):
        definitions[f"sex_code_{int(code)}"] = np.isfinite(sex_codes) & (sex_codes == code)

    results: dict[str, object] = {}
    for name, mask in definitions.items():
        count = int(mask.sum())
        distinct_patients = int(len(np.unique(patient_ids[mask])))
        if count == 0:
            results[name] = {
                "status": "no_records",
                "recordings": 0,
                "distinct_patients": 0,
                "metrics": None,
            }
            continue
        y = targets[mask]
        p = probabilities[mask]
        metrics = multilabel_metrics(y, p, label_names)
        results[name] = {
            "status": (
                "descriptive_underpowered"
                if distinct_patients < minimum_patients
                else "descriptive"
            ),
            "recordings": count,
            "distinct_patients": distinct_patients,
            "patient_count_threshold": minimum_patients,
            "label_prevalence": {
                label: float(y[:, index].mean())
                for index, label in enumerate(label_names)
            },
            "macro_auroc": metrics.macro_auroc,
            "macro_average_precision": metrics.macro_average_precision,
            "macro_brier": metrics.macro_brier,
            "per_label_auroc": metrics.per_label_auroc,
            "per_label_average_precision": metrics.per_label_average_precision,
        }
    return {
        "unit": "recordings; distinct patient counts reported; no patient identifiers retained",
        "age_definition": "0-120 years; age 300 sentinel/out-of-range values are excluded from age groups",
        "sex_definition": "raw release codes only; no code-to-category interpretation assumed",
        "minimum_distinct_patients_for_descriptive_flag": minimum_patients,
        "age_missing_or_out_of_range_records": int((~valid_age).sum()),
        "sex_missing_records": int((~np.isfinite(sex_codes)).sum()),
        "groups": results,
        "limitations": [
            "All group metrics are exploratory validation-fold descriptions.",
            "Subgroup sizes and confounding do not support fairness or deployment claims.",
            "No subgroup-specific thresholds were fitted.",
        ],
    }
