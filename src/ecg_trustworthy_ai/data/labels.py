import ast
import json
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def parse_scp_codes(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(code): float(likelihood) for code, likelihood in value.items()}
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(value)
    if not isinstance(parsed, dict):
        raise ValueError("SCP codes must decode to a mapping")
    return {str(code): float(likelihood) for code, likelihood in parsed.items()}


def load_diagnostic_mapping(statements_path: Path) -> dict[str, str]:
    statements = pd.read_csv(statements_path, index_col=0)
    if "diagnostic_class" not in statements.columns:
        raise ValueError("scp_statements.csv lacks diagnostic_class")
    mapping: dict[str, str] = {}
    for code, row in statements.iterrows():
        diagnostic_class = row["diagnostic_class"]
        if isinstance(diagnostic_class, str) and diagnostic_class in SUPERCLASSES:
            mapping[str(code)] = diagnostic_class
    return mapping


def generate_multilabel_targets(
    scp_code_values: Iterable[object],
    diagnostic_mapping: Mapping[str, str],
    confidence_threshold: float = 50.0,
) -> list[dict[str, int]]:
    if not 0.0 <= confidence_threshold <= 100.0:
        raise ValueError("confidence_threshold must be between 0 and 100")

    targets: list[dict[str, int]] = []
    for value in scp_code_values:
        scp_codes = parse_scp_codes(value)
        invalid_likelihoods = [
            likelihood
            for likelihood in scp_codes.values()
            if not isinstance(likelihood, (int, float))
            or not 0.0 <= float(likelihood) <= 100.0
        ]
        if invalid_likelihoods:
            raise ValueError("SCP likelihoods must be numeric values from 0 to 100")
        codes = {
            code
            for code, likelihood in scp_codes.items()
            if likelihood >= confidence_threshold
        }
        target = {superclass: int(bool(codes & {
            code for code, target_class in diagnostic_mapping.items()
            if target_class == superclass
        })) for superclass in SUPERCLASSES}
        targets.append(target)
    return targets
