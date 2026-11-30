from src.ecg_trustworthy_ai.data.labels import (
    generate_multilabel_targets,
    parse_scp_codes,
)


def test_parse_scp_codes_accepts_python_style_dictionary() -> None:
    assert parse_scp_codes("{'NORM': 100.0, 'SR': 0.0}") == {
        "NORM": 100.0,
        "SR": 0.0,
    }


def test_generate_targets_is_multilabel() -> None:
    mapping = {"NORM": "NORM", "AMI": "MI", "STACH": "STTC"}
    targets = generate_multilabel_targets(
        ["{'NORM': 100, 'AMI': 100}"],
        mapping,
        confidence_threshold=0.0,
    )
    assert targets == [{"NORM": 1, "MI": 1, "STTC": 0, "CD": 0, "HYP": 0}]


def test_zero_likelihood_is_not_positive() -> None:
    mapping = {"NORM": "NORM", "SBRAD": "NORM"}
    targets = generate_multilabel_targets(
        ["{'NORM': 100, 'SBRAD': 0}"],
        mapping,
        confidence_threshold=0.0,
    )
    assert targets[0]["NORM"] == 1


def test_primary_threshold_includes_exactly_50() -> None:
    mapping = {"NORM": "NORM"}
    targets = generate_multilabel_targets(
        ["{'NORM': 50}"],
        mapping,
        confidence_threshold=50.0,
    )
    assert targets[0]["NORM"] == 1


def test_invalid_likelihood_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="0 to 100"):
        generate_multilabel_targets(["{'NORM': 101}"], {"NORM": "NORM"})
