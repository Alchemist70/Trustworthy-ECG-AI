import json
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from types import SimpleNamespace

from ecg_trustworthy_ai.evaluation.bootstrap import (
    paired_patient_cluster_bootstrap_difference,
    patient_cluster_bootstrap,
)
from ecg_trustworthy_ai.evaluation.calibration import (
    PlattMultilabelCalibration,
    TemperatureScaler,
    binary_entropy,
    calibration_metrics,
)
from ecg_trustworthy_ai.evaluation.robustness import (
    add_baseline_wander,
    add_gaussian_noise,
    add_powerline_interference,
    scale_amplitude,
)
from ecg_trustworthy_ai.evaluation.selective import (
    recording_uncertainty,
    retained_mask,
    risk_coverage_curve,
)
from ecg_trustworthy_ai.evaluation.thresholds import (
    compare_threshold_metrics,
    select_f1_thresholds,
)
from ecg_trustworthy_ai.evaluation.inference import (
    _verify_validation_cache,
    _validation_cache_identity_hashes,
    predict_partition,
)
from ecg_trustworthy_ai.data.dataset import PTBXL_LEAD_NAMES
from scripts.evaluate_baseline import (
    _format_optional_metric,
    _write_research_report,
    cross_validated_calibration,
)


def test_temperature_and_platt_calibration_are_stable() -> None:
    logits = np.array([[-3.0, -2.0], [-1.0, 1.0], [1.0, -1.0], [3.0, 2.0]])
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    shared = TemperatureScaler.fit(logits, targets, mode="shared")
    separate = TemperatureScaler.fit(logits, targets, mode="per_label")
    platt = PlattMultilabelCalibration.fit(logits, targets)

    for probabilities in (
        shared.predict_proba(logits),
        separate.predict_proba(logits),
        platt.predict_proba(logits),
    ):
        assert probabilities.shape == targets.shape
        assert np.isfinite(probabilities).all()
        assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_calibration_rejects_nonfinite_inputs_and_reports_ece() -> None:
    with pytest.raises(ValueError, match="finite"):
        TemperatureScaler.fit(
            np.array([[np.inf], [0.0]]),
            np.array([[1], [0]]),
        )
    targets = np.array([[0], [1], [1], [0]])
    probabilities = np.full((4, 1), 0.5)
    metrics = calibration_metrics(targets, probabilities, ["A"], n_bins=5)
    assert metrics.per_label["A"]["ece_equal_width"] == pytest.approx(0.0)
    assert metrics.per_label["A"]["count"] == 4
    assert binary_entropy(np.array([[0.5]])).item() == pytest.approx(np.log(2))


def test_uncertainty_and_risk_coverage_use_record_level_entropy() -> None:
    targets = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    probabilities = np.array([[0.05, 0.05], [0.95, 0.95], [0.45, 0.55], [0.5, 0.5]])
    uncertainty = recording_uncertainty(probabilities)
    assert uncertainty[0] < uncertainty[3]
    assert retained_mask(probabilities, 0.0).all()
    result = risk_coverage_curve(
        targets, probabilities, ecg_ids=np.array([4, 3, 2, 1]), coverages=(0.5, 1.0)
    )
    assert [row["retained_recordings"] for row in result["curves"]] == [2, 4]
    assert "normalized binary entropy" in result["uncertainty"]


def test_f1_threshold_selection_is_per_label_and_explicit() -> None:
    targets = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    probabilities = np.array([[0.1, 0.2], [0.4, 0.8], [0.7, 0.6], [0.9, 0.3]])
    selected = select_f1_thresholds(targets, probabilities, ["A", "B"])
    comparison = compare_threshold_metrics(targets, probabilities, ["A", "B"], selected)
    assert selected["A"]["status"] == "selected"
    assert 0.0 <= selected["A"]["threshold"] <= 1.0
    assert comparison["per_label"]["A"]["f1"] == pytest.approx(1.0)
    assert comparison["fixed_0_5_macro_metrics"]["f1"] is not None


def test_perturbations_preserve_shape_are_finite_and_seeded() -> None:
    signal = np.zeros((2, 12, 1000), dtype=np.float32)
    first = add_gaussian_noise(signal, 0.01, np.random.default_rng(42))
    second = add_gaussian_noise(signal, 0.01, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    for perturbed in (
        add_baseline_wander(signal, 0.05),
        add_powerline_interference(signal, 0.02, phase=0.25),
        scale_amplitude(signal + 1.0, 0.9),
    ):
        assert perturbed.shape == signal.shape
        assert np.isfinite(perturbed).all()
    with pytest.raises(ValueError, match="parameters"):
        add_powerline_interference(signal, 0.01, frequency_hz=51.0)


def test_patient_cluster_bootstrap_is_reproducible_and_paired() -> None:
    targets = np.array([[0, 0], [1, 1], [0, 1], [1, 0], [0, 0], [1, 1]])
    probabilities = np.array(
        [[0.1, 0.1], [0.9, 0.9], [0.2, 0.8], [0.8, 0.2], [0.2, 0.3], [0.8, 0.7]]
    )
    patients = np.array([10, 11, 12, 13, 10, 11])
    first = patient_cluster_bootstrap(targets, probabilities, patients, 50, 7)
    second = patient_cluster_bootstrap(targets, probabilities, patients, 50, 7)
    assert first == second
    assert first["metrics"]["macro_auroc"]["estimate"] == pytest.approx(1.0)
    paired = paired_patient_cluster_bootstrap_difference(
        targets, probabilities, probabilities, patients, 50, 7
    )
    assert paired["metrics"]["macro_auroc"]["bootstrap_mean_difference_comparison_minus_reference"] == pytest.approx(0.0)
    assert paired["metrics"]["macro_auroc"]["point_difference_comparison_minus_reference"] == pytest.approx(0.0)


def test_grouped_bootstrap_rejects_missing_patient_ids() -> None:
    with pytest.raises(ValueError, match="missing"):
        patient_cluster_bootstrap(
            np.array([[0], [1]]),
            np.array([[0.2], [0.8]]),
            np.array([1.0, np.nan]),
            n_resamples=10,
        )


def test_bootstrap_point_estimate_and_undefined_label_are_explicit() -> None:
    targets = np.array([[0, 0], [1, 0], [0, 0], [1, 0]])
    probabilities = np.array([[0.1, 0.4], [0.8, 0.3], [0.2, 0.2], [0.9, 0.1]])
    patients = np.array([10, 11, 10, 12])

    result = patient_cluster_bootstrap(
        targets, probabilities, patients, n_resamples=30, seed=3
    )

    assert result["metrics"]["macro_auroc"]["estimate"] == pytest.approx(1.0)
    assert result["undefined_point_estimate_labels"] == {
        "auroc": 1,
        "average_precision": 1,
    }
    assert result["undefined_label_occurrences_across_replicates"]["auroc"] > 0
    assert result["metrics"]["macro_brier"]["valid_replicates"] == 30


def test_calibration_oof_is_complete_and_patient_grouped(monkeypatch) -> None:
    import scripts.evaluate_baseline as evaluate_baseline

    def fake_fit(method, logits, targets):
        return SimpleNamespace(
            success=True,
            mode="shared",
            temperatures=(1.0,),
            messages=("synthetic test calibrator",),
            slopes=(1.0,) * targets.shape[1],
            intercepts=(0.0,) * targets.shape[1],
            predict_proba=expit,
        )

    monkeypatch.setattr(evaluate_baseline, "_fit_fold_calibrator", fake_fit)
    rng = np.random.default_rng(42)
    patient_group = np.repeat(np.arange(50), 2)
    group_index = np.repeat(np.arange(50), 2)
    targets = np.column_stack(
        (
            group_index % 2,
            group_index % 3 == 0,
            group_index % 4 < 2,
            group_index % 5 == 0,
            group_index % 7 < 3,
        )
    ).astype(np.int8)
    logits = (targets * 2.0 - 1.0) + rng.normal(0.0, 0.7, targets.shape)
    scores = expit(logits)
    ecg_ids = np.arange(len(targets), dtype=np.int64)

    oof, summaries, result = cross_validated_calibration(
        logits,
        targets,
        scores,
        patient_group,
        ecg_ids,
        n_splits=5,
    )
    assignments = result["oof_predictions"]["calibration_cv_fold"].to_numpy()

    assert set(oof) == {
        "uncalibrated",
        "temperature_shared",
        "temperature_per_label",
        "platt_per_label",
    }
    assert len(summaries) == len(oof)
    assert np.all((assignments >= 1) & (assignments <= 5))
    for patient in np.unique(patient_group):
        assert len(np.unique(assignments[patient_group == patient])) == 1
    for probabilities in oof.values():
        assert probabilities.shape == targets.shape
        assert np.isfinite(probabilities).all()


@pytest.mark.parametrize("identity_index", (0, 1))
def test_validation_cache_accepts_legacy_and_full_identity(
    tmp_path, monkeypatch, identity_index
) -> None:
    import sys

    manifest = tmp_path / "SHA256SUMS.txt"
    manifest.write_text("test manifest", encoding="utf-8")
    metadata = pd.DataFrame(
        {"filename_lr": [f"records100/00000/{index:06d}" for index in (1, 2, 3)]},
        index=pd.Index([1, 2, 3], name="ecg_id"),
    )

    legacy, full = _validation_cache_identity_hashes(metadata, tmp_path)
    assert legacy != full

    cache_path = tmp_path / "validation.npy"
    np.save(cache_path, np.zeros((3, 12, 1000), dtype=np.float32))
    progress_path = tmp_path / "validation.progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "completed_records": 3,
                "total_records": 3,
                "record_ids_sha256": (legacy, full)[identity_index],
            }
        ),
        encoding="utf-8",
    )
    signal = np.zeros((1000, 12), dtype=np.float32)
    monkeypatch.setitem(
        sys.modules,
        "wfdb",
        SimpleNamespace(
            rdrecord=lambda _path: SimpleNamespace(
                p_signal=signal,
                fs=100,
                sig_name=list(PTBXL_LEAD_NAMES),
                units=["mV"] * 12,
            )
        ),
    )

    cached = _verify_validation_cache(metadata, cache_path, progress_path, tmp_path)
    assert not np.any(cached)
    cached._mmap.close()


def test_validation_inference_rejects_test_partition_before_data_access() -> None:
    with pytest.raises(ValueError, match="only permits validation"):
        predict_partition(None, None, None, partition="test")


def test_research_report_rejects_missing_required_schema(tmp_path) -> None:
    with pytest.raises(ValueError, match="baseline_metrics is missing required fields"):
        _write_research_report(
            tmp_path / "report.md",
            {},
            {},
            {},
            {},
            {},
            {},
            {},
            {},
            "uncalibrated",
        )


def test_report_formats_undefined_metrics_explicitly() -> None:
    assert _format_optional_metric(None) == "NA"
    with pytest.raises(ValueError, match="finite numeric"):
        _format_optional_metric(float("nan"))
