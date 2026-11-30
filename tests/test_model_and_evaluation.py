import numpy as np

try:
    import torch
except ImportError:
    torch = None

import pytest

from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics
from ecg_trustworthy_ai.evaluation.selective import retained_mask
from ecg_trustworthy_ai.evaluation.robustness import add_baseline_wander, scale_amplitude


@pytest.mark.skipif(torch is None, reason="PyTorch is not installed")
def test_conv_baseline_output_shape() -> None:
    from ecg_trustworthy_ai.models.baseline import ECGConvBaseline

    model = ECGConvBaseline(num_labels=5)
    logits = model(torch.zeros((2, 12, 1000), dtype=torch.float32))
    assert logits.shape == (2, 5)


def test_multilabel_metrics() -> None:
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.7], [0.1, 0.2]])
    metrics = multilabel_metrics(targets, probabilities, ["A", "B"])
    assert metrics.macro_auroc == pytest.approx(1.0)


def test_selective_mask_and_perturbations() -> None:
    probabilities = np.array([[0.9, 0.1], [0.6, 0.4], [0.51, 0.49]])
    assert retained_mask(probabilities, 0.0).sum() == 3
    signal = np.ones((12, 100), dtype=np.float32)
    assert add_baseline_wander(signal, 0.1).shape == signal.shape
    assert np.isclose(scale_amplitude(signal, 2.0).mean(), 2.0)
