import numpy as np
import pytest

from ecg_trustworthy_ai.data.preprocessing import standardize_leadwise


def test_standardize_leadwise_preserves_shape_and_zero_mean() -> None:
    signal = np.arange(40, dtype=np.float32).reshape(10, 4)
    standardized = standardize_leadwise(signal)
    assert standardized.shape == signal.shape
    np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=1e-6)


def test_standardize_rejects_non_matrix_input() -> None:
    with pytest.raises(ValueError, match="time, leads"):
        standardize_leadwise(np.zeros((10,), dtype=np.float32))
