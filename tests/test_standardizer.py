import numpy as np
import pytest

from ecg_trustworthy_ai.data.preprocessing_standardizer import LeadwiseStandardizer


def test_standardizer_uses_training_statistics() -> None:
    samples = np.ones((4, 12, 1000), dtype=np.float32)
    samples[:, 0, :] *= 2.0
    standardizer = LeadwiseStandardizer.fit_from_samples(samples)
    transformed = standardizer.transform(np.ones((1000, 12), dtype=np.float32))
    assert transformed.shape == (1000, 12)
    assert np.isfinite(transformed).all()
