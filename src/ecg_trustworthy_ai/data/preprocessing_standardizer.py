import numpy as np
from typing import Iterable


class LeadwiseStandardizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if self.mean.shape != (12,) or self.std.shape != (12,) :
            raise ValueError("mean and std must have shape (12,)")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all():
            raise ValueError("mean and std must contain only finite values")
        if np.any(self.std <= 0):
            raise ValueError("all lead standard deviations must be positive")

    @classmethod
    def fit_from_samples(cls, samples: np.ndarray) -> "LeadwiseStandardizer":
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 3 or samples.shape[1] != 12:
            raise ValueError("training samples must have shape (records, 12, time)")
        return cls.fit_from_records(samples)

    @classmethod
    def fit_from_records(
        cls, signals: Iterable[np.ndarray]
    ) -> "LeadwiseStandardizer":
        total = np.zeros(12, dtype=np.float64)
        total_squared = np.zeros(12, dtype=np.float64)
        sample_count = 0
        for signal in signals:
            signal = np.asarray(signal, dtype=np.float32)
            if signal.ndim != 2 or signal.shape[0] != 12 or signal.shape[1] == 0:
                raise ValueError("each recording must have shape (12, time)")
            if not np.isfinite(signal).all():
                raise ValueError("training recordings must contain only finite values")
            values = signal.astype(np.float64, copy=False)
            total += values.sum(axis=1)
            total_squared += np.square(values).sum(axis=1)
            sample_count += signal.shape[1]
        if sample_count == 0:
            raise ValueError("at least one training recording is required")
        mean = total / sample_count
        variance = np.maximum(total_squared / sample_count - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std = np.where(std > np.finfo(np.float32).eps, std, 1.0)
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=np.float32)
        if signal.shape != (1000, 12) and signal.shape != (5000, 12):
            raise ValueError(f"unexpected ECG signal shape: {signal.shape}")
        return (signal - self.mean[None, :]) / self.std[None, :]
