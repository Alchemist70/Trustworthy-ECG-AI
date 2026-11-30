import numpy as np


def standardize_leadwise(signal: np.ndarray) -> np.ndarray:
    if signal.ndim != 2:
        raise ValueError("signal must have shape (time, leads)")
    mean = np.mean(signal, axis=0, keepdims=True)
    std = np.std(signal, axis=0, keepdims=True)
    std = np.where(std > 0, std, 1.0)
    return (signal - mean) / std
