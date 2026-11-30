from __future__ import annotations

import numpy as np


def _validated_signal(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim not in {2, 3}:
        raise ValueError("signal must have shape (leads, time) or (batch, leads, time)")
    if signal.shape[-1] == 0 or not np.isfinite(signal).all():
        raise ValueError("signal must have a non-empty time axis and finite values")
    return signal


def add_gaussian_noise(
    signal: np.ndarray,
    sigma: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    signal = _validated_signal(signal)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a finite non-negative value in signal units")
    generator = rng if rng is not None else np.random.default_rng()
    perturbed = signal + generator.normal(0.0, sigma, size=signal.shape)
    if not np.isfinite(perturbed).all():
        raise FloatingPointError("Gaussian-noise transformation produced non-finite values")
    return perturbed.astype(np.float32, copy=False)


def add_baseline_wander(
    signal: np.ndarray,
    amplitude: float,
    frequency_hz: float = 0.33,
    sampling_hz: float = 100.0,
) -> np.ndarray:
    signal = _validated_signal(signal)
    if (
        not np.isfinite(amplitude)
        or not np.isfinite(frequency_hz)
        or not np.isfinite(sampling_hz)
        or amplitude < 0
        or frequency_hz < 0
        or sampling_hz <= 0
        or frequency_hz > sampling_hz / 2
    ):
        raise ValueError("invalid baseline-wander parameters")
    time = np.arange(signal.shape[-1], dtype=np.float64) / sampling_hz
    wander = amplitude * np.sin(2.0 * np.pi * frequency_hz * time)
    perturbed = signal + wander.astype(np.float32)
    if not np.isfinite(perturbed).all():
        raise FloatingPointError("baseline-wander transformation produced non-finite values")
    return perturbed.astype(np.float32, copy=False)


def add_powerline_interference(
    signal: np.ndarray,
    amplitude: float,
    frequency_hz: float = 50.0,
    sampling_hz: float = 100.0,
    phase: float = 0.0,
) -> np.ndarray:
    signal = _validated_signal(signal)
    if (
        not np.isfinite(amplitude)
        or not np.isfinite(frequency_hz)
        or not np.isfinite(sampling_hz)
        or not np.isfinite(phase)
        or amplitude < 0
        or frequency_hz <= 0
        or sampling_hz <= 0
        or frequency_hz > sampling_hz / 2
    ):
        raise ValueError("invalid powerline-interference parameters")
    time = np.arange(signal.shape[-1], dtype=np.float64) / sampling_hz
    interference = amplitude * np.cos(2.0 * np.pi * frequency_hz * time + phase)
    perturbed = signal + interference.astype(np.float32)
    if not np.isfinite(perturbed).all():
        raise FloatingPointError(
            "powerline-interference transformation produced non-finite values"
        )
    return perturbed.astype(np.float32, copy=False)


def scale_amplitude(signal: np.ndarray, factor: float) -> np.ndarray:
    signal = _validated_signal(signal)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("factor must be a finite positive value")
    perturbed = signal * factor
    if not np.isfinite(perturbed).all():
        raise FloatingPointError("amplitude scaling produced non-finite values")
    return perturbed.astype(np.float32, copy=False)
