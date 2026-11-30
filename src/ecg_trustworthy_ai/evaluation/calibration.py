from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss


def _validate_arrays(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    if logits.ndim != 2 or logits.shape != targets.shape or logits.shape[0] == 0:
        raise ValueError("logits and targets must be non-empty matching 2D arrays")
    if not np.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    return logits, targets.astype(np.float64, copy=False)


def binary_entropy(probabilities: np.ndarray, epsilon: float = 1e-7) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 0.5)")
    p = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


@dataclass(frozen=True)
class TemperatureScaler:
    mode: str
    temperatures: tuple[float, ...]
    success: bool
    messages: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        logits: np.ndarray,
        targets: np.ndarray,
        mode: str = "shared",
    ) -> "TemperatureScaler":
        logits, targets = _validate_arrays(logits, targets)
        if mode not in {"shared", "per_label"}:
            raise ValueError("mode must be 'shared' or 'per_label'")
        if np.any(targets.sum(axis=0) == 0) or np.any(targets.sum(axis=0) == len(targets)):
            raise ValueError("temperature fitting requires both classes for every label")

        def loss_for(log_temperature: float, x: np.ndarray, y: np.ndarray) -> float:
            probabilities = expit(x / np.exp(log_temperature))
            clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
            return float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))

        if mode == "shared":
            result = minimize_scalar(
                loss_for,
                args=(logits, targets),
                bounds=(-4.0, 4.0),
                method="bounded",
                options={"xatol": 1e-8, "maxiter": 500},
            )
            return cls(
                mode=mode,
                temperatures=(float(np.exp(result.x)),),
                success=bool(result.success),
                messages=(str(result.message),),
            )

        temperatures: list[float] = []
        messages: list[str] = []
        success = True
        for index in range(logits.shape[1]):
            result = minimize_scalar(
                loss_for,
                args=(logits[:, index], targets[:, index]),
                bounds=(-4.0, 4.0),
                method="bounded",
                options={"xatol": 1e-8, "maxiter": 500},
            )
            temperatures.append(float(np.exp(result.x)))
            messages.append(str(result.message))
            success = success and bool(result.success)
        return cls(mode, tuple(temperatures), success, tuple(messages))

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or not np.isfinite(logits).all():
            raise ValueError("logits must be a finite 2D array")
        if self.mode == "shared":
            if len(self.temperatures) != 1:
                raise ValueError("shared temperature scaler must have one parameter")
            return logits / self.temperatures[0]
        if len(self.temperatures) != logits.shape[1]:
            raise ValueError("per-label temperature count does not match logits")
        return logits / np.asarray(self.temperatures)[None, :]

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return expit(self.transform_logits(logits))


@dataclass(frozen=True)
class PlattMultilabelCalibration:
    slopes: tuple[float, ...]
    intercepts: tuple[float, ...]
    success: bool
    messages: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        logits: np.ndarray,
        targets: np.ndarray,
        l2: float = 1e-4,
    ) -> "PlattMultilabelCalibration":
        logits, targets = _validate_arrays(logits, targets)
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if np.any(targets.sum(axis=0) == 0) or np.any(targets.sum(axis=0) == len(targets)):
            raise ValueError("Platt fitting requires both classes for every label")
        slopes: list[float] = []
        intercepts: list[float] = []
        messages: list[str] = []
        success = True
        for index in range(logits.shape[1]):
            x = logits[:, index]
            y = targets[:, index]

            def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
                slope = np.exp(parameters[0])
                intercept = parameters[1]
                z = slope * x + intercept
                p = expit(z)
                clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
                value = -np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
                value += 0.5 * l2 * float(np.sum(parameters**2))
                residual = p - y
                gradient = np.array(
                    [
                        np.mean(residual * slope * x) + l2 * parameters[0],
                        np.mean(residual) + l2 * parameters[1],
                    ]
                )
                return float(value), gradient

            result = minimize(
                objective,
                np.array([0.0, 0.0]),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            slopes.append(float(np.exp(result.x[0])))
            intercepts.append(float(result.x[1]))
            messages.append(str(result.message))
            success = success and bool(result.success)
        return cls(tuple(slopes), tuple(intercepts), success, tuple(messages))

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or logits.shape[1] != len(self.slopes):
            raise ValueError("logit columns do not match Platt parameters")
        if not np.isfinite(logits).all():
            raise ValueError("logits must contain only finite values")
        return expit(
            logits * np.asarray(self.slopes)[None, :]
            + np.asarray(self.intercepts)[None, :]
        )


@dataclass(frozen=True)
class CalibrationMetrics:
    macro_brier: float
    macro_log_loss: float
    macro_ece: float
    per_label: dict[str, dict[str, Optional[float] | int]]


def calibration_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
    n_bins: int = 15,
) -> CalibrationMetrics:
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.ndim != 2 or targets.shape != probabilities.shape or not len(targets):
        raise ValueError("targets and probabilities must be non-empty matching 2D arrays")
    if targets.shape[1] != len(label_names) or not label_names:
        raise ValueError("label_names must match target columns")
    if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must contain only finite binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")

    per_label: dict[str, dict[str, Optional[float] | int]] = {}
    briers: list[float] = []
    losses: list[float] = []
    eces: list[float] = []
    for index, name in enumerate(label_names):
        y = targets[:, index].astype(np.int8)
        p = probabilities[:, index]
        clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
        brier = float(np.mean((p - y) ** 2))
        loss = float(log_loss(y, clipped, labels=[0, 1]))
        bin_id = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
        ece = 0.0
        bins: list[dict[str, float | int]] = []
        for bin_index in range(n_bins):
            mask = bin_id == bin_index
            count = int(mask.sum())
            if count == 0:
                continue
            mean_probability = float(p[mask].mean())
            observed_frequency = float(y[mask].mean())
            ece += count / len(y) * abs(mean_probability - observed_frequency)
            bins.append(
                {
                    "bin": bin_index,
                    "count": count,
                    "mean_probability": mean_probability,
                    "observed_frequency": observed_frequency,
                }
            )
        per_label[name] = {
            "count": len(y),
            "positive_count": int(y.sum()),
            "prevalence": float(y.mean()),
            "brier": brier,
            "log_loss": loss,
            "ece_equal_width": float(ece),
            "bins": bins,
        }
        briers.append(brier)
        losses.append(loss)
        eces.append(float(ece))
    return CalibrationMetrics(
        macro_brier=float(np.mean(briers)),
        macro_log_loss=float(np.mean(losses)),
        macro_ece=float(np.mean(eces)),
        per_label=per_label,
    )


@dataclass
class IsotonicMultilabelCalibration:
    calibrators: list[IsotonicRegression]

    @classmethod
    def fit(
        cls,
        probabilities: np.ndarray,
        targets: np.ndarray,
    ) -> "IsotonicMultilabelCalibration":
        probabilities = np.asarray(probabilities, dtype=np.float64)
        targets = np.asarray(targets)
        if (
            probabilities.ndim != 2
            or probabilities.shape != targets.shape
            or not len(probabilities)
        ):
            raise ValueError("probabilities and targets must be non-empty matching 2D arrays")
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise ValueError("probabilities must be finite values in [0, 1]")
        if not np.isfinite(targets).all() or not np.isin(targets, (0, 1)).all():
            raise ValueError("targets must contain only finite binary values")
        calibrators: list[IsotonicRegression] = []
        for index in range(targets.shape[1]):
            if len(np.unique(targets[:, index])) < 2:
                raise ValueError(f"label {index} lacks both classes")
            calibrators.append(
                IsotonicRegression(out_of_bounds="clip").fit(
                    probabilities[:, index], targets[:, index]
                )
            )
        return cls(calibrators=calibrators)

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[1] != len(self.calibrators):
            raise ValueError("probability columns do not match calibrators")
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise ValueError("probabilities must be finite values in [0, 1]")
        return np.column_stack(
            [
                calibrator.predict(probabilities[:, index])
                for index, calibrator in enumerate(self.calibrators)
            ]
        )
