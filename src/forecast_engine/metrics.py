from __future__ import annotations

import math
from collections.abc import Sequence

from forecast_engine.types import AccuracyMetrics, DataValidationError

VALID_METRICS = ("mae", "rmse", "smape", "mase")


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Mean Absolute Error."""
    _validate_pair(actual, predicted)
    return sum(abs(a - p) for a, p in zip(actual, predicted, strict=True)) / len(actual)


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Root Mean Squared Error."""
    _validate_pair(actual, predicted)
    mse = sum((a - p) ** 2 for a, p in zip(actual, predicted, strict=True)) / len(actual)
    return math.sqrt(mse)


def smape(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Symmetric Mean Absolute Percentage Error (percentage scale, 0-200)."""
    _validate_pair(actual, predicted)
    total = 0.0
    for a, p in zip(actual, predicted, strict=True):
        denom = abs(a) + abs(p)
        if denom == 0.0:
            continue
        total += 200.0 * abs(a - p) / denom
    return total / len(actual)


def naive_scale(train: Sequence[float], season_length: int = 1) -> float | None:
    """Compute in-sample naive or seasonal-naive one-step MAE denominator for MASE."""
    lag = season_length if season_length >= 2 and len(train) > season_length else 1
    if len(train) <= lag:
        return None
    diffs = [abs(train[i] - train[i - lag]) for i in range(lag, len(train))]
    scale = sum(diffs) / len(diffs)
    return scale if scale > 1e-12 else None


def mase(
    actual: Sequence[float],
    predicted: Sequence[float],
    train: Sequence[float],
    season_length: int = 1,
) -> float | None:
    """Mean Absolute Scaled Error relative to in-sample naive/seasonal-naive MAE."""
    scale = naive_scale(train, season_length=season_length)
    if scale is None:
        return None
    return mae(actual, predicted) / scale


def compute_metrics(
    actual: Sequence[float],
    predicted: Sequence[float],
    scale_denom: float | None = None,
) -> AccuracyMetrics:
    """Compute MAE, RMSE, sMAPE, and optional MASE for aligned actual/predicted sequences."""
    _validate_pair(actual, predicted)
    mae_val = mae(actual, predicted)
    rmse_val = rmse(actual, predicted)
    smape_val = smape(actual, predicted)
    mase_val = None if scale_denom is None or scale_denom <= 1e-12 else mae_val / scale_denom
    return AccuracyMetrics(
        mae=mae_val,
        rmse=rmse_val,
        smape=smape_val,
        mase=mase_val,
        n_points=len(actual),
    )


def metric_value(metrics: AccuracyMetrics, name: str) -> float:
    """Extract a comparable numeric score from AccuracyMetrics (lower is better)."""
    key = name.lower()
    if key not in VALID_METRICS:
        raise DataValidationError(
            f"Unsupported metric '{name}'. Expected one of: {', '.join(VALID_METRICS)}"
        )
    if key == "mase":
        return metrics.mase if metrics.mase is not None else metrics.rmse
    return float(getattr(metrics, key))


def conformal_quantile(abs_residuals: Sequence[float], confidence_level: float) -> float:
    """Finite-sample conformal quantile: ceil((1 - alpha) * (n + 1)) / n on sorted residuals.

    Guarantees marginal finite-sample coverage >= confidence_level under exchangeability.
    """
    if not (0.0 < confidence_level < 1.0):
        raise DataValidationError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level}"
        )
    if not abs_residuals:
        return 0.0
    ordered = sorted(abs(float(r)) for r in abs_residuals)
    n = len(ordered)
    rank = math.ceil(confidence_level * (n + 1))
    idx = min(max(rank - 1, 0), n - 1)
    return ordered[idx]


def _validate_pair(actual: Sequence[float], predicted: Sequence[float]) -> None:
    if len(actual) != len(predicted):
        raise DataValidationError(
            f"Length mismatch between actual ({len(actual)}) and predicted ({len(predicted)})"
        )
    if len(actual) == 0:
        raise DataValidationError("Cannot compute metrics on empty sequences")
