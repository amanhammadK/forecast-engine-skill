from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ForecastEngineError(Exception):
    """Base error for forecast-engine."""


class DataValidationError(ForecastEngineError):
    """Raised when input data or parameters are malformed or invalid."""


class ModelEligibilityError(ForecastEngineError):
    """Raised when a model cannot be fitted to a given series."""


@dataclass(frozen=True)
class TimeSeries:
    """Validated univariate time series."""

    values: tuple[float, ...]
    timestamps: tuple[str, ...]
    frequency: str = "step"
    value_name: str = "value"
    date_name: str = "timestamp"
    missing_filled: int = 0

    def __len__(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class AccuracyMetrics:
    """Standard deterministic forecasting error metrics."""

    mae: float
    rmse: float
    smape: float
    mase: float | None
    n_points: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mae": round(self.mae, 6),
            "rmse": round(self.rmse, 6),
            "smape": round(self.smape, 6),
            "mase": None if self.mase is None else round(self.mase, 6),
            "n_points": self.n_points,
        }


@dataclass(frozen=True)
class ModelFit:
    """Fitted forecasting model state and diagnostics."""

    model: str
    params: dict[str, float | int]
    fitted_values: tuple[float, ...]
    residuals: tuple[float, ...]
    season_length: int
    sse: float
    state: dict[str, Any] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "params": self.params,
            "season_length": self.season_length,
            "insample_sse": round(self.sse, 6),
        }


@dataclass(frozen=True)
class FoldResult:
    """Metrics and predictions for one rolling-origin CV fold."""

    fold_index: int
    train_size: int
    origin_timestamp: str
    actuals: tuple[float, ...]
    predictions: tuple[float, ...]
    metrics: AccuracyMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_index": self.fold_index,
            "train_size": self.train_size,
            "origin_timestamp": self.origin_timestamp,
            "actuals": [round(v, 6) for v in self.actuals],
            "predictions": [round(v, 6) for v in self.predictions],
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class ModelBacktestResult:
    """Aggregated rolling-origin cross-validation result for one model."""

    model: str
    metrics: AccuracyMetrics
    folds: tuple[FoldResult, ...]
    horizon_abs_residuals: dict[int, tuple[float, ...]]
    per_horizon_mae: dict[int, float]

    def to_dict(self, include_folds: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "model": self.model,
            "folds_evaluated": len(self.folds),
            "metrics": self.metrics.to_dict(),
            "per_horizon_mae": {
                str(step): round(val, 6) for step, val in sorted(self.per_horizon_mae.items())
            },
        }
        if include_folds:
            data["folds"] = [fold.to_dict() for fold in self.folds]
        return data


@dataclass(frozen=True)
class BacktestReport:
    """Comparison leaderboard across candidate models."""

    metric: str
    horizon: int
    season_length: int
    window: str
    series_length: int
    best_model: str
    results: tuple[ModelBacktestResult, ...]
    skipped: dict[str, str] = field(default_factory=dict)

    def to_dict(self, include_folds: bool = False) -> dict[str, Any]:
        return {
            "selection_metric": self.metric,
            "horizon": self.horizon,
            "season_length": self.season_length,
            "window": self.window,
            "series_length": self.series_length,
            "best_model": self.best_model,
            "leaderboard": [r.to_dict(include_folds=include_folds) for r in self.results],
            "skipped_models": self.skipped,
        }


@dataclass(frozen=True)
class ForecastPoint:
    """Single step ahead forecast with conformal prediction bounds."""

    step: int
    timestamp: str
    forecast: float
    lower: float
    upper: float
    interval_half_width: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "forecast": round(self.forecast, 6),
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "interval_half_width": round(self.interval_half_width, 6),
        }


@dataclass(frozen=True)
class ForecastResult:
    """Complete deterministic forecast output."""

    selected_model: str
    requested_model: str
    selection_metric: str
    horizon: int
    season_length: int
    confidence_level: float
    interval_method: str
    calibration_samples: int
    series_length: int
    frequency: str
    non_negative: bool
    fit: ModelFit
    forecasts: tuple[ForecastPoint, ...]
    backtest_metrics: AccuracyMetrics | None
    leaderboard: tuple[ModelBacktestResult, ...] = ()
    skipped_models: dict[str, str] = field(default_factory=dict)
    history_tail: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_model": self.selected_model,
            "requested_model": self.requested_model,
            "selection_metric": self.selection_metric,
            "horizon": self.horizon,
            "season_length": self.season_length,
            "confidence_level": self.confidence_level,
            "interval_method": self.interval_method,
            "calibration_samples": self.calibration_samples,
            "series_length": self.series_length,
            "frequency": self.frequency,
            "non_negative": self.non_negative,
            "model_fit": self.fit.to_dict(),
            "backtest_metrics": (
                None if self.backtest_metrics is None else self.backtest_metrics.to_dict()
            ),
            "forecasts": [pt.to_dict() for pt in self.forecasts],
            "leaderboard": [item.to_dict(include_folds=False) for item in self.leaderboard],
            "skipped_models": self.skipped_models,
        }


@dataclass(frozen=True)
class SeriesInspection:
    """Diagnostic summary of an input time series."""

    length: int
    frequency: str
    start_timestamp: str
    end_timestamp: str
    min_value: float
    max_value: float
    mean: float
    std: float
    trend_slope: float
    all_positive: bool
    missing_filled: int
    detected_season_length: int
    seasonality_strength: float
    eligible_models: tuple[str, ...]
    ineligible_models: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "length": self.length,
            "frequency": self.frequency,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "min": round(self.min_value, 6),
            "max": round(self.max_value, 6),
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "trend_slope": round(self.trend_slope, 6),
            "all_positive": self.all_positive,
            "missing_filled": self.missing_filled,
            "detected_season_length": self.detected_season_length,
            "seasonality_strength": round(self.seasonality_strength, 6),
            "eligible_models": list(self.eligible_models),
            "ineligible_models": self.ineligible_models,
        }
