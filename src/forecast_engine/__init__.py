"""Deterministic pure-Python time-series forecasting library and Agent Skill CLI."""

from __future__ import annotations

__version__ = "0.1.0"

from forecast_engine.backtest import backtest_models, rolling_origin_backtest
from forecast_engine.engine import forecast_series, inspect_series, resolve_season_length
from forecast_engine.io import detect_season_length, load_series, series_from_values
from forecast_engine.metrics import (
    VALID_METRICS,
    compute_metrics,
    conformal_quantile,
    mae,
    mase,
    rmse,
    smape,
)
from forecast_engine.models import (
    ALL_MODELS,
    MODEL_SPECS,
    check_model_eligibility,
    fit_model,
    normalize_model_name,
    predict_steps,
)
from forecast_engine.types import (
    AccuracyMetrics,
    BacktestReport,
    DataValidationError,
    FoldResult,
    ForecastEngineError,
    ForecastPoint,
    ForecastResult,
    ModelBacktestResult,
    ModelEligibilityError,
    ModelFit,
    SeriesInspection,
    TimeSeries,
)

__all__ = [
    "ALL_MODELS",
    "MODEL_SPECS",
    "VALID_METRICS",
    "AccuracyMetrics",
    "BacktestReport",
    "DataValidationError",
    "FoldResult",
    "ForecastEngineError",
    "ForecastPoint",
    "ForecastResult",
    "ModelBacktestResult",
    "ModelEligibilityError",
    "ModelFit",
    "SeriesInspection",
    "TimeSeries",
    "__version__",
    "backtest_models",
    "check_model_eligibility",
    "compute_metrics",
    "conformal_quantile",
    "detect_season_length",
    "fit_model",
    "forecast_series",
    "inspect_series",
    "load_series",
    "mae",
    "mase",
    "normalize_model_name",
    "predict_steps",
    "resolve_season_length",
    "rmse",
    "rolling_origin_backtest",
    "series_from_values",
    "smape",
]
