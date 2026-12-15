from __future__ import annotations

import math
from collections.abc import Sequence

from forecast_engine.backtest import backtest_models, rolling_origin_backtest
from forecast_engine.io import (
    detect_season_length,
    generate_future_timestamps,
    linear_trend_slope,
)
from forecast_engine.metrics import VALID_METRICS, conformal_quantile
from forecast_engine.models import (
    ALL_MODELS,
    check_model_eligibility,
    fit_model,
    normalize_model_name,
    predict_steps,
)
from forecast_engine.types import (
    AccuracyMetrics,
    DataValidationError,
    ForecastPoint,
    ForecastResult,
    ModelBacktestResult,
    ModelEligibilityError,
    ModelFit,
    SeriesInspection,
    TimeSeries,
)


def inspect_series(
    series: TimeSeries,
    *,
    season_length: int | None = None,
) -> SeriesInspection:
    """Compute descriptive statistics, seasonality diagnostics, and model eligibility."""
    vals = series.values
    n = len(vals)
    mean_val = sum(vals) / n
    var_val = sum((v - mean_val) ** 2 for v in vals) / n
    std_val = math.sqrt(var_val)
    slope = linear_trend_slope(vals)
    detected_m, strength = detect_season_length(vals, frequency=series.frequency)
    check_m = season_length if season_length is not None else detected_m

    eligible: list[str] = []
    ineligible: dict[str, str] = {}
    for model_name in ALL_MODELS:
        ok, reason = check_model_eligibility(model_name, vals, season_length=check_m)
        if ok:
            eligible.append(model_name)
        elif reason is not None:
            ineligible[model_name] = reason

    return SeriesInspection(
        length=n,
        frequency=series.frequency,
        start_timestamp=series.timestamps[0],
        end_timestamp=series.timestamps[-1],
        min_value=min(vals),
        max_value=max(vals),
        mean=mean_val,
        std=std_val,
        trend_slope=slope,
        all_positive=min(vals) > 0.0,
        missing_filled=series.missing_filled,
        detected_season_length=detected_m,
        seasonality_strength=strength,
        eligible_models=tuple(eligible),
        ineligible_models=ineligible,
    )


def forecast_series(
    series: TimeSeries,
    *,
    horizon: int = 6,
    model: str = "auto",
    season_length: int | str = 1,
    metric: str = "mase",
    confidence_level: float = 0.90,
    folds: int | None = 5,
    step: int | None = None,
    min_train_size: int | None = None,
    window: str = "expanding",
    non_negative: bool = False,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
) -> ForecastResult:
    """Fit or auto-select a deterministic forecasting model with conformal prediction intervals."""
    if horizon < 1:
        raise DataValidationError(f"horizon must be >= 1, got {horizon}")
    if not (0.0 < confidence_level < 1.0):
        raise DataValidationError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level}"
        )
    metric_key = metric.lower()
    if metric_key not in VALID_METRICS:
        raise DataValidationError(
            f"Unsupported metric '{metric}'. Expected one of: {', '.join(VALID_METRICS)}"
        )

    resolved_season = resolve_season_length(series, season_length)
    requested = normalize_model_name(model, allow_auto=True)

    leaderboard: tuple[ModelBacktestResult, ...] = ()
    skipped: dict[str, str] = {}
    selected_backtest: ModelBacktestResult | None = None

    if requested == "auto":
        try:
            report = backtest_models(
                series,
                models=ALL_MODELS,
                horizon=horizon,
                season_length=resolved_season,
                metric=metric_key,
                folds=folds,
                step=step,
                min_train_size=min_train_size,
                window=window,
            )
            selected_name = report.best_model
            leaderboard = report.results
            skipped = report.skipped
            selected_backtest = report.results[0]
        except ModelEligibilityError:
            # Series is too short for multi-fold rolling-origin CV with this horizon;
            # fall back deterministically to lowest in-sample RMSE across eligible models.
            selected_name, skipped = _select_short_series_model(
                series.values, season_length=resolved_season
            )
    else:
        selected_name = requested
        try:
            selected_backtest = rolling_origin_backtest(
                series,
                selected_name,
                horizon=horizon,
                season_length=resolved_season,
                folds=folds,
                step=step,
                min_train_size=min_train_size,
                window=window,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
            leaderboard = (selected_backtest,)
        except ModelEligibilityError:
            selected_backtest = None

    # Refit the selected model on the full series to produce the final point forecasts.
    final_fit = fit_model(
        selected_name,
        series.values,
        season_length=resolved_season,
        alpha=alpha if requested != "auto" else None,
        beta=beta if requested != "auto" else None,
        gamma=gamma if requested != "auto" else None,
    )
    point_preds = predict_steps(final_fit, horizon)
    if non_negative:
        point_preds = [max(0.0, p) for p in point_preds]

    half_widths, interval_method, calibration_samples = _compute_conformal_half_widths(
        final_fit=final_fit,
        backtest_result=selected_backtest,
        horizon=horizon,
        confidence_level=confidence_level,
    )

    future_ts = generate_future_timestamps(series.timestamps, horizon, frequency=series.frequency)
    forecast_points: list[ForecastPoint] = []
    for step_idx, (ts, pred, width) in enumerate(
        zip(future_ts, point_preds, half_widths, strict=True), start=1
    ):
        low = pred - width
        high = pred + width
        if non_negative:
            low = max(0.0, low)
            high = max(low, high)
        forecast_points.append(
            ForecastPoint(
                step=step_idx,
                timestamp=ts,
                forecast=pred,
                lower=low,
                upper=high,
                interval_half_width=width,
            )
        )

    bt_metrics: AccuracyMetrics | None = (
        selected_backtest.metrics if selected_backtest is not None else None
    )
    tail_len = min(len(series), max(12, horizon * 2))
    history_tail = tuple(zip(series.timestamps[-tail_len:], series.values[-tail_len:], strict=True))

    return ForecastResult(
        selected_model=selected_name,
        requested_model=requested,
        selection_metric=metric_key,
        horizon=horizon,
        season_length=resolved_season,
        confidence_level=confidence_level,
        interval_method=interval_method,
        calibration_samples=calibration_samples,
        series_length=len(series),
        frequency=series.frequency,
        non_negative=non_negative,
        fit=final_fit,
        forecasts=tuple(forecast_points),
        backtest_metrics=bt_metrics,
        leaderboard=leaderboard,
        skipped_models=skipped,
        history_tail=history_tail,
    )


def resolve_season_length(series: TimeSeries, season_length: int | str) -> int:
    """Resolve explicit integer season_length or 'auto' via detrended ACF."""
    if isinstance(season_length, str):
        token = season_length.strip().lower()
        if token == "auto":
            detected, _ = detect_season_length(series.values, frequency=series.frequency)
            return detected
        try:
            parsed = int(token)
        except ValueError as exc:
            raise DataValidationError(
                f"Invalid season_length '{season_length}'. Use a positive integer or 'auto'."
            ) from exc
        if parsed < 1:
            raise DataValidationError(f"season_length must be >= 1, got {parsed}")
        return parsed

    if season_length < 1:
        raise DataValidationError(f"season_length must be >= 1, got {season_length}")
    return int(season_length)


def _select_short_series_model(
    values: Sequence[float],
    *,
    season_length: int,
) -> tuple[str, dict[str, str]]:
    """Fallback selector when series is too short for multi-fold rolling-origin CV."""
    best_model: str | None = None
    best_rmse = math.inf
    skipped: dict[str, str] = {}

    for model_name in ALL_MODELS:
        ok, reason = check_model_eligibility(model_name, values, season_length=season_length)
        if not ok:
            skipped[model_name] = reason or "ineligible"
            continue
        try:
            fit = fit_model(model_name, values, season_length=season_length)
        except ModelEligibilityError as exc:
            skipped[model_name] = str(exc)
            continue
        n_res = max(1, len(fit.residuals))
        insample_rmse = math.sqrt(fit.sse / n_res)
        if insample_rmse < best_rmse:
            best_rmse = insample_rmse
            best_model = model_name

    if best_model is None:
        raise ModelEligibilityError("No forecasting model could be fitted to this series.")
    return best_model, skipped


def _compute_conformal_half_widths(
    *,
    final_fit: ModelFit,
    backtest_result: ModelBacktestResult | None,
    horizon: int,
    confidence_level: float,
) -> tuple[list[float], str, int]:
    """Compute residual-based conformal prediction interval half-widths per horizon step."""
    if backtest_result is not None and len(backtest_result.folds) >= 1:
        pooled: list[float] = []
        for h in range(1, horizon + 1):
            pooled.extend(backtest_result.horizon_abs_residuals.get(h, ()))

        n_folds = len(backtest_result.folds)
        if n_folds >= 3:
            # Per-horizon finite-sample conformal quantile using out-of-sample CV residuals.
            widths = [
                conformal_quantile(
                    backtest_result.horizon_abs_residuals.get(h, ()) or pooled,
                    confidence_level,
                )
                for h in range(1, horizon + 1)
            ]
            return widths, "rolling_conformal_per_horizon", len(pooled)

        # Too few folds for independent per-step quantiles: pool out-of-sample residuals.
        pooled_q = conformal_quantile(pooled, confidence_level)
        return [pooled_q for _ in range(horizon)], "rolling_conformal_pooled", len(pooled)

    # Fallback when rolling-origin backtesting was not feasible: in-sample absolute residuals
    # scaled by sqrt(h) to reflect multi-step uncertainty growth.
    abs_res = [abs(r) for r in final_fit.residuals]
    base_q = conformal_quantile(abs_res, confidence_level) if abs_res else 0.0
    widths = [base_q * math.sqrt(h) for h in range(1, horizon + 1)]
    return widths, "insample_conformal_fallback", len(abs_res)
