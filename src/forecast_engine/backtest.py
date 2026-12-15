from __future__ import annotations

from collections.abc import Sequence

from forecast_engine.metrics import (
    VALID_METRICS,
    compute_metrics,
    metric_value,
    naive_scale,
)
from forecast_engine.models import (
    ALL_MODELS,
    check_model_eligibility,
    fit_model,
    normalize_model_name,
    predict_steps,
)
from forecast_engine.types import (
    BacktestReport,
    DataValidationError,
    FoldResult,
    ModelBacktestResult,
    ModelEligibilityError,
    TimeSeries,
)


def compute_fold_origins(
    series_length: int,
    *,
    horizon: int,
    min_train_size: int,
    folds: int | None = None,
    step: int | None = None,
) -> list[int]:
    """Compute deterministic training-end indices (exclusive) for rolling-origin CV."""
    if horizon < 1:
        raise DataValidationError(f"horizon must be >= 1, got {horizon}")
    if min_train_size < 2:
        raise DataValidationError(f"min_train_size must be >= 2, got {min_train_size}")

    max_origin = series_length - horizon
    if max_origin < min_train_size:
        return []

    if step is not None and step < 1:
        raise DataValidationError(f"step must be >= 1, got {step}")

    if folds is not None:
        if folds < 1:
            raise DataValidationError(f"folds must be >= 1, got {folds}")
        if step is None:
            available = max_origin - min_train_size + 1
            if available <= folds:
                return list(range(min_train_size, max_origin + 1))
            # Take the most recent `folds` origins spaced evenly across the available window
            # while always including `max_origin` so recent dynamics are evaluated.
            if folds == 1:
                return [max_origin]
            span = max_origin - min_train_size
            origins = [min_train_size + round(i * span / (folds - 1)) for i in range(folds)]
            # Deduplicate while preserving ascending order.
            return sorted(set(origins))

        # Work backwards from max_origin with the given step, keeping up to `folds`.
        origins = []
        cursor = max_origin
        while cursor >= min_train_size and len(origins) < folds:
            origins.append(cursor)
            cursor -= step
        return list(reversed(origins))

    effective_step = step if step is not None else max(1, horizon // 2)
    origins = []
    cursor = max_origin
    max_default_folds = 12
    while cursor >= min_train_size and len(origins) < max_default_folds:
        origins.append(cursor)
        cursor -= effective_step
    return list(reversed(origins))


def rolling_origin_backtest(
    series: TimeSeries,
    model: str,
    *,
    horizon: int,
    season_length: int = 1,
    folds: int | None = 5,
    step: int | None = None,
    min_train_size: int | None = None,
    window: str = "expanding",
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
) -> ModelBacktestResult:
    """Evaluate a single forecasting model using rolling-origin cross-validation."""
    if window not in {"expanding", "sliding"}:
        raise DataValidationError(f"window must be 'expanding' or 'sliding', got '{window}'")

    canonical = normalize_model_name(model)
    n = len(series)
    required_min = _min_train_for_model(canonical, season_length)
    eff_min_train = max(required_min, min_train_size or required_min)

    origins = compute_fold_origins(
        n,
        horizon=horizon,
        min_train_size=eff_min_train,
        folds=folds,
        step=step,
    )
    if not origins:
        raise ModelEligibilityError(
            f"Not enough observations ({n}) to backtest '{canonical}' with horizon={horizon} "
            f"and min_train_size={eff_min_train}."
        )

    sliding_width = origins[0]
    fold_results: list[FoldResult] = []
    all_actuals: list[float] = []
    all_preds: list[float] = []
    horizon_abs: dict[int, list[float]] = {h: [] for h in range(1, horizon + 1)}

    for idx, origin in enumerate(origins):
        start = 0 if window == "expanding" else max(0, origin - sliding_width)
        train_vals = series.values[start:origin]
        test_vals = series.values[origin : origin + horizon]

        eligible, reason = check_model_eligibility(
            canonical, train_vals, season_length=season_length
        )
        if not eligible:
            raise ModelEligibilityError(
                f"Model '{canonical}' ineligible on fold {idx + 1} (n={len(train_vals)}): {reason}"
            )

        fit = fit_model(
            canonical,
            train_vals,
            season_length=season_length,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        preds = predict_steps(fit, horizon)
        fold_scale = naive_scale(train_vals, season_length=season_length)
        fold_metrics = compute_metrics(test_vals, preds, scale_denom=fold_scale)
        fold_results.append(
            FoldResult(
                fold_index=idx + 1,
                train_size=len(train_vals),
                origin_timestamp=series.timestamps[origin - 1],
                actuals=tuple(test_vals),
                predictions=tuple(preds),
                metrics=fold_metrics,
            )
        )
        all_actuals.extend(test_vals)
        all_preds.extend(preds)
        for h_idx, (act, pred) in enumerate(zip(test_vals, preds, strict=True), start=1):
            horizon_abs[h_idx].append(abs(act - pred))

    overall_scale = naive_scale(series.values[: origins[-1]], season_length=season_length)
    overall_metrics = compute_metrics(all_actuals, all_preds, scale_denom=overall_scale)
    per_horizon_mae = {
        h: (sum(errs) / len(errs) if errs else 0.0) for h, errs in horizon_abs.items()
    }
    return ModelBacktestResult(
        model=canonical,
        metrics=overall_metrics,
        folds=tuple(fold_results),
        horizon_abs_residuals={h: tuple(errs) for h, errs in horizon_abs.items()},
        per_horizon_mae=per_horizon_mae,
    )


def backtest_models(
    series: TimeSeries,
    models: Sequence[str] | None = None,
    *,
    horizon: int = 6,
    season_length: int = 1,
    metric: str = "mase",
    folds: int | None = 5,
    step: int | None = None,
    min_train_size: int | None = None,
    window: str = "expanding",
) -> BacktestReport:
    """Backtest multiple candidate models and return a ranked leaderboard."""
    metric_key = metric.lower()
    if metric_key not in VALID_METRICS:
        raise DataValidationError(
            f"Unsupported selection metric '{metric}'. Expected one of: {', '.join(VALID_METRICS)}"
        )

    candidate_names = list(ALL_MODELS) if not models else [normalize_model_name(m) for m in models]
    # Preserve order while removing duplicates.
    deduped = list(dict.fromkeys(candidate_names))

    # When comparing multiple models in one leaderboard, align on a shared min_train_size
    # if requested, or let each eligible model run on the maximum shared window when feasible.
    results: list[ModelBacktestResult] = []
    skipped: dict[str, str] = {}

    for model_name in deduped:
        try:
            res = rolling_origin_backtest(
                series,
                model_name,
                horizon=horizon,
                season_length=season_length,
                folds=folds,
                step=step,
                min_train_size=min_train_size,
                window=window,
            )
            results.append(res)
        except ModelEligibilityError as exc:
            skipped[model_name] = str(exc)

    if not results:
        reasons = "; ".join(f"{k}: {v}" for k, v in skipped.items())
        raise ModelEligibilityError(
            f"No candidate models could be backtested (series_length={len(series)}, "
            f"horizon={horizon}, season_length={season_length}). Details: {reasons}"
        )

    ranked = sorted(results, key=lambda r: (metric_value(r.metrics, metric_key), r.metrics.rmse))
    return BacktestReport(
        metric=metric_key,
        horizon=horizon,
        season_length=season_length,
        window=window,
        series_length=len(series),
        best_model=ranked[0].model,
        results=tuple(ranked),
        skipped=skipped,
    )


def _min_train_for_model(model: str, season_length: int) -> int:
    if model == "naive":
        return 2
    if model == "seasonal_naive":
        return max(2, season_length)
    if model == "ses":
        return 3
    if model == "holt":
        return 4
    if model in {"holt_winters_add", "holt_winters_mul"}:
        return max(4, 2 * season_length)
    return 4
