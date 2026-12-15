from __future__ import annotations

import pytest

from forecast_engine.backtest import (
    backtest_models,
    compute_fold_origins,
    rolling_origin_backtest,
)
from forecast_engine.io import series_from_values
from forecast_engine.metrics import conformal_quantile, mae, mase, rmse, smape
from forecast_engine.types import DataValidationError, ModelEligibilityError


def test_error_metrics_accuracy() -> None:
    actual = [10.0, 20.0, 30.0]
    pred = [12.0, 18.0, 33.0]
    assert mae(actual, pred) == pytest.approx((2 + 2 + 3) / 3)
    assert rmse(actual, pred) == pytest.approx(((4 + 4 + 9) / 3) ** 0.5)
    assert smape([0.0, 10.0], [0.0, 10.0]) == 0.0
    assert smape([10.0], [30.0]) == pytest.approx(100.0)

    train = [10.0, 12.0, 14.0, 16.0]  # naive step diff = 2.0
    assert mase([18.0], [20.0], train, season_length=1) == pytest.approx(1.0)
    assert mase([10.0], [12.0], [5.0, 5.0, 5.0], season_length=1) is None


def test_conformal_quantile_finite_sample_property() -> None:
    residuals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    # ceil(0.9 * 11) = 10 -> 10th element (10.0)
    assert conformal_quantile(residuals, 0.90) == 10.0
    # ceil(0.5 * 11) = 6 -> 6th element (6.0)
    assert conformal_quantile(residuals, 0.50) == 6.0

    with pytest.raises(DataValidationError):
        conformal_quantile(residuals, 1.0)


def test_compute_fold_origins_spacing_and_bounds() -> None:
    origins = compute_fold_origins(40, horizon=4, min_train_size=12, folds=5)
    assert len(origins) == 5
    assert origins[0] >= 12
    assert origins[-1] == 36
    assert origins == sorted(origins)

    stepped = compute_fold_origins(30, horizon=3, min_train_size=10, folds=4, step=2)
    assert stepped == [21, 23, 25, 27]


def test_rolling_origin_backtest_expanding_and_sliding() -> None:
    vals = [10.0 + 2.0 * i for i in range(30)]
    ts = series_from_values(vals)

    expanding = rolling_origin_backtest(ts, "holt", horizon=3, folds=4, window="expanding")
    assert len(expanding.folds) == 4
    assert expanding.folds[0].train_size < expanding.folds[-1].train_size
    assert expanding.metrics.mae < 0.05

    sliding = rolling_origin_backtest(ts, "holt", horizon=3, folds=4, window="sliding")
    assert len(sliding.folds) == 4
    assert all(f.train_size == sliding.folds[0].train_size for f in sliding.folds)


def test_backtest_models_ranks_holt_winters_first_on_seasonal_series() -> None:
    pattern = [-20.0, 5.0, 30.0, -15.0]
    vals = [100.0 + 3.0 * i + pattern[i % 4] for i in range(40)]
    ts = series_from_values(vals)

    report = backtest_models(ts, horizon=4, season_length=4, metric="rmse", folds=4)
    assert report.best_model in {"holt_winters_add", "holt_winters_mul"}
    assert report.results[0].metrics.rmse < 2.0
    assert report.results[0].metrics.rmse < report.results[-1].metrics.rmse


def test_backtest_models_raises_when_no_model_fits() -> None:
    ts = series_from_values([1.0, 2.0, 3.0])
    with pytest.raises(ModelEligibilityError):
        backtest_models(ts, models=["holt_winters_add"], horizon=2, season_length=4)
