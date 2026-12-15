from __future__ import annotations

import pytest

from forecast_engine.models import (
    check_model_eligibility,
    fit_model,
    normalize_model_name,
    predict_steps,
)
from forecast_engine.types import DataValidationError, ModelEligibilityError


def test_normalize_model_aliases() -> None:
    assert normalize_model_name("seasonal-naive") == "seasonal_naive"
    assert normalize_model_name("snaive") == "seasonal_naive"
    assert normalize_model_name("hw-add") == "holt_winters_add"
    assert normalize_model_name("hw-mul") == "holt_winters_mul"
    assert normalize_model_name("auto", allow_auto=True) == "auto"

    with pytest.raises(DataValidationError):
        normalize_model_name("arima")


def test_naive_and_seasonal_naive_predictions() -> None:
    values = [10.0, 20.0, 30.0, 12.0, 22.0, 32.0]
    naive_fit = fit_model("naive", values)
    assert predict_steps(naive_fit, 3) == [32.0, 32.0, 32.0]

    snaive_fit = fit_model("seasonal_naive", values, season_length=3)
    assert predict_steps(snaive_fit, 5) == [12.0, 22.0, 32.0, 12.0, 22.0]


def test_ses_constant_and_manual_alpha() -> None:
    constant = [50.0] * 12
    fit = fit_model("ses", constant)
    preds = predict_steps(fit, 4)
    assert all(pytest.approx(50.0, abs=1e-6) == p for p in preds)

    series = [10.0, 20.0, 30.0, 40.0, 50.0]
    fit_manual = fit_model("ses", series, alpha=0.5)
    assert fit_manual.params["alpha"] == 0.5
    # Deterministic recurrence: l0=10 -> 10 -> 15 -> 22.5 -> 31.25 -> 40.625
    assert predict_steps(fit_manual, 2) == [pytest.approx(40.625), pytest.approx(40.625)]


def test_holt_recovers_exact_linear_trend() -> None:
    values = [10.0 + 3.5 * i for i in range(20)]
    fit = fit_model("holt", values)
    preds = predict_steps(fit, 4)
    expected = [10.0 + 3.5 * (20 + h) for h in range(4)]
    for pred, exp in zip(preds, expected, strict=True):
        assert pred == pytest.approx(exp, abs=1e-3)


def test_holt_winters_additive_recovers_trend_and_seasonality() -> None:
    seasonal_pattern = [-15.0, 5.0, 25.0, -15.0]
    values = [100.0 + 2.0 * i + seasonal_pattern[i % 4] for i in range(28)]
    fit = fit_model("holt_winters_add", values, season_length=4)
    preds = predict_steps(fit, 4)
    expected = [100.0 + 2.0 * (28 + h) + seasonal_pattern[(28 + h) % 4] for h in range(4)]
    for pred, exp in zip(preds, expected, strict=True):
        assert pred == pytest.approx(exp, abs=1.5)


def test_holt_winters_multiplicative_recovers_growing_amplitude() -> None:
    factors = [0.8, 1.0, 1.3, 0.9]
    values = [(100.0 + 5.0 * i) * factors[i % 4] for i in range(28)]
    fit = fit_model("holt_winters_mul", values, season_length=4)
    preds = predict_steps(fit, 4)
    expected = [(100.0 + 5.0 * (28 + h)) * factors[(28 + h) % 4] for h in range(4)]
    for pred, exp in zip(preds, expected, strict=True):
        assert pred == pytest.approx(exp, rel=0.05)


def test_holt_winters_mul_rejects_non_positive_values() -> None:
    values = [10.0, 20.0, 0.0, 15.0, 12.0, 22.0, 5.0, 18.0]
    ok, reason = check_model_eligibility("holt_winters_mul", values, season_length=4)
    assert not ok
    assert reason is not None and "positive" in reason

    with pytest.raises(ModelEligibilityError):
        fit_model("holt_winters_mul", values, season_length=4)


def test_model_fitting_is_deterministic() -> None:
    seasonal = [12.0, 18.0, 25.0, 15.0]
    values = [50.0 + 1.2 * i + seasonal[i % 4] + (i % 3) * 0.4 for i in range(24)]
    fit_a = fit_model("holt_winters_add", values, season_length=4)
    fit_b = fit_model("holt_winters_add", values, season_length=4)
    assert fit_a.params == fit_b.params
    assert predict_steps(fit_a, 6) == predict_steps(fit_b, 6)
