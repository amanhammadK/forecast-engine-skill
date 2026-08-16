import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.forecast import ForecastEngine, forecast_time_series

def test_forecast_basic():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    result = forecast_time_series(data, periods_ahead=1)
    assert "forecast_value" in result
    assert "method_used" in result
    assert isinstance(result["forecast_value"], float)

def test_forecast_value_range():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    result = forecast_time_series(data, periods_ahead=1)
    assert 80 < result["forecast_value"] < 130

def test_ensemble_forecast():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    engine = ForecastEngine(data)
    ensemble = engine.ensemble_forecast(periods_ahead=1)
    assert "sma" in ensemble
    assert "wma" in ensemble
    assert "exp_smoothing" in ensemble
    assert "holt_linear" in ensemble

def test_change_point_detection():
    data = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50]
    engine = ForecastEngine(data)
    cps = engine.change_point_detection()
    assert len(cps) >= 1
    assert cps[0]["index"] == 10

def test_auto_detect_best_method():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109,
            111, 110, 112, 114, 113, 115, 117, 116, 118, 120]
    engine = ForecastEngine(data)
    result = engine.auto_detect_best_method()
    assert "best_method" in result
    assert result["best_method"] in ["sma", "wma", "exp_smoothing", "holt_linear", "holt_winters", "arima"]

def test_confidence_intervals():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    engine = ForecastEngine(data)
    ci = engine.compute_confidence_intervals()
    assert "lower" in ci
    assert "upper" in ci
    assert len(ci["lower"]) == 10

def test_cross_validation():
    data = list(range(50))
    engine = ForecastEngine(data)
    cv = engine.rolling_window_cv()
    assert "mean_mae" in cv
    assert "n_folds" in cv

def test_scenario_analysis():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    engine = ForecastEngine(data)
    scenarios = engine.scenario_analysis()
    assert "optimistic" in scenarios
    assert "pessimistic" in scenarios

def test_explain_forecast():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    engine = ForecastEngine(data)
    explanation = engine.explain_forecast(110.0, "sma", {"sma": 110.0})
    assert len(explanation) > 0

def test_feature_engineering():
    data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109]
    engine = ForecastEngine(data)
    features = engine.feature_engineering()
    assert "lag_1" in features
    assert "sma_3" in features
