# @ts-nocheck
from mcp import Server
from .forecast import ForecastEngine, forecast_time_series
from typing import List, Optional

server = Server(name="forecast-engine-skill", version="1.0.0")

@server.tool("analyze_forecast")
async def analyze_forecast(data: List[float], periods_ahead: int = 1) -> dict:
    """Analyze and forecast time series data."""
    engine = ForecastEngine(data)
    result = engine.forecast(periods_ahead)
    return result

@server.tool("detect_change_points")
async def detect_change_points(data: List[float]) -> dict:
    """Detect change points in time series data."""
    engine = ForecastEngine(data)
    return {"change_points": engine.change_point_detection()}

@server.tool("compare_methods")
async def compare_methods(data: List[float]) -> dict:
    """Compare different forecasting methods."""
    engine = ForecastEngine(data)
    ensemble = engine.ensemble_forecast(periods_ahead=1)
    weights = engine.optimize_ensemble_weights(ensemble)
    return {"predictions": ensemble, "weights": weights}

@server.tool("auto_detect_method")
async def auto_detect_method(data: List[float]) -> dict:
    """Auto-detect the best forecasting method for the data."""
    engine = ForecastEngine(data)
    return engine.auto_detect_best_method()
