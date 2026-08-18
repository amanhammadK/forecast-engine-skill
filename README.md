# Forecast Engine Skill

[![MCP](https://img.shields.io/badge/MCP-Compatible-blue)](https://modelcontextprotocol.io)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

MCP server for time series forecasting — ensemble methods, change point detection, scenario analysis, and automatic method selection.

## Features

- **Ensemble Forecasting** — Combines 6 forecasting methods with optimized weights
- **Auto Method Detection** — Automatically selects the best method based on data characteristics
- **Change Point Detection** — Identifies structural breaks in time series data
- **Scenario Analysis** — Generates optimistic, base, and pessimistic forecasts with confidence intervals
- **Cross-Validation** — Rolling window cross-validation for model evaluation
- **Feature Engineering** — Extracts lag features, moving averages, and differenced series
- **Confidence Intervals** — Computes 90%, 95%, and 99% confidence bands
- **Data Characterization** — Analyzes trend strength, seasonality, and noise levels

## Forecasting Methods

| Method | Best For | Complexity |
|--------|----------|------------|
| Simple Moving Average (SMA) | Stable, low-trend data | Low |
| Weighted Moving Average (WMA) | Data with recent importance | Low |
| Exponential Smoothing | Smooth trends | Low |
| Holt Linear Trend | Data with consistent trend | Medium |
| Holt-Winters Triple | Seasonal data | High |
| ARIMA | Complex patterns | High |

## Tools

| Tool | Description |
|------|-------------|
| `analyze_forecast` | Full forecast with ensemble weighting and diagnostics |
| `detect_change_points` | Find structural breaks in time series |
| `compare_methods` | Compare predictions across all methods |
| `auto_detect_method` | Identify the best forecasting method for your data |

## Installation

```bash
pip install mcp
```

### From Source

```bash
git clone https://github.com/your-org/forecast-engine-skill.git
cd forecast-engine-skill
pip install -r requirements.txt
```

## Usage

### MCP Server Configuration

```json
{
  "mcpServers": {
    "forecast": {
      "command": "python",
      "args": ["path/to/forecast-engine-skill/index.py"]
    }
  }
}
```

### Run a Forecast

```python
# Via MCP tool call
result = await client.call_tool({
    "name": "analyze_forecast",
    "arguments": {
        "data": [100, 102, 101, 103, 105, 104, 106, 108, 107, 109],
        "periods_ahead": 5
    }
})
```

### Standalone Usage

```python
from src.forecast import forecast_time_series

data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109,
        111, 110, 112, 114, 113, 115, 117, 116, 118, 120]

result = forecast_time_series(data, periods_ahead=5)

print(f"Forecast: {result['forecast_value']}")
print(f"Method: {result['method_used']}")
print(f"MAE: {result['cross_validation']['mean_mae']}")
print(f"Confidence: [{result['confidence_intervals']['lower']}, {result['confidence_intervals']['upper']}]")
```

### Detect Change Points

```python
result = await client.call_tool({
    "name": "detect_change_points",
    "arguments": {
        "data": [100, 101, 102, 103, 150, 151, 152, 153]
    }
})

# Returns change point at index 4 with magnitude +47
```

## Architecture

```
┌─────────────────────────────────────────────┐
│             MCP Client (IDE/Agent)          │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│          Forecast Engine MCP Server         │
│  ┌──────────────┐  ┌─────────────────────┐  │
│  │analyze_forecast│  │detect_change_points│  │
│  └──────┬───────┘  └──────────┬──────────┘  │
│         │                     │             │
│         ▼                     ▼             │
│  ┌──────────────────────────────────────┐   │
│  │          ForecastEngine              │   │
│  │  ┌─────────┐ ┌─────────┐ ┌────────┐ │   │
│  │  │  SMA    │ │  WMA    │ │  ES    │ │   │
│  │  └─────────┘ └─────────┘ └────────┘ │   │
│  │  ┌─────────┐ ┌─────────┐ ┌────────┐ │   │
│  │  │  Holt   │ │HoltWintr│ │ ARIMA  │ │   │
│  │  └─────────┘ └─────────┘ └────────┘ │   │
│  │           Ensemble Optimizer         │   │
│  └──────────────────────────────────────┘   │
│  ┌──────────────────────────────────────┐   │
│  │        Analysis Layer                │   │
│  │  • Change point detection            │   │
│  │  • Confidence intervals              │   │
│  │  • Cross-validation                  │   │
│  │  • Scenario analysis                 │   │
│  └──────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
```

## Auto Method Selection

The engine analyzes three data characteristics to select the optimal method:

| Characteristic | Measurement | Impact |
|---------------|-------------|--------|
| **Trend Strength** | R² of linear regression | Favors Holt/ARIMA |
| **Seasonality** | Periodogram analysis | Favors Holt-Winters |
| **Noise Level** | Residual variance | Favors SMA/WMA |

### Scoring Formula

```
score_sma = 1.0 - (trend × 0.5 + noise × 0.3)
score_holt_linear = trend × 1.2 - noise × 0.5
score_holt_winters = seasonality × 1.5 - noise × 0.3
score_arima = 0.5 + (trend × 0.2) - (noise × 0.1)
```

## Ensemble Optimization

The ensemble optimizer uses iterative weight tuning:

1. Start with equal weights across all methods
2. Perturb each weight by ±0.05
3. Select the combination that minimizes prediction error
4. Repeat until convergence (max 100 iterations)

## Response Format

```json
{
  "forecast_value": 121.4532,
  "method_used": "holt_winters",
  "method_scores": {
    "sma": 0.35,
    "wma": 0.42,
    "exp_smoothing": 0.58,
    "holt_linear": 0.72,
    "holt_winters": 0.89,
    "arima": 0.65
  },
  "individual_predictions": {
    "sma": 118.5,
    "wma": 119.2,
    "exp_smoothing": 120.1,
    "holt_linear": 121.0,
    "holt_winters": 122.3,
    "arima": 120.8
  },
  "ensemble_weights": {
    "holt_winters": 0.35,
    "holt_linear": 0.25,
    "arima": 0.20,
    "exp_smoothing": 0.12,
    "wma": 0.05,
    "sma": 0.03
  },
  "confidence_intervals": {
    "lower": 118.2341,
    "upper": 124.6723,
    "std_error": 1.6423,
    "confidence_level": 0.95
  },
  "change_points": [],
  "scenarios": {
    "optimistic": { "forecast": 127.5, "lower_95ci": 121.3, "upper_95ci": 133.7 },
    "base": { "forecast": 121.5, "lower_95ci": 115.3, "upper_95ci": 127.7 },
    "pessimistic": { "forecast": 115.4, "lower_95ci": 109.2, "upper_95ci": 121.6 }
  },
  "cross_validation": {
    "mean_mae": 2.3421,
    "mean_mape": 1.95,
    "n_folds": 8
  },
  "data_characteristics": {
    "trend_strength": 0.82,
    "seasonality_strength": 0.45,
    "noise_level": 0.12,
    "data_points": 20,
    "frequency": "daily"
  },
  "explanation": [
    "Forecast value: 121.4532",
    "Primary method: holt_winters",
    "Data points used: 20",
    "Overall trend: upward from mean 110.5000",
    "Most recent change: 2.0000",
    "Model agreement spread: 3.8000 (lower = more agreement)"
  ]
}
```

## Testing

```bash
python -m pytest __tests__/
```

## License

MIT
