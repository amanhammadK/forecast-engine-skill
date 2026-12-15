---
name: forecast-engine
description: Deterministic univariate time-series forecasting, rolling-origin cross-validation, and conformal prediction intervals via the forecast-engine CLI. Use whenever a user asks to forecast future values, backtest seasonal or trend models, inspect seasonality, or produce uncertainty bounds from CSV or JSON time-series data.
---

# Forecast Engine Skill

Use the `forecast-engine` CLI (zero external dependencies, pure Python 3.10+) to inspect univariate time series, evaluate candidate forecasting models with rolling-origin cross-validation, and generate deterministic point forecasts with residual-based conformal prediction intervals.

Never estimate or eyeball numeric forecasts in prose when tabular or JSON history is available. Always run `forecast-engine` and report the exact model, backtest metrics, and prediction bounds from its JSON output.

## Prerequisites

Verify the CLI is installed (or run via `python -m forecast_engine`):

```bash
forecast-engine --version
```

If missing, install from the repository:

```bash
pip install git+https://github.com/amanhammadK/forecast-engine-skill.git
```

## Standard Agent Workflow

Follow this three-step sequence for any forecasting task:

### 1. Inspect the Series First

Run `inspect` to verify observation count, inferred cadence, missing values, positivity, detected seasonal period, and eligible models.

```bash
forecast-engine inspect data.csv --value-col demand --date-col date --output json
```

Key JSON fields to check:
- `length`: Total observations. Seasonal Holt-Winters models require at least `2 * season_length` observations.
- `frequency`: Inferred cadence (`hourly`, `daily`, `weekly`, `monthly`, `quarterly`, `yearly`, or `step`).
- `detected_season_length` and `seasonality_strength`: Detrended autocorrelation peak. Values `>= 2` with strength `>= 0.35` indicate clear seasonality.
- `all_positive`: If `false`, `holt_winters_mul` is ineligible and automatically skipped.
- `eligible_models` / `ineligible_models`: Explains which models can run before forecasting.

If the input has missing entries, re-run with `--fill-missing linear` (preferred for smooth series), `--fill-missing ffill`, or `--fill-missing drop`.

### 2. Backtest Candidate Models (Optional Explicit Audit)

When the user asks to compare methods or validate accuracy on historical cutoffs, run `backtest`:

```bash
forecast-engine backtest data.csv --horizon 6 --season-length auto --metric mase --folds 5 --output json
```

Add `--include-folds` if you need per-origin actuals and predictions for diagnostics.

### 3. Generate Forecast with Conformal Prediction Intervals

Run `forecast` with `--model auto` to automatically rank all eligible models via rolling-origin cross-validation, refit the winner on the full series, and compute residual-based conformal intervals:

```bash
forecast-engine forecast data.csv --horizon 6 --model auto --season-length auto --metric mase --level 0.90 --output json
```

Useful flags:
- `--model <name>`: Pin a specific model (`naive`, `seasonal_naive`, `ses`, `holt`, `holt_winters_add`, `holt_winters_mul`, or `auto`).
- `--season-length <int|auto>`: Override auto-detected seasonality (for example `12` for monthly data or `7` for daily data).
- `--level <float>`: Confidence level strictly in `(0, 1)`, such as `0.80`, `0.90`, or `0.95`.
- `--non-negative`: Clamp forecasts and lower bounds at `0.0` for counts, traffic, or demand metrics.
- `--window sliding|expanding`: Use `sliding` if older history reflects a superseded regime.
- `--output json|csv|ascii`: Use `json` for programmatic reasoning, `csv` for exports, and `ascii` for quick terminal plots.
- Pass `-` as the input path to pipe JSON or CSV over stdin.

## Interpreting Forecast JSON Output

The `forecast --output json` payload has a fixed, deterministic schema:

- `selected_model`: Canonical name of the model fitted to the full series.
- `model_fit.params`: Fitted smoothing weights (`alpha`, `beta`, `gamma`) and `season_length`.
- `backtest_metrics`: Out-of-sample rolling-origin `mae`, `rmse`, `smape` (percentage scale 0-200), and `mase` (`< 1.0` beats the in-sample naive/seasonal-naive baseline). May be `null` only on very short series where no CV fold fits.
- `interval_method`:
  - `rolling_conformal_per_horizon`: Separate finite-sample conformal quantiles per forecast step `h` from out-of-sample CV residuals (3+ folds).
  - `rolling_conformal_pooled`: Pooled out-of-sample CV residual quantile (1-2 folds).
  - `insample_conformal_fallback`: In-sample residual quantile scaled by `sqrt(h)` when the series is too short for rolling-origin CV. Always mention this caveat to the user when present.
- `calibration_samples`: Number of residuals used to calibrate prediction intervals.
- `forecasts`: Ordered list of objects with `step`, `timestamp`, `forecast`, `lower`, `upper`, and `interval_half_width`.
- `leaderboard`: Ranked backtest comparison across all evaluated models.
- `skipped_models`: Map of model names to exact eligibility reasons (for example, insufficient observations or non-positive values).

## Exit Codes and Error Handling

- `0`: Success.
- `1`: Model eligibility or execution failure (for example, requesting `holt_winters_mul` on a series containing zeros or negative values).
- `2`: Invalid CLI arguments, missing input file, malformed CSV/JSON, or unhandled missing values (`--fill-missing`).

When exit code `1` or `2` occurs, read `stderr`, adjust flags (such as `--value-col`, `--fill-missing`, `--season-length`, or `--horizon`), and re-run rather than guessing numbers.
