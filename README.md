# forecast-engine-skill

Agent Skill (`SKILL.md`) and deterministic pure-Python time-series forecasting CLI (`forecast-engine`) and library (`forecast_engine`). Runs on Python 3.10+ with zero third-party runtime dependencies.

Implements six classical forecasting models (naive, seasonal-naive, Simple Exponential Smoothing, Holt linear trend, additive Holt-Winters, and multiplicative Holt-Winters), automatic rolling-origin cross-validation (MAE, RMSE, sMAPE, MASE), finite-sample residual-based conformal prediction intervals, and JSON, CSV, and ASCII output.

## Architecture

```text
  CSV / JSON / stdin
          |
          v
  +------------------+     frequency inference, missing-value handling,
  |   io.py          | --> detrended ACF seasonality detection
  +------------------+
          |
          v
  +------------------+     expanding or sliding rolling-origin folds
  |   backtest.py    | --> fits candidate models (models.py) per origin
  +------------------+     collects MAE / RMSE / sMAPE / MASE + residuals
          |
          v
  +------------------+     selects best model, refits on full series,
  |   engine.py      | --> calibrates finite-sample conformal quantiles
  +------------------+
          |
          v
  +------------------+
  |  formatters.py   | --> JSON | CSV | ASCII chart and tables
  +------------------+
```

## Installation

```bash
pip install git+https://github.com/amanhammadK/forecast-engine-skill.git
```

Verify installation:

```bash
forecast-engine --version
```

You can also run the package as a module without installing scripts on `PATH`:

```bash
python -m forecast_engine --help
```

## Using as an Agent Skill

The repository root contains [`SKILL.md`](SKILL.md) with standard YAML frontmatter (`name` and `description`) and structured CLI workflows. Point your agent skill loader at this repository (or copy `SKILL.md` into your skills directory) and install the CLI in the agent's Python environment so the agent can inspect series, backtest candidate models, and parse deterministic JSON forecast payloads instead of estimating numbers in prose.

## CLI Examples

### Forecast with Automatic Model Selection and ASCII Output

```bash
forecast-engine forecast monthly_orders.csv \
  --horizon 6 \
  --model auto \
  --season-length auto \
  --metric mase \
  --level 0.90 \
  --output ascii
```

Sample output:

```text
Forecast Summary | model=holt_winters_add (requested=auto) | horizon=6 | season=12 | PI=90%
Series: n=36, freq=monthly | interval_method=rolling_conformal_per_horizon (n=30)
Parameters: alpha=0.005, beta=0.001, gamma=0.977, season_length=12
Backtest (mase): MAE=0.0808  RMSE=0.1396  sMAPE=0.03%  MASE=0.0021

ASCII Chart (# history, * forecast, : prediction interval):
   358.82 |                  *
   347.99 |                 *
   337.17 |                *
   326.35 |               *
   315.52 |      ###     *
   304.70 |     #   #   *
   293.87 |    #     ###
   283.05 |   #
   272.22 |  #
   261.40 | #
          +-------------======
           history (12) | forecast (6)

Step | Timestamp | Forecast | Lower(90%) | Upper(90%)
-----+-----------+----------+------------+-----------
   1 | 2025-01   | 299.7864 |   299.4196 |   300.1531
   2 | 2025-02   | 311.3862 |   311.0408 |   311.7316
   3 | 2025-03   | 323.9860 |   323.6646 |   324.3074
   4 | 2025-04   | 334.3858 |   334.0912 |   334.6805
   5 | 2025-05   | 346.9857 |   346.7207 |   347.2507
   6 | 2025-06   | 358.5856 |   358.3531 |   358.8180

Model Leaderboard (ranked by mase):
Model            | Folds |     MAE |    RMSE | sMAPE(%) |   MASE
-----------------+-------+---------+---------+----------+-------
holt_winters_add |     5 |  0.0808 |  0.1396 |     0.03 | 0.0021
holt_winters_mul |     5 |  2.0527 |  2.7616 |     0.71 | 0.0535
ses              |     5 | 16.4062 | 20.8805 |     6.43 | 0.4272
naive            |     5 | 18.9267 | 23.4020 |     7.60 | 0.4929
seasonal_naive   |     5 | 38.4000 | 38.4000 |    14.83 | 1.0000
holt             |     5 | 40.9524 | 50.0132 |    15.08 | 1.0665
```

### Rolling-Origin Backtest Leaderboard

```bash
forecast-engine backtest monthly_orders.csv \
  --horizon 6 \
  --season-length 12 \
  --metric mase \
  --folds 5 \
  --output ascii
```

```text
Rolling-Origin Backtest | best=holt_winters_add | metric=mase | horizon=6 | season=12 | window=expanding

Rank | Model            | Folds |     MAE |    RMSE | sMAPE(%) |   MASE
-----+------------------+-------+---------+---------+----------+-------
   1 | holt_winters_add |     5 |  0.0808 |  0.1396 |     0.03 | 0.0021
   2 | holt_winters_mul |     5 |  2.0527 |  2.7616 |     0.71 | 0.0535
   3 | ses              |     5 | 16.4062 | 20.8805 |     6.43 | 0.4272
   4 | naive            |     5 | 18.9267 | 23.4020 |     7.60 | 0.4929
   5 | seasonal_naive   |     5 | 38.4000 | 38.4000 |    14.83 | 1.0000
   6 | holt             |     5 | 40.9524 | 50.0132 |    15.08 | 1.0665
```

### Piping JSON over Stdin

```bash
echo '[10, 12, 14, 16, 18, 20, 22, 24]' | forecast-engine forecast - --horizon 3 --model holt --output json
```

## Subcommands and Flags

| Subcommand | Purpose | Key Flags |
| --- | --- | --- |
| `forecast <input>` | Fit or auto-select a model and output point forecasts with conformal prediction intervals | `-H/--horizon`, `-m/--model`, `-s/--season-length`, `--metric`, `--level`, `--folds`, `--step`, `--min-train-size`, `--window`, `--non-negative`, `--alpha`, `--beta`, `--gamma`, `-o/--output` (`json`, `csv`, `ascii`) |
| `backtest <input>` | Run rolling-origin cross-validation across candidate models and print a ranked leaderboard | `-H/--horizon`, `--models`, `-s/--season-length`, `--metric`, `--folds`, `--step`, `--min-train-size`, `--window`, `--include-folds`, `-o/--output` (`json`, `csv`, `ascii`) |
| `inspect <input>` | Summarize length, inferred cadence, range, trend slope, ACF seasonality, and model eligibility | `-s/--season-length`, `-o/--output` (`json`, `ascii`) |
| `models` | List all six built-in models, aliases, parameters, and eligibility constraints | `-o/--output` (`json`, `ascii`) |

Shared input flags on `forecast`, `backtest`, and `inspect`:

| Flag | Default | Description |
| --- | --- | --- |
| `input` | required | Path to CSV or JSON file, or `-` for stdin |
| `--value-col` | auto | Numeric column or JSON field name |
| `--date-col` | auto | Timestamp or period column or JSON field name |
| `--input-format` | auto | Force `csv` or `json` parsing |
| `--fill-missing` | `error` | Missing-value policy: `error`, `ffill`, `linear`, or `drop` |

Exit codes: `0` on success, `1` on model eligibility or execution error, `2` on invalid arguments or malformed input data.

## Supported Models

| Model | Aliases | Seasonal | Positive Only | Minimum Observations |
| --- | --- | --- | --- | --- |
| `naive` | `last`, `rw` | no | no | `>= 2` |
| `seasonal_naive` | `seasonal-naive`, `snaive` | yes | no | `>= season_length` |
| `ses` | `simple-exponential-smoothing`, `exp-smooth` | no | no | `>= 3` |
| `holt` | `holt-linear`, `double-exponential` | no | no | `>= 4` |
| `holt_winters_add` | `holt-winters-add`, `hw-add` | yes | no | `>= 2 * season_length` |
| `holt_winters_mul` | `holt-winters-mul`, `hw-mul` | yes | yes | `>= 2 * season_length` |

Smoothing parameters (`alpha`, `beta`, `gamma`) are estimated deterministically via coarse grid search followed by coordinate refinement minimizing one-step-ahead SSE.

## Python API

```python
from forecast_engine import forecast_series, series_from_values

series = series_from_values(
    [100, 112, 130, 108, 106, 119, 138, 115, 114, 127, 146, 122],
    timestamps=[f"2024-{m:02d}" for m in range(1, 13)],
)
result = forecast_series(series, horizon=4, model="auto", season_length=4, confidence_level=0.90)

print(result.selected_model, result.interval_method)
for pt in result.forecasts:
    print(pt.timestamp, round(pt.forecast, 2), round(pt.lower, 2), round(pt.upper, 2))
```

## Development and Testing

```bash
pip install -e ".[dev]"
ruff format --check src tests
ruff check src tests
pytest -q
```

## License

MIT License. See [LICENSE](LICENSE).
