from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from forecast_engine import __version__
from forecast_engine.backtest import backtest_models
from forecast_engine.engine import forecast_series, inspect_series, resolve_season_length
from forecast_engine.formatters import (
    format_backtest_ascii,
    format_backtest_csv,
    format_backtest_json,
    format_forecast_ascii,
    format_forecast_csv,
    format_forecast_json,
    format_inspection_ascii,
    format_inspection_json,
    format_models_ascii,
    format_models_json,
)
from forecast_engine.io import load_series
from forecast_engine.metrics import VALID_METRICS
from forecast_engine.models import ALL_MODELS, MODEL_SPECS
from forecast_engine.types import DataValidationError, ForecastEngineError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forecast-engine",
        description=(
            "Deterministic pure-Python time-series forecasting CLI with rolling-origin "
            "cross-validation and residual-based conformal prediction intervals."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # forecast subcommand
    p_fc = subparsers.add_parser(
        "forecast",
        help="Fit or auto-select a forecasting model and output predictions with intervals.",
    )
    _add_input_args(p_fc)
    p_fc.add_argument(
        "--horizon",
        "-H",
        type=int,
        default=6,
        help="Number of future steps to forecast (default: 6).",
    )
    p_fc.add_argument(
        "--model",
        "-m",
        default="auto",
        help=(
            "Model to fit: auto, naive, seasonal_naive, ses, holt, "
            "holt_winters_add, holt_winters_mul (default: auto)."
        ),
    )
    p_fc.add_argument(
        "--season-length",
        "-s",
        default="auto",
        help="Seasonal cycle length as an integer >= 1 or 'auto' (default: auto).",
    )
    p_fc.add_argument(
        "--metric",
        default="mase",
        choices=VALID_METRICS,
        help="Model selection metric for rolling-origin CV (default: mase).",
    )
    p_fc.add_argument(
        "--level",
        type=float,
        default=0.90,
        help="Conformal prediction interval confidence level in (0, 1) (default: 0.90).",
    )
    p_fc.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of rolling-origin CV folds (default: 5).",
    )
    p_fc.add_argument(
        "--step",
        type=int,
        default=None,
        help="Optional step size between consecutive CV origins.",
    )
    p_fc.add_argument(
        "--min-train-size",
        type=int,
        default=None,
        help="Optional minimum training observations per CV fold.",
    )
    p_fc.add_argument(
        "--window",
        choices=("expanding", "sliding"),
        default="expanding",
        help="Rolling-origin CV window strategy (default: expanding).",
    )
    p_fc.add_argument(
        "--non-negative",
        action="store_true",
        help="Clamp point forecasts and lower prediction bounds at 0.0.",
    )
    p_fc.add_argument("--alpha", type=float, default=None, help="Override level smoothing alpha.")
    p_fc.add_argument("--beta", type=float, default=None, help="Override trend smoothing beta.")
    p_fc.add_argument(
        "--gamma", type=float, default=None, help="Override seasonal smoothing gamma."
    )
    p_fc.add_argument(
        "--output",
        "-o",
        choices=("json", "csv", "ascii"),
        default="json",
        help="Output format: json, csv, or ascii (default: json).",
    )

    # backtest subcommand
    p_bt = subparsers.add_parser(
        "backtest",
        help="Run rolling-origin cross-validation across candidate models.",
    )
    _add_input_args(p_bt)
    p_bt.add_argument(
        "--horizon",
        "-H",
        type=int,
        default=6,
        help="Forecast horizon per CV fold (default: 6).",
    )
    p_bt.add_argument(
        "--models",
        default="all",
        help="Comma-separated list of models or 'all' (default: all).",
    )
    p_bt.add_argument(
        "--season-length",
        "-s",
        default="auto",
        help="Seasonal cycle length as an integer >= 1 or 'auto' (default: auto).",
    )
    p_bt.add_argument(
        "--metric",
        default="mase",
        choices=VALID_METRICS,
        help="Primary leaderboard ranking metric (default: mase).",
    )
    p_bt.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of rolling-origin CV folds (default: 5).",
    )
    p_bt.add_argument(
        "--step",
        type=int,
        default=None,
        help="Optional step size between consecutive CV origins.",
    )
    p_bt.add_argument(
        "--min-train-size",
        type=int,
        default=None,
        help="Optional minimum training observations per CV fold.",
    )
    p_bt.add_argument(
        "--window",
        choices=("expanding", "sliding"),
        default="expanding",
        help="Rolling-origin CV window strategy (default: expanding).",
    )
    p_bt.add_argument(
        "--include-folds",
        action="store_true",
        help="Include per-fold predictions and metrics in JSON output.",
    )
    p_bt.add_argument(
        "--output",
        "-o",
        choices=("json", "csv", "ascii"),
        default="json",
        help="Output format: json, csv, or ascii (default: json).",
    )

    # inspect subcommand
    p_ins = subparsers.add_parser(
        "inspect",
        help="Summarize series statistics, inferred frequency, seasonality, and model eligibility.",
    )
    _add_input_args(p_ins)
    p_ins.add_argument(
        "--season-length",
        "-s",
        type=int,
        default=None,
        help="Optional explicit season length to evaluate model eligibility against.",
    )
    p_ins.add_argument(
        "--output",
        "-o",
        choices=("json", "ascii"),
        default="json",
        help="Output format: json or ascii (default: json).",
    )

    # models subcommand
    p_mod = subparsers.add_parser(
        "models",
        help="List all built-in forecasting models, aliases, and requirements.",
    )
    p_mod.add_argument(
        "--output",
        "-o",
        choices=("json", "ascii"),
        default="json",
        help="Output format: json or ascii (default: json).",
    )

    return parser


def _add_input_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "input",
        help="Path to CSV or JSON file, or '-' to read from stdin.",
    )
    subparser.add_argument(
        "--value-col",
        default=None,
        help="Column or JSON field containing numeric observations.",
    )
    subparser.add_argument(
        "--date-col",
        default=None,
        help="Column or JSON field containing timestamps or period labels.",
    )
    subparser.add_argument(
        "--input-format",
        choices=("csv", "json"),
        default=None,
        help="Explicit input format (auto-detected by default).",
    )
    subparser.add_argument(
        "--fill-missing",
        choices=("error", "ffill", "linear", "drop"),
        default="error",
        help="Strategy for missing values (default: error).",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "models":
            if args.output == "ascii":
                print(format_models_ascii(MODEL_SPECS))
            else:
                print(format_models_json(MODEL_SPECS))
            return 0

        series = load_series(
            args.input,
            value_col=args.value_col,
            date_col=args.date_col,
            file_format=args.input_format,
            fill_missing=args.fill_missing,
        )

        if args.command == "inspect":
            inspection = inspect_series(series, season_length=args.season_length)
            if args.output == "ascii":
                print(format_inspection_ascii(inspection))
            else:
                print(format_inspection_json(inspection))
            return 0

        if args.command == "backtest":
            season_len = resolve_season_length(series, args.season_length)
            if args.models.strip().lower() == "all":
                model_list: Sequence[str] = ALL_MODELS
            else:
                model_list = [m.strip() for m in args.models.split(",") if m.strip()]
                if not model_list:
                    raise DataValidationError("--models must contain at least one model name.")
            report = backtest_models(
                series,
                models=model_list,
                horizon=args.horizon,
                season_length=season_len,
                metric=args.metric,
                folds=args.folds,
                step=args.step,
                min_train_size=args.min_train_size,
                window=args.window,
            )
            if args.output == "csv":
                print(format_backtest_csv(report))
            elif args.output == "ascii":
                print(format_backtest_ascii(report))
            else:
                print(format_backtest_json(report, include_folds=args.include_folds))
            return 0

        if args.command == "forecast":
            result = forecast_series(
                series,
                horizon=args.horizon,
                model=args.model,
                season_length=args.season_length,
                metric=args.metric,
                confidence_level=args.level,
                folds=args.folds,
                step=args.step,
                min_train_size=args.min_train_size,
                window=args.window,
                non_negative=args.non_negative,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
            )
            if args.output == "csv":
                print(format_forecast_csv(result))
            elif args.output == "ascii":
                print(format_forecast_ascii(result))
            else:
                print(format_forecast_json(result))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2

    except DataValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ForecastEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
