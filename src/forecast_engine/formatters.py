from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence

from forecast_engine.models import ModelSpec
from forecast_engine.types import (
    BacktestReport,
    ForecastResult,
    SeriesInspection,
)


def format_forecast_json(result: ForecastResult, *, indent: int = 2) -> str:
    return json.dumps(result.to_dict(), indent=indent)


def format_forecast_csv(result: ForecastResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["step", "timestamp", "forecast", "lower", "upper", "interval_half_width", "model"]
    )
    for pt in result.forecasts:
        writer.writerow(
            [
                pt.step,
                pt.timestamp,
                f"{pt.forecast:.6f}",
                f"{pt.lower:.6f}",
                f"{pt.upper:.6f}",
                f"{pt.interval_half_width:.6f}",
                result.selected_model,
            ]
        )
    return buf.getvalue().rstrip("\n")


def format_forecast_ascii(result: ForecastResult, *, chart_height: int = 10) -> str:
    lines: list[str] = []
    pct = int(round(result.confidence_level * 100))
    lines.append(
        f"Forecast Summary | model={result.selected_model} "
        f"(requested={result.requested_model}) | horizon={result.horizon} "
        f"| season={result.season_length} | PI={pct}%"
    )
    lines.append(
        f"Series: n={result.series_length}, freq={result.frequency} | "
        f"interval_method={result.interval_method} (n={result.calibration_samples})"
    )
    if result.fit.params:
        param_str = ", ".join(f"{k}={v}" for k, v in result.fit.params.items())
        lines.append(f"Parameters: {param_str}")
    if result.backtest_metrics is not None:
        m = result.backtest_metrics
        mase_str = "n/a" if m.mase is None else f"{m.mase:.4f}"
        lines.append(
            f"Backtest ({result.selection_metric}): "
            f"MAE={m.mae:.4f}  RMSE={m.rmse:.4f}  sMAPE={m.smape:.2f}%  MASE={mase_str}"
        )

    lines.append("")
    lines.extend(_render_ascii_chart(result, height=chart_height))
    lines.append("")

    headers = ["Step", "Timestamp", "Forecast", f"Lower({pct}%)", f"Upper({pct}%)"]
    rows = [
        [
            str(pt.step),
            pt.timestamp,
            f"{pt.forecast:.4f}",
            f"{pt.lower:.4f}",
            f"{pt.upper:.4f}",
        ]
        for pt in result.forecasts
    ]
    lines.extend(_format_table(headers, rows, right_align={0, 2, 3, 4}))

    if len(result.leaderboard) > 1:
        lines.append("")
        lines.append(f"Model Leaderboard (ranked by {result.selection_metric}):")
        lb_headers = ["Model", "Folds", "MAE", "RMSE", "sMAPE(%)", "MASE"]
        lb_rows = [
            [
                item.model,
                str(len(item.folds)),
                f"{item.metrics.mae:.4f}",
                f"{item.metrics.rmse:.4f}",
                f"{item.metrics.smape:.2f}",
                "n/a" if item.metrics.mase is None else f"{item.metrics.mase:.4f}",
            ]
            for item in result.leaderboard
        ]
        lines.extend(_format_table(lb_headers, lb_rows, right_align={1, 2, 3, 4, 5}))

    return "\n".join(lines)


def format_backtest_json(
    report: BacktestReport,
    *,
    include_folds: bool = False,
    indent: int = 2,
) -> str:
    return json.dumps(report.to_dict(include_folds=include_folds), indent=indent)


def format_backtest_csv(report: BacktestReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["rank", "model", "folds", "mae", "rmse", "smape", "mase", "n_points"])
    for rank, item in enumerate(report.results, start=1):
        m = item.metrics
        writer.writerow(
            [
                rank,
                item.model,
                len(item.folds),
                f"{m.mae:.6f}",
                f"{m.rmse:.6f}",
                f"{m.smape:.6f}",
                "" if m.mase is None else f"{m.mase:.6f}",
                m.n_points,
            ]
        )
    return buf.getvalue().rstrip("\n")


def format_backtest_ascii(report: BacktestReport) -> str:
    lines: list[str] = [
        f"Rolling-Origin Backtest | best={report.best_model} | metric={report.metric} "
        f"| horizon={report.horizon} | season={report.season_length} | window={report.window}"
    ]
    lines.append("")
    headers = ["Rank", "Model", "Folds", "MAE", "RMSE", "sMAPE(%)", "MASE"]
    rows = [
        [
            str(idx),
            item.model,
            str(len(item.folds)),
            f"{item.metrics.mae:.4f}",
            f"{item.metrics.rmse:.4f}",
            f"{item.metrics.smape:.2f}",
            "n/a" if item.metrics.mase is None else f"{item.metrics.mase:.4f}",
        ]
        for idx, item in enumerate(report.results, start=1)
    ]
    lines.extend(_format_table(headers, rows, right_align={0, 2, 3, 4, 5, 6}))

    if report.skipped:
        lines.append("")
        lines.append("Skipped Models:")
        for model_name, reason in report.skipped.items():
            lines.append(f"  - {model_name}: {reason}")
    return "\n".join(lines)


def format_inspection_json(inspection: SeriesInspection, *, indent: int = 2) -> str:
    return json.dumps(inspection.to_dict(), indent=indent)


def format_inspection_ascii(inspection: SeriesInspection) -> str:
    obs_range = f"{inspection.start_timestamp} .. {inspection.end_timestamp}"
    lines = [
        "Series Inspection",
        f"  Observations     : {inspection.length} ({obs_range})",
        f"  Frequency        : {inspection.frequency}",
        f"  Range            : min={inspection.min_value:.4f}, max={inspection.max_value:.4f}",
        f"  Mean / Std       : {inspection.mean:.4f} / {inspection.std:.4f}",
        f"  Linear Trend     : {inspection.trend_slope:+.4f} per step",
        f"  Strictly Positive: {inspection.all_positive}",
        f"  Missing Filled   : {inspection.missing_filled}",
        f"  Detected Season  : {inspection.detected_season_length} "
        f"(strength={inspection.seasonality_strength:.3f})",
        f"  Eligible Models  : {', '.join(inspection.eligible_models)}",
    ]
    if inspection.ineligible_models:
        lines.append("  Ineligible Models:")
        for name, reason in inspection.ineligible_models.items():
            lines.append(f"    - {name}: {reason}")
    return "\n".join(lines)


def format_models_json(specs: Sequence[ModelSpec], *, indent: int = 2) -> str:
    return json.dumps({"models": [s.to_dict() for s in specs]}, indent=indent)


def format_models_ascii(specs: Sequence[ModelSpec]) -> str:
    headers = ["Model", "Seasonal", "Positive Only", "Min Obs", "Description"]
    rows = [
        [
            s.name,
            "yes" if s.seasonal else "no",
            "yes" if s.requires_positive else "no",
            s.min_observations_note,
            s.description,
        ]
        for s in specs
    ]
    return "\n".join(_format_table(headers, rows))


def _render_ascii_chart(result: ForecastResult, *, height: int = 10) -> list[str]:
    hist_vals = [v for _, v in result.history_tail]
    f_vals = [pt.forecast for pt in result.forecasts]
    lows = [pt.lower for pt in result.forecasts]
    highs = [pt.upper for pt in result.forecasts]

    all_points = [*hist_vals, *f_vals, *lows, *highs]
    if not all_points:
        return []

    y_min = min(all_points)
    y_max = max(all_points)
    if abs(y_max - y_min) < 1e-12:
        y_min -= 1.0
        y_max += 1.0

    # Keep total plot width compact (<= 48 columns) by taking the most recent history points.
    max_hist = max(4, 42 - len(f_vals))
    hist_plot = hist_vals[-max_hist:]
    width = len(hist_plot) + len(f_vals)
    grid = [[" " for _ in range(width)] for _ in range(height)]

    def to_row(val: float) -> int:
        ratio = (val - y_min) / (y_max - y_min)
        row = int(round((1.0 - ratio) * (height - 1)))
        return max(0, min(height - 1, row))

    for col, val in enumerate(hist_plot):
        grid[to_row(val)][col] = "#"

    offset = len(hist_plot)
    for idx, pt in enumerate(result.forecasts):
        col = offset + idx
        r_high = to_row(pt.upper)
        r_low = to_row(pt.lower)
        for r in range(min(r_high, r_low), max(r_high, r_low) + 1):
            grid[r][col] = ":"
        grid[to_row(pt.forecast)][col] = "*"

    lines: list[str] = ["ASCII Chart (# history, * forecast, : prediction interval):"]
    for r in range(height):
        y_tick = y_max - (r / max(1, height - 1)) * (y_max - y_min)
        row_str = "".join(grid[r])
        lines.append(f"{y_tick:9.2f} | {row_str}")
    axis_hist = "-" * len(hist_plot)
    axis_fcst = "=" * len(f_vals)
    lines.append(f"{'':9s} +-{axis_hist}{axis_fcst}")
    lines.append(f"{'':11s}history ({len(hist_plot)}) | forecast ({len(f_vals)})")
    return lines


def _format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    right_align: set[int] | None = None,
) -> list[str]:
    right = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if i in right else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    out = [fmt_row(headers), sep]
    out.extend(fmt_row(row) for row in rows)
    return out
