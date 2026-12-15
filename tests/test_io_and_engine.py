from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from forecast_engine.engine import forecast_series, inspect_series
from forecast_engine.io import (
    detect_season_length,
    generate_future_timestamps,
    infer_frequency,
    load_series,
    series_from_values,
)
from forecast_engine.types import DataValidationError


def test_load_csv_and_missing_value_strategies(tmp_path: Path) -> None:
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text(
        "date,sales\n2025-01-01,10\n2025-01-02,\n2025-01-03,30\n2025-01-04,40\n",
        encoding="utf-8",
    )

    with pytest.raises(DataValidationError):
        load_series(csv_file)

    linear = load_series(csv_file, fill_missing="linear")
    assert linear.values == (10.0, 20.0, 30.0, 40.0)
    assert linear.missing_filled == 1
    assert linear.frequency == "daily"

    ffill = load_series(csv_file, fill_missing="ffill")
    assert ffill.values == (10.0, 10.0, 30.0, 40.0)

    dropped = load_series(csv_file, fill_missing="drop")
    assert dropped.values == (10.0, 30.0, 40.0)
    assert len(dropped.timestamps) == 3


def test_load_json_formats_and_validation(tmp_path: Path) -> None:
    arr_file = tmp_path / "arr.json"
    arr_file.write_text(json.dumps([10, 12, 14, 16]), encoding="utf-8")
    ts_arr = load_series(arr_file)
    assert ts_arr.values == (10.0, 12.0, 14.0, 16.0)
    assert ts_arr.frequency == "step"

    obj_file = tmp_path / "records.json"
    obj_file.write_text(
        json.dumps(
            [
                {"month": "2025-01", "demand": 100},
                {"month": "2025-02", "demand": 110},
                {"month": "2025-03", "demand": 120},
            ]
        ),
        encoding="utf-8",
    )
    ts_rec = load_series(obj_file)
    assert ts_rec.frequency == "monthly"
    assert ts_rec.values == (100.0, 110.0, 120.0)

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_series(bad_file)


def test_frequency_inference_and_month_end_rollover() -> None:
    monthly_dates = ["2024-01-31", "2024-02-29", "2024-03-31"]
    assert infer_frequency(monthly_dates) == "monthly"
    future = generate_future_timestamps(monthly_dates, 3, frequency="monthly")
    assert future == ["2024-04-30", "2024-05-31", "2024-06-30"]

    ym = ["2025-11", "2025-12"]
    assert infer_frequency(ym) == "monthly"
    assert generate_future_timestamps(ym, 2, frequency="monthly") == ["2026-01", "2026-02"]


def test_detect_season_length() -> None:
    vals = [100.0 + 0.5 * i + 20.0 * math.sin(2.0 * math.pi * i / 7.0) for i in range(42)]
    period, strength = detect_season_length(vals, frequency="daily")
    assert period == 7
    assert strength > 0.7

    linear_only = [10.0 + 2.0 * i for i in range(24)]
    period_lin, _ = detect_season_length(linear_only)
    assert period_lin == 1


def test_forecast_series_auto_conformal_and_non_negative() -> None:
    pattern = [-12.0, 4.0, 18.0, -10.0]
    vals = [100.0 + 2.0 * i + pattern[i % 4] + (i % 2) * 1.5 for i in range(36)]
    timestamps = [f"2020-{((i) % 12) + 1:02d}" for i in range(36)]
    # Use clean integer steps for quarter-like series
    ts = series_from_values(vals, [str(i + 1) for i in range(36)])
    assert len(timestamps) == 36

    result = forecast_series(
        ts,
        horizon=4,
        model="auto",
        season_length=4,
        metric="mase",
        confidence_level=0.90,
        folds=4,
    )
    assert result.selected_model in {"holt_winters_add", "holt_winters_mul"}
    assert result.interval_method == "rolling_conformal_per_horizon"
    assert len(result.forecasts) == 4
    for pt in result.forecasts:
        assert pt.lower <= pt.forecast <= pt.upper
        assert pt.interval_half_width >= 0.0

    # Short series triggers in-sample fallback cleanly and respects non_negative clamp.
    short_ts = series_from_values([5.0, 3.0, 1.0, 0.5, 0.2])
    short_res = forecast_series(
        short_ts,
        horizon=3,
        model="holt",
        season_length=1,
        non_negative=True,
    )
    assert short_res.interval_method == "insample_conformal_fallback"
    assert all(pt.forecast >= 0.0 and pt.lower >= 0.0 for pt in short_res.forecasts)


def test_inspect_series_reports_eligibility() -> None:
    vals = [-5.0, 2.0, 8.0, 1.0, -4.0, 3.0, 9.0, 2.0, -3.0, 4.0, 10.0, 3.0]
    ts = series_from_values(vals)
    summary = inspect_series(ts, season_length=4)
    assert summary.length == 12
    assert summary.all_positive is False
    assert "holt_winters_add" in summary.eligible_models
    assert "holt_winters_mul" in summary.ineligible_models
