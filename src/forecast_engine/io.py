from __future__ import annotations

import calendar
import csv
import io
import json
import math
import sys
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from forecast_engine.types import DataValidationError, TimeSeries

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y-%m",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
)
_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "."}


def load_series(
    source: str | Path,
    *,
    value_col: str | None = None,
    date_col: str | None = None,
    file_format: str | None = None,
    fill_missing: str = "error",
) -> TimeSeries:
    """Load a univariate time series from CSV, JSON, or stdin ('-')."""
    if fill_missing not in {"error", "ffill", "linear", "drop"}:
        raise DataValidationError(
            f"Invalid fill_missing strategy '{fill_missing}'. "
            "Use one of: error, ffill, linear, drop."
        )

    raw_text, inferred_fmt = _read_source(source, file_format)
    if not raw_text.strip():
        raise DataValidationError("Input data is empty.")

    if inferred_fmt == "json":
        raw_timestamps, raw_values, d_name, v_name = _parse_json(
            raw_text, value_col=value_col, date_col=date_col
        )
    elif inferred_fmt == "csv":
        raw_timestamps, raw_values, d_name, v_name = _parse_csv(
            raw_text, value_col=value_col, date_col=date_col
        )
    else:
        raise DataValidationError(
            f"Unsupported input format '{inferred_fmt}'. Expected 'csv' or 'json'."
        )

    timestamps, values, missing_filled = _handle_missing(
        raw_timestamps, raw_values, strategy=fill_missing
    )

    if len(values) < 2:
        raise DataValidationError(
            f"Time series must contain at least 2 numeric observations, got {len(values)}."
        )

    freq = infer_frequency(timestamps)
    return TimeSeries(
        values=tuple(values),
        timestamps=tuple(timestamps),
        frequency=freq,
        value_name=v_name,
        date_name=d_name,
        missing_filled=missing_filled,
    )


def series_from_values(
    values: Sequence[float],
    timestamps: Sequence[str] | None = None,
    *,
    value_name: str = "value",
    date_name: str = "timestamp",
) -> TimeSeries:
    """Construct a validated TimeSeries directly from Python sequences."""
    cleaned: list[float] = []
    for idx, val in enumerate(values):
        fval = float(val)
        if not math.isfinite(fval):
            raise DataValidationError(f"Non-finite value at index {idx}: {val!r}")
        cleaned.append(fval)

    if len(cleaned) < 2:
        raise DataValidationError(
            f"Time series must contain at least 2 numeric observations, got {len(cleaned)}."
        )

    if timestamps is None:
        ts = tuple(str(i) for i in range(len(cleaned)))
    else:
        if len(timestamps) != len(cleaned):
            raise DataValidationError(
                f"timestamps length ({len(timestamps)}) must match values length ({len(cleaned)})."
            )
        ts = tuple(str(t) for t in timestamps)

    return TimeSeries(
        values=tuple(cleaned),
        timestamps=ts,
        frequency=infer_frequency(ts),
        value_name=value_name,
        date_name=date_name,
        missing_filled=0,
    )


def infer_frequency(timestamps: Sequence[str]) -> str:
    """Infer regular calendar/time cadence from parsed timestamps."""
    parsed = [_parse_timestamp(ts) for ts in timestamps]
    if len(parsed) < 2 or any(p is None for p in parsed):
        return "step"

    dts = [p[0] for p in parsed if p is not None]
    fmts = [p[1] for p in parsed if p is not None]

    if all(fmt == "%Y-%m" for fmt in fmts):
        month_diffs = [
            (dts[i].year - dts[i - 1].year) * 12 + (dts[i].month - dts[i - 1].month)
            for i in range(1, len(dts))
        ]
        if all(d == 1 for d in month_diffs):
            return "monthly"
        if all(d == 3 for d in month_diffs):
            return "quarterly"
        if all(d == 12 for d in month_diffs):
            return "yearly"

    deltas = [(dts[i] - dts[i - 1]).total_seconds() for i in range(1, len(dts))]
    if not deltas or any(d <= 0 for d in deltas):
        return "step"

    median_sec = sorted(deltas)[len(deltas) // 2]
    if abs(median_sec - 3600.0) <= 60.0:
        return "hourly"
    if abs(median_sec - 86400.0) <= 3600.0:
        return "daily"
    if abs(median_sec - 7 * 86400.0) <= 3600.0:
        return "weekly"
    if 27 * 86400.0 <= median_sec <= 32 * 86400.0:
        return "monthly"
    if 88 * 86400.0 <= median_sec <= 93 * 86400.0:
        return "quarterly"
    if 364 * 86400.0 <= median_sec <= 367 * 86400.0:
        return "yearly"
    return "step"


def generate_future_timestamps(
    timestamps: Sequence[str],
    horizon: int,
    frequency: str | None = None,
) -> list[str]:
    """Generate deterministic future timestamps matching the input format and cadence."""
    freq = frequency or infer_frequency(timestamps)
    if not timestamps:
        return [f"t+{i}" for i in range(1, horizon + 1)]

    last_raw = timestamps[-1]
    parsed = _parse_timestamp(last_raw)

    if parsed is None or freq == "step":
        try:
            last_int = int(last_raw)
            step = 1
            if len(timestamps) >= 2:
                prev_int = int(timestamps[-2])
                if last_int - prev_int > 0:
                    step = last_int - prev_int
            return [str(last_int + step * h) for h in range(1, horizon + 1)]
        except ValueError:
            return [f"t+{h}" for h in range(1, horizon + 1)]

    last_dt, fmt = parsed
    future: list[str] = []
    for h in range(1, horizon + 1):
        if freq == "hourly":
            nxt = last_dt + timedelta(hours=h)
        elif freq == "daily":
            nxt = last_dt + timedelta(days=h)
        elif freq == "weekly":
            nxt = last_dt + timedelta(weeks=h)
        elif freq == "monthly":
            nxt = _add_months(last_dt, h)
        elif freq == "quarterly":
            nxt = _add_months(last_dt, 3 * h)
        elif freq == "yearly":
            nxt = _add_months(last_dt, 12 * h)
        else:
            future.append(f"t+{h}")
            continue
        future.append(nxt.strftime(fmt))
    return future


def detect_season_length(
    values: Sequence[float],
    *,
    frequency: str = "step",
    max_lag: int | None = None,
) -> tuple[int, float]:
    """Detect dominant seasonal period and autocorrelation strength from detrended series.

    Returns (season_length, strength) where season_length == 1 indicates non-seasonal.
    """
    n = len(values)
    if n < 6:
        return 1, 0.0

    # Linear detrending before computing autocorrelation.
    detrended = _linear_detrend(values)
    variance = sum(x * x for x in detrended)
    if variance <= 1e-12:
        return 1, 0.0

    upper_lag = min(max_lag or (n // 2), n // 2)
    if upper_lag < 2:
        return 1, 0.0

    acf: dict[int, float] = {}
    for lag in range(2, upper_lag + 1):
        cov = sum(detrended[i] * detrended[i - lag] for i in range(lag, n))
        acf[lag] = cov / variance

    # Candidate periods prioritized by frequency when clearly supported.
    freq_priors = {
        "hourly": (24, 168),
        "daily": (7, 30),
        "weekly": (52, 4),
        "monthly": (12, 6, 4),
        "quarterly": (4,),
    }
    for prior in freq_priors.get(frequency, ()):
        if prior in acf and acf[prior] >= 0.35 and n >= 2 * prior:
            return prior, max(0.0, min(1.0, acf[prior]))

    # Otherwise select the strongest local peak with lag <= n // 2.
    best_lag = 1
    best_val = 0.0
    for lag, val in acf.items():
        if n < 2 * lag:
            continue
        prev_val = acf.get(lag - 1, -1.0)
        next_val = acf.get(lag + 1, -1.0)
        is_peak = val >= prev_val and val >= next_val
        if is_peak and val > best_val:
            best_val = val
            best_lag = lag

    if best_val >= 0.35 and best_lag >= 2:
        return best_lag, max(0.0, min(1.0, best_val))
    return 1, max(0.0, min(1.0, best_val))


def linear_trend_slope(values: Sequence[float]) -> float:
    """Ordinary least squares slope of values against index 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


def _linear_detrend(values: Sequence[float]) -> list[float]:
    n = len(values)
    slope = linear_trend_slope(values)
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    intercept = y_mean - slope * x_mean
    return [y - (intercept + slope * i) for i, y in enumerate(values)]


def _read_source(source: str | Path, file_format: str | None) -> tuple[str, str]:
    if str(source) == "-":
        text = sys.stdin.read()
        fmt = file_format.lower() if file_format else _sniff_format(text)
        return text, fmt

    path = Path(source)
    if not path.exists():
        raise DataValidationError(f"Input file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if file_format:
        fmt = file_format.lower()
    else:
        suffix = path.suffix.lower()
        if suffix in {".json", ".jsonl"}:
            fmt = "json"
        elif suffix in {".csv", ".tsv"}:
            fmt = "csv"
        else:
            fmt = _sniff_format(text)
    return text, fmt


def _sniff_format(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return "json"
    return "csv"


def _parse_json(
    raw_text: str,
    *,
    value_col: str | None,
    date_col: str | None,
) -> tuple[list[str], list[float | None], str, str]:
    try:
        payload: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Malformed JSON input: {exc}") from exc

    if isinstance(payload, dict):
        if "values" in payload and isinstance(payload["values"], list):
            vals = [_parse_optional_float(v, idx) for idx, v in enumerate(payload["values"])]
            raw_ts = payload.get("timestamps") or payload.get("dates")
            if raw_ts is not None:
                if not isinstance(raw_ts, list) or len(raw_ts) != len(vals):
                    raise DataValidationError(
                        "JSON 'timestamps'/'dates' must be a list matching 'values' length."
                    )
                ts = [str(t) for t in raw_ts]
            else:
                ts = [str(i) for i in range(len(vals))]
            return ts, vals, "timestamp", value_col or "value"
        if "series" in payload and isinstance(payload["series"], list):
            payload = payload["series"]
        else:
            raise DataValidationError(
                "JSON object must contain a 'values' or 'series' list, "
                "or be a top-level JSON array."
            )

    if not isinstance(payload, list) or not payload:
        raise DataValidationError("JSON input must be a non-empty list of numbers or records.")

    if all(isinstance(item, (int, float)) or item is None for item in payload):
        vals = [_parse_optional_float(v, idx) for idx, v in enumerate(payload)]
        ts = [str(i) for i in range(len(vals))]
        return ts, vals, "timestamp", value_col or "value"

    if not all(isinstance(item, dict) for item in payload):
        raise DataValidationError(
            "JSON array must contain either all numbers or all record objects."
        )

    records: list[dict[str, Any]] = payload
    keys = list(records[0].keys())
    v_col = value_col or _infer_value_column(
        records, keys, exclude={date_col} if date_col else set()
    )
    d_col = date_col or _infer_date_column(records, keys, exclude={v_col})

    if v_col not in records[0]:
        raise DataValidationError(f"Value column '{v_col}' not found in JSON records.")

    timestamps: list[str] = []
    values: list[float | None] = []
    for idx, rec in enumerate(records):
        if v_col not in rec:
            raise DataValidationError(f"Missing value column '{v_col}' in record {idx}.")
        values.append(_parse_optional_float(rec[v_col], idx))
        if d_col and d_col in rec and rec[d_col] is not None:
            timestamps.append(str(rec[d_col]))
        else:
            timestamps.append(str(idx))
    return timestamps, values, d_col or "timestamp", v_col


def _parse_csv(
    raw_text: str,
    *,
    value_col: str | None,
    date_col: str | None,
) -> tuple[list[str], list[float | None], str, str]:
    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        raise DataValidationError("CSV input has no header row.")

    fieldnames = [f.strip() for f in reader.fieldnames if f is not None]
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        cleaned = {
            (k.strip() if k is not None else ""): (v.strip() if v is not None else "")
            for k, v in raw_row.items()
        }
        if any(cleaned.values()):
            rows.append(cleaned)

    if not rows:
        raise DataValidationError("CSV input contains no data rows.")

    if value_col:
        if value_col not in fieldnames:
            raise DataValidationError(
                f"Value column '{value_col}' not found in CSV headers: {fieldnames}"
            )
        v_col = value_col
    else:
        v_col = _infer_value_column(rows, fieldnames, exclude={date_col} if date_col else set())

    if date_col:
        if date_col not in fieldnames:
            raise DataValidationError(
                f"Date column '{date_col}' not found in CSV headers: {fieldnames}"
            )
        d_col: str | None = date_col
    else:
        d_col = _infer_date_column(rows, fieldnames, exclude={v_col})

    timestamps: list[str] = []
    values: list[float | None] = []
    for idx, row in enumerate(rows):
        values.append(_parse_optional_float(row.get(v_col), idx))
        if d_col and row.get(d_col):
            timestamps.append(row[d_col])
        else:
            timestamps.append(str(idx))
    return timestamps, values, d_col or "timestamp", v_col


def _infer_value_column(
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    exclude: set[str],
) -> str:
    preferred = ("value", "y", "target", "sales", "demand", "count", "close", "metric")
    for name in columns:
        if name not in exclude and name.lower() in preferred:
            return name

    # Fallback: last column that parses mostly as numeric.
    for name in reversed(columns):
        if name in exclude:
            continue
        parsed = 0
        for row in rows[: min(len(rows), 20)]:
            try:
                val = _parse_optional_float(row.get(name), 0)
                if val is not None:
                    parsed += 1
            except DataValidationError:
                pass
        if parsed > 0:
            return name

    raise DataValidationError(
        f"Could not infer numeric value column from headers {list(columns)}. Pass --value-col."
    )


def _infer_date_column(
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    exclude: set[str],
) -> str | None:
    preferred = ("date", "ds", "timestamp", "time", "datetime", "period", "month", "day")
    for name in columns:
        if name not in exclude and name.lower() in preferred:
            return name
    for name in columns:
        if name in exclude:
            continue
        sample = rows[0].get(name)
        if sample is not None and _parse_timestamp(str(sample)) is not None:
            return name
    return None


def _parse_optional_float(raw: Any, row_idx: int) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise DataValidationError(f"Boolean value is not numeric at row {row_idx}: {raw!r}")
    if isinstance(raw, (int, float)):
        fval = float(raw)
        if math.isnan(fval):
            return None
        if not math.isfinite(fval):
            raise DataValidationError(f"Non-finite numeric value at row {row_idx}: {raw!r}")
        return fval

    text = str(raw).strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    try:
        fval = float(text)
    except ValueError as exc:
        raise DataValidationError(f"Non-numeric value at row {row_idx}: {raw!r}") from exc
    if math.isnan(fval):
        return None
    if not math.isfinite(fval):
        raise DataValidationError(f"Non-finite numeric value at row {row_idx}: {raw!r}")
    return fval


def _handle_missing(
    timestamps: list[str],
    values: list[float | None],
    *,
    strategy: str,
) -> tuple[list[str], list[float], int]:
    missing_indices = [i for i, v in enumerate(values) if v is None]
    if not missing_indices:
        return timestamps, [float(v) for v in values if v is not None], 0

    if strategy == "error":
        raise DataValidationError(
            f"Found {len(missing_indices)} missing value(s) at row index(es) "
            f"{missing_indices[:5]}. Pass --fill-missing ffill|linear|drop to handle them."
        )

    if strategy == "drop":
        kept_ts = [t for t, v in zip(timestamps, values, strict=True) if v is not None]
        kept_vals = [float(v) for v in values if v is not None]
        return kept_ts, kept_vals, len(missing_indices)

    n = len(values)
    out: list[float | None] = list(values)

    if strategy == "ffill":
        # Forward fill, then backfill leading nulls if any.
        last: float | None = None
        for i in range(n):
            if out[i] is not None:
                last = out[i]
            elif last is not None:
                out[i] = last
        next_val: float | None = None
        for i in range(n - 1, -1, -1):
            if out[i] is not None:
                next_val = out[i]
            elif next_val is not None:
                out[i] = next_val

    elif strategy == "linear":
        known = [(i, float(v)) for i, v in enumerate(out) if v is not None]
        if not known:
            raise DataValidationError("All observations are missing.")
        for i in range(n):
            if out[i] is not None:
                continue
            prev_pair = next((p for p in reversed(known) if p[0] < i), None)
            next_pair = next((p for p in known if p[0] > i), None)
            if prev_pair and next_pair:
                i0, v0 = prev_pair
                i1, v1 = next_pair
                weight = (i - i0) / (i1 - i0)
                out[i] = v0 + weight * (v1 - v0)
            elif prev_pair:
                out[i] = prev_pair[1]
            elif next_pair:
                out[i] = next_pair[1]

    if any(v is None for v in out):
        raise DataValidationError("Could not impute all missing values.")
    return timestamps, [float(v) for v in out if v is not None], len(missing_indices)


def _parse_timestamp(raw: str) -> tuple[datetime, str] | None:
    text = raw.strip()
    if not text:
        return None
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
            return dt, fmt
        except ValueError:
            continue
    # Fallback ISO date check
    try:
        dt_iso = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt_iso.tzinfo is not None:
            dt_iso = dt_iso.replace(tzinfo=None)
        return dt_iso, "%Y-%m-%dT%H:%M:%S"
    except ValueError:
        return None


def _add_months(dt: datetime, months: int) -> datetime:
    month_index = (dt.month - 1) + months
    year = dt.year + month_index // 12
    month = (month_index % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    day = min(dt.day, last_day)
    base = date(year, month, day)
    return datetime(base.year, base.month, base.day, dt.hour, dt.minute, dt.second)
