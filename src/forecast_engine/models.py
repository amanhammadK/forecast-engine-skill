from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from forecast_engine.types import DataValidationError, ModelEligibilityError, ModelFit


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a built-in forecasting model."""

    name: str
    aliases: tuple[str, ...]
    description: str
    seasonal: bool
    requires_positive: bool
    min_observations_note: str
    parameters: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "description": self.description,
            "seasonal": self.seasonal,
            "requires_positive": self.requires_positive,
            "min_observations": self.min_observations_note,
            "parameters": list(self.parameters),
        }


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="naive",
        aliases=("last", "rw"),
        description="Last-observation carry-forward baseline.",
        seasonal=False,
        requires_positive=False,
        min_observations_note=">= 2",
        parameters=(),
    ),
    ModelSpec(
        name="seasonal_naive",
        aliases=("seasonal-naive", "snaive"),
        description="Repeats observations from the previous seasonal cycle.",
        seasonal=True,
        requires_positive=False,
        min_observations_note=">= season_length (with season_length >= 2)",
        parameters=("season_length",),
    ),
    ModelSpec(
        name="ses",
        aliases=("simple-exponential-smoothing", "exp-smooth"),
        description="Simple Exponential Smoothing for level-only series.",
        seasonal=False,
        requires_positive=False,
        min_observations_note=">= 3",
        parameters=("alpha",),
    ),
    ModelSpec(
        name="holt",
        aliases=("holt-linear", "double-exponential"),
        description="Holt linear trend exponential smoothing.",
        seasonal=False,
        requires_positive=False,
        min_observations_note=">= 4",
        parameters=("alpha", "beta"),
    ),
    ModelSpec(
        name="holt_winters_add",
        aliases=("holt-winters-add", "hw-add", "hw_add"),
        description="Additive Holt-Winters triple exponential smoothing.",
        seasonal=True,
        requires_positive=False,
        min_observations_note=">= 2 * season_length (with season_length >= 2)",
        parameters=("alpha", "beta", "gamma", "season_length"),
    ),
    ModelSpec(
        name="holt_winters_mul",
        aliases=("holt-winters-mul", "hw-mul", "hw_mul"),
        description="Multiplicative Holt-Winters triple exponential smoothing for positive series.",
        seasonal=True,
        requires_positive=True,
        min_observations_note=">= 2 * season_length and all values > 0",
        parameters=("alpha", "beta", "gamma", "season_length"),
    ),
)

ALL_MODELS: tuple[str, ...] = tuple(spec.name for spec in MODEL_SPECS)

_ALIAS_MAP: dict[str, str] = {}
for _spec in MODEL_SPECS:
    _ALIAS_MAP[_spec.name] = _spec.name
    _ALIAS_MAP[_spec.name.replace("_", "-")] = _spec.name
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias.lower()] = _spec.name


def normalize_model_name(name: str, *, allow_auto: bool = False) -> str:
    """Resolve CLI/user model name or alias to canonical model identifier."""
    key = name.strip().lower()
    if allow_auto and key == "auto":
        return "auto"
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    valid = ("auto", *ALL_MODELS) if allow_auto else ALL_MODELS
    raise DataValidationError(f"Unknown model '{name}'. Valid options: {', '.join(valid)}")


def check_model_eligibility(
    model: str,
    values: Sequence[float],
    season_length: int = 1,
) -> tuple[bool, str | None]:
    """Check whether a model can be fitted to the given series and season length."""
    canonical = normalize_model_name(model)
    n = len(values)
    if canonical == "naive":
        return (True, None) if n >= 2 else (False, "requires at least 2 observations")
    if canonical == "seasonal_naive":
        if season_length < 2:
            return False, "requires season_length >= 2"
        if n < season_length:
            return False, f"requires at least {season_length} observations (got {n})"
        return True, None
    if canonical == "ses":
        return (True, None) if n >= 3 else (False, "requires at least 3 observations")
    if canonical == "holt":
        return (True, None) if n >= 4 else (False, "requires at least 4 observations")
    if canonical == "holt_winters_add":
        if season_length < 2:
            return False, "requires season_length >= 2"
        if n < 2 * season_length:
            return False, f"requires at least {2 * season_length} observations (got {n})"
        return True, None
    if canonical == "holt_winters_mul":
        if season_length < 2:
            return False, "requires season_length >= 2"
        if n < 2 * season_length:
            return False, f"requires at least {2 * season_length} observations (got {n})"
        if min(values) <= 0.0:
            return False, "requires strictly positive observations (min value <= 0)"
        return True, None
    return False, f"unsupported model '{canonical}'"


def fit_model(
    model: str,
    values: Sequence[float],
    *,
    season_length: int = 1,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
) -> ModelFit:
    """Fit the requested deterministic time-series model to values."""
    canonical = normalize_model_name(model)
    eligible, reason = check_model_eligibility(canonical, values, season_length=season_length)
    if not eligible:
        raise ModelEligibilityError(f"Model '{canonical}' is ineligible: {reason}")

    _validate_smoothing_param("alpha", alpha)
    _validate_smoothing_param("beta", beta)
    _validate_smoothing_param("gamma", gamma)

    if canonical == "naive":
        return _fit_naive(values)
    if canonical == "seasonal_naive":
        return _fit_seasonal_naive(values, season_length)
    if canonical == "ses":
        return _fit_ses(values, alpha=alpha)
    if canonical == "holt":
        return _fit_holt(values, alpha=alpha, beta=beta)
    if canonical == "holt_winters_add":
        return _fit_holt_winters_add(
            values, season_length=season_length, alpha=alpha, beta=beta, gamma=gamma
        )
    if canonical == "holt_winters_mul":
        return _fit_holt_winters_mul(
            values, season_length=season_length, alpha=alpha, beta=beta, gamma=gamma
        )
    raise ModelEligibilityError(f"Unsupported model '{canonical}'")


def predict_steps(fit: ModelFit, horizon: int) -> list[float]:
    """Generate deterministic h-step ahead point forecasts from a fitted model."""
    if horizon < 1:
        raise DataValidationError(f"horizon must be >= 1, got {horizon}")

    model = fit.model
    state = fit.state

    if model == "naive":
        last = float(state["last"])
        return [last for _ in range(horizon)]

    if model == "seasonal_naive":
        cycle: tuple[float, ...] = state["cycle"]
        m = len(cycle)
        return [cycle[(h - 1) % m] for h in range(1, horizon + 1)]

    if model == "ses":
        level = float(state["level"])
        return [level for _ in range(horizon)]

    if model == "holt":
        level = float(state["level"])
        trend = float(state["trend"])
        return [level + h * trend for h in range(1, horizon + 1)]

    if model == "holt_winters_add":
        level = float(state["level"])
        trend = float(state["trend"])
        seasonals: tuple[float, ...] = state["seasonals"]
        n = int(state["n"])
        m = len(seasonals)
        return [level + h * trend + seasonals[(n + h - 1) % m] for h in range(1, horizon + 1)]

    if model == "holt_winters_mul":
        level = float(state["level"])
        trend = float(state["trend"])
        seasonals = state["seasonals"]
        n = int(state["n"])
        m = len(seasonals)
        return [(level + h * trend) * seasonals[(n + h - 1) % m] for h in range(1, horizon + 1)]

    raise ModelEligibilityError(f"Unsupported fitted model '{model}'")


def _fit_naive(values: Sequence[float]) -> ModelFit:
    fitted = [values[0], *values[:-1]]
    residuals = [values[i] - fitted[i] for i in range(1, len(values))]
    sse = sum(r * r for r in residuals)
    return ModelFit(
        model="naive",
        params={},
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=1,
        sse=sse,
        state={"last": float(values[-1])},
    )


def _fit_seasonal_naive(values: Sequence[float], season_length: int) -> ModelFit:
    n = len(values)
    fitted = [values[i] if i < season_length else values[i - season_length] for i in range(n)]
    if n > season_length:
        residuals = [values[i] - fitted[i] for i in range(season_length, n)]
    else:
        residuals = [0.0]
    sse = sum(r * r for r in residuals)
    cycle = tuple(float(v) for v in values[-season_length:])
    return ModelFit(
        model="seasonal_naive",
        params={"season_length": season_length},
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=season_length,
        sse=sse,
        state={"cycle": cycle},
    )


def _run_ses(values: Sequence[float], alpha: float) -> tuple[float, list[float], float]:
    level = float(values[0])
    fitted: list[float] = []
    sse = 0.0
    for idx, y in enumerate(values):
        fitted.append(level)
        err = y - level
        if idx >= 1:
            sse += err * err
        level = alpha * y + (1.0 - alpha) * level
    return sse, fitted, level


def _fit_ses(values: Sequence[float], *, alpha: float | None = None) -> ModelFit:
    if alpha is None:
        best_alpha = 0.2
        best_sse = math.inf
        for step in range(1, 20):
            cand = step * 0.05
            sse, _, _ = _run_ses(values, cand)
            if sse < best_sse:
                best_sse = sse
                best_alpha = cand

        for delta in (0.02, 0.005, 0.001):
            improved = True
            while improved:
                improved = False
                for direction in (-1.0, 1.0):
                    cand = _clamp(best_alpha + direction * delta, 0.001, 0.999)
                    sse, _, _ = _run_ses(values, cand)
                    if sse + 1e-12 < best_sse:
                        best_sse = sse
                        best_alpha = cand
                        improved = True
        chosen_alpha = round(best_alpha, 6)
    else:
        chosen_alpha = alpha

    sse, fitted, level = _run_ses(values, chosen_alpha)
    residuals = [values[i] - fitted[i] for i in range(1, len(values))]
    return ModelFit(
        model="ses",
        params={"alpha": round(chosen_alpha, 4)},
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=1,
        sse=sse,
        state={"level": level},
    )


def _run_holt(
    values: Sequence[float],
    alpha: float,
    beta: float,
) -> tuple[float, list[float], float, float]:
    level = float(values[0])
    trend = float(values[1] - values[0])
    fitted: list[float] = [level]
    sse = 0.0
    for idx in range(1, len(values)):
        pred = level + trend
        fitted.append(pred)
        y = float(values[idx])
        err = y - pred
        sse += err * err
        next_level = alpha * y + (1.0 - alpha) * pred
        next_trend = beta * (next_level - level) + (1.0 - beta) * trend
        level = next_level
        trend = next_trend
    return sse, fitted, level, trend


def _fit_holt(
    values: Sequence[float],
    *,
    alpha: float | None = None,
    beta: float | None = None,
) -> ModelFit:
    if alpha is None or beta is None:
        alpha_grid = (alpha,) if alpha is not None else (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
        beta_grid = (beta,) if beta is not None else (0.01, 0.05, 0.15, 0.3, 0.5, 0.7)
        best_a = alpha if alpha is not None else 0.3
        best_b = beta if beta is not None else 0.1
        best_sse = math.inf
        for a in alpha_grid:
            for b in beta_grid:
                sse, _, _, _ = _run_holt(values, a, b)
                if sse < best_sse:
                    best_sse = sse
                    best_a, best_b = a, b

        for delta in (0.05, 0.015, 0.004):
            for _ in range(10):
                improved = False
                candidates: list[tuple[float, float]] = []
                if alpha is None:
                    candidates.append((_clamp(best_a - delta, 0.001, 0.999), best_b))
                    candidates.append((_clamp(best_a + delta, 0.001, 0.999), best_b))
                if beta is None:
                    candidates.append((best_a, _clamp(best_b - delta, 0.001, 0.999)))
                    candidates.append((best_a, _clamp(best_b + delta, 0.001, 0.999)))
                for ca, cb in candidates:
                    sse, _, _, _ = _run_holt(values, ca, cb)
                    if sse + 1e-12 < best_sse:
                        best_sse = sse
                        best_a, best_b = ca, cb
                        improved = True
                if not improved:
                    break
        chosen_alpha, chosen_beta = best_a, best_b
    else:
        chosen_alpha, chosen_beta = alpha, beta

    sse, fitted, level, trend = _run_holt(values, chosen_alpha, chosen_beta)
    residuals = [values[i] - fitted[i] for i in range(1, len(values))]
    return ModelFit(
        model="holt",
        params={"alpha": round(chosen_alpha, 4), "beta": round(chosen_beta, 4)},
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=1,
        sse=sse,
        state={"level": level, "trend": trend},
    )


def _run_holt_winters_add(
    values: Sequence[float],
    season_length: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[float, list[float], float, float, list[float]]:
    m = season_length
    level = sum(values[:m]) / m
    trend = sum((values[m + i] - values[i]) / m for i in range(m)) / m
    seasonals = [values[i] - level for i in range(m)]

    fitted: list[float] = []
    sse = 0.0
    for t, y in enumerate(values):
        s_idx = t % m
        s_prev = seasonals[s_idx]
        pred = level + trend + s_prev
        fitted.append(pred)
        err = y - pred
        if t >= m:
            sse += err * err
        prev_level = level
        level = alpha * (y - s_prev) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[s_idx] = gamma * (y - prev_level - trend) + (1.0 - gamma) * s_prev
    return sse, fitted, level, trend, seasonals


def _fit_holt_winters_add(
    values: Sequence[float],
    *,
    season_length: int,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
) -> ModelFit:
    chosen_a, chosen_b, chosen_g = _optimize_hw_params(
        lambda a, b, g: _run_holt_winters_add(values, season_length, a, b, g)[0],
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    sse, fitted, level, trend, seasonals = _run_holt_winters_add(
        values, season_length, chosen_a, chosen_b, chosen_g
    )
    residuals = [values[i] - fitted[i] for i in range(season_length, len(values))]
    return ModelFit(
        model="holt_winters_add",
        params={
            "alpha": round(chosen_a, 4),
            "beta": round(chosen_b, 4),
            "gamma": round(chosen_g, 4),
            "season_length": season_length,
        },
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=season_length,
        sse=sse,
        state={
            "level": level,
            "trend": trend,
            "seasonals": tuple(seasonals),
            "n": len(values),
        },
    )


def _run_holt_winters_mul(
    values: Sequence[float],
    season_length: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[float, list[float], float, float, list[float]]:
    m = season_length
    level = sum(values[:m]) / m
    if level <= 1e-12:
        return math.inf, [], level, 0.0, [1.0] * m
    trend = sum((values[m + i] - values[i]) / m for i in range(m)) / m
    seasonals = [values[i] / level for i in range(m)]

    fitted: list[float] = []
    sse = 0.0
    for t, y in enumerate(values):
        s_idx = t % m
        s_prev = seasonals[s_idx]
        if s_prev <= 1e-12:
            return math.inf, [], level, trend, seasonals
        pred = (level + trend) * s_prev
        if not math.isfinite(pred):
            return math.inf, [], level, trend, seasonals
        fitted.append(pred)
        err = y - pred
        if t >= m:
            sse += err * err
        prev_level = level
        prev_trend = trend
        level = alpha * (y / s_prev) + (1.0 - alpha) * (level + trend)
        if level <= 1e-12 or not math.isfinite(level):
            return math.inf, [], level, trend, seasonals
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        denom = prev_level + prev_trend
        if denom <= 1e-12:
            denom = level
        s_new = gamma * (y / denom) + (1.0 - gamma) * s_prev
        if s_new <= 1e-12 or not math.isfinite(s_new):
            return math.inf, [], level, trend, seasonals
        seasonals[s_idx] = s_new
    return sse, fitted, level, trend, seasonals


def _fit_holt_winters_mul(
    values: Sequence[float],
    *,
    season_length: int,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
) -> ModelFit:
    chosen_a, chosen_b, chosen_g = _optimize_hw_params(
        lambda a, b, g: _run_holt_winters_mul(values, season_length, a, b, g)[0],
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    sse, fitted, level, trend, seasonals = _run_holt_winters_mul(
        values, season_length, chosen_a, chosen_b, chosen_g
    )
    if not math.isfinite(sse):
        raise ModelEligibilityError(
            "Multiplicative Holt-Winters diverged numerically on this series."
        )
    residuals = [values[i] - fitted[i] for i in range(season_length, len(values))]
    return ModelFit(
        model="holt_winters_mul",
        params={
            "alpha": round(chosen_a, 4),
            "beta": round(chosen_b, 4),
            "gamma": round(chosen_g, 4),
            "season_length": season_length,
        },
        fitted_values=tuple(fitted),
        residuals=tuple(residuals),
        season_length=season_length,
        sse=sse,
        state={
            "level": level,
            "trend": trend,
            "seasonals": tuple(seasonals),
            "n": len(values),
        },
    )


def _optimize_hw_params(
    objective: Callable[[float, float, float], float],
    *,
    alpha: float | None,
    beta: float | None,
    gamma: float | None,
) -> tuple[float, float, float]:
    if alpha is not None and beta is not None and gamma is not None:
        return alpha, beta, gamma

    a_grid = (alpha,) if alpha is not None else (0.1, 0.3, 0.5, 0.7, 0.9)
    b_grid = (beta,) if beta is not None else (0.01, 0.1, 0.25, 0.45)
    g_grid = (gamma,) if gamma is not None else (0.05, 0.2, 0.4, 0.6, 0.8)

    best_a = alpha if alpha is not None else 0.3
    best_b = beta if beta is not None else 0.1
    best_g = gamma if gamma is not None else 0.2
    best_sse = math.inf

    for a in a_grid:
        for b in b_grid:
            for g in g_grid:
                sse = objective(a, b, g)
                if sse < best_sse:
                    best_sse = sse
                    best_a, best_b, best_g = a, b, g

    for delta in (0.08, 0.025, 0.008):
        for _ in range(8):
            improved = False
            candidates: list[tuple[float, float, float]] = []
            if alpha is None:
                candidates.append((_clamp(best_a - delta, 0.005, 0.99), best_b, best_g))
                candidates.append((_clamp(best_a + delta, 0.005, 0.99), best_b, best_g))
            if beta is None:
                candidates.append((best_a, _clamp(best_b - delta, 0.001, 0.95), best_g))
                candidates.append((best_a, _clamp(best_b + delta, 0.001, 0.95), best_g))
            if gamma is None:
                candidates.append((best_a, best_b, _clamp(best_g - delta, 0.005, 0.99)))
                candidates.append((best_a, best_b, _clamp(best_g + delta, 0.005, 0.99)))
            for ca, cb, cg in candidates:
                sse = objective(ca, cb, cg)
                if sse + 1e-12 < best_sse:
                    best_sse = sse
                    best_a, best_b, best_g = ca, cb, cg
                    improved = True
            if not improved:
                break

    return best_a, best_b, best_g


def _validate_smoothing_param(name: str, value: float | None) -> None:
    if value is None:
        return
    if not (0.0 < value < 1.0):
        raise DataValidationError(f"Parameter '{name}' must be strictly between 0 and 1.")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
