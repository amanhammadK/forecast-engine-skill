import math
import statistics
from datetime import datetime, timedelta
from collections import defaultdict
from typing import List, Dict, Optional, Tuple, Any


class ForecastEngine:
    def __init__(self, data, timestamps=None, frequency=None):
        self.data = list(data)
        self.timestamps = timestamps
        self.frequency = frequency or self._detect_frequency()
        self.n = len(self.data)
        if self.n < 2:
            raise ValueError("Need at least 2 data points")

    def _detect_frequency(self):
        if self.timestamps and len(self.timestamps) >= 2:
            ts = sorted(self.timestamps)
            diffs = [(ts[i+1] - ts[i]).total_seconds() for i in range(len(ts)-1)]
            median_diff = statistics.median(diffs)
            if median_diff <= 3600:
                return "hourly"
            elif median_diff <= 86400:
                return "daily"
            elif median_diff <= 604800:
                return "weekly"
            else:
                return "monthly"
        return "daily"

    def simple_moving_average(self, window=None):
        if window is None:
            window = max(3, self.n // 4)
        window = min(window, self.n)
        sma_values = []
        for i in range(self.n):
            start = max(0, i - window + 1)
            sma_values.append(sum(self.data[start:i+1]) / (i - start + 1))
        return sma_values[-1] if sma_values else self.data[-1]

    def weighted_moving_average(self, window=None):
        if window is None:
            window = max(3, self.n // 4)
        window = min(window, self.n)
        recent = self.data[-window:]
        weights = list(range(1, window + 1))
        total_weight = sum(weights)
        return sum(v * w for v, w in zip(recent, weights)) / total_weight

    def exponential_smoothing(self, alpha=None):
        if alpha is None:
            alpha = 0.3
        alpha = max(0.01, min(0.99, alpha))
        result = self.data[0]
        for i in range(1, self.n):
            result = alpha * self.data[i] + (1 - alpha) * result
        return result

    def holt_linear_trend(self, alpha=None, beta=None):
        if alpha is None:
            alpha = 0.3
        if beta is None:
            beta = 0.1
        alpha = max(0.01, min(0.99, alpha))
        beta = max(0.01, min(0.99, beta))
        level = self.data[0]
        trend = self.data[1] - self.data[0] if self.n > 1 else 0
        for i in range(1, self.n):
            new_level = alpha * self.data[i] + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            level = new_level
        return level, trend

    def holt_winters_triple(self, period=None, alpha=None, beta=None, gamma=None):
        if period is None:
            period = self._detect_period()
        if period is None or period >= self.n:
            return self.holt_linear_trend(alpha, beta)
        if alpha is None:
            alpha = 0.3
        if beta is None:
            beta = 0.1
        if gamma is None:
            gamma = 0.1
        alpha = max(0.01, min(0.99, alpha))
        beta = max(0.01, min(0.99, beta))
        gamma = max(0.01, min(0.99, gamma))
        m = period
        initial_level = statistics.mean(self.data[:m])
        initial_trend = (statistics.mean(self.data[m:2*m]) - statistics.mean(self.data[:m])) / m if self.n >= 2*m else 0
        seasonal = [0.0] * m
        for i in range(m):
            seasonal[i] = self.data[i] - initial_level
        level = initial_level
        trend = initial_trend
        for i in range(self.n):
            season_idx = i % m
            new_level = alpha * (self.data[i] - seasonal[season_idx]) + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            seasonal[season_idx] = gamma * (self.data[i] - new_level) + (1 - gamma) * seasonal[season_idx]
            level = new_level
        return level, trend, seasonal

    def arima_forecast(self, p=1, d=1, q=0, periods_ahead=1):
        series = list(self.data)
        for _ in range(d):
            series = [series[i] - series[i-1] for i in range(1, len(series))]
        if len(series) < p + q + 1:
            return self.linear_trend_extrapolation(periods_ahead)
        if p > 0:
            coeffs = self._compute_ar_coeffs(series, p)
            forecast_val = sum(coeffs[j] * series[-(j+1)] for j in range(min(p, len(series))))
        else:
            forecast_val = statistics.mean(series) if series else 0
        result = forecast_val
        for _ in range(d):
            result = result + self.data[-1] if d == 1 else result
        return result

    def _compute_ar_coeffs(self, series, p):
        n = len(series)
        if n <= p:
            return [1.0 / p] * p
        y = series[p:]
        X = []
        for i in range(len(y)):
            row = []
            for j in range(p):
                idx = p + i - j - 1
                if idx < 0 or idx >= n:
                    row.append(0.0)
                else:
                    row.append(series[idx])
            X.append(row)
        if not X or not y:
            return [1.0 / p] * p
        try:
            XtX = [[sum(X[i][k] * X[i][j] for i in range(len(X))) for j in range(p)] for k in range(p)]
            XtY = [sum(X[i][k] * y[i] for i in range(len(X))) for k in range(p)]
            coeffs = self._solve_linear_system(XtX, XtY)
            return coeffs if coeffs else [1.0 / p] * p
        except Exception:
            return [1.0 / p] * p

    def _solve_linear_system(self, A, b):
        n = len(A)
        aug = [row[:] + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            max_row = col
            for row in range(col + 1, n):
                if abs(aug[row][col]) > abs(aug[max_row][col]):
                    max_row = row
            aug[col], aug[max_row] = aug[max_row], aug[col]
            if abs(aug[col][col]) < 1e-10:
                return None
            for row in range(col + 1, n):
                factor = aug[row][col] / aug[col][col]
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = (aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))) / aug[i][i]
        return x

    def _detect_period(self):
        if self.n < 14:
            return None
        max_lag = min(self.n // 2, 365)
        best_lag = None
        best_corr = -1
        mean_val = statistics.mean(self.data)
        var_val = sum((x - mean_val) ** 2 for x in self.data) / self.n
        if var_val == 0:
            return None
        for lag in range(7, max_lag + 1):
            if lag >= self.n:
                break
            n_pairs = self.n - lag
            if n_pairs < 2:
                continue
            cov = sum((self.data[i] - mean_val) * (self.data[i+lag] - mean_val) for i in range(n_pairs))
            corr = cov / (n_pairs * var_val)
            if corr > best_corr and corr > 0.3:
                best_corr = corr
                best_lag = lag
        return best_lag

    def change_point_detection(self, min_segment=None):
        if min_segment is None:
            min_segment = max(5, self.n // 10)
        if self.n < min_segment * 2:
            return []
        best_cp = None
        best_improvement = 0
        overall_mean = statistics.mean(self.data)
        overall_var = statistics.variance(self.data) if self.n > 1 else 1
        for cp in range(min_segment, self.n - min_segment):
            left = self.data[:cp]
            right = self.data[cp:]
            left_mean = statistics.mean(left)
            right_mean = statistics.mean(right)
            left_var = statistics.variance(left) if len(left) > 1 else 0
            right_var = statistics.variance(right) if len(right) > 1 else 0
            improvement = overall_var - (left_var * len(left) + right_var * len(right)) / self.n
            if improvement > best_improvement:
                best_improvement = improvement
                best_cp = cp
        if best_cp is not None and best_improvement > 0:
            magnitude = self.data[best_cp] - self.data[best_cp - 1]
            direction = "increase" if magnitude > 0 else "decrease"
            return [{
                "index": best_cp,
                "magnitude": round(magnitude, 4),
                "direction": direction,
                "confidence": round(min(1.0, best_improvement / (abs(overall_var) + 1e-10)), 3),
                "left_mean": round(statistics.mean(self.data[:best_cp]), 4),
                "right_mean": round(statistics.mean(self.data[best_cp:]), 4),
            }]
        return []

    def rolling_window_cv(self, window_size=None, test_size=None, stride=1):
        if window_size is None:
            window_size = max(10, self.n // 2)
        if test_size is None:
            test_size = max(3, self.n // 10)
        if window_size + test_size > self.n:
            window_size = self.n - test_size
        if window_size < 5:
            return {"error": "Insufficient data for cross-validation"}
        errors_mae = []
        errors_mape = []
        for start in range(0, self.n - window_size - test_size + 1, stride):
            train = self.data[start:start + window_size]
            actual = self.data[start + window_size:start + window_size + test_size]
            engine = ForecastEngine(train)
            preds = []
            for j in range(len(actual)):
                pred = engine.simple_moving_average(min(5, len(train)))
                preds.append(pred)
            mae = statistics.mean([abs(a - p) for a, p in zip(actual, preds)])
            non_zero = [a for a in actual if abs(a) > 1e-10]
            mape_vals = [abs((a - p) / a) * 100 for a, p in zip(actual, preds) if abs(a) > 1e-10]
            mape = statistics.mean(mape_vals) if mape_vals else float('inf')
            errors_mae.append(mae)
            errors_mape.append(mape)
        return {
            "mean_mae": round(statistics.mean(errors_mae), 4) if errors_mae else 0,
            "mean_mape": round(statistics.mean(errors_mape), 2) if errors_mape else 0,
            "std_mae": round(statistics.stdev(errors_mae), 4) if len(errors_mae) > 1 else 0,
            "n_folds": len(errors_mae),
        }

    def feature_engineering(self):
        features = {}
        if self.timestamps and len(self.timestamps) == self.n:
            features["day_of_week"] = [t.weekday() if hasattr(t, 'weekday') else 0 for t in self.timestamps]
            features["month"] = [t.month if hasattr(t, 'month') else 1 for t in self.timestamps]
            features["hour"] = [t.hour if hasattr(t, 'hour') else 0 for t in self.timestamps]
        else:
            features["index"] = list(range(self.n))
        for lag in [1, 2, 3, 7, 14]:
            if lag < self.n:
                features[f"lag_{lag}"] = [self.data[i - lag] if i >= lag else None for i in range(self.n)]
        for w in [3, 7, 14]:
            if w <= self.n:
                features[f"sma_{w}"] = []
                for i in range(self.n):
                    start = max(0, i - w + 1)
                    features[f"sma_{w}"].append(round(sum(self.data[start:i+1]) / (i - start + 1), 4))
        if self.n > 1:
            features["diff_1"] = [0] + [self.data[i] - self.data[i-1] for i in range(1, self.n)]
        if self.n > 7:
            features["diff_7"] = [None] * 7 + [self.data[i] - self.data[i-7] for i in range(7, self.n)]
        return features

    def ensemble_forecast(self, periods_ahead=1):
        predictions = {}
        predictions["sma"] = self.simple_moving_average()
        predictions["wma"] = self.weighted_moving_average()
        predictions["exp_smoothing"] = self.exponential_smoothing()
        lt, lrt = self.holt_linear_trend()
        predictions["holt_linear"] = lt + lrt * periods_ahead
        try:
            hw = self.holt_winters_triple()
            if isinstance(hw, tuple) and len(hw) == 3:
                level, trend, seasonal = hw
                m = len(seasonal)
                future_idx = (self.n - 1 + periods_ahead) % m
                predictions["holt_winters"] = level + trend * periods_ahead + seasonal[future_idx]
        except Exception:
            pass
        predictions["arima"] = self.arima_forecast(periods_ahead=periods_ahead)
        return predictions

    def optimize_ensemble_weights(self, predictions):
        methods = list(predictions.keys())
        if len(methods) < 2:
            return {m: 1.0 for m in methods}
        weights = {m: 1.0 / len(methods) for m in methods}
        best_weights = dict(weights)
        best_error = float('inf')
        for _ in range(100):
            improved = False
            for m in methods:
                for delta in [-0.05, 0.05]:
                    new_weights = dict(best_weights)
                    new_weights[m] = max(0.01, min(0.99, new_weights[m] + delta))
                    total = sum(new_weights.values())
                    new_weights = {k: v / total for k, v in new_weights.items()}
                    pred_vals = [predictions[m] * new_weights[m] for m in methods]
                    ensemble_pred = sum(pred_vals)
                    actual = self.data[-1]
                    error = abs(actual - ensemble_pred)
                    if error < best_error:
                        best_error = error
                        best_weights = new_weights
                        improved = True
            if not improved:
                break
        return best_weights

    def explain_forecast(self, forecast_value, method_used, predictions):
        explanation = []
        explanation.append(f"Forecast value: {round(forecast_value, 4)}")
        explanation.append(f"Primary method: {method_used}")
        explanation.append(f"Data points used: {self.n}")
        mean_val = statistics.mean(self.data)
        std_val = statistics.stdev(self.data) if self.n > 1 else 0
        trend_dir = "upward" if forecast_value > mean_val else "downward" if forecast_value < mean_val else "flat"
        explanation.append(f"Overall trend: {trend_dir} from mean {round(mean_val, 4)}")
        if self.n > 1:
            recent_change = self.data[-1] - self.data[-2]
            explanation.append(f"Most recent change: {round(recent_change, 4)}")
        if predictions:
            vals = list(predictions.values())
            spread = max(vals) - min(vals) if vals else 0
            explanation.append(f"Model agreement spread: {round(spread, 4)} (lower = more agreement)")
        return explanation

    def scenario_analysis(self, scenarios=None):
        if scenarios is None:
            scenarios = {
                "optimistic": {"shift_pct": 5, "volatility_factor": 0.8},
                "base": {"shift_pct": 0, "volatility_factor": 1.0},
                "pessimistic": {"shift_pct": -5, "volatility_factor": 1.2},
            }
        base_forecast = self.ensemble_forecast(periods_ahead=1)
        base_value = statistics.mean(base_forecast.values())
        results = {}
        for name, params in scenarios.items():
            shift = params.get("shift_pct", 0) / 100
            vol_factor = params.get("volatility_factor", 1.0)
            adjusted = base_value * (1 + shift)
            std_val = statistics.stdev(self.data) if self.n > 1 else 0
            adjusted_std = std_val * vol_factor
            lower = adjusted - 1.96 * adjusted_std
            upper = adjusted + 1.96 * adjusted_std
            results[name] = {
                "forecast": round(adjusted, 4),
                "lower_95ci": round(lower, 4),
                "upper_95ci": round(upper, 4),
                "shift_pct": params.get("shift_pct", 0),
                "volatility_factor": vol_factor,
            }
        return results

    def linear_trend_extrapolation(self, periods_ahead=1):
        if self.n < 2:
            return self.data[-1]
        x_mean = (self.n - 1) / 2
        y_mean = statistics.mean(self.data)
        numerator = sum((i - x_mean) * (self.data[i] - y_mean) for i in range(self.n))
        denominator = sum((i - x_mean) ** 2 for i in range(self.n))
        if denominator == 0:
            return y_mean
        slope = numerator / denominator
        intercept = y_mean - slope * x_mean
        return slope * (self.n - 1 + periods_ahead) + intercept

    def compute_confidence_intervals(self, confidence=0.95):
        if self.n < 3:
            mean_val = statistics.mean(self.data)
            return {
                "lower": [mean_val * 0.8] * self.n,
                "upper": [mean_val * 1.2] * self.n,
                "point_estimates": list(self.data),
                "std_error": 0,
                "confidence_level": confidence,
            }
        residuals = []
        sma = self.simple_moving_average(min(5, self.n))
        for i in range(self.n):
            residuals.append(self.data[i] - sma)
        std_error = statistics.stdev(residuals) if len(residuals) > 1 else 0
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence, 1.96)
        lower = []
        upper = []
        point_estimates = []
        for i in range(self.n):
            window = min(i + 1, 10)
            local_mean = statistics.mean(self.data[max(0, i - window + 1):i+1])
            local_std = std_error * math.sqrt(1 + 1/window)
            point_estimates.append(local_mean)
            lower.append(round(local_mean - z * local_std, 4))
            upper.append(round(local_mean + z * local_std, 4))
        return {
            "lower": lower,
            "upper": upper,
            "point_estimates": point_estimates,
            "std_error": round(std_error, 4),
            "confidence_level": confidence,
        }

    def auto_detect_best_method(self):
        scores = {}
        trend_strength = self._compute_trend_strength()
        seasonality_strength = self._compute_seasonality_strength()
        noise_level = self._compute_noise_level()
        scores["sma"] = 1.0 - (trend_strength * 0.5 + noise_level * 0.3)
        scores["wma"] = 1.0 - (trend_strength * 0.4 + noise_level * 0.3)
        scores["exp_smoothing"] = 0.5 + (trend_strength * 0.3) - (noise_level * 0.2)
        scores["holt_linear"] = trend_strength * 1.2 - noise_level * 0.5
        scores["holt_winters"] = seasonality_strength * 1.5 - noise_level * 0.3
        scores["arima"] = 0.5 + (trend_strength * 0.2) - (noise_level * 0.1)
        best_method = max(scores, key=scores.get)
        return {
            "best_method": best_method,
            "method_scores": {k: round(max(0, min(1, v)), 3) for k, v in scores.items()},
            "data_characteristics": {
                "trend_strength": round(trend_strength, 3),
                "seasonality_strength": round(seasonality_strength, 3),
                "noise_level": round(noise_level, 3),
                "data_points": self.n,
                "frequency": self.frequency,
            },
        }

    def _compute_trend_strength(self):
        if self.n < 3:
            return 0.0
        x_mean = (self.n - 1) / 2
        y_mean = statistics.mean(self.data)
        numerator = sum((i - x_mean) * (self.data[i] - y_mean) for i in range(self.n))
        denominator = sum((i - x_mean) ** 2 for i in range(self.n))
        if denominator == 0:
            return 0.0
        slope = numerator / denominator
        total_var = statistics.variance(self.data) if self.n > 1 else 1
        explained_var = slope ** 2 * sum((i - x_mean) ** 2 for i in range(self.n)) / self.n
        return min(1.0, explained_var / (total_var + 1e-10))

    def _compute_seasonality_strength(self):
        period = self._detect_period()
        if period is None or period >= self.n:
            return 0.0
        seasonal_sums = defaultdict(list)
        for i, val in enumerate(self.data):
            seasonal_sums[i % period].append(val)
        seasonal_means = {k: statistics.mean(v) for k, v in seasonal_sums.items()}
        overall_mean = statistics.mean(self.data)
        between_var = sum(statistics.variance(v) for v in seasonal_sums.values() if len(v) > 1) / period if period > 0 else 0
        total_var = statistics.variance(self.data) if self.n > 1 else 1
        return min(1.0, between_var / (total_var + 1e-10))

    def _compute_noise_level(self):
        if self.n < 3:
            return 0.5
        sma_values = []
        w = min(5, self.n)
        for i in range(self.n):
            start = max(0, i - w + 1)
            sma_values.append(sum(self.data[start:i+1]) / (i - start + 1))
        residuals = [self.data[i] - sma_values[i] for i in range(self.n)]
        residual_var = statistics.variance(residuals) if len(residuals) > 1 else 0
        total_var = statistics.variance(self.data) if self.n > 1 else 1
        return min(1.0, residual_var / (total_var + 1e-10))

    def forecast(self, periods_ahead=1):
        best = self.auto_detect_best_method()
        method = best["best_method"]
        if method == "sma":
            forecast_val = self.simple_moving_average()
        elif method == "wma":
            forecast_val = self.weighted_moving_average()
        elif method == "exp_smoothing":
            forecast_val = self.exponential_smoothing()
        elif method == "holt_linear":
            level, trend = self.holt_linear_trend()
            forecast_val = level + trend * periods_ahead
        elif method == "holt_winters":
            try:
                level, trend, seasonal = self.holt_winters_triple()
                m = len(seasonal)
                future_idx = (self.n - 1 + periods_ahead) % m
                forecast_val = level + trend * periods_ahead + seasonal[future_idx]
            except Exception:
                forecast_val = self.linear_trend_extrapolation(periods_ahead)
        elif method == "arima":
            forecast_val = self.arima_forecast(periods_ahead=periods_ahead)
        else:
            forecast_val = self.linear_trend_extrapolation(periods_ahead)

        ensemble = self.ensemble_forecast(periods_ahead)
        weights = self.optimize_ensemble_weights(ensemble)
        weighted_forecast = sum(ensemble[m] * weights.get(m, 1.0/len(ensemble)) for m in ensemble)

        ci = self.compute_confidence_intervals()
        change_points = self.change_point_detection()
        scenarios = self.scenario_analysis()
        cv = self.rolling_window_cv()
        explanation = self.explain_forecast(weighted_forecast, method, ensemble)

        return {
            "forecast_value": round(weighted_forecast, 4),
            "method_used": method,
            "method_scores": best["method_scores"],
            "individual_predictions": {k: round(v, 4) for k, v in ensemble.items()},
            "ensemble_weights": {k: round(v, 4) for k, v in weights.items()},
            "confidence_intervals": {
                "lower": ci["lower"][-1] if ci["lower"] else None,
                "upper": ci["upper"][-1] if ci["upper"] else None,
                "std_error": ci["std_error"],
                "confidence_level": ci["confidence_level"],
            },
            "change_points": change_points,
            "scenarios": scenarios,
            "cross_validation": cv,
            "data_characteristics": best["data_characteristics"],
            "explanation": explanation,
        }


def forecast_time_series(data, timestamps=None, periods_ahead=1, frequency=None):
    engine = ForecastEngine(data, timestamps, frequency)
    return engine.forecast(periods_ahead)


if __name__ == "__main__":
    test_data = [100, 102, 101, 103, 105, 104, 106, 108, 107, 109,
                 111, 110, 112, 114, 113, 115, 117, 116, 118, 120]
    result = forecast_time_series(test_data, periods_ahead=5)
    print(f"Forecast: {result['forecast_value']}")
    print(f"Method: {result['method_used']}")
    print(f"MAE: {result['cross_validation'].get('mean_mae', 'N/A')}")
    print(f"MAPE: {result['cross_validation'].get('mean_mape', 'N/A')}%")
    print(f"Confidence: [{result['confidence_intervals']['lower']}, {result['confidence_intervals']['upper']}]")
    for scenario, vals in result['scenarios'].items():
        print(f"  {scenario}: {vals['forecast']} [{vals['lower_95ci']}, {vals['upper_95ci']}]")
