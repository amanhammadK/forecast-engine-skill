from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from forecast_engine.cli import main


def _write_monthly_csv(path: Path, n: int = 36) -> Path:
    seasonal = [-15.0, -8.0, 0.0, 10.0, 18.0, 25.0, 22.0, 15.0, 5.0, -5.0, -12.0, -15.0]
    lines = ["date,orders"]
    year, month = 2022, 1
    for i in range(n):
        val = 200.0 + 3.0 * i + seasonal[i % 12] + ((i % 3) - 1) * 1.2
        lines.append(f"{year:04d}-{month:02d},{val:.2f}")
        month += 1
        if month > 12:
            month = 1
            year += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_cli_forecast_json_csv_ascii(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _write_monthly_csv(tmp_path / "monthly.csv")

    code = main(
        [
            "forecast",
            str(data),
            "--horizon",
            "4",
            "--model",
            "auto",
            "--season-length",
            "12",
            "--output",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_model"] in {"holt_winters_add", "holt_winters_mul"}
    assert len(payload["forecasts"]) == 4
    assert payload["forecasts"][0]["timestamp"] == "2025-01"
    assert payload["backtest_metrics"]["mase"] < 1.0

    code_csv = main(["forecast", str(data), "--horizon", "3", "--output", "csv"])
    assert code_csv == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 3
    assert set(rows[0].keys()) >= {"step", "timestamp", "forecast", "lower", "upper", "model"}

    code_ascii = main(["forecast", str(data), "--horizon", "3", "--output", "ascii"])
    assert code_ascii == 0
    ascii_out = capsys.readouterr().out
    assert "ASCII Chart" in ascii_out
    assert "Forecast Summary" in ascii_out


def test_cli_backtest_inspect_and_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _write_monthly_csv(tmp_path / "monthly.csv")

    assert (
        main(
            [
                "backtest",
                str(data),
                "--horizon",
                "3",
                "--season-length",
                "12",
                "--include-folds",
                "--output",
                "json",
            ]
        )
        == 0
    )
    bt = json.loads(capsys.readouterr().out)
    assert bt["best_model"] in {"holt_winters_add", "holt_winters_mul"}
    assert len(bt["leaderboard"]) >= 4
    assert "folds" in bt["leaderboard"][0]

    assert main(["backtest", str(data), "--horizon", "3", "--output", "csv"]) == 0
    assert "rank,model,folds,mae,rmse,smape,mase" in capsys.readouterr().out

    assert main(["backtest", str(data), "--horizon", "3", "--output", "ascii"]) == 0
    assert "Rolling-Origin Backtest" in capsys.readouterr().out

    assert main(["inspect", str(data), "--output", "json"]) == 0
    ins = json.loads(capsys.readouterr().out)
    assert ins["length"] == 36
    assert ins["frequency"] == "monthly"
    assert ins["detected_season_length"] == 12

    assert main(["inspect", str(data), "--output", "ascii"]) == 0
    assert "Series Inspection" in capsys.readouterr().out

    assert main(["models", "--output", "json"]) == 0
    mods = json.loads(capsys.readouterr().out)
    assert len(mods["models"]) == 6

    assert main(["models", "--output", "ascii"]) == 0
    assert "holt_winters_add" in capsys.readouterr().out


def test_cli_stdin_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = json.dumps([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0])
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    code = main(["forecast", "-", "--horizon", "2", "--model", "holt", "--output", "json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["selected_model"] == "holt"
    assert out["forecasts"][0]["forecast"] == pytest.approx(30.0, abs=0.2)


def test_cli_exit_codes_for_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Missing file -> exit 2
    assert main(["inspect", str(tmp_path / "missing.csv")]) == 2
    assert "not found" in capsys.readouterr().err.lower()

    # Ineligible model -> exit 1
    neg_file = tmp_path / "neg.json"
    neg_file.write_text(json.dumps([-5, -2, 0, 3, -4, -1, 1, 4]), encoding="utf-8")
    assert main(["forecast", str(neg_file), "--model", "holt_winters_mul", "-s", "4"]) == 1
    assert "ineligible" in capsys.readouterr().err.lower()

    # Bad confidence level -> exit 2
    pos_file = tmp_path / "pos.json"
    pos_file.write_text(json.dumps([10, 11, 12, 13, 14, 15]), encoding="utf-8")
    assert main(["forecast", str(pos_file), "--level", "1.5"]) == 2
    assert "confidence_level" in capsys.readouterr().err


def test_module_entrypoint_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "forecast_engine", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "forecast-engine" in proc.stdout
