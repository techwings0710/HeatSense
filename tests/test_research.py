"""Phase 1 checks using archived IMD observations and deliberate parser errors."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heatsense.config import load_config
from heatsense.heatwave import imd_heatwave_status as migrated_heatwave_status
from heatsense.imd import GRID_SIZE, extract_point_range, nearest_grid, parse_tmax_binary
from heatsense.model import make_features
from heatsense.signal_processing import butterworth_lowpass, dominant_period_days

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CONFIG = ROOT / "configs" / "mumbai-2024.toml"
LAT, LON = 19.0760, 72.8777


@pytest.fixture
def archived_grd() -> bytes:
    return (RAW_DIR / "IMD_TMAX_2024.grd").read_bytes()


def test_parse_archived_leap_and_common_years(archived_grd):
    common = (RAW_DIR / "IMD_TMAX_2023.grd").read_bytes()
    assert parse_tmax_binary(common, 2023).shape == (365, GRID_SIZE, GRID_SIZE)
    assert parse_tmax_binary(archived_grd, 2024).shape == (366, GRID_SIZE, GRID_SIZE)
    with pytest.raises(ValueError, match="Unexpected IMD Tmax file size for 2023"):
        parse_tmax_binary(archived_grd, 2023)
    with pytest.raises(ValueError, match="Unexpected IMD Tmax file size for 2024"):
        parse_tmax_binary(archived_grd[:-1], 2024)


@pytest.mark.parametrize("lat, lon", [(7.49, 72.5), (19.5, 97.51), (float("nan"), 72.5)])
def test_reject_coordinates_outside_grid(lat, lon):
    with pytest.raises(ValueError, match="inside the IMD Tmax grid"):
        nearest_grid(lat, lon)


def test_daily_calendar_retains_missing_tmax_and_provenance(tmp_path, archived_grd):
    grid_lat, grid_lon, i, j = nearest_grid(LAT, LON)
    assert (grid_lat, grid_lon) == (19.5, 72.5)
    values = np.frombuffer(archived_grd, dtype="<f4").copy().reshape(-1, GRID_SIZE, GRID_SIZE)
    # Mutate an isolated copy to exercise missing-value detection on and after leap day.
    values[59:61, i, j] = [99.9, 80.0]
    raw_copy = tmp_path / "IMD_TMAX_2024.grd"
    raw_copy.write_bytes(values.tobytes())
    before = hashlib.sha256(raw_copy.read_bytes()).hexdigest()

    daily = extract_point_range(tmp_path, 2024, 2024, LAT, LON)
    assert list(daily["Date"]) == list(pd.date_range("2024-01-01", "2024-12-31", freq="D"))
    assert daily.loc[59:60, "Max_Temperature"].isna().all()
    assert daily.loc[59:60, "Quality_Flag"].tolist() == ["missing", "missing"]
    assert daily["Source_Year"].unique().tolist() == [2024]
    assert daily["Source_File"].unique().tolist() == [raw_copy.name]
    assert daily["Source_SHA256"].unique().tolist() == [before]
    assert hashlib.sha256(raw_copy.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="complete daily Tmax series"):
        make_features(daily)
    with pytest.raises(ValueError, match="unique, consecutive daily dates"):
        make_features(daily.drop(index=[59, 60]))


def test_daily_calendar_crosses_years():
    daily = extract_point_range(RAW_DIR, 2023, 2024, LAT, LON)
    assert len(daily) == 731
    assert daily["Date"].is_unique
    assert daily["Date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert daily.loc[364:365, "Source_Year"].tolist() == [2023, 2024]


@pytest.mark.parametrize(
    "old,new,message",
    [
        ("start_year = 2024", "start_year = true", "must be integers"),
        ("start_year = 2024", "start_year = 2025", "chronological order"),
        ("latitude = 19.0760", "latitude = 91.0", "inside the IMD Tmax grid"),
        ("raw_dir =", "raw_path =", "Invalid config fields"),
    ],
)
def test_reject_invalid_config(tmp_path, old, new, message):
    invalid = tmp_path / "invalid.toml"
    invalid.write_text(CONFIG.read_text().replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(invalid)


def run_cli(cwd: Path, *args: str):
    return subprocess.run(
        [sys.executable, "-m", "heatsense", *args], cwd=cwd, capture_output=True, text=True,
    )


def test_cli_preprocess_and_forecast_from_outside_repo(tmp_path):
    help_result = run_cli(tmp_path, "--help")
    assert help_result.returncode == 0
    assert "preprocess" in help_result.stdout and "forecast" in help_result.stdout

    csv = tmp_path / "daily.csv"
    preprocess = run_cli(tmp_path, "preprocess", "--config", str(CONFIG), "--out", str(csv))
    assert preprocess.returncode == 0, preprocess.stderr
    daily = pd.read_csv(csv)
    assert len(daily) == 366
    assert "2024-02-29" in daily["Date"].values
    assert daily["Quality_Flag"].unique().tolist() == ["valid"]

    output = tmp_path / "forecast.json"
    args = ("forecast", "--config", str(CONFIG), "--out", str(output))
    forecast = run_cli(tmp_path, *args)
    assert forecast.returncode == 0, forecast.stderr
    report = json.loads(output.read_text())
    assert report["model"] == "Random Forest"
    assert report["inputs"][0]["Source_SHA256"] == daily.loc[0, "Source_SHA256"]
    assert report["holdout"]["sample_count"] == 71
    assert report["holdout"]["start_target_date"] == "2024-10-22"
    assert report["holdout"]["end_target_date"] == "2024-12-31"
    assert all(np.isfinite(list(report["holdout"]["metrics"].values())))
    assert report["forecast"]["issue_date"] == "2024-12-31"
    predictions = report["forecast"]["predictions"]
    assert [row["lead_days"] for row in predictions] == list(range(1, 8))
    assert [row["target_date"] for row in predictions] == [
        f"2025-01-{day:02d}" for day in range(1, 8)
    ]
    assert all(np.isfinite(row["predicted_tmax"]) for row in predictions)

    repeated = run_cli(tmp_path, *args)
    assert repeated.returncode == 1
    assert "Output already exists" in repeated.stderr
    assert json.loads(output.read_text()) == report


def test_cli_rejects_missing_input_and_protects_raw_output(tmp_path):
    config = tmp_path / "study.toml"
    config.write_text(CONFIG.read_text().replace("../data/raw", "raw"), encoding="utf-8")
    output = tmp_path / "daily.csv"
    result = run_cli(tmp_path, "preprocess", "--config", str(config), "--out", str(output))
    assert result.returncode == 1
    assert "IMD_TMAX_2024.grd" in result.stderr
    assert not output.exists()

    raw_output = tmp_path / "raw" / "daily.csv"
    result = run_cli(tmp_path, "preprocess", "--config", str(config), "--out", str(raw_output))
    assert result.returncode == 1
    assert "outside raw_dir" in result.stderr
    assert not raw_output.parent.exists()


def test_migrated_diagnostics_on_archived_data():
    daily = extract_point_range(RAW_DIR, 2024, 2024, LAT, LON)
    filtered = butterworth_lowpass(daily["Max_Temperature"].to_numpy())
    assert len(filtered) == len(daily)
    assert np.isfinite(filtered).all()
    assert dominant_period_days(filtered) > 0
    assert migrated_heatwave_status(48, 2, "plains")[0] == "Severe Heatwave"
