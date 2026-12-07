"""Offline commands for extracting IMD Tmax and reproducing the RF baseline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from .config import load_config
from .imd import extract_point_range
from .model import train_forecast

LOGGER = logging.getLogger(__name__)


def _forecast_report(frame: pd.DataFrame, horizon: int) -> str:
    result = train_forecast(frame, horizon=horizon)
    issue_date = frame["Date"].iloc[-1].date()
    start, end = result.test_frame["Date"].iloc[[0, -1]]
    sources = frame[["Source_Year", "Source_File", "Source_SHA256"]].drop_duplicates()

    return json.dumps({
        "model": result.model_name,
        "unit": frame["Unit"].iloc[0],
        "source": frame["Source"].iloc[0],
        "grid_latitude": frame["Grid_Latitude"].iloc[0],
        "grid_longitude": frame["Grid_Longitude"].iloc[0],
        "inputs": sources.to_dict(orient="records"),
        "holdout": {
            "protocol": "chronological, one day ahead with observed lags",
            "start_target_date": start.date().isoformat(),
            "end_target_date": end.date().isoformat(),
            "sample_count": len(result.test_frame),
            "metrics": result.metrics,
        },
        "forecast": {
            "protocol": "recursive with fixed training fit",
            "issue_date": issue_date.isoformat(),
            "predictions": [
                {
                    "target_date": target.date().isoformat(),
                    "lead_days": (target.date() - issue_date).days,
                    "predicted_tmax": prediction,
                }
                for target, prediction in result.forecast.itertuples(index=False, name=None)
            ],
        },
    }, indent=2, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heatsense", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preprocess = commands.add_parser("preprocess", help="Export one IMD Tmax grid cell as daily CSV.")
    forecast = commands.add_parser("forecast", help="Run the legacy Random Forest benchmark.")
    for command, output_format in ((preprocess, "CSV"), (forecast, "JSON")):
        command.add_argument("--config", required=True, type=Path, help="Path to a study TOML file.")
        command.add_argument("--out", required=True, type=Path, help=f"New {output_format} output file.")
    forecast.add_argument("--horizon", type=int, default=7, help="Recursive forecast days (default: 7).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        config = load_config(args.config)
        output = args.out.resolve()
        if output.is_relative_to(config.raw_dir):
            raise ValueError("The output file must be outside raw_dir.")
        if output.exists():
            raise FileExistsError(f"Output already exists: {args.out}")
        if args.command == "forecast" and args.horizon < 1:
            raise ValueError("Forecast horizon must be at least one day.")

        frame = extract_point_range(
            config.raw_dir, config.start_year, config.end_year, config.latitude, config.longitude,
        )
        LOGGER.info("Read %d source days (%d missing).", len(frame), frame["Max_Temperature"].isna().sum())
        if args.command == "preprocess":
            content = frame.to_csv(index=False, date_format="%Y-%m-%d")
        else:
            content = _forecast_report(frame, args.horizon)

        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8", newline="")
        try:
            with stream:
                stream.write(content)
        except OSError:
            output.unlink(missing_ok=True)
            raise
        LOGGER.info("Wrote %s", args.out)
        return 0
    except (OSError, ValueError, OverflowError) as exc:
        LOGGER.error("%s", exc)
        return 1
