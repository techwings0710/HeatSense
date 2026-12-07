"""Read cached annual IMD 1-degree Tmax GRD files."""

from __future__ import annotations

import calendar
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

GRID_SIZE = 31
GRID_LAT_START = 7.5
GRID_LON_START = 67.5
GRID_STEP = 1.0
IMD_MISSING_TMAX = 99.9
SOURCE = "IMD daily gridded Tmax (1 degree)"
UNIT = "degC"


def grid_axes() -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(GRID_SIZE) * GRID_STEP
    return GRID_LAT_START + offsets, GRID_LON_START + offsets


def nearest_grid(lat: float, lon: float) -> tuple[float, float, int, int]:
    lats, lons = grid_axes()
    if not (lats[0] <= lat <= lats[-1] and lons[0] <= lon <= lons[-1]):
        raise ValueError(
            "Coordinates must be inside the IMD Tmax grid "
            "(latitude 7.5 to 37.5, longitude 67.5 to 97.5)."
        )
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    return float(lats[i]), float(lons[j]), i, j


def parse_tmax_binary(raw: bytes, year: int) -> np.ndarray:
    """Decode little-endian float32 values as [day, latitude, longitude]."""
    days = 366 if calendar.isleap(year) else 365
    expected_bytes = days * GRID_SIZE * GRID_SIZE * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected IMD Tmax file size for {year}: got {len(raw):,} bytes, "
            f"expected {expected_bytes:,}."
        )

    values = np.frombuffer(raw, dtype="<f4").copy()
    values[np.isclose(values, IMD_MISSING_TMAX, atol=0.02)] = np.nan
    values[(values < -30) | (values > 65)] = np.nan
    return values.reshape(days, GRID_SIZE, GRID_SIZE)


def extract_point_range(
    raw_dir: Path, start_year: int, end_year: int, lat: float, lon: float,
) -> pd.DataFrame:
    """Return one row per source day, including days with missing Tmax."""
    if not 1 <= start_year <= end_year <= 9999:
        raise ValueError("Years must be in chronological order within 1 to 9999.")
    grid_lat, grid_lon, i, j = nearest_grid(lat, lon)
    frames = []
    for year in range(start_year, end_year + 1):
        path = raw_dir / f"IMD_TMAX_{year}.grd"
        raw = path.read_bytes()
        values = parse_tmax_binary(raw, year)[:, i, j]
        dates = pd.date_range(f"{year:04d}-01-01", periods=len(values), freq="D")
        frames.append(pd.DataFrame({
            "Date": dates,
            "Max_Temperature": values,
            "Unit": UNIT,
            "Grid_Latitude": grid_lat,
            "Grid_Longitude": grid_lon,
            "Source": SOURCE,
            "Source_Year": year,
            "Source_File": path.name,
            "Source_SHA256": hashlib.sha256(raw).hexdigest(),
            "Quality_Flag": np.where(np.isnan(values), "missing", "valid"),
        }))
    return pd.concat(frames, ignore_index=True)
