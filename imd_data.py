from __future__ import annotations

import calendar
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

from app_config import (
    GRID_LAT_START,
    GRID_LON_START,
    GRID_SIZE,
    GRID_STEP,
    IMD_MISSING_TMAX,
    IMD_TMAX_ENDPOINT,
    RAW_DIR,
)


def grid_axes():
    lat = GRID_LAT_START + np.arange(GRID_SIZE) * GRID_STEP
    lon = GRID_LON_START + np.arange(GRID_SIZE) * GRID_STEP
    return lat, lon


def nearest_grid(lat: float, lon: float) -> tuple[float, float, int, int]:
    lats, lons = grid_axes()
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    return float(lats[i]), float(lons[j]), i, j


def expected_days(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def parse_tmax_binary(raw: bytes, year: int) -> np.ndarray:
    """
    Parse an IMD annual Tmax binary response into:
        [day, latitude, longitude]

    IMD archive documentation specifies a 31 x 31 grid and one float32
    value per grid point per day.
    """
    nday = expected_days(year)
    expected_values = nday * GRID_SIZE * GRID_SIZE
    expected_bytes = expected_values * 4

    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected file size for {year}: got {len(raw):,} bytes, "
            f"expected {expected_bytes:,}. The server may have returned an HTML/error page."
        )

    arr = np.frombuffer(raw, dtype=np.float32).copy()
    arr = arr.reshape((nday, GRID_SIZE, GRID_SIZE))
    arr[np.isclose(arr, IMD_MISSING_TMAX, atol=0.02)] = np.nan

    # Sanity filter: Tmax values outside a physically plausible range for
    # this product are treated as missing/corrupt.
    arr[(arr < -30) | (arr > 65)] = np.nan
    return arr


def fetch_tmax_year(year: int, force: bool = False, timeout: int = 90) -> Path:
    """
    Download one official IMD annual maximum-temperature .GRD payload.

    Endpoint and POST field are the same pattern used by open-source IMD
    download clients:
        POST https://imdpune.gov.in/cmpg/Griddata/maxtemp.php
        body: maxtemp=<year>
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"IMD_TMAX_{year}.grd"

    if out.exists() and not force:
        return out

    with requests.Session() as session:
        response = session.post(
            IMD_TMAX_ENDPOINT,
            data={"maxtemp": int(year)},
            timeout=timeout,
            headers={"User-Agent": "HeatSense-AI/1.0 academic-project"},
        )
        response.raise_for_status()
        raw = response.content

    # Validate before saving.
    parse_tmax_binary(raw, year)
    out.write_bytes(raw)
    return out


def load_tmax_year(year: int, fetch_if_missing: bool = True) -> np.ndarray:
    path = RAW_DIR / f"IMD_TMAX_{year}.grd"
    if not path.exists():
        if not fetch_if_missing:
            raise FileNotFoundError(path)
        path = fetch_tmax_year(year)
    return parse_tmax_binary(path.read_bytes(), year)


def extract_point_year(
    year: int,
    lat: float,
    lon: float,
    fetch_if_missing: bool = True,
) -> pd.DataFrame:
    arr = load_tmax_year(year, fetch_if_missing=fetch_if_missing)
    grid_lat, grid_lon, i, j = nearest_grid(lat, lon)
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")

    df = pd.DataFrame({
        "Date": dates,
        "Max_Temperature": arr[:, i, j],
        "Grid_Latitude": grid_lat,
        "Grid_Longitude": grid_lon,
        "Source_Year": year,
    })
    return df.dropna(subset=["Max_Temperature"]).reset_index(drop=True)


def extract_point_range(
    start_year: int,
    end_year: int,
    lat: float,
    lon: float,
    fetch_if_missing: bool = True,
) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        frames.append(
            extract_point_year(
                year,
                lat,
                lon,
                fetch_if_missing=fetch_if_missing,
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("Date").reset_index(drop=True)


def load_uploaded_grd(uploaded_bytes: bytes, year: int, lat: float, lon: float) -> pd.DataFrame:
    arr = parse_tmax_binary(uploaded_bytes, year)
    grid_lat, grid_lon, i, j = nearest_grid(lat, lon)
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return pd.DataFrame({
        "Date": dates,
        "Max_Temperature": arr[:, i, j],
        "Grid_Latitude": grid_lat,
        "Grid_Longitude": grid_lon,
        "Source_Year": year,
    }).dropna(subset=["Max_Temperature"]).reset_index(drop=True)


def available_cached_years() -> list[int]:
    years = []
    for p in RAW_DIR.glob("IMD_TMAX_*.grd"):
        try:
            years.append(int(p.stem.split("_")[-1]))
        except ValueError:
            pass
    return sorted(set(years))
