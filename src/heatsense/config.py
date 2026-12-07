"""Load and validate a single-point IMD Tmax study configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .imd import nearest_grid


@dataclass(frozen=True)
class StudyConfig:
    raw_dir: Path
    start_year: int
    end_year: int
    latitude: float
    longitude: float


def load_config(path: Path) -> StudyConfig:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    expected = {"raw_dir", "start_year", "end_year", "latitude", "longitude"}
    if data.keys() != expected:
        missing = ", ".join(sorted(expected - data.keys())) or "none"
        unknown = ", ".join(sorted(data.keys() - expected)) or "none"
        raise ValueError(f"Invalid config fields (missing: {missing}; unknown: {unknown}).")

    raw_dir = data["raw_dir"]
    if not isinstance(raw_dir, str) or not raw_dir.strip():
        raise ValueError("raw_dir must be a non-empty path.")
    start_year, end_year = data["start_year"], data["end_year"]
    if type(start_year) is not int or type(end_year) is not int:
        raise ValueError("start_year and end_year must be integers.")
    if not 1 <= start_year <= end_year <= 9999:
        raise ValueError("Years must be in chronological order within 1 to 9999.")

    lat, lon = data["latitude"], data["longitude"]
    if type(lat) not in (int, float) or type(lon) not in (int, float):
        raise ValueError("latitude and longitude must be numeric.")
    nearest_grid(lat, lon)
    return StudyConfig(
        (path.resolve().parent / raw_dir).resolve(), start_year, end_year, float(lat), float(lon),
    )
