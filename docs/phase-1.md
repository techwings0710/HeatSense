# Phase 1 reproduction log

The starting revision was `d3f9c1b2ef876b0ca920e346baf5d84bd943e6c4`
on `main`, with a clean working tree. The original `python -m pytest -q` run passed
all 4 tests before the migration. Phase 1 work is on `research-v2`.

## Environment and verification

| Component | Version |
| --- | --- |
| Python and platform | 3.13.5, macOS arm64 |
| NumPy | 2.5.4 |
| pandas | 3.0.6 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| pytest | 9.1.1 |
| Original app dependencies | requests 2.34.2, Streamlit 1.65.0, Plotly 7.1.0 |
| Research build backend | setuptools 84.0.0 |

The package index was unreachable from the verification environment. The clean
virtual environment used build isolation and local wheels to install `.[dev]`.
The installed entry point and `python -m heatsense` both served help, `pip check`
passed, and the research environment had neither Streamlit nor Plotly. The migrated
suite passed all 17 tests. The wheel contained only the research package and its
metadata. All 15 checked-in GRDs parsed successfully, covering 5,479 source days.
GitHub Actions is configured for Python 3.11 and 3.13.
The hosted workflow has yet to run.

## Two-city smoke test using archived IMD data

Run the Mumbai commands from the [repository README](../README.md).
For Delhi, make a copy of `configs/mumbai-2024.toml` in the same directory, set
`latitude = 28.6139` and `longitude = 77.2090`, and pass that file to both commands
with distinct output paths.

Both runs used the checked-in `data/raw/IMD_TMAX_2024.grd` with SHA-256
`de50b8732a3e0fd7dea29a9c5604ca78b5c02e78b8164fb20ad2f6e00ed4c017`.
Each cell had 366 valid days. The model used its original chronological split and
one-day-ahead inputs built from observations available through the previous day.
The holdout contains 71 target days per cell, from 22 October to 31 December 2024.

| City | Selected IMD cell (°N, °E) | Holdout MAE (°C) | Holdout RMSE (°C) | Holdout R² |
| --- | --- | ---: | ---: | ---: |
| Mumbai | 19.5, 72.5 | 0.650942 | 0.802784 | 0.826027 |
| Delhi | 28.5, 77.5 | 2.177131 | 2.523350 | 0.750803 |

For each city, the CLI matched the original `extract_point_range` and
`train_forecast` run on daily dates and temperatures. All three scores and all
seven recursive predictions matched within an absolute tolerance of `1e-12`.
For the original comparison, call `imd_data.extract_point_range(2024, 2024, lat, lon,
fetch_if_missing=False)` and pass its frame to `model.train_forecast` in the legacy
environment.

The recursive forecast was issued on 31 December 2024, using the original fit
from 15 January through 21 October 2024 and the observed history through the
issue day. It produced predictions for 1–7 January 2025. The reported scores
measure the retrospective one-day holdout. Recursive forecast skill remains
unmeasured.

## Limits and Phase 2

The CLI reads local IMD Tmax only. Annual file checksums and size checks describe
local inputs. Provider coverage, product terms, and observation windows for other
sources still need verification. The daily export retains missing observations.
The baseline requires complete daily observations and fails on gaps. Centered
and zero-phase legacy signal routines are available for offline analysis. The
baseline uses raw-temperature lag features and annual seasonality.

Phase 2 starts with verification of IMD Tmin and rainfall, ERA5, and station
air-quality formats and coverage. Its deliverables include a normalized daily
schema, observation windows and coverage masks, aligned outputs, data cards, and
manifests. Causal signal features and rolling multi-horizon experiments belong
to later phases.
