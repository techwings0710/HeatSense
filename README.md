# HeatSense

HeatSense is a Python command-line package for retrospective research with daily maximum
temperature from the India Meteorological Department (IMD). Phase 1 extracts a point series
from local GRD files and reproduces the prototype's Random Forest benchmark.

## Install and test

From the repository root with Python 3.11 or later:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
heatsense --help
python -m pytest -q
```

The tests use the checked-in IMD files and run offline. The optional `dev` extra installs pytest.
The legacy Streamlit app remains in the repository and its original instructions are available
with `git show main:README.md`.

## Run the 2024 Mumbai example

```sh
heatsense preprocess --config configs/mumbai-2024.toml --out outputs/mumbai-2024.csv
heatsense forecast --config configs/mumbai-2024.toml --out outputs/mumbai-2024.json
```

Both commands read local annual files named `IMD_TMAX_YYYY.grd`. The TOML file specifies
`raw_dir`, the inclusive `start_year` and `end_year`, and the requested `latitude` and `longitude`.
Relative `raw_dir` paths are resolved from the config file. Relative output paths are resolved
from the working directory. Each run requires a new output filename outside the raw directory.
The commands return a nonzero exit status for invalid configuration, missing files, invalid
file sizes, or an unsupported forecast input.

`preprocess` selects the nearest IMD grid cell and exports a CSV with one row per source
calendar date, including leap days. Each row includes Tmax in degrees Celsius, the selected
grid coordinates, the source product and year, the original filename, its SHA-256 checksum,
and a quality flag. A `missing` flag accompanies a blank temperature. The calendar dates
are the days supplied by IMD and carry no assigned aggregation timezone in Phase 1.

`forecast` requires a complete daily series and writes the one-day-ahead holdout scores and a
separate recursive temperature forecast. The recursive forecast defaults to seven days and
includes the issue date, target dates, and leads. Pass `--horizon DAYS` to change its length.
The model fit uses the legacy training segment. Retrospective signal diagnostics and legacy
heatwave helpers are available as Python modules.

See [the Phase 1 reproduction log](docs/phase-1.md) for measured results and protocol limits.
