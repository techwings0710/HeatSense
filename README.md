# HeatSense AI — IMD Edition

A polished Streamlit heatwave-intelligence website for a **Networks, Signals and Systems** academic project.

It uses the **India Meteorological Department (IMD), Climate Research & Services, Pune** annual gridded maximum-temperature archive as its primary observation source.

## What the website does

- Downloads official IMD daily maximum-temperature annual binary files.
- Parses the documented **31 × 31, 1° × 1°** temperature grid.
- Extracts the grid cell nearest to a selected Indian city/coordinate.
- Treats temperature as a discrete-time signal.
- Applies a Butterworth low-pass filter.
- Performs FFT / frequency-domain analysis.
- Trains a lightweight machine-learning model.
- Back-tests the model on held-out chronological data.
- Produces a **7-day recursive Tmax forecast**.
- Computes departure from a smoothed historical daily normal.
- Applies published IMD heatwave temperature thresholds as an **academic model-indication layer**.
- Shows an India-wide gridded-temperature map for the latest valid archive day.

## Important distinction

This is **not an official IMD forecast or warning service**.

The observational data are sourced from the IMD archive, but the AI forecast is produced by this project. Official heatwave declarations can involve operational observations, persistence and spatial rules in addition to the temperature thresholds used here.

## Official IMD source

Main portal:

https://imdpune.gov.in/lrfindex.php

Maximum temperature archive:

https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html

The IMD archive documents:

- Daily maximum temperature
- 1.0° × 1.0° resolution
- 31 × 31 grid
- Latitude 7.5°N to 37.5°N
- Longitude 67.5°E to 97.5°E
- Celsius
- 365/366 records per annual file

The downloader posts the chosen year to:

```text
https://imdpune.gov.in/cmpg/Griddata/maxtemp.php
```

with form field:

```text
maxtemp=<YEAR>
```

## Install

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

Then:

```bash
pip install -r requirements.txt
```

## Download IMD archive years

For a strong final model, download several years. Example:

```bash
python scripts/fetch_imd.py --start 2010 --end 2024
```

The files will be cached in:

```text
data/raw/
```

You can also just run the website. Missing years are fetched when they are needed.

## Run the website

```bash
streamlit run app.py
```

## Export one location as CSV

Example for Mumbai:

```bash
python scripts/export_location_csv.py \
  --lat 19.0760 \
  --lon 72.8777 \
  --start 2010 \
  --end 2024 \
  --out data/processed/mumbai_tmax.csv
```

## Website pages

### Overview
Current/latest archive observation, Day+1 AI prediction, departure from normal, heat-risk score, low-pass temperature trend.

### 7-Day Forecast
Seven predicted daily maximum temperatures with climatological normal and model-indicated heatwave status.

### Signal Lab
Original discrete signal, Butterworth low-pass output, FFT magnitude spectrum and dominant periodicity.

### India Heatmap
Latest valid IMD annual-grid day plotted across all valid 1° grid points.

### Model & Data
Back-test metrics, observed-vs-predicted graph, feature importance and data provenance.

## NSS concepts

The project explicitly demonstrates:

- discrete-time representation
- sampling
- filtering
- low-pass systems
- Fourier Transform / FFT
- time-domain vs frequency-domain analysis
- system input/output interpretation
- signal-derived feature extraction

## ML features

- lag 1, 2, 3, 7 days
- 3-, 7-, and 14-day rolling means
- one-day rate of change
- recent 7-day range
- sine/cosine annual seasonality

## Published heatwave threshold logic used

For plains, the project checks the published IMD criteria including:

- heatwave consideration when Tmax is at least 40°C
- departure from normal of 4.5°C to 6.4°C for heatwave
- departure ≥ 6.5°C for severe heatwave
- actual Tmax ≥45°C for heatwave
- actual Tmax ≥47°C for severe heatwave

For coastal grids, the project uses the coastal condition of Tmax ≥37°C with departure ≥4.5°C.

These are presented as **model indications**, not official warnings.

## Project structure

```text
HeatSense-IMD/
├── app.py
├── app_config.py
├── imd_data.py
├── signal_processing.py
├── model.py
├── heatwave.py
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── scripts/
│   ├── fetch_imd.py
│   └── export_location_csv.py
├── tests/
│   └── test_core.py
└── .streamlit/
    └── config.toml
```

## Suggested project title

**HeatSense AI: Signal Processing and Machine-Learning Based Heatwave Early Warning Using IMD Gridded Temperature Data**
