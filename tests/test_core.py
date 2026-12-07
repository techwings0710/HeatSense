import calendar

import numpy as np
import pandas as pd

from heatsense.heatwave import attach_departure, climatology, imd_heatwave_status
from heatsense.imd import nearest_grid, parse_tmax_binary
from heatsense.model import train_forecast
from heatsense.signal_processing import butterworth_lowpass, fft_spectrum


def fake_binary(year: int):
    nday = 366 if calendar.isleap(year) else 365
    t = np.arange(nday)
    base = 33 + 5 * np.sin(2*np.pi*t/365.25)
    arr = np.repeat(base[:,None,None], 31, axis=1)
    arr = np.repeat(arr, 31, axis=2).astype("<f4")
    return arr.tobytes()


def test_imd_binary_parser():
    arr = parse_tmax_binary(fake_binary(2024), 2024)
    assert arr.shape == (366,31,31)
    assert np.isfinite(arr).all()


def test_nearest_grid():
    la, lo, i, j = nearest_grid(19.076,72.878)
    assert la == 19.5
    assert lo == 72.5
    assert 0 <= i < 31 and 0 <= j < 31


def test_pipeline():
    dates = pd.date_range("2018-01-01","2024-12-31",freq="D")
    x = (
        32
        + 5*np.sin(2*np.pi*np.arange(len(dates))/365.25)
        + 0.7*np.sin(2*np.pi*np.arange(len(dates))/20)
    )
    df = pd.DataFrame({"Date":dates,"Max_Temperature":x})

    filtered = butterworth_lowpass(x)
    f,m = fft_spectrum(filtered)
    assert len(f) == len(m) and len(f) > 0

    result = train_forecast(df, horizon=7, model_name="Random Forest")
    assert len(result.forecast) == 7
    assert result.metrics["MAE"] >= 0

    clim = climatology(df)
    fc = attach_departure(result.forecast, clim)
    assert "Departure" in fc.columns


def test_heatwave_logic():
    assert imd_heatwave_status(46, 2, "plains")[0] == "Heatwave"
    assert imd_heatwave_status(48, 2, "plains")[0] == "Severe Heatwave"
    assert imd_heatwave_status(38, 5, "coastal")[0] == "Heatwave"
