from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def moving_average(signal, window: int = 7) -> np.ndarray:
    s = pd.Series(np.asarray(signal, dtype=float))
    return s.rolling(window, center=True, min_periods=1).mean().to_numpy()


def butterworth_lowpass(
    signal,
    cutoff_cycles_per_day: float = 0.10,
    order: int = 3,
    sampling_frequency: float = 1.0,
) -> np.ndarray:
    x = np.asarray(signal, dtype=float)
    if len(x) < 20:
        return x.copy()

    nyquist = sampling_frequency / 2
    cutoff = min(max(cutoff_cycles_per_day, 0.001), nyquist * 0.95)
    b, a = butter(order, cutoff / nyquist, btype="low")
    return filtfilt(b, a, x)


def fft_spectrum(signal, sampling_interval_days: float = 1.0):
    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return np.array([]), np.array([])
    centered = x - x.mean()
    spectrum = np.fft.rfft(centered)
    freq = np.fft.rfftfreq(len(centered), d=sampling_interval_days)
    mag = np.abs(spectrum) / len(centered)
    mask = freq > 0
    return freq[mask], mag[mask]


def dominant_period_days(signal):
    freq, mag = fft_spectrum(signal)
    if len(freq) == 0 or len(mag) == 0:
        return None
    idx = int(np.argmax(mag))
    if freq[idx] <= 0:
        return None
    return float(1 / freq[idx])
