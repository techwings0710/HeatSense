"""Legacy heatwave demonstration helpers retained for reproduction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def climatology(df: pd.DataFrame, base_start: int | None = None, base_end: int | None = None) -> pd.DataFrame:
    """Smooth daily normals for legacy analysis using the supplied reference observations."""
    data = df[["Date", "Max_Temperature"]].dropna().copy()
    if base_start is not None:
        data = data[data["Date"].dt.year >= base_start]
    if base_end is not None:
        data = data[data["Date"].dt.year <= base_end]

    data["DOY"] = data["Date"].dt.dayofyear
    daily = data.groupby("DOY")["Max_Temperature"].mean()

    # Smooth the climatological daily normal with a centered 15-day window.
    full = pd.Series(index=np.arange(1, 367), dtype=float)
    full.loc[daily.index] = daily.values
    full = full.interpolate(limit_direction="both")
    smooth = full.rolling(15, center=True, min_periods=5).mean()
    smooth = smooth.interpolate(limit_direction="both")

    return pd.DataFrame({"DOY": smooth.index, "Normal_Tmax": smooth.values})


def attach_departure(forecast: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    out = forecast.copy()
    out["DOY"] = out["Date"].dt.dayofyear
    out = out.merge(clim, on="DOY", how="left")
    out["Departure"] = out["Predicted_Tmax"] - out["Normal_Tmax"]
    return out


def imd_heatwave_status(
    tmax: float,
    departure: float | None,
    terrain: str = "plains",
) -> tuple[str, str]:
    """
    Academic implementation of the published IMD heat-wave temperature criteria.

    Operational declaration involves spatial/persistence rules and official
    observations; this project therefore reports "model indication" rather
    than an official IMD warning.
    """
    tmax = float(tmax)
    dep = None if departure is None or not np.isfinite(departure) else float(departure)

    if terrain == "coastal":
        if dep is not None and tmax >= 37 and dep >= 4.5:
            if dep >= 6.5:
                return "Severe Heatwave", "Model indicates severe heat anomaly at a coastal grid."
            return "Heatwave", "Model indicates heatwave-level departure at a coastal grid."
        return "No Heatwave", "Forecast does not meet the coastal model-indication threshold."

    # plains
    if tmax >= 47:
        return "Severe Heatwave", "Forecast reaches the IMD severe-heatwave actual-temperature threshold."
    if tmax >= 45:
        return "Heatwave", "Forecast reaches the IMD heatwave actual-temperature threshold."

    if tmax >= 40 and dep is not None:
        if dep >= 6.5:
            return "Severe Heatwave", "Forecast is ≥40°C with a severe positive departure from normal."
        if dep >= 4.5:
            return "Heatwave", "Forecast is ≥40°C with a heatwave-level positive departure from normal."

    if tmax >= 40:
        return "Hot", "Forecast is ≥40°C but the departure criterion is not met."

    return "No Heatwave", "Forecast does not meet the plains model-indication threshold."


def risk_score(tmax: float, departure: float | None, terrain: str = "plains") -> int:
    dep = 0 if departure is None or not np.isfinite(departure) else departure
    if terrain == "coastal":
        score = 15 + max(0, tmax - 30) * 5 + max(0, dep) * 6
    else:
        score = 10 + max(0, tmax - 34) * 6 + max(0, dep) * 5
    return int(np.clip(round(score), 0, 100))
