"""Legacy chronological Tmax benchmark and recursive forecast."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_7",
    "roll_3", "roll_7", "roll_14",
    "rate_1", "range_7",
    "doy_sin", "doy_cos",
]


@dataclass
class ForecastResult:
    model: RandomForestRegressor | HistGradientBoostingRegressor
    model_name: str
    metrics: dict[str, float]
    test_frame: pd.DataFrame
    forecast: pd.DataFrame
    feature_importance: pd.DataFrame | None


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df[["Date", "Max_Temperature"]].sort_values("Date").copy()
    if not pd.api.types.is_datetime64_any_dtype(data["Date"]):
        raise ValueError("Date must be a datetime column containing source calendar dates.")
    dates = pd.DatetimeIndex(data["Date"])
    if (
        dates.tz is not None
        or dates.hasnans
        or not dates.equals(dates.normalize())
        or not (dates[1:] - dates[:-1] == pd.Timedelta(days=1)).all()
    ):
        raise ValueError("The legacy baseline requires unique, consecutive daily dates.")
    if not np.isfinite(data["Max_Temperature"].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("The legacy baseline requires a complete daily Tmax series with finite values.")

    s = data["Max_Temperature"]

    for lag in (1, 2, 3, 7):
        data[f"lag_{lag}"] = s.shift(lag)

    data["roll_3"] = s.shift(1).rolling(3).mean()
    data["roll_7"] = s.shift(1).rolling(7).mean()
    data["roll_14"] = s.shift(1).rolling(14).mean()
    data["rate_1"] = s.shift(1) - s.shift(2)
    data["range_7"] = (
        s.shift(1).rolling(7).max() - s.shift(1).rolling(7).min()
    )

    doy = data["Date"].dt.dayofyear
    data["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    data["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    return data.dropna().reset_index(drop=True)


def _row_for_next(history: pd.DataFrame, next_date: pd.Timestamp) -> pd.DataFrame:
    s = history["Max_Temperature"].astype(float).reset_index(drop=True)
    doy = next_date.dayofyear
    row = {
        "lag_1": s.iloc[-1],
        "lag_2": s.iloc[-2],
        "lag_3": s.iloc[-3],
        "lag_7": s.iloc[-7],
        "roll_3": s.iloc[-3:].mean(),
        "roll_7": s.iloc[-7:].mean(),
        "roll_14": s.iloc[-14:].mean(),
        "rate_1": s.iloc[-1] - s.iloc[-2],
        "range_7": s.iloc[-7:].max() - s.iloc[-7:].min(),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }
    return pd.DataFrame([row], columns=FEATURES)


def train_forecast(
    df: pd.DataFrame,
    horizon: int = 7,
    model_name: str = "Random Forest",
) -> ForecastResult:
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one day.")
    if model_name not in ("Random Forest", "Gradient Boosting"):
        raise ValueError(f"Unknown legacy model: {model_name!r}.")
    feat = make_features(df)
    if len(feat) < 120:
        raise ValueError("At least about 4 months of valid daily data is required.")

    split = max(int(len(feat) * 0.8), len(feat) - 365)
    split = min(split, len(feat) - 30)

    train = feat.iloc[:split]
    test = feat.iloc[split:]

    if model_name == "Gradient Boosting":
        model = HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=25,
            l2_regularization=0.2,
            random_state=42,
        )
    else:
        model_name = "Random Forest"
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

    model.fit(train[FEATURES], train["Max_Temperature"])
    pred = model.predict(test[FEATURES])

    metrics = {
        "MAE": float(mean_absolute_error(test["Max_Temperature"], pred)),
        "RMSE": float(np.sqrt(mean_squared_error(test["Max_Temperature"], pred))),
        "R2": float(r2_score(test["Max_Temperature"], pred)),
    }

    test_frame = test[["Date", "Max_Temperature"]].copy()
    test_frame["Predicted"] = pred

    history = df[["Date", "Max_Temperature"]].sort_values("Date").copy()
    rows = []
    for _ in range(horizon):
        next_date = history["Date"].iloc[-1] + pd.Timedelta(days=1)
        x_next = _row_for_next(history, next_date)
        y_next = float(model.predict(x_next)[0])
        rows.append({"Date": next_date, "Predicted_Tmax": y_next})
        history = pd.concat([
            history,
            pd.DataFrame([{"Date": next_date, "Max_Temperature": y_next}])
        ], ignore_index=True)

    importance = None
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)

    return ForecastResult(
        model=model,
        model_name=model_name,
        metrics=metrics,
        test_frame=test_frame,
        forecast=pd.DataFrame(rows),
        feature_importance=importance,
    )
