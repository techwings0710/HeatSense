from __future__ import annotations

from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_config import (
    APP_NAME,
    APP_TAGLINE,
    CITY_PRESETS,
    IMD_ARCHIVE_PAGE,
    IMD_HOME,
)
from heatwave import attach_departure, climatology, imd_heatwave_status, risk_score
from imd_data import (
    available_cached_years,
    extract_point_range,
    fetch_tmax_year,
    grid_axes,
    load_tmax_year,
    nearest_grid,
)
from model import train_forecast
from signal_processing import butterworth_lowpass, dominant_period_days, fft_spectrum


st.set_page_config(
    page_title="HeatSense AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root {
    --bg: #08111f;
    --panel: #0f1c2e;
    --panel2: #14243a;
    --muted: #93a4b8;
    --text: #f5f7fb;
    --accent: #ff7a45;
    --accent2: #ffbe4f;
    --border: rgba(255,255,255,.08);
}
.stApp {
    background:
      radial-gradient(circle at 12% 8%, rgba(255,122,69,.15), transparent 25%),
      radial-gradient(circle at 82% 0%, rgba(255,190,79,.08), transparent 30%),
      #08111f;
    color: var(--text);
}
.block-container {max-width: 1450px; padding-top: 1.6rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1728 0%, #091321 100%);
    border-right: 1px solid var(--border);
}
.hero {
    padding: 28px 30px;
    border: 1px solid var(--border);
    border-radius: 22px;
    background:
      linear-gradient(120deg, rgba(255,122,69,.16), rgba(255,190,79,.03)),
      rgba(15,28,46,.92);
    box-shadow: 0 20px 60px rgba(0,0,0,.25);
    margin-bottom: 16px;
}
.hero-kicker {font-size: .78rem; letter-spacing: .16em; text-transform: uppercase; color: #ffb28f; font-weight: 700;}
.hero h1 {font-size: 2.35rem; margin: .25rem 0 .35rem; line-height: 1.05;}
.hero p {color: #aebdce; max-width: 850px; margin: 0;}
.source-pill {
    display: inline-block; margin-top: 13px; padding: 6px 10px; border-radius: 999px;
    border: 1px solid rgba(255,255,255,.09); color: #dce6f2; background: rgba(255,255,255,.04);
    font-size: .79rem;
}
.card {
    background: rgba(15,28,46,.88);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 20px;
}
.small-muted {color:#93a4b8; font-size:.83rem}
.alert-normal {border-left: 4px solid #5bd3a6;}
.alert-hot {border-left: 4px solid #ffbd5b;}
.alert-wave {border-left: 4px solid #ff7a45;}
.alert-severe {border-left: 4px solid #ff4f64;}
div[data-testid="stMetric"] {
    background: rgba(15,28,46,.9);
    border: 1px solid var(--border);
    padding: 14px 16px;
    border-radius: 16px;
}
div[data-testid="stMetricLabel"] {color:#93a4b8;}
hr {border-color: var(--border);}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {
    background: rgba(15,28,46,.75);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 16px;
}

.forecast-row {
    display:grid; grid-template-columns:repeat(7,minmax(110px,1fr)); gap:10px; margin:.4rem 0 1rem;
}
.forecast-day {
    background:linear-gradient(180deg,rgba(20,36,58,.98),rgba(11,24,41,.98));
    border:1px solid rgba(255,255,255,.08); border-radius:16px; padding:14px 12px; min-height:138px;
}
.forecast-day .dow {color:#93a4b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em}
.forecast-day .temp {font-size:1.55rem;font-weight:750;margin:.35rem 0}
.forecast-day .dep {color:#b7c5d5;font-size:.8rem}
.forecast-day .status {margin-top:.55rem;font-size:.78rem;font-weight:700}
.data-banner {
    display:flex;justify-content:space-between;gap:16px;align-items:center;
    background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.07);
    border-radius:14px;padding:11px 14px;margin:8px 0 14px;color:#b8c6d6;font-size:.83rem;
}
.nss-grid {display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:10px}
.nss-chip {background:rgba(15,28,46,.8);border:1px solid rgba(255,255,255,.08);border-radius:14px;padding:13px}
.nss-chip b {display:block;color:#f7f9fc;margin-bottom:3px}
.nss-chip span {color:#93a4b8;font-size:.8rem}
@media(max-width:1000px){.forecast-row{grid-template-columns:repeat(2,1fr)}.nss-grid{grid-template-columns:repeat(2,1fr)}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=3600)
def get_series(start_year: int, end_year: int, lat: float, lon: float):
    return extract_point_range(start_year, end_year, lat, lon, fetch_if_missing=True)


@st.cache_resource(show_spinner=False)
def get_model(df_json: str, model_name: str):
    df = pd.read_json(StringIO(df_json), orient="split")
    df["Date"] = pd.to_datetime(df["Date"])
    return train_forecast(df, horizon=7, model_name=model_name)


def status_class(status: str) -> str:
    if status == "Severe Heatwave":
        return "alert-severe"
    if status == "Heatwave":
        return "alert-wave"
    if status == "Hot":
        return "alert-hot"
    return "alert-normal"


st.markdown(f"""
<div class="hero">
  <div class="hero-kicker">NETWORKS • SIGNALS • SYSTEMS × AI</div>
  <h1>☀️ {APP_NAME}</h1>
  <p>{APP_TAGLINE}. Explore historical Tmax signals, frequency content,
  machine-learning forecasts and model-indicated heatwave risk from the nearest IMD 1° grid point.</p>
  <div class="source-pill">Official source: India Meteorological Department, Climate Research & Services, Pune</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Forecast controls")
    city = st.selectbox("Location", list(CITY_PRESETS.keys()), index=0)
    preset = CITY_PRESETS[city]
    lat = st.number_input("Latitude", value=float(preset["lat"]), format="%.4f")
    lon = st.number_input("Longitude", value=float(preset["lon"]), format="%.4f")
    terrain = st.selectbox(
        "IMD criterion type",
        ["coastal", "plains"],
        index=0 if preset["terrain"] == "coastal" else 1,
        help="Used only for the project heatwave-indication logic."
    )

    current_year = datetime.now().year
    start_year = st.number_input("Training start year", min_value=1951, max_value=2024, value=2010, step=1)
    end_year = st.number_input("Training end year", min_value=1951, max_value=2024, value=2024, step=1)

    model_name = st.selectbox("ML model", ["Random Forest", "Gradient Boosting"])

    st.markdown("---")
    grid_lat, grid_lon, _, _ = nearest_grid(lat, lon)
    st.caption(f"Nearest IMD grid: **{grid_lat:.1f}°N, {grid_lon:.1f}°E**")
    st.caption("Archive product: daily maximum temperature, 1° × 1° grid.")

    with st.expander("Data sync"):
        cached = available_cached_years()
        st.caption(
            "Cached years: " + (", ".join(map(str, cached[-8:])) if cached else "none")
        )
        sync_year = st.number_input("Download one IMD year", 1951, 2024, 2024, 1)
        if st.button("Sync from IMD", use_container_width=True):
            try:
                with st.spinner(f"Downloading IMD Tmax {sync_year}…"):
                    path = fetch_tmax_year(int(sync_year), force=True)
                st.success(f"Saved {path.name}")
                st.cache_data.clear()
            except Exception as exc:
                st.error(f"IMD download failed: {exc}")

try:
    if int(start_year) > int(end_year):
        st.error("Training start year must be earlier than or equal to the end year.")
        st.stop()

    with st.spinner("Loading official IMD gridded temperature archive…"):
        df = get_series(int(start_year), int(end_year), float(lat), float(lon))

    if len(df) < 150:
        st.error("Not enough valid IMD observations were found for this grid/year range.")
        st.stop()

except Exception as exc:
    st.error("Could not load IMD archive data.")
    st.code(str(exc))
    st.info(
        "The app is designed to download the annual IMD Tmax binary files directly. "
        "If the IMD server is temporarily unavailable, use the sidebar Data Sync later, "
        "or place downloaded files in data/raw as IMD_TMAX_YYYY.grd."
    )
    st.stop()

df["Date"] = pd.to_datetime(df["Date"])
latest = df.iloc[-1]
clim = climatology(df)

with st.spinner("Training forecast model…"):
    model_result = get_model(df.to_json(orient="split", date_format="iso"), model_name)

forecast = attach_departure(model_result.forecast, clim)
statuses = forecast.apply(
    lambda r: imd_heatwave_status(r["Predicted_Tmax"], r["Departure"], terrain),
    axis=1,
)
forecast["Status"] = [s[0] for s in statuses]
forecast["Reason"] = [s[1] for s in statuses]
forecast["Risk"] = [
    risk_score(t, d, terrain)
    for t, d in zip(forecast["Predicted_Tmax"], forecast["Departure"])
]

tomorrow = forecast.iloc[0]
status = tomorrow["Status"]
status_reason = tomorrow["Reason"]

st.markdown(
    f"""
    <div class="data-banner">
      <span><b>IMD observational archive:</b> {int(start_year)}–{int(end_year)}</span>
      <span>Latest loaded observation: <b>{latest['Date']:%d %b %Y}</b></span>
      <span>Forecasts below are <b>project AI outputs</b>, not official IMD forecasts.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Latest IMD Tmax", f"{latest['Max_Temperature']:.1f} °C")
m1.caption(f"Observed {latest['Date']:%d %b %Y}")
m2.metric("Day +1 forecast", f"{tomorrow['Predicted_Tmax']:.1f} °C")
m3.metric("Departure from normal", f"{tomorrow['Departure']:+.1f} °C")
m4.metric("Heat risk", f"{int(tomorrow['Risk'])}/100")
m5.metric("Model MAE", f"{model_result.metrics['MAE']:.2f} °C")

st.markdown(
    f"""
    <div class="card {status_class(status)}" style="margin-top:12px">
      <div class="small-muted">DAY +1 MODEL INDICATION</div>
      <div style="font-size:1.45rem;font-weight:750;margin:.18rem 0">{status}</div>
      <div style="color:#b9c7d8">{status_reason}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

overview, forecast_tab, signal_tab, map_tab, model_tab = st.tabs([
    "Overview", "7-Day Forecast", "Signal Lab", "India Heatmap", "Model & Data"
])

with overview:
    c1, c2 = st.columns([1.65, 1])
    with c1:
        recent = df.tail(180).copy()
        recent["Filtered"] = butterworth_lowpass(recent["Max_Temperature"].to_numpy(), 0.10)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recent["Date"], y=recent["Max_Temperature"],
            name="IMD Tmax", mode="lines",
            line=dict(width=1.5, color="#7ea6d8")
        ))
        fig.add_trace(go.Scatter(
            x=recent["Date"], y=recent["Filtered"],
            name="Low-pass trend", mode="lines",
            line=dict(width=3, color="#ff8a5b")
        ))
        fig.update_layout(
            title=f"{city}: last 180 days at nearest IMD grid",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=430,
            margin=dict(l=20,r=20,t=55,b=20),
            legend=dict(orientation="h", y=1.08),
            yaxis_title="Maximum temperature (°C)",
            xaxis_title=None,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=int(tomorrow["Risk"]),
            number={"suffix": "/100"},
            title={"text": "Day +1 heat risk"},
            gauge={
                "axis": {"range": [0,100]},
                "bar": {"color": "#ff7a45"},
                "bgcolor": "#14243a",
                "steps": [
                    {"range":[0,35],"color":"#173d39"},
                    {"range":[35,60],"color":"#5d4a20"},
                    {"range":[60,80],"color":"#663727"},
                    {"range":[80,100],"color":"#5b2433"},
                ],
            }
        ))
        gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=25,r=25,t=50,b=20),
        )
        st.plotly_chart(gauge, use_container_width=True)

        st.markdown(
            f"""
            <div class="card">
              <div class="small-muted">SELECTED GRID</div>
              <div style="font-size:1.15rem;font-weight:700">{grid_lat:.1f}°N, {grid_lon:.1f}°E</div>
              <div class="small-muted" style="margin-top:8px">Training observations</div>
              <div style="font-size:1.15rem;font-weight:700">{len(df):,} daily values</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with forecast_tab:
    display_fc = forecast.copy()
    display_fc["Date_Label"] = display_fc["Date"].dt.strftime("%a, %d %b")

    cards = []
    for _, r in display_fc.iterrows():
        status_color = (
            "#ff4f64" if r["Status"] == "Severe Heatwave"
            else "#ff7a45" if r["Status"] == "Heatwave"
            else "#ffbd5b" if r["Status"] == "Hot"
            else "#62d6ae"
        )
        cards.append(
            f"""
            <div class="forecast-day">
              <div class="dow">{r['Date']:%a}</div>
              <div style="font-size:.82rem;color:#c7d1dc">{r['Date']:%d %b}</div>
              <div class="temp">{r['Predicted_Tmax']:.1f}°</div>
              <div class="dep">{r['Departure']:+.1f}° vs normal</div>
              <div class="status" style="color:{status_color}">{r['Status']}</div>
            </div>
            """
        )
    st.markdown('<div class="forecast-row">' + "".join(cards) + '</div>', unsafe_allow_html=True)

    band = 1.645 * model_result.metrics["RMSE"]
    display_fc["Lower_90"] = display_fc["Predicted_Tmax"] - band
    display_fc["Upper_90"] = display_fc["Predicted_Tmax"] + band

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(display_fc["Date_Label"]) + list(display_fc["Date_Label"])[::-1],
        y=list(display_fc["Upper_90"]) + list(display_fc["Lower_90"])[::-1],
        fill="toself",
        fillcolor="rgba(255,122,69,.12)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="Approx. 90% uncertainty",
    ))
    fig.add_trace(go.Bar(
        x=display_fc["Date_Label"],
        y=display_fc["Predicted_Tmax"],
        name="Predicted Tmax",
        marker_color=[
            "#ff4f64" if s == "Severe Heatwave"
            else "#ff7a45" if s == "Heatwave"
            else "#ffbd5b" if s == "Hot"
            else "#63b4ff"
            for s in display_fc["Status"]
        ]
    ))
    fig.add_trace(go.Scatter(
        x=display_fc["Date_Label"],
        y=display_fc["Normal_Tmax"],
        name="Climatological normal",
        mode="lines+markers",
        line=dict(color="#95a8bd", width=2, dash="dot"),
    ))
    fig.update_layout(
        title="Seven-day recursive AI forecast",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=460,
        yaxis_title="Temperature (°C)",
        xaxis_title=None,
        margin=dict(l=20,r=20,t=55,b=20),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, use_container_width=True)

    fc_table = display_fc[[
        "Date", "Predicted_Tmax", "Lower_90", "Upper_90",
        "Normal_Tmax", "Departure", "Risk", "Status"
    ]].copy()
    fc_table.columns = [
        "Date", "Predicted Tmax (°C)", "90% Low", "90% High",
        "Normal Tmax (°C)", "Departure (°C)", "Risk / 100", "Model indication"
    ]
    st.dataframe(
        fc_table.style.format({
            "Predicted Tmax (°C)": "{:.1f}",
            "90% Low": "{:.1f}",
            "90% High": "{:.1f}",
            "Normal Tmax (°C)": "{:.1f}",
            "Departure (°C)": "{:+.1f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Forecasts are model outputs derived from historical IMD observations, not official IMD operational forecasts. "
        "The uncertainty band is an approximate back-test-error band (±1.645 × RMSE), not a calibrated meteorological confidence interval."
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download 7-day forecast CSV",
            data=fc_table.to_csv(index=False).encode("utf-8"),
            file_name=f"heatsense_{city.lower()}_7day_forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        export_history = df[["Date", "Max_Temperature", "Grid_Latitude", "Grid_Longitude"]].copy()
        st.download_button(
            "⬇️ Download selected IMD time series",
            data=export_history.to_csv(index=False).encode("utf-8"),
            file_name=f"imd_tmax_{city.lower()}_{int(start_year)}_{int(end_year)}.csv",
            mime="text/csv",
            use_container_width=True,
        )

with signal_tab:
    sig = df.tail(min(730, len(df))).copy()
    filtered = butterworth_lowpass(sig["Max_Temperature"].to_numpy(), 0.10)
    freq, mag = fft_spectrum(filtered)
    period = dominant_period_days(filtered)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sig["Date"], y=sig["Max_Temperature"],
            mode="lines", name="Original IMD signal",
            line=dict(color="#7898bd", width=1.2)
        ))
        fig.add_trace(go.Scatter(
            x=sig["Date"], y=filtered,
            mode="lines", name="Butterworth LPF",
            line=dict(color="#ff8a5b", width=2.5)
        ))
        fig.update_layout(
            title="Time-domain signal & low-pass output",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            margin=dict(l=20,r=20,t=55,b=20),
            yaxis_title="Tmax (°C)",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=freq, y=mag, mode="lines",
            line=dict(color="#ffc46b", width=2)
        ))
        fig.update_layout(
            title="FFT magnitude spectrum",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            margin=dict(l=20,r=20,t=55,b=20),
            xaxis_title="Frequency (cycles/day)",
            yaxis_title="Magnitude",
        )
        st.plotly_chart(fig, use_container_width=True)

    if period:
        st.info(
            f"Strongest non-zero spectral component in this analysis window: approximately **{period:.1f} days**. "
            "This is a signal-analysis result, not a forecast by itself."
        )

    st.markdown("""
    **Why this is a Networks, Signals & Systems project**

    <div class="nss-grid">
      <div class="nss-chip"><b>Discrete-time signal</b><span>One IMD Tmax sample per day becomes x[n].</span></div>
      <div class="nss-chip"><b>Low-pass system</b><span>Butterworth filtering suppresses rapid fluctuations and exposes the slower thermal trend.</span></div>
      <div class="nss-chip"><b>Frequency domain</b><span>FFT converts the temperature signal from time domain to spectral components.</span></div>
      <div class="nss-chip"><b>AI after signal processing</b><span>Lagged and filtered signal features feed the machine-learning forecasting stage.</span></div>
    </div>
    """, unsafe_allow_html=True)

with map_tab:
    latest_year = int(end_year)
    try:
        arr = load_tmax_year(latest_year, fetch_if_missing=True)
        valid_day_indices = np.where(np.isfinite(arr).any(axis=(1,2)))[0]
        if len(valid_day_indices) == 0:
            raise ValueError("No valid days in the selected year.")
        day_idx = int(valid_day_indices[-1])
        date = pd.Timestamp(f"{latest_year}-01-01") + pd.Timedelta(days=day_idx)
        grid = arr[day_idx]
        lats, lons = grid_axes()

        rows = []
        for i, la in enumerate(lats):
            for j, lo in enumerate(lons):
                val = grid[i,j]
                if np.isfinite(val):
                    rows.append({"lat": la, "lon": lo, "Tmax": float(val)})
        map_df = pd.DataFrame(rows)

        fig = px.scatter_geo(
            map_df,
            lat="lat",
            lon="lon",
            color="Tmax",
            size=np.clip(map_df["Tmax"] - map_df["Tmax"].min() + 1, 2, 16),
            color_continuous_scale=["#2d6cdf","#f6d365","#ff7a45","#d52247"],
            scope="asia",
            projection="natural earth",
            hover_data={"lat":":.1f","lon":":.1f","Tmax":":.1f"},
            title=f"India heat field • IMD 1° grid • {date:%d %b %Y}",
        )
        fig.update_traces(marker=dict(line=dict(width=0.25, color="rgba(255,255,255,.28)"), opacity=0.9))
        fig.update_geos(
            lataxis_range=[5, 39],
            lonaxis_range=[66, 99],
            showcountries=True,
            showcoastlines=True,
            bgcolor="rgba(0,0,0,0)",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=620,
            margin=dict(l=0,r=0,t=55,b=0),
            coloraxis_colorbar_title="°C",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Points represent valid 1° × 1° IMD grid cells, not weather stations.")
    except Exception as exc:
        st.warning(f"Heatmap could not be generated: {exc}")

with model_tab:
    a, b, c = st.columns(3)
    a.metric("MAE", f"{model_result.metrics['MAE']:.2f} °C")
    b.metric("RMSE", f"{model_result.metrics['RMSE']:.2f} °C")
    c.metric("R²", f"{model_result.metrics['R2']:.3f}")

    test = model_result.test_frame.tail(365)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=test["Date"], y=test["Max_Temperature"],
        name="Observed", mode="lines",
        line=dict(color="#8bb9ea", width=1.8)
    ))
    fig.add_trace(go.Scatter(
        x=test["Date"], y=test["Predicted"],
        name="Model", mode="lines",
        line=dict(color="#ff8a5b", width=1.8)
    ))
    fig.update_layout(
        title="Back-test: observed vs predicted Tmax",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=430,
        margin=dict(l=20,r=20,t=55,b=20),
        yaxis_title="Tmax (°C)",
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, use_container_width=True)

    if model_result.feature_importance is not None:
        imp = model_result.feature_importance.sort_values("Importance")
        fig = px.bar(
            imp,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature importance",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
            margin=dict(l=20,r=20,t=55,b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Data provenance")
    st.markdown(
        f"""
        - **Primary observations:** India Meteorological Department, Climate Research & Services, Pune.
        - **Product:** daily gridded maximum temperature, **1° × 1°**, 31 × 31 grid.
        - **Archive page:** `{IMD_ARCHIVE_PAGE}`
        - **Grid:** 7.5°N–37.5°N and 67.5°E–97.5°E.
        - **Temperature unit:** °C.
        - **Archive freshness in this project:** the downloaded observational dataset currently runs through **31 Dec 2024**.
        - The selected city is represented by the **nearest grid cell**, not a station reading.
        """
    )

    st.markdown("#### Interpretation")
    st.warning(
        "Heatwave labels shown here are academic/model indications. Official IMD heatwave declaration "
        "also depends on operational observations, spatial coverage and persistence criteria. "
        "Do not use this site for public-safety decisions."
    )

st.markdown("---")
st.caption(
    "HeatSense AI • Academic NSS project • IMD observational archive + signal processing + machine learning"
)
