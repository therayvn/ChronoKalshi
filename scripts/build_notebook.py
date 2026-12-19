"""Generate the editable research notebook from its source cells."""

from pathlib import Path
import sys
from textwrap import dedent

import nbformat as nbf

cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))


def code(source):
    cells.append(nbf.v4.new_code_cell(dedent(source).strip()))


md("""
# Central Park weather data exploration

KNYC is the temperature and daily-maximum target. This notebook uses archived observations, archived forecasts, and exchange records. The station associations and forecast–observation comparisons are descriptive.

Set the observation window below. The coverage section uses the most recent audit inventory. Enable `REFRESH_AUDIT` to rescan available partitions. The minute-resolution calculations read the selected months. All axes use UTC unless the label specifies local time.
""")
code("""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import display
from plotly.subplots import make_subplots

from chronokalshi.explore import (anomalies, conditional_associations, correlations,
                                 indicative_distribution, lead_lag, observed_panel, regimes)
from chronokalshi.features import (OBS_COLUMNS, analysis_targets, exact_observations, read_files,
                                  read_observations, weather_day)
from chronokalshi.quality import audit
from chronokalshi.store import Lake, months, utc

warnings.filterwarnings("ignore", category=FutureWarning)
pio.renderers.default = "plotly_mimetype"
pio.templates.default = "plotly_white"
ROOT = Path(os.getenv("CHRONOKALSHI_LAKE", "data"))
START, END = utc("2024-06-01"), utc("2024-09-01")
MARKET_DAY = "2026-10-06"
MARKET_SERIES = "KXHIGHNY"
INDEX_DAY = "2026-10-06"
REFRESH_AUDIT = False
HORIZONS = [5, 15, 30, 60, 120, 180, 360, 720, 1440]
STATIONS = pd.read_parquet(ROOT / "metadata/stations.parquet")
EDGES = pd.read_parquet(ROOT / "metadata/edges.parquet")
SIDS = STATIONS.station.tolist()
NEIGHBORS = [station for station in SIDS if station != "KNYC"]

def load(pattern, columns=None):
    return read_files(sorted(ROOT.glob(pattern)), columns)

def show(figure):
    figure.update_layout(margin=dict(l=40, r=25, t=65, b=45), font_size=12)
    figure.show()

def valid_nwp(pattern, start, end, columns=None):
    blocks = []
    for path in sorted(ROOT.glob(pattern)):
        month = next((piece.split("=")[1] for piece in path.parts if piece.startswith("month=")), None)
        if month and not (f"{start - pd.Timedelta(days=16):%Y-%m}" <= month <= f"{end:%Y-%m}"):
            continue
        data = read_files([path], columns)
        if "valid_at" in data:
            blocks.append(data.loc[data.valid_at.between(start, end, inclusive="left")])
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=columns)
""")
md("""
## A. Archive coverage and missingness

A coverage bar represents a partition containing observations. The color scale for native minute data uses the full civil calendar in UTC. A month without an acquired partition is left blank. A usable streak here means consecutive months with at least 90% of the calendar’s native temperature minutes.
""")
code("""
inventory_path = ROOT / "metadata/inventory.parquet"
quality_path = ROOT / "metadata/observation_quality.parquet"
if REFRESH_AUDIT or not (inventory_path.exists() and quality_path.exists()):
    catalog, quality = audit(Lake(ROOT))
else:
    catalog, quality = pd.read_parquet(inventory_path), pd.read_parquet(quality_path)
assert len(STATIONS) == 9 and len(EDGES) == 72
summary = (
    catalog.assign(source=catalog.source.fillna("partitioned product"))
    .groupby(["layer", "table", "source"], dropna=False)
    .agg(rows=("rows", "sum"), MiB=("bytes", lambda x: x.sum() / 2**20),
         first=("first", lambda x: min(x.dropna(), default="")), last=("last", lambda x: max(x.dropna(), default="")))
    .reset_index()
)
display(summary.round({"MiB": 2}))

available = quality.loc[quality.nonnull_rows.gt(0)].copy()
variable_coverage = available.groupby(["source", "station", "variable"]).agg(
    first=("first", "min"), last=("last", "max"), count=("nonnull_rows", "sum"),
).reset_index()
variable_coverage["series"] = variable_coverage.station + " · " + variable_coverage.variable
show(px.timeline(variable_coverage, x_start="first", x_end="last", y="series", color="source",
                 hover_data=["count"], height=750, title="Observation variable extents by station"))

archive = catalog.loc[(catalog.layer.eq("normalized") &
                      catalog.table.isin(["observations", "nwp", "markets", "trades", "candles", "official_index", "daily"]))].dropna(subset=["first", "last"]).copy()
archive["stream"] = archive.table + " · " + archive.model.fillna(archive.series).fillna(archive.source).fillna("all")
archive["plot_start"] = utc(archive["first"])
archive["plot_end"] = utc(archive["last"])
extents = archive.groupby(["table", "stream"]).agg(
    first=("plot_start", "min"), last=("plot_end", "max"), rows=("rows", "sum"),
).reset_index()
show(px.timeline(extents, x_start="first", x_end="last", y="stream", color="table",
                 hover_data="rows", height=550, title="Forecast, market and daily climate archive extents"))
overlap = extents.assign(key=1).merge(extents.assign(key=1), on="key", suffixes=("_left", "_right"))
overlap = overlap.loc[overlap.stream_left.lt(overlap.stream_right)].copy()
overlap["overlap_days"] = (
    overlap[["last_left", "last_right"]].min(axis=1) - overlap[["first_left", "first_right"]].max(axis=1)
).dt.days.clip(lower=0)
display(overlap[["stream_left", "stream_right", "overlap_days"]].nlargest(15, "overlap_days"))
forecast_quality = load("metadata/nwp_variables.parquet")
if not forecast_quality.empty:
    availability = forecast_quality.groupby(["model", "source", "variable"])[["present", "rows"]].sum().reset_index()
    availability["product"] = availability.model + " · " + availability["source"]
    availability["present_pct"] = 100 * availability.present / availability.rows
    by_variable = availability.pivot(index="product", columns="variable", values="present_pct")
    show(px.imshow(by_variable, aspect="auto", zmin=0, zmax=100, color_continuous_scale="Blues",
                   labels={"color": "% present"}, title="Forecast variable availability in acquired records"))
""")
code("""
native = quality.loc[quality.source.eq("iem_minute") & quality.variable.eq("temp_f")].copy()
native["missing_pct"] = 100 * (1 - native.valid_timestamps / native.expected_native_minutes)
coverage_matrix = native.pivot(index="station", columns="month", values="missing_pct").sort_index(axis=1)
show(px.imshow(coverage_matrix, aspect="auto", zmin=0, zmax=100, color_continuous_scale="YlOrRd",
               labels={"color": "% missing", "x": "UTC month", "y": "Station"}, title="Native temperature missing by station and month"))

native["year"] = native.month.str[:4]
annual = native.groupby(["station", "year"])[["valid_timestamps", "expected_native_minutes"]].sum()
annual["missing_pct"] = 100 * (1 - annual.valid_timestamps / annual.expected_native_minutes)
show(px.imshow(annual.missing_pct.unstack(), aspect="auto", zmin=0, zmax=100,
               color_continuous_scale="YlOrRd", title="Native temperature missing in acquired months by year"))
hourly_q = pd.read_parquet(ROOT / "metadata/hourly_quality.parquet")
recent = hourly_q.loc[hourly_q.month.between(START.strftime("%Y-%m"), (END - pd.Timedelta(days=1)).strftime("%Y-%m"))]
hours = recent.groupby(["station", "hour"])[["present_minutes", "calendar_minutes"]].sum()
hours["missing_pct"] = 100 * (1 - hours.present_minutes / hours.calendar_minutes)
show(px.imshow(hours.missing_pct.unstack(), aspect="auto", zmin=0, zmax=100, color_continuous_scale="YlOrRd",
               labels={"x": "Eastern hour", "color": "% missing"}, title="Native temperature missing by Eastern clock hour"))

streaks = []
for station, group in native.sort_values("month").groupby("station"):
    calendar = pd.period_range(group.month.min(), group.month.max(), freq="M")
    usable = group.set_index(pd.PeriodIndex(group.month, freq="M")).missing_pct.reindex(calendar).le(10)
    runs = usable.ne(usable.shift()).cumsum()
    periods = [period.index for _, period in usable.groupby(runs) if period.iloc[0]]
    if periods:
        longest = max(periods, key=len)
        streaks.append((station, str(longest[0]), str(longest[-1]), len(longest)))
display(pd.DataFrame(streaks, columns=["station", "first month", "last month", "months"]))
display(pd.DataFrame({"archive": ["IEM ASOS", "METAR/SPECI", "Forecasts", "Kalshi"],
                      "time resolution": ["native 1 minute", "irregular reports", "product-dependent, hourly here",
                                          "individual trades and 1-minute candles where collected"]}))
""")
md("""
## B. Geography and directed graph

The map uses instrument coordinates from the IEM station inventory. Edges follow WGS84 geodesic distances and bearings. Graph arrows below show the eight inbound edges to KNYC. The table contains both directions for every pair.
""")
code("""
station_map = px.scatter_geo(STATIONS, lat="latitude", lon="longitude", text="station", color="is_target",
                             color_discrete_map={True: "#d94841", False: "#236493"},
                             hover_data=[name for name in ["name", "elevation_m", "setting", "coastline_km",
                                                          "urbanization_group"] if name in STATIONS],
                             projection="mercator", title="Central Park and surrounding ASOS stations")
station_map.update_traces(marker_size=12, textposition="top center")
station_map.update_geos(lataxis_range=[40.49, 41.19], lonaxis_range=[-74.82, -72.97], showland=True,
                        landcolor="#eef2e8", showlakes=True, lakecolor="#d9e6f0", showcountries=False)
show(station_map)

geo = STATIONS.set_index("station")
target = geo.loc["KNYC"]
graph = go.Figure()
for edge in EDGES.loc[EDGES.destination.eq("KNYC")].itertuples(index=False):
    item = geo.loc[edge.origin]
    graph.add_annotation(x=target.longitude, y=target.latitude, ax=item.longitude, ay=item.latitude,
                         axref="x", ayref="y", text="", showarrow=True, arrowhead=3, arrowsize=1,
                         arrowwidth=1.3, arrowcolor="#7192a6")
graph.add_scatter(x=STATIONS.longitude, y=STATIONS.latitude, text=STATIONS.station,
                  customdata=STATIONS[["elevation_m", "setting"]],
                  hovertemplate="%{text}<br>%{customdata[0]} m<br>%{customdata[1]}<extra></extra>",
                  mode="markers+text", textposition="top center",
                  marker=dict(size=12, color=np.where(STATIONS.is_target, "#d94841", "#236493")))
graph.update_layout(title="Directed edges into KNYC", xaxis_title="Longitude", yaxis_title="Latitude")
show(graph)
display(STATIONS)
display(EDGES.round(2))
""")
md("""
## C. Observation-only station relationships

Each grid value is an actual report from the interval ending at its timestamp. Empty bins stay empty. Anomalies subtract the station’s mean for the local hour and 15-day block of the year within this research window. A positive lead means the surrounding station’s timestamp comes before KNYC’s. Partial correlations condition on the current KNYC anomaly and two trailing KNYC tendencies.
""")
code("""
weather = read_observations(ROOT, SIDS, START, END + pd.Timedelta(hours=24),
                            [*OBS_COLUMNS, "skyc1", "skyl1"])
case_weather = weather.loc[weather.observed_at.lt(END)].copy()
panels = {step: observed_panel(case_weather, SIDS, START, END, step) for step in [1, 5, 15, 60]}
obs_hour = panels[60]
anomaly_panels = {step: anomalies(panel) for step, panel in panels.items()}
lag_rows, association_rows, base_rows = [], [], []
for step, panel in panels.items():
    anom = anomaly_panels[step]
    tendency = anom.diff(max(1, 60 // step))
    summary = pd.DataFrame({
        "absolute": correlations(panel), "anomaly": correlations(anom), "one-hour tendency": correlations(tendency),
    })
    base_rows.append(summary.assign(minutes=step).reset_index(names="station"))
    lag_rows.append(lead_lag(tendency, step).assign(minutes=step))
    association_rows.append(conditional_associations(tendency, anom, step).assign(minutes=step))
station_correlations = pd.concat(base_rows, ignore_index=True)
display(station_correlations.round(3))
lags = pd.concat(lag_rows, ignore_index=True)
show(px.line(lags, x="lead_minutes", y="correlation", color="station", facet_col="minutes",
             facet_col_wrap=2, hover_data=["pairs"], title="Lead–lag correlation of observed station temperature tendencies"))
partials = pd.concat(association_rows, ignore_index=True)
if not partials.empty:
    show(px.scatter(partials, x="correlation", y="partial_correlation", color="station",
                    facet_col="minutes", facet_col_wrap=2, hover_data=["horizon_minutes", "pairs"],
                    title="Neighbor tendency association with subsequent KNYC anomaly change"))
    display(partials.loc[partials.minutes.eq(15)].sort_values("partial_correlation", ascending=False).head(12).round(3))
""")
code("""
wind_dir = observed_panel(case_weather, SIDS, START, END, 60, "wind_from_deg")
wind_kt = observed_panel(case_weather, SIDS, START, END, 60, "wind_kt")
pressure = observed_panel(case_weather, SIDS, START, END, 60, "pressure_hpa")
wind_sector = pd.cut((wind_dir.KNYC + 22.5) % 360, np.arange(0, 361, 45), right=False,
                     labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
wind_band = pd.cut(wind_kt.KNYC, [-0.01, 3, 8, 15, np.inf], labels=["0–3", "3–8", "8–15", "15+"])
local = obs_hour.index.tz_convert("America/New_York")
seasons = pd.Series(np.take(["DJF", "MAM", "JJA", "SON"], (local.month % 12) // 3), index=obs_hour.index)
hourly_anomaly = anomaly_panels[60].diff()
segments = []
for grouping, series in {"wind sector": wind_sector, "wind speed (kt)": wind_band, "season": seasons,
                         "Eastern hour": pd.Series(local.hour, index=obs_hour.index)}.items():
    for value, frame in hourly_anomaly.groupby(series, observed=True):
        for station, rho in correlations(frame, minimum=20).items():
            n = frame[[station, "KNYC"]].dropna().shape[0]
            segments.append((grouping, str(value), station, rho, n))
segment = pd.DataFrame(segments, columns=["condition", "stratum", "station", "correlation", "paired hours"])
show(px.scatter(segment, x="stratum", y="correlation", color="station", facet_col="condition",
                facet_col_wrap=2, hover_data=["paired hours"], title="Hourly tendency associations by wind, season, and clock hour"))
spread = obs_hour[NEIGHBORS].sub(obs_hour.KNYC, axis=0)
show(px.box(spread.melt(var_name="station", value_name="spread_f").dropna(), x="station", y="spread_f",
            labels={"spread_f": "Neighbor minus Central Park (°F)"}, title="Hourly paired temperature spreads"))
""")
code("""
seasonal_panels = []
for a, b in months(f"{START.year}-01-01", f"{START.year+1}-01-01"):
    reports = read_observations(ROOT, SIDS, a, b, ["temp_f"], sources=("iem_metar",))
    seasonal_panels.append(observed_panel(reports, SIDS, a, b, 60))
annual_hourly = pd.concat(seasonal_panels)
season_clock = annual_hourly.index.tz_convert("America/New_York")
annual_season = np.take(["DJF", "MAM", "JJA", "SON"], (season_clock.month % 12) // 3)
annual_anomaly = anomalies(annual_hourly).diff()
association = [
    (season, station, value, frame[[station, "KNYC"]].dropna().shape[0])
    for season, frame in annual_anomaly.groupby(annual_season)
    for station, value in correlations(frame).items()
]
annual_results = pd.DataFrame(association, columns=["season", "station", "correlation", "pairs"])
show(px.bar(annual_results, x="season", y="correlation", color="station", barmode="group",
            hover_data="pairs", title=f"Seasonal hourly tendency associations from {START.year} METAR/SPECI reports"))
""")
md("""
## D. Forecast–observation correspondence

Residuals are forecast minus observation. Verification uses a nearby actual station report and records the time offset. Stitched forecasts have valid times but unknown run timestamps. Lead and cycle charts use native or single-run forecasts with known initialization times.
""")
code("""
residual_columns = ["station", "model", "source", "product", "valid_at", "init_at", "lead_minutes", "member",
                    "temp_f", "observed_temp_f", "temp_error_f", "verification_offset_minutes"]
residual = valid_nwp("derived/nwp_residuals/source=*/model=*/**/rows.parquet", START, END, residual_columns)
if not residual.empty:
    residual["series"] = residual.model + " · " + residual["source"]
    residual["init_hour"] = utc(residual.init_at).dt.hour
    statistics = residual.groupby(["series", "station"]).temp_error_f.agg(["count", "mean", "median", "std"])
    display(statistics.round(2))
    show(px.imshow(statistics["mean"].unstack(), aspect="auto", color_continuous_scale="RdBu_r",
                   color_continuous_midpoint=0, labels={"color": "°F"}, title="Mean archived forecast residual by station"))
    native_errors = residual.dropna(subset=["lead_minutes", "init_hour", "temp_error_f"]).copy()
    if not native_errors.empty:
        leads = native_errors.groupby(["series", "station", "lead_minutes"], observed=True).temp_error_f.agg(
            median="median", count="size", mae=lambda x: x.abs().mean()).reset_index()
        show(px.line(leads, x="lead_minutes", y="mae", color="station", facet_col="series", facet_col_wrap=2,
                     hover_data=["count"], title="Absolute temperature residual by forecast lead"))
        cycle = native_errors.groupby(["series", "init_hour"], observed=True).temp_error_f.agg(["median", "count"]).reset_index()
        show(px.bar(cycle, x="init_hour", y="median", color="series", barmode="group",
                    hover_data="count", title="Median residual by UTC initialization cycle"))
    subset = residual.loc[residual.valid_at.between(utc("2024-07-01"), utc("2024-07-04"))].copy()
    subset = subset.loc[subset.station.eq("KNYC")].sort_values("valid_at")
    if not subset.empty:
        subset["trajectory"] = subset["series"] + " · " + subset.init_at.astype(str)
        fig = px.line(subset, x="valid_at", y="temp_f", color="trajectory", title="Central Park forecast runs and verifying observations")
        obs = subset.drop_duplicates("valid_at")
        fig.add_scatter(x=obs.valid_at, y=obs.observed_temp_f, name="Observation", mode="lines+markers",
                        line=dict(color="#222222", width=2))
        show(fig)
    for source, group in residual.loc[residual["product"].eq("stitched_forecast")].groupby("series"):
        err = group.pivot_table(index="valid_at", columns="station", values="temp_error_f").asfreq("h")
        model_temp = group.pivot_table(index="valid_at", columns="station", values="temp_f")
        if "KNYC" in err and len(err.columns) > 1:
            show(px.imshow(err.corr(min_periods=30), zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           title=f"Spatial temperature residual correlation · {source}"))
            show(px.line(lead_lag(err, 60, 360), x="lead_minutes", y="correlation", color="station",
                         hover_data="pairs", title=f"Station residual lead–lag relative to KNYC · {source}"))
            nwp_spread = model_temp.drop(columns="KNYC").sub(model_temp.KNYC, axis=0)
            display(nwp_spread.describe().T[["count", "mean", "std", "min", "max"]].round(2))
else:
    print("No matched forecast–observation pairs in the selected window.")
""")
md("""
## E. Weather-regime case studies

Each event is the strongest qualifying episode in the selected window for its screen. These rules use surface signatures. The inversion breakup screen is a proxy because the point records do not establish vertical stability. Wind shifts and station timing describe how the signal moved across the sampled network.
""")
code("""
ceiling_data = read_observations(ROOT, SIDS, START, END, [*OBS_COLUMNS, "skyc1", "skyl1"], sources=("iem_metar",))
low_cloud = pd.DataFrame(index=obs_hour.index, columns=SIDS, dtype=float)
for sid, group in ceiling_data.groupby("station"):
    height = pd.to_numeric(group.skyl1, errors="coerce")
    valid = group.skyc1.notna()
    indicator = (height.le(3000) & group.skyc1.isin(["SCT", "BKN", "OVC", "VV"])).where(valid)
    clock = group.observed_at.dt.ceil("h")
    low_cloud[sid] = indicator.groupby(clock).last().reindex(obs_hour.index).astype(float)
coastal = geo.index[geo.exposure_group.eq("coastal")].tolist()
inland = geo.index[geo.exposure_group.eq("inland")].tolist()
screens = regimes(obs_hour, wind_dir, wind_kt, pressure, low_cloud, coastal, inland)
cases = pd.DataFrame([
    {"regime": label, "center": scores.idxmax() if scores.notna().any() else pd.NaT,
     "qualifying hours": scores.count()} for label, scores in screens.items()
])
display(cases)
if not residual.empty:
    labels = screens.notna().stack().rename("qualified").reset_index()
    labels.columns = ["valid_at", "regime", "qualified"]
    by_regime = residual.merge(labels.loc[labels.qualified, ["valid_at", "regime"]], on="valid_at")
    if not by_regime.empty:
        stats = by_regime.groupby(["regime", "series"]).temp_error_f.agg(["count", "mean", "median"]).reset_index()
        show(px.bar(stats, x="regime", y="median", color="series", barmode="group", hover_data="count",
                    title="Observed-regime stratification of forecast residuals"))

colors = dict(zip(SIDS, px.colors.qualitative.Plotly))
for event in cases.dropna(subset=["center"]).itertuples(index=False):
    center = event.center
    a, b = center - pd.Timedelta(hours=8), center + pd.Timedelta(hours=8)
    focused = panels[15].loc[a:b]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=["Temperature (°F)", "One-hour change (°F)", "Wind from (°), marker size by speed",
                                        "Inland minus coastal temperature (°F)"])
    for sid in SIDS:
        line = dict(color=colors[sid], width=3 if sid == "KNYC" else 1)
        fig.add_scatter(x=focused.index, y=focused[sid], name=sid, legendgroup=sid, line=line, row=1, col=1)
        fig.add_scatter(x=focused.index, y=panels[15][sid].diff(4).loc[a:b], legendgroup=sid,
                        showlegend=False, line=line, row=2, col=1)
        wind, speed = wind_dir.loc[a:b, sid], wind_kt.loc[a:b, sid]
        fig.add_scatter(x=wind.index, y=wind, mode="markers", legendgroup=sid, showlegend=False,
                        marker=dict(color=colors[sid], size=speed.fillna(0).clip(2, 15)), row=3, col=1)
    gradient = (focused[inland].mean(axis=1) - focused[coastal].mean(axis=1))
    fig.add_scatter(x=gradient.index, y=gradient, name="Inland − coast", line=dict(color="#734a8e"), row=4, col=1)
    if not residual.empty:
        forecasts = residual.loc[residual.station.eq("KNYC") & residual.valid_at.between(a, b)]
        for model, points in forecasts.groupby("series"):
            values = points.groupby("valid_at").temp_f.median()
            fig.add_scatter(x=values.index, y=values, name=model, line=dict(dash="dot"), row=1, col=1)
    fig.add_vline(x=center.timestamp() * 1000, line_dash="dash", line_color="#777777")
    fig.update_layout(title=f"{event.regime} · {center:%Y-%m-%d %H:%M UTC}", height=640)
    show(fig)
    transition = panels[15].diff(4).loc[center - pd.Timedelta(hours=4):center + pd.Timedelta(hours=4)].abs()
    timing = transition.dropna(axis=1, how="all").idxmax().rename("Largest absolute 1-hour change").to_frame()
    if "KNYC" in timing.index:
        timing["Minutes relative to KNYC"] = (
            (timing.iloc[:, 0] - timing.loc["KNYC"].iloc[0]).dt.total_seconds() / 60
        )
    display(timing.sort_values(timing.columns[0]))
""")
md("""
## F. Kalshi markets and the NYC Weather Index

The daily series uses Central Park. The hourly index integrates the eight airport stations. Prices and quotes come from the API’s archived trades and candles. The indicative distribution requires a simultaneous set of internally compatible bid and ask bounds. The hourly chart compares the contract-reported index settlement value with an equal-weight ASOS reconstruction.
""")
code("""
def market_overlay(series, day, display_book=False):
    contracts = load(f"normalized/kalshi/markets/series={series}/rows.parquet")
    if contracts.empty:
        print(f"No contract inventory for {series}.")
        return
    selected = contracts.loc[contracts.contract_day.eq(day)].copy()
    if selected.empty:
        print(f"No contracts for {series} on {day}.")
        return
    h = utc(day) + pd.Timedelta(hours=5)
    event_time = utc(selected.index_event_at).dropna()
    start = h - pd.Timedelta(hours=4)
    stop = h + pd.Timedelta(hours=28)
    if not event_time.empty:
        start, stop = event_time.min() - pd.Timedelta(hours=3), event_time.max() + pd.Timedelta(hours=3)
    obs = read_observations(ROOT, SIDS, start, stop)
    panel = observed_panel(obs, SIDS, start, stop, 5)
    raw_target = exact_observations(obs, "KNYC", research_event_time=True).temp_f.dropna()
    observed_high = raw_target.groupby(weather_day(raw_target.index)).cummax()
    if series == "KXHIGHNY":
        selected_events = selected.event_ticker.unique()
    else:
        event_counts = selected.groupby("event_ticker").volume_fp_numeric.sum().sort_values(ascending=False)
        selected_events = event_counts.head(4).index
    selection = selected.loc[selected.event_ticker.isin(selected_events)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["Market price (USD)", "Temperature (°F)"])
    prices = []
    for event, items in selection.groupby("event_ticker"):
        candles = load(f"normalized/kalshi/candles/series={series}/event={event}/rows.parquet")
        trades = load(f"normalized/kalshi/trades/series={series}/event={event}/rows.parquet")
        if not candles.empty:
            prices.append(candles.assign(event_ticker=event))
            for ticker, values in candles.loc[candles.candle_end_at.between(start, stop)].groupby("ticker"):
                values = values.sort_values("candle_end_at")
                if "price_close" in values:
                    fig.add_scatter(x=values.candle_end_at, y=values.price_close, name=ticker,
                                    mode="lines+markers", marker_size=2, row=1, col=1)
                if display_book and {"yes_bid_close", "yes_ask_close"} <= set(values):
                    for column in ["yes_bid_close", "yes_ask_close"]:
                        fig.add_scatter(x=values.candle_end_at, y=values[column], name=f"{ticker} {column}",
                                        mode="lines", visible="legendonly", row=1, col=1)
        if not trades.empty:
            values = trades.loc[trades.created_time.between(start, stop)]
            for ticker, group in values.groupby("ticker"):
                fig.add_scatter(x=group.created_time, y=group.yes_price_dollars, text=group.count_fp, name=ticker + " trade",
                                mode="markers", marker_size=4, visible="legendonly", row=1, col=1)
        for field in ["floor_strike_numeric", "cap_strike_numeric"]:
            if field in items:
                for strike in items[field].dropna().unique():
                    fig.add_scatter(x=[start, stop], y=[strike, strike], name=f"{strike:g}°F strike",
                                    mode="lines", line=dict(color="#a3a3a3", dash="dot"),
                                    visible="legendonly" if len(selection) > 15 else True, row=2, col=1)
    for station in panel:
        fig.add_scatter(x=panel.index, y=panel[station], name=station, mode="lines",
                        line=dict(width=3 if station == "KNYC" else 1), row=2, col=1)
    fig.add_scatter(x=observed_high.index[::5], y=observed_high.iloc[::5], name="KNYC running daily maximum",
                    line=dict(color="#333333", dash="dash"), row=2, col=1)
    month = day[:7]
    index = load(f"derived/index/reconstructed/month={month}/rows.parquet")
    if not index.empty:
        index = index.loc[index.event_at.between(start, stop)].iloc[::5]
        fig.add_scatter(x=index.event_at, y=index.value_f, name="ASOS reconstructed index", row=2, col=1)
    official = load("normalized/kalshi/official_index/series=*/rows.parquet")
    if not official.empty:
        official = official.loc[official.event_at.between(start, stop)]
        fig.add_scatter(x=official.event_at, y=official.value_f, name="Contract-reported index value", mode="markers",
                        marker=dict(size=10, symbol="diamond"), row=2, col=1)
    forecasts = valid_nwp("normalized/nwp/source=*/model=*/**/rows.parquet", start, stop,
                          ["valid_at", "temp_f", "station", "model", "product"])
    if not forecasts.empty:
        for model, values in forecasts.loc[forecasts.station.eq("KNYC")].groupby("model"):
            by_time = values.groupby("valid_at").temp_f.median()
            fig.add_scatter(x=by_time.index, y=by_time, name=model, mode="lines", line=dict(dash="dot"), row=2, col=1)
    fig.update_layout(height=650, title=f"{series} · {day}")
    show(fig)
    if prices:
        candles = pd.concat(prices, ignore_index=True)
        for event, contracts_for_event in selection.groupby("event_ticker"):
            quotes = candles.loc[candles.event_ticker.eq(event) & candles.candle_end_at.le(stop)]
            for stamp, frame in quotes.sort_values("candle_end_at", ascending=False).groupby("candle_end_at", sort=False):
                implied = indicative_distribution(frame.drop_duplicates("ticker"), contracts_for_event)
                if not implied.empty:
                    show(px.bar(implied, x="temperature_bin_f", y="probability", hover_data="method",
                                title=f"Indicative settlement distribution · {event} · {stamp:%H:%M UTC}"))
                    break
            else:
                print(f"{event} has no complete, compatible quote panel in the acquired candles.")
    else:
        print("No candles were acquired for the displayed contracts.")

market_overlay(MARKET_SERIES, MARKET_DAY, display_book=True)
market_overlay("KXTEMPNYCHS", INDEX_DAY)
""")
md("""
## G. Distributional target analysis

Changes use exact observed timestamps at both ends of each horizon. Counts vary by horizon because samples are missing. Remaining headroom uses the daily sampled maximum on sufficiently observed local-standard-time days. The market expiration values and NWS climate maxima retain their own series.
""")
code("""
target_exact = exact_observations(weather, "KNYC", research_event_time=True)
targets = analysis_targets(target_exact, START, END, HORIZONS)
quantile_rows, distribution_rows = [], []
for horizon in HORIZONS:
    changes = targets[f"change_{horizon}m_f"].dropna()
    quantile_rows.append({
        "minutes": horizon, "pairs": len(changes), "p01": changes.quantile(.01), "p05": changes.quantile(.05),
        "p50": changes.quantile(.50), "p95": changes.quantile(.95), "p99": changes.quantile(.99),
        "|change| ≥ 5°F": changes.abs().ge(5).mean(), "|change| ≥ 10°F": changes.abs().ge(10).mean(),
    })
    distribution_rows.append(changes.iloc[::max(1, len(changes)//4500)].rename("delta_f").to_frame().assign(minutes=str(horizon)))
display(pd.DataFrame(quantile_rows).round(3))
show(px.violin(pd.concat(distribution_rows), x="minutes", y="delta_f", box=True,
               title="Empirical KNYC temperature change by horizon"))

changes = obs_hour.diff()
show(px.imshow(changes.cov(min_periods=30), aspect="auto", color_continuous_scale="RdBu_r",
               color_continuous_midpoint=0, title="Spatial covariance of hourly temperature changes"))
joint = changes[["KNYC", "KLGA", "KEWR", "KSMQ"]].dropna().melt(id_vars="KNYC", var_name="station", value_name="neighbor")
show(px.density_heatmap(joint, x="KNYC", y="neighbor", facet_col="station", nbinsx=26, nbinsy=26,
                       title="Joint distributions of paired hourly changes"))
temporal = pd.DataFrame([(lag, changes.KNYC.cov(changes.KNYC.shift(lag))) for lag in range(25)],
                        columns=["lag_hours", "covariance_f2"])
show(px.bar(temporal, x="lag_hours", y="covariance_f2", title="Temporal covariance of KNYC hourly changes"))

conditioned = []
for label, scores in screens.items():
    values = obs_hour.KNYC.diff(-1).mul(-1).where(scores.notna()).dropna()
    if len(values):
        conditioned.append(values.to_frame("change_f").assign(regime=label))
if conditioned:
    show(px.box(pd.concat(conditioned), x="regime", y="change_f", points=False,
                title="Next-hour observed KNYC temperature change by regime screen"))
""")
code("""
measured = targets.set_index("observed_at")["temp_f"]
days = weather_day(measured.index)
coverage = measured.groupby(days).transform("count")
running = measured.groupby(days).cummax()
remaining = (measured.groupby(days).transform("max") - running).where(coverage.ge(1152))
hour = measured.index.tz_convert("Etc/GMT+5").hour
by_clock = remaining.groupby(hour).quantile([.05, .25, .5, .75, .95]).unstack()
plot = by_clock.reset_index(names="hour").melt(id_vars="hour", var_name="quantile", value_name="remaining_f")
show(px.line(plot, x="hour", y="remaining_f", color="quantile", markers=True,
             labels={"hour": "Local standard time", "remaining_f": "Remaining sampled maximum increase (°F)"},
             title="Empirical remaining daily temperature headroom"))

official = load("normalized/daily/source=nws_cli/year=*/rows.parquet", ["day", "max_f", "issued_at"])
official = official.sort_values("issued_at").dropna(subset=["max_f"]).drop_duplicates("day", keep="last")
climate = load("normalized/daily/source=noaa_ghcn_daily/year=*/rows.parquet", ["day", "max_f"])
sample = load("derived/targets/sampled_daily/month=*/rows.parquet", ["day", "max_f", "samples"])
settled = load("normalized/kalshi/settled_daily_max/series=*/rows.parquet", ["day", "value_f", "series_ticker"])
settled = settled.rename(columns={"value_f": "max_f"})
maxima = pd.concat([
    official.assign(dataset="NWS CLI"), climate.assign(dataset="NOAA GHCN-Daily"),
    sample.assign(dataset="Sampled station maximum"), settled.assign(dataset="Kalshi expiration value")
], ignore_index=True).dropna(subset=["max_f"])
show(px.ecdf(maxima.iloc[::max(1, len(maxima)//23000)], x="max_f", color="dataset",
             title="Distribution of daily maxima for each source’s available dates"))
comparison = official[["day", "max_f"]].merge(settled[["day", "max_f"]], on="day", suffixes=("_cli", "_kalshi"))
if not comparison.empty:
    comparison["delta_f"] = comparison.max_f_kalshi - comparison.max_f_cli
    display(comparison.delta_f.describe().to_frame("Kalshi minus NWS CLI (°F)"))
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
})
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("01_weather_data_exploration.ipynb")
nbf.write(notebook, output)
