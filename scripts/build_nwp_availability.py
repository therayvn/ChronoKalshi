"""Compare normalized NWP coverage with extracted Muse CSVs in a Plotly report."""

import argparse
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pyarrow.parquet as pq

from chronokalshi.store import atomic


ROOT = Path(__file__).resolve().parents[1]
START, END = "2026-04-02", "2026-12-17"
STATIONS = ("KNYC", "KCDW", "KEWR", "KFRG", "KHPN", "KISP", "KLGA", "KSMQ", "KTEB")
TEMP = "temperature_2m"
SURFACE = (TEMP, "dew_point_2m", "relative_humidity_2m", "cloud_cover", "shortwave_radiation",
           "wind_speed_10m", "wind_direction_10m", "surface_pressure", "precipitation")
FIELDS = (*SURFACE, "boundary_layer_height")
MODELS = {"ecmwf_ifs": "ifs", "ecmwf_aifs025_single": "aifs", "gfs_hrrr": "hrrr",
          "gfs_global": "gfs", "ncep_rrfs_conus": "rrfs", "ecmwf_ifs025": "ifs025",
          "icon_global": "icon", "gefs": "gefs", "gefs_pgrb2ap5": "gefs", "pgrb2ap5": "gefs"}
MEMBERS = ("c00", *(f"p{i:02}" for i in range(1, 31)))
MUSE_COLUMNS = ("provider_model", "model", "product", "station", "init_at_utc", "valid_at_utc",
                "lead_hours", "member", "variable", "value", "unit")
CSV_NAME = re.compile(r".+_\d{4}-\d{2}\.csv$", re.IGNORECASE)

INK, MUTED, GRID = "#1b2839", "#526476", "#e8eef3"
LAKE, MUSE, GAP, PLAN = "#344e73", "#087e78", "#e8edf3", "#be6727"


def hours(first, last, freq="h"):
    start = pd.Timestamp(first, tz="UTC")
    end = pd.Timestamp(last, tz="UTC")
    if freq == "h":
        end += pd.Timedelta(hours=23)
    return pd.date_range(start, end, freq=freq)


@dataclass
class Coverage:
    """Presence on an explicit run/time × station × variable × lead × member grid."""

    times: pd.DatetimeIndex
    stations: tuple = STATIONS
    variables: tuple = (TEMP,)
    leads: tuple = (0,)
    members: tuple = ("deterministic",)
    initialized: bool = True
    lake: np.ndarray = field(init=False)
    muse: np.ndarray = field(init=False)

    def __post_init__(self):
        shape = tuple(map(len, (self.times, self.stations, self.variables, self.leads, self.members)))
        self.lake = np.zeros(shape, dtype=bool)
        self.muse = np.zeros(shape, dtype=bool)

    def mark(self, rows, destination):
        axes = (self.times, self.stations, self.variables, self.leads, self.members)
        indices = np.array([pd.Index(axis).get_indexer(rows[name]) for axis, name in zip(
            axes, ("time", "station", "variable", "lead", "member"), strict=True)])
        inside = (indices >= 0).all(axis=0)
        destination[tuple(indices[:, inside])] = True


def targets():
    daily = hours(START, END, "D")
    aifs = daily.where(daily != pd.Timestamp("2026-06-11", tz="UTC"), daily + pd.Timedelta(hours=12))
    return {
        ("ifs", True): Coverage(hours(START, END + " 12:00", "12h"), variables=FIELDS, leads=tuple(range(48))),
        ("aifs", True): Coverage(aifs, variables=SURFACE, leads=tuple(range(68))),
        ("hrrr", True): Coverage(daily, stations=("KNYC",), leads=tuple(range(49))),
        ("gfs", True): Coverage(daily, stations=("KNYC",), leads=tuple(range(49))),
        ("rrfs", True): Coverage(hours("2026-09-29", END, "D"), stations=("KNYC",), leads=tuple(range(49))),
        ("gefs", True): Coverage(daily, stations=("KNYC",), leads=tuple(range(0, 49, 3)), members=MEMBERS),
        ("ifs025", False): Coverage(hours("2024-11-03", "2026-12-16"), initialized=False),
        ("icon", False): Coverage(hours("2022-11-24", "2026-12-16"), initialized=False),
        ("rrfs", False): Coverage(hours("2026-10-19", "2026-10-20"), initialized=False),
    }


def monthly(folder, coverage, padded=False):
    first = coverage.times[0] - pd.Timedelta(days=10 if padded else 0)
    last = coverage.times[-1] + pd.Timedelta(days=10 if padded else 0)
    for path in sorted(folder.glob("month=*/rows.parquet")):
        if f"month={first:%Y-%m}" <= path.parent.name <= f"month={last:%Y-%m}":
            yield path


def load_lake(lake, grids):
    archive = lake / "normalized/nwp_single_runs/model=ifs"
    ifs = grids["ifs", True]
    for path in monthly(archive, ifs):
        rows = pd.read_parquet(path, columns=["station_id", "initialization_time_utc", "valid_time_utc",
                                              "forecast_lead_hours", "variable", "value", "availability_basis"])
        rows = rows.loc[np.isfinite(rows.value) & rows.availability_basis.isin(["estimated", "recorded"])]
        rows = rows.rename(columns={"station_id": "station", "initialization_time_utc": "time",
                                    "forecast_lead_hours": "lead"})
        rows = rows.loc[rows.valid_time_utc.eq(rows.time + pd.to_timedelta(rows.lead, unit="h"))]
        ifs.mark(rows.assign(member="deterministic"), ifs.lake)

    native = {"gefs": ("noaa_gefs_grib",), "hrrr": ("noaa_hrrr_zarr", "noaa_hrrr_grib")}
    for (model, initialized), grid in grids.items():
        if model == "ifs":
            continue
        main = ("open_meteo_single",) if initialized else ("open_meteo_history",)
        for source in (*main, *native.get(model, ())):
            folder = lake / "normalized/nwp" / f"source={source}" / f"model={model}"
            for path in monthly(folder, grid, padded=initialized):
                schema = set(pq.read_schema(path).names)
                identity = ["station", "valid_at", "init_at", "lead_minutes", "member"]
                variables = [name for name in grid.variables if name in schema]
                if not variables:
                    continue
                rows = pd.read_parquet(path, columns=[*identity, *variables])
                if initialized:
                    lead = rows.lead_minutes / 60
                    good = rows.init_at.notna() & rows.valid_at.eq(rows.init_at + pd.to_timedelta(lead, unit="h"))
                    rows = rows.loc[good].assign(time=rows.init_at, lead=lead)
                else:
                    rows = rows.loc[rows.init_at.isna()].assign(time=rows.valid_at, lead=0)
                rows = rows.loc[rows.time.isin(grid.times) & rows.station.isin(grid.stations)]
                for variable in variables:
                    values = rows.loc[np.isfinite(rows[variable])].assign(variable=variable)
                    grid.mark(values, grid.lake)


def load_muse(folder, grids):
    counts = {"files": 0, "rows": 0, "valid": 0, "empty_files": 0}
    for path in sorted(folder.rglob("*.csv")):
        if not CSV_NAME.fullmatch(path.name):
            continue
        counts["files"] += 1
        rows = pd.read_csv(path, usecols=list(MUSE_COLUMNS))
        counts["rows"] += len(rows)
        if rows.empty:
            counts["empty_files"] += 1
            continue
        init = pd.to_datetime(rows.init_at_utc, utc=True, errors="coerce")
        valid = pd.to_datetime(rows.valid_at_utc, utc=True, errors="coerce")
        lead = pd.to_numeric(rows.lead_hours, errors="coerce")
        offsets = pd.to_timedelta(lead.where(lead.between(0, 384)), unit="h")
        stitched = rows["product"].str.contains("stitched|history|historical", case=False, na=False)
        timing = (stitched & rows.init_at_utc.isna() & rows.lead_hours.isna()
                  | ~stitched & init.notna() & valid.eq(init + offsets))
        known_model = rows.provider_model.str.lower().map(MODELS).fillna(rows.model.str.lower().map(MODELS))
        numeric = pd.to_numeric(rows.value, errors="coerce")
        usable = (timing & valid.notna() & np.isfinite(numeric) & rows.unit.notna()
                  & known_model.notna() & rows.station.isin(STATIONS) & rows.member.notna()
                  & rows.variable.notna())
        counts["valid"] += int(usable.sum())
        rows = rows.loc[usable].assign(model_key=known_model, initialized=~stitched,
                                       time=init.where(~stitched, valid), lead=lead.where(~stitched, 0))
        for key, group in rows.groupby(["model_key", "initialized"], sort=False):
            if key in grids:
                grid = grids[key]
                grid.mark(group, grid.muse)
    return counts


def tally(grid, selection=np.s_[:], *, cycles=False):
    lake, muse = grid.lake[selection], grid.muse[selection]
    if cycles:
        reduce_axes = tuple(range(1, lake.ndim))
        lake, muse = lake.any(axis=reduce_axes), muse.any(axis=reduce_axes)
    return int(lake.sum()), int((muse & ~lake).sum()), lake.size


def chart_style(figure, height, *, left=175, bottom=52, top=18):
    figure.update_layout(template="plotly_white", height=height, paper_bgcolor="white", plot_bgcolor="white",
                         margin=dict(l=left, r=27, t=top, b=bottom), font=dict(size=13, color=INK),
                         hoverlabel=dict(bgcolor="white", font_color=INK), legend=dict(font=dict(size=12)),
                         separators=".,")
    figure.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return figure


def coverage_bars(rows):
    labels, metrics, units = zip(*rows, strict=True)
    baseline, new, total = np.array(metrics).T
    missing = total - baseline - new
    figure = go.Figure()
    for name, values, color in (("Normalized lake", baseline, LAKE), ("Added by Muse CSVs", new, MUSE),
                                ("Still missing", missing, GAP)):
        figure.add_bar(name=name, y=labels, x=100 * values / total, orientation="h", marker_color=color,
                       customdata=list(zip(values, total, units, strict=True)),
                       hovertemplate=(f"<b>%{{y}}</b><br>{name}: %{{x:.2f}}%"
                                      "<br>%{customdata[0]:,} of %{customdata[1]:,} %{customdata[2]}<extra></extra>"))
    rates = 100 * (baseline + new) / total
    figure.add_scatter(x=[102] * len(labels), y=labels, mode="text", textposition="middle right",
                       text=["<0.1%" if 0 < rate < .1 else f"{rate:.1f}%" for rate in rates],
                       textfont=dict(size=12, color=INK), hoverinfo="skip", showlegend=False)
    chart_style(figure, 110 + 40 * len(rows), bottom=50)
    figure.update_layout(barmode="stack", bargap=.36,
                         legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"), margin_t=46)
    figure.update_xaxes(range=[0, 112], tickvals=list(range(0, 101, 20)), ticksuffix="%", showgrid=True)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def replay_windows(grid, timing, present):
    """Check the next 24 hourly values on the same run selected in the saved replay."""
    run_idx = grid.times.get_indexer(timing.initialization)
    start = timing.first_lead.fillna(-100).to_numpy(dtype=int)
    lead_idx = start[:, None] + np.arange(24)
    temperature = present[:, :, grid.variables.index(TEMP), :, 0].all(axis=1)
    known = (run_idx[:, None] >= 0) & (lead_idx >= 0) & (lead_idx < temperature.shape[1])
    return (known & temperature[run_idx.clip(min=0)[:, None],
                                lead_idx.clip(min=0, max=temperature.shape[1] - 1)]).all(axis=1)


def replay_chart(grids, study):
    path = study / "nwp_timing.parquet"
    if not path.exists():
        return None, ""
    timing = pd.read_parquet(path, columns=["day", "issue_at", "initialization", "first_lead", "cohort"])
    names = ("IFS HRES", "AIFS")
    scenarios = [[], [], []]
    counts = []
    for model, cohort, target_end in (("ifs", "IFS", 47), ("aifs", "AIFS", 55)):
        grid = grids[model, True]
        sample = timing.loc[timing.cohort.eq(cohort)].drop_duplicates(["day", "issue_at"])
        counts.append(len(sample))
        combined = grid.lake | grid.muse
        plan = combined.copy()
        if model == "ifs":
            plan[:, :, 0, 24:target_end + 1, 0] = True
        else:
            plan[:, 1:, 0, 48:target_end + 1, 0] = True
        for result, present in zip(scenarios, (grid.lake, combined, plan), strict=True):
            result.append(int(replay_windows(grid, sample, present).sum()))
    if not all(counts):
        return None, ""
    figure = go.Figure()
    traces = (("Normalized lake", LAKE), ("Lake + Muse CSVs", MUSE), ("If lead extension is filled", PLAN))
    for (name, color), values in zip(traces, scenarios, strict=True):
        rates = 100 * np.array(values) / counts
        figure.add_bar(name=name, x=names, y=rates, text=[f"{rate:.1f}%" for rate in rates],
                       textposition="outside", cliponaxis=False, marker_color=color,
                       customdata=list(zip(values, counts, strict=True)),
                       hovertemplate="%{x}<br>%{customdata[0]:,} of %{customdata[1]:,} complete windows<extra>%{fullData.name}</extra>")
    chart_style(figure, 315, left=57, top=45)
    figure.update_layout(barmode="group", bargap=.44, legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    figure.update_yaxes(range=[0, 108], ticksuffix="%", dtick=25)
    figure.update_xaxes(showgrid=False)
    details = (f"{counts[0]:,} saved issuance/settlement pairs in the IFS replay and {counts[1]:,} in AIFS. "
               "Each window requires 24 hourly temperatures at all nine stations from the run selected at issuance. "
               "The lead-extension scenario fills IFS leads 24–47 and regional AIFS leads 48–55. "
               "It measures coverage under the saved release assumptions.")
    return figure, details


def lead_chart(grids):
    ifs, aifs = (grids[name, True] for name in ("ifs", "aifs"))
    i = (ifs.lake | ifs.muse)[..., 0]
    a = (aifs.lake | aifs.muse)[:, 1:, :, :, 0]
    labels = ("IFS · network temperature", "IFS · KNYC wind and dew point", "IFS · KNYC cloud and pressure",
              "IFS · KNYC other weather", "AIFS · regional temperature", "AIFS · regional other weather",
              "AIFS · regional shortwave", "AIFS · regional precipitation")
    ifs_groups = (("dew_point_2m", "wind_speed_10m", "wind_direction_10m"), ("cloud_cover", "surface_pressure"),
                  ("relative_humidity_2m", "shortwave_radiation", "precipitation", "boundary_layer_height"))
    aifs_other = tuple(name for name in SURFACE if name not in (TEMP, "shortwave_radiation", "precipitation"))

    def rates(values, fields, group):
        columns = [fields.index(name) for name in group]
        return values[:, :, columns, :].mean(axis=(0, 1, 2))

    lines = [rates(i, ifs.variables, (TEMP,))]
    lines.extend(rates(i[:, :1], ifs.variables, group) for group in ifs_groups)
    lines = [np.pad(line, (0, len(aifs.leads) - len(ifs.leads)), constant_values=np.nan) for line in lines]
    aifs_groups = ((TEMP,), aifs_other, ("shortwave_radiation",), ("precipitation",))
    lines.extend(rates(a, aifs.variables, group) for group in aifs_groups)
    figure = go.Figure(go.Heatmap(z=100 * np.asarray(lines), x=aifs.leads, y=labels,
                                  zmin=0, zmax=100, colorscale=[[0, GAP], [.55, "#81c0bb"], [1, MUSE]],
                                  xgap=1, ygap=3, colorbar=dict(title=dict(text="Present"), ticksuffix="%", len=.85),
                                  hovertemplate="%{y}<br>Lead %{x}h<br>%{z:.1f}% of samples present<extra></extra>"))
    chart_style(figure, 335, left=232)
    figure.update_xaxes(title_text="Hours after initialization", tickvals=[0, 11, 23, 35, 47, 55, 67], showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def daily_chart(grids):
    daily = grids["hrrr", True].times
    labels = ("HRRR", "GFS", "RRFS", "GEFS")
    states = []
    for name in labels:
        grid = grids[name.lower(), True]
        lake = grid.lake.any(axis=(1, 2, 3, 4))
        muse = grid.muse.any(axis=(1, 2, 3, 4))
        codes = np.select([lake, muse], [1, 2], default=0)
        states.append(pd.Series(codes, index=grid.times, dtype=float).reindex(daily).to_numpy())
    figure = go.Figure(go.Heatmap(x=daily.strftime("%Y-%m-%d"), y=labels, z=np.asarray(states),
                                  zmin=0, zmax=2, zsmooth=False, ygap=4,
                                  colorscale=[[0, GAP], [.2499, GAP], [.25, LAKE], [.7499, LAKE], [.75, MUSE], [1, MUSE]],
                                  customdata=np.take(["Missing", "Normalized lake", "Added by Muse CSVs"],
                                                     np.nan_to_num(states).astype(int)),
                                  colorbar=dict(tickvals=[0, 1, 2], ticktext=["Missing", "Lake", "Muse"], len=.82),
                                  hovertemplate="%{y} · %{x|%b %d, %Y} 00 UTC<br>%{customdata}<extra></extra>"))
    chart_style(figure, 223, left=80, bottom=45)
    figure.update_xaxes(type="date", dtick="M1", tickformat="%b", showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def evidence_chart(study):
    path = study / "contrasts.parquet"
    if not path.exists():
        return None
    contrasts = pd.read_parquet(path, columns=["cohort", "model", "view", "contrast", "variable",
                                               "gain", "low", "high", "dates"])
    rows = contrasts.query("cohort == 'AIFS' and model == 'XGBoost' and view == 'Overall' "
                           "and contrast == 'NWP only' and variable != 'temperature'").sort_values("gain", ascending=False)
    if rows.empty:
        return None
    labels = {"wind_speed": "Wind speed", "dew_point": "Dew point", "wind_dir": "Wind direction",
              "pressure": "Surface pressure", "humidity": "Relative humidity", "precip": "Precipitation",
              "shortwave": "Shortwave radiation", "cloud": "Cloud cover"}
    figure = go.Figure(go.Scatter(x=rows.gain, y=rows.variable.map(labels).fillna(rows.variable), mode="markers",
                                  marker=dict(size=10, color=np.where(rows.low.gt(0), MUSE,
                                                                      np.where(rows.high.lt(0), "#a44f44", LAKE))),
                                  error_x=dict(type="data", symmetric=False, array=rows.high - rows.gain,
                                               arrayminus=rows.gain - rows.low, color=MUTED, thickness=1.4),
                                  customdata=rows[["low", "high", "dates"]].to_numpy(),
                                  hovertemplate=("%{y}<br>Gain %{x:+.3f} °F CRPS"
                                                 "<br>95% interval %{customdata[0]:+.3f} to %{customdata[1]:+.3f}"
                                                 "<br>%{customdata[2]} test dates<extra></extra>")))
    figure.add_vline(x=0, line_width=1, line_color=MUTED)
    chart_style(figure, 325)
    figure.update_xaxes(title_text="Improvement in CRPS (°F) · positive is better", tickformat="+.2f")
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def section(title, note, figure, *, first=False):
    div = pio.to_html(figure, full_html=False, include_plotlyjs=first,
                      config={"responsive": True, "displaylogo": False, "displayModeBar": False})
    return f"<section><h2>{escape(title)}</h2><p>{escape(note)}</p>{div}</section>"


def build_report(grids, study, counts):
    ifs, aifs, hrrr, gfs, rrfs, gefs = (grids[key, True] for key in ("ifs", "aifs", "hrrr", "gfs", "rrfs", "gefs"))
    aifs_amount = tally(aifs, np.s_[:, 1:, :, :48, :])
    ifs_temperature = tally(ifs, np.s_[:, :, :1, 24:, :])
    ifs_weather = tally(ifs, np.s_[:, :1, 1:, :, :])
    hrrr_cycles, gfs_cycles = (tally(grid, cycles=True) for grid in (hrrr, gfs))
    rrfs_cycles = tally(rrfs, rrfs.times.isin(hours("2026-10-16", "2026-10-21", "D")), cycles=True)
    initialized = [
        ("AIFS · regional weather", aifs_amount, "station/field/lead values"),
        ("IFS · temperature, leads 24–47", ifs_temperature, "station/lead temperatures"),
        ("IFS · KNYC weather fields", ifs_weather, "field/lead values"),
        ("HRRR · daily 00 UTC", hrrr_cycles, "KNYC cycles with temperature"),
        ("GFS · daily 00 UTC", gfs_cycles, "KNYC cycles with temperature"),
        ("RRFS · Oct 16–21", rrfs_cycles, "KNYC cycles with temperature"),
        ("GEFS · member temperatures", tally(gefs), "KNYC member/lead temperatures"),
    ]
    blocks = [section("Coverage of the initialized pulls",
                      "Each bar shows coverage of its labeled target. HRRR, GFS and RRFS count cycles with at least one "
                      "KNYC temperature. GEFS counts member/lead values. Hover for exact counts.",
                      coverage_bars(initialized), first=True)]
    replay, detail = replay_chart(grids, study)
    if replay is not None:
        blocks.append(section("Complete 24-hour temperature paths in model replay", detail, replay))
    blocks.append(section("Which fields run out first", "Share of run and station samples present at each lead, "
                          "using the lake and Muse CSVs together. The IFS audit is scoped to leads 0–47. "
                          "The AIFS panel includes lead 0 for radiation and precipitation.",
                          lead_chart(grids)))
    evidence = evidence_chart(study)
    if evidence is not None:
        blocks.append(section("Which new IFS fields to try first", "Direction from the existing AIFS XGBoost "
                              "forecast-only feature tests beyond temperature, with paired 95% intervals. "
                              "Start with dew point and 10 m wind. Verify their value on IFS before a broader field pull.",
                              evidence))
    blocks.append(section("Dates still needed for model comparisons", "KNYC 00 UTC cycles with any temperature. "
                          "RRFS coverage begins September 29. A colored GEFS cell can contain only one lead.",
                          daily_chart(grids)))
    stitched = [(name, tally(grids[model, False]), "station/hour temperatures") for model, name in (
        ("ifs025", "IFS 0.25° · Nov 2024–Dec 2026"), ("icon", "ICON · Nov 2022–Dec 2026"),
        ("rrfs", "RRFS · Oct 19–20, 2026"))]
    blocks.append(section("Stitched historical gaps", "Temperature coverage at all nine stations in the requested "
                          "date ranges. These pulls support exploratory historical models.", coverage_bars(stitched)))

    aifs_current, aifs_new, aifs_total = aifs_amount
    ifs_missing = ifs_temperature[2] - sum(ifs_temperature[:2])
    rejected = counts["rows"] - counts["valid"]
    print(f"Muse rows: {counts['rows']:,}; accepted: {counts['valid']:,}; rejected: {rejected:,}; "
          f"header-only CSVs: {counts['empty_files']:,}/{counts['files']:,}")
    for label, (base, added, total), _ in [*initialized, *stitched]:
        print(f"{label}: {base:,} lake + {added:,} Muse / {total:,}")
    actions = []
    if aifs_new:
        actions.append(f"<li><strong>Import regional AIFS.</strong> {aifs_new:,} additional values are staged. "
                       f"Together with the lake that covers {(aifs_current + aifs_new) / aifs_total:.1%} of the requested cells.</li>")
    if ifs_missing:
        actions.append(f"<li><strong>Pull IFS HRES temperature next.</strong> {ifs_missing:,} station/lead values are missing "
                       "across the 00 and 12 UTC runs. Pull leads 24–47 at all nine stations.</li>")
    aifs_extension = tally(aifs, np.s_[:, 1:, :1, 48:56, :])
    if sum(aifs_extension[:2]) < aifs_extension[2]:
        actions.append("<li><strong>Extend regional AIFS temperature through lead 55.</strong> "
                       "Prioritize this for full spatial paths in the AIFS graph models.</li>")
    if sum(ifs_weather[:2]) < ifs_weather[2]:
        actions.append("<li><strong>Add IFS dew point and 10 m wind at KNYC.</strong> Then test cloud and pressure. "
                       "Use the longer temperature paths as the comparison baseline.</li>")
    hrrr_missing = hrrr_cycles[2] - sum(hrrr_cycles[:2])
    gfs_missing = gfs_cycles[2] - sum(gfs_cycles[:2])
    if hrrr_missing or gfs_missing:
        actions.append(f"<li><strong>Fill the comparison calendar.</strong> {hrrr_missing} HRRR and {gfs_missing} GFS "
                       "daily 00 UTC temperature cycles remain missing. RRFS and GEFS principally extend benchmark coverage.</li>")
    action_html = f'<aside aria-label="Next steps"><ol>{"".join(actions)}</ol></aside>' if actions else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NWP availability · ChronoKalshi</title>
<style>
  :root {{color-scheme: light; font-family: system-ui, sans-serif; color: {INK}; background: #f1f5f8;}}
  body {{margin: 0;}}
  main {{max-width: 1120px; margin: auto; padding: 44px clamp(12px, 4vw, 48px);}}
  header {{padding: 0 0 22px;}}
  h1 {{font-size: clamp(2rem, 5vw, 3.4rem); letter-spacing: -.045em; line-height: 1.05; margin: 0 0 10px;}}
  h2 {{font-size: 1.25rem; letter-spacing: -.01em; margin: 0 0 5px;}}
  p {{color: {MUTED}; line-height: 1.5; margin: 0; max-width: 82ch;}}
  section {{margin: 0 0 18px; padding: 21px 18px 7px; background: white; border: 1px solid #dce5ec;
           border-radius: 10px; min-width: 0;}}
  section > h2, section > p {{padding-inline: 6px;}}
  aside {{margin: 0 0 20px; padding: 14px 20px; border-left: 3px solid {MUSE}; background: #e6f3f1;}}
  ol {{margin: 0; padding-left: 1.4rem;}} li {{padding: 4px 0; line-height: 1.45;}}
  footer {{color: {MUTED}; font-size: .86rem; line-height: 1.5;}}
  @media(max-width: 560px) {{main {{padding-top: 24px;}} section {{padding-inline: 4px;}}}}
</style>
</head>
<body><main>
<header><h1>NWP availability</h1><p>Central Park and eight nearby stations · initialized-run audit for April 2–December 17, 2026. The models read the normalized lake. Muse coverage reflects staged CSVs.</p></header>
{action_html}
{"".join(blocks)}
<footer>Muse scan · {counts['valid']:,} structurally valid rows across {counts['files']} data CSVs. {counts['empty_files']} CSVs contain headers only. {rejected:,} rows failed validation. Coverage counts each station, run or valid time, field, lead and member once.</footer>
</main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=ROOT / "data")
    parser.add_argument("--muse", type=Path, help="Directory of extracted Muse CSV packages (default: LAKE/raw/muse)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    muse = args.muse or args.lake / "raw/muse"
    legacy_muse = args.lake / "raw/backfill_muse"
    if args.muse is None and not muse.exists() and legacy_muse.is_dir():
        muse = legacy_muse
    if not muse.is_dir():
        parser.error(f"Muse CSV directory does not exist: {muse}")
    grids = targets()
    load_lake(args.lake, grids)
    counts = load_muse(muse, grids)
    output = args.output or args.lake / "forecast/nwp_availability.html"
    html = build_report(grids, args.lake / "forecast/meteorological_feature_importance", counts)
    atomic(output, lambda path: path.write_text(html, encoding="utf-8"))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
