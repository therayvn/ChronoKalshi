"""Plotly views of saved, out-of-sample forecast distributions."""

from pathlib import Path
import zlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EASTERN = "America/New_York"
COLORS = ("#2764ab", "#a6401c", "#26704a", "#8550a0", "#a33766", "#315a63", "#646b13", "#6a5042")
METRICS = {
    "error": "Signed error (°F)", "absolute_error": "Absolute error (°F)", "crps": "CRPS (°F)",
    "width_90": "90% interval width (°F)", "abs_revision": "Absolute forecast revision (°F)",
}


def color(model):
    return COLORS[zlib.crc32(model.encode()) % len(COLORS)]


def filter_scores(scores, *, start=None, end=None, season=None, regime=None, model_family=None,
                  observed_range=None, minimum_error=None, minimum_disagreement=None):
    mask = np.ones(len(scores), dtype=bool)
    for bound, op in ((start, scores.day.ge), (end, scores.day.le)):
        if bound is not None:
            mask &= op(bound).to_numpy()
    if season:
        mask &= scores.season.eq(season).to_numpy()
    if regime:
        mask &= scores.regimes.str.split(",").map(lambda names: regime in names).to_numpy()
    if model_family:
        mask &= scores.family.eq(model_family).to_numpy()
    if observed_range is not None:
        mask &= scores.observed_extreme.between(*observed_range).to_numpy()
    if minimum_error is not None:
        mask &= scores.groupby(["model", "day"]).absolute_error.transform("max").ge(minimum_error).to_numpy()
    if minimum_disagreement is not None:
        mask &= scores.nwp__disagreement.ge(minimum_disagreement).to_numpy()
    return scores.loc[mask]


def _rgba(hexadecimal, alpha):
    return "rgba({},{},{},{})".format(*(int(hexadecimal[i:i + 2], 16) for i in (1, 3, 5)), alpha)


def spaghetti(scores, models, metric="error"):
    models = list(models)
    if not models:
        return go.Figure()
    cols = min(2, len(models))
    rows = int(np.ceil(len(models) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=models, shared_xaxes=True, shared_yaxes=True)
    for j, model in enumerate(models):
        r, c = divmod(j, cols)
        where = dict(row=r + 1, col=c + 1)
        selected = scores.loc[scores.model.eq(model)].copy()
        selected["hour"] = -selected.minutes_left / 60
        col = color(model)
        for day, line in selected.groupby("day"):
            line = line.sort_values("hour")
            fig.add_trace(go.Scattergl(x=line.hour, y=line[metric], mode="lines", name=day,
                line=dict(color=_rgba(col, .20), width=1), showlegend=False,
                customdata=line.issue_at.dt.tz_convert(EASTERN).dt.strftime("%b %d %H:%M %Z"),
                hovertemplate="%{customdata}<br>%{y:.2f}<extra>%{fullData.name}</extra>"), **where)
        summary = selected.groupby("hour")[metric]
        for a, b, opacity, title in ((.1, .9, .10, "10th–90th percentile"), (.25, .75, .20, "Interquartile range")):
            lo, hi = summary.quantile(a), summary.quantile(b)
            fig.add_trace(go.Scatter(x=lo.index, y=lo, mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"), **where)
            fig.add_trace(go.Scatter(x=hi.index, y=hi, mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=_rgba(col, opacity), name=title, showlegend=j == 0), **where)
        for statistic, data, dash in (("Mean", summary.mean(), "dash"), ("Median", summary.median(), "solid")):
            fig.add_trace(go.Scatter(x=data.index, y=data, name=statistic, mode="lines",
                                     line=dict(color=col, width=2, dash=dash), showlegend=j == 0), **where)
        if metric == "error":
            fig.add_hline(y=0, line_width=2, line_color="#202322", **where)
    fig.update_xaxes(title_text="Hours relative to end of observation window", range=[-40.3, .3])
    fig.update_yaxes(title_text=METRICS[metric], matches="y")
    fig.update_layout(template="plotly_white", height=290 * rows + 100)
    return fig


def evolution(hourly, scores, models, metric):
    axis = scores.groupby("checkpoint").minutes_left.median().rename("lead").reset_index()
    selected = hourly.merge(axis, on="checkpoint").loc[lambda d: d.model.isin(models)].sort_values("lead", ascending=False)
    selected["hour"] = -selected.lead / 60
    return px.line(selected, x="hour", y=metric, color="model", markers=True, hover_name="checkpoint",
        color_discrete_map={m: color(m) for m in models}, template="plotly_white",
        labels={"hour": "Hours relative to end of observation window", metric: metric.upper()})


def archived_day(directory, day, model):
    path = Path(directory) / "archive" / model / day[:7] / "forecasts.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path, filters=[("day", "==", day)]).sort_values("issue_at")


def distribution_heatmap(rows, low=-50, high=130):
    selected = rows.loc[rows.available]
    if selected.empty:
        return go.Figure().update_layout(title="No forecast for this model and date")
    observed = selected.observed_extreme.dropna()
    assigned = np.concatenate(selected.pmf_outcomes.to_numpy())
    seen = np.r_[assigned, selected.actual.dropna().to_numpy(), observed.to_numpy()]
    bottom, top = int(seen.min()) - 1, int(seen.max()) + 1
    temps = np.arange(max(low - 1, bottom), min(high + 1, top) + 1)
    mass = np.zeros((len(temps), len(rows)))
    for j, row in enumerate(rows.itertuples()):
        if row.available:
            mass[np.asarray(row.pmf_outcomes) - temps[0], j] = row.pmf_probabilities
        else:
            mass[:, j] = np.nan
    x = rows.issue_at.dt.tz_convert(EASTERN).dt.strftime("%m-%d %H:%M %Z")
    outcome = [f"≤{low - 1}" if v == low - 1 else f"≥{high + 1}" if v == high + 1 else str(v) for v in temps]
    fig = go.Figure(go.Heatmap(x=x, y=temps, z=mass, text=np.repeat(np.array(outcome)[:, None], len(x), axis=1),
        colorscale="Teal", colorbar=dict(title="Probability"), hovertemplate="%{x}<br>%{text} °F<br>%{z:.1%}<extra></extra>"))
    fig.add_scatter(x=x, y=rows.actual, mode="lines", name="Official CLI", line=dict(color="#202322", dash="dash"))
    fig.add_scatter(x=x, y=rows.observed_extreme, mode="lines", name="Observed running extreme",
                    line=dict(color="#e36b27", width=3))
    fig.add_scatter(x=x, y=rows["median"], mode="lines", name="Predictive median",
                    line=dict(color="#7c366c", width=2))
    return fig.update_layout(template="plotly_white", yaxis_title="Settlement temperature (°F)",
                             xaxis_title="Forecast issuance (Eastern time)", yaxis=dict(tickmode="array",
                             tickvals=temps[::max(1, len(temps) // 12)], ticktext=outcome[::max(1, len(temps) // 12)]))


def fan_chart(rows, intervals=(50, 80, 90, 95)):
    fig = go.Figure()
    if rows.empty or not rows.available.any():
        return fig.update_layout(title="No forecast for this model and date")
    model = rows.model.iat[0]
    col = color(model)
    x = rows.issue_at.dt.tz_convert(EASTERN).dt.strftime("%m-%d %H:%M %Z")
    for interval in sorted(intervals, reverse=True):
        fig.add_scatter(x=x, y=rows[f"lower_{interval}"], mode="lines", line=dict(width=0), showlegend=False)
        fig.add_scatter(x=x, y=rows[f"upper_{interval}"], mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor=_rgba(col, .16), name=f"{interval}% interval")
    fig.add_scatter(x=x, y=rows["median"], mode="lines", line=dict(color=col, width=3), name=model)
    fig.add_scatter(x=x, y=rows.actual, mode="lines", name="Official CLI", line=dict(color="#202322", dash="dash"))
    return fig.update_layout(template="plotly_white", yaxis_title="Temperature (°F)", xaxis_title="Issuance (Eastern time)")


def snapshots(directory, day, models, issue_at):
    fig = go.Figure()
    for model in models:
        forecasts = archived_day(directory, day, model)
        if forecasts.empty:
            continue
        time = forecasts.loc[forecasts.issue_at.eq(issue_at) & forecasts.available]
        if time.empty:
            continue
        fig.add_bar(x=time.pmf_outcomes.iat[0], y=time.pmf_probabilities.iat[0], name=model, marker_color=color(model))
    return fig.update_layout(template="plotly_white", barmode="group", yaxis_title="Probability",
                             xaxis_title="Settlement temperature (°F)", title=str(issue_at.tz_convert(EASTERN)))


def trajectory_plot(directory, day, models, issue_at, verified, settings, running=None):
    fig = go.Figure()
    for model in models:
        path = Path(directory) / "archive" / model / day[:7] / "trajectories.parquet"
        if not path.exists():
            continue
        paths = pd.read_parquet(path, filters=[("target_date", "==", day), ("issue_at", "==", issue_at)])
        if paths.empty:
            continue
        for n, temperatures in enumerate(paths.temperature_f.iat[0]):
            fig.add_scatter(x=pd.to_datetime(paths.valid_utc_ns.iat[0], utc=True).tz_convert(EASTERN),
                y=temperatures, mode="lines", name=model, legendgroup=model, showlegend=n == 0,
                line=dict(color=_rgba(color(model), .35 if len(paths.temperature_f.iat[0]) > 1 else .95)))
    actual = verified.loc[verified.day.eq(day)]
    if not actual.empty:
        values = np.array(actual.verification.iat[0]).reshape(-1, len(settings["station_ids"]))[:, 0]
        time = pd.date_range(actual.start_at.iat[0], periods=len(values),
                             freq=f"{settings['trajectory_minutes']}min").tz_convert(EASTERN)
        fig.add_scatter(x=time, y=values, mode="lines", name="Archived KNYC readings", line=dict(color="#263332", width=3))
    if running is not None and len(running):
        fig.add_scatter(x=running.issue_at.dt.tz_convert(EASTERN), y=running.observed_extreme, mode="lines",
                        name="Observed running extreme", line=dict(color="#e36b27", dash="dash"))
    return fig.update_layout(template="plotly_white", yaxis_title="Temperature (°F)",
                             xaxis_title="Verification time (Eastern)")
