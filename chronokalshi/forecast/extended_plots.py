"""Presentation views for the full-calendar forecast report."""

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .extended_metrics import clock_slot
from .plots import _rgba, archived_day, filter_scores

COLORS = ["#3A63AD", "#268066", "#9B4B86", "#D06A34", "#7463A8", "#24889A", "#879535",
          "#A4464E", "#586775", "#6B7F95", "#874F32", "#A06284", "#3E7B77", "#7C7135"]
TICKS = [-14, -8, 0, 6, 10, 14, 18, 22, 25]
LABELS = ["10 AM<br>Previous day", "4 PM", "Midnight<br>Target day", "6 AM", "10 AM",
          "2 PM", "6 PM", "10 PM", "Window close"]
REGIMES = {"sea_breeze_proxy": "Sea breeze proxy", "cold_front_proxy": "Cold front proxy",
           "warm_front_proxy": "Warm front proxy", "clear_radiational_heating": "Clear-sky heating",
           "persistent_cloud": "Cloudy", "inversion_proxy": "Inversion proxy", "heat_wave": "Heat wave",
           "precipitation_reported": "Precipitation", "high_nwp_disagreement": "High NWP disagreement"}


def names(manifest, leaderboard):
    individual = manifest["constituents"]
    labels = {value: key for key, value in individual.items()}
    for row in leaderboard.loc[leaderboard.family.eq("raw_nwp")].itertuples():
        base = row.model.removesuffix("_full_trajectory")
        short = {"raw_ifs": "IFS HRES", "raw_gfs": "GFS", "raw_hrrr": "HRRR",
                 "raw_initialized_blend": "Initialized composite"}.get(base, base)
        suffix = " · full raw window" if row.model.endswith("_full_trajectory") else " + running extreme"
        labels[row.model] = short + suffix
    labels.update({"ensemble_equal": "Equal weights", "ensemble_static": "Static CRPS",
                   "ensemble_issuance": "Issuance dependent", "ensemble_regime": "Weather regime",
                   "ensemble_dynamic": "Joint dynamic"})
    labels[manifest["selected"]] += " (selected)"
    colors = {model: COLORS[i % len(COLORS)] for i, model in enumerate(labels)}
    colors[manifest["selected"]] = "#172E36"
    return labels, colors


def style(fig, title=None, *, height=500, time=True):
    fig.update_layout(template="plotly_white", title=title, height=height, font=dict(family="Arial", size=13),
                      margin=dict(l=65, r=32, t=70, b=112 if time else 65), legend=dict(orientation="h", y=-.17),
                      hoverlabel=dict(bgcolor="white"))
    if time:
        fig.update_xaxes(tickvals=TICKS, ticktext=LABELS, range=[-14.25, 25.25],
                         title_text="Forecast issuance · Eastern time")
    return fig


def band(fig, x, lo, hi, color, alpha=.13, name=None, where=None):
    pos = where or {}
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line_width=0, showlegend=False, hoverinfo="skip"), **pos)
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line_width=0, fill="tonexty", name=name,
        fillcolor=_rgba(color, alpha), showlegend=name is not None, hoverinfo="skip"), **pos)


def evolution(hourly, manifest, labels, colors):
    chosen, best = manifest["selected"], manifest["best_individual"]
    fig = go.Figure()
    for model in [*manifest["constituents"].values(), chosen]:
        line = hourly.loc[hourly.model.eq(model)].sort_values("slot")
        if model in (chosen, best):
            band(fig, line.slot, line.low, line.high, colors[model])
        fig.add_scatter(x=line.slot, y=line.crps, name=labels[model], mode="lines+markers",
                        marker_size=4 if model in (chosen, best) else 2.5,
                        line=dict(color=colors[model], width=3.7 if model in (chosen, best) else 1.6),
                        customdata=line[["dates", "forecasts"]].to_numpy(),
                        hovertemplate="%{y:.2f} °F<br>%{customdata[0]} target dates<extra>%{fullData.name}</extra>")
    fig.update_yaxes(title_text="Mean settlement CRPS (°F)", rangemode="tozero")
    return style(fig, "Out-of-sample CRPS by issuance")


def raw_evolution(hourly, skill, manifest, labels, colors):
    fig = go.Figure()
    nwp = hourly.loc[hourly.model.str.startswith("raw_")]
    for name, line in nwp.groupby("model"):
        paired = skill.loc[skill.reference.eq(name) & skill.grouping.eq("slot")].copy()
        paired["slot"] = pd.to_numeric(paired.window)
        # Join to the hourly schedule so gaps remain gaps instead of connecting sparse checkpoints.
        grid = pd.DataFrame({"slot": sorted(hourly.slot.unique())}).merge(paired, on="slot", how="left")
        for value, dash, suffix in (("baseline_crps", "solid", ""), ("crps", "dot", " · ensemble on same rows")):
            fig.add_scatter(x=grid.slot, y=grid[value], name=labels[name] + suffix, mode="lines+markers",
                line=dict(color=colors[name], dash=dash), marker_size=4, customdata=grid.dates,
                hovertemplate="%{y:.2f} °F<br>%{customdata} matched dates<extra>%{fullData.name}</extra>")
    fig.update_yaxes(title_text="Matched settlement CRPS (°F)", rangemode="tozero")
    return style(fig, "Initialized NWP forecasts on matched issuances")


def spaghetti(scores, models, labels, colors, metric, **filters):
    filtered = filter_scores(scores, **filters)
    subset = filtered.loc[filtered.model.isin(models)].copy()
    subset["slot"] = clock_slot(subset)
    columns = 2
    rows = math.ceil(len(models) / columns)
    fig = make_subplots(rows=rows, cols=columns, subplot_titles=[labels[m] for m in models],
                        shared_xaxes=True, shared_yaxes=True, vertical_spacing=.065)
    for i, model in enumerate(models):
        coords = {"row": i // columns + 1, "col": i % columns + 1}
        selected = subset.loc[subset.model.eq(model)].sort_values(["day", "issue_at"])
        x, y, days = [], [], []
        for day, daily in selected.groupby("day", sort=False):
            x.extend([*daily.slot, np.nan])
            y.extend([*daily[metric], np.nan])
            days.extend([day] * (len(daily) + 1))
        c = colors[model]
        fig.add_trace(go.Scattergl(x=x, y=y, text=days, mode="lines", name="Individual target dates",
            line=dict(color=_rgba(c, .14), width=1), showlegend=i == 0,
            hovertemplate="%{text}<br>%{y:.2f} °F<extra></extra>"), **coords)
        by_slot = selected.groupby("slot")[metric]
        for lo, hi, opacity, name in ((.10, .90, .12, "10th–90th percentiles"), (.25, .75, .23, "Interquartile range")):
            lower, upper = by_slot.quantile(lo), by_slot.quantile(hi)
            band(fig, lower.index, lower, upper, c, opacity, name if i == 0 else None, coords)
        for values, dash, name in ((by_slot.mean(), "dash", "Mean"), (by_slot.median(), "solid", "Median")):
            fig.add_trace(go.Scatter(x=values.index, y=values, mode="lines", name=name, showlegend=i == 0,
                         line=dict(color=c, width=2.6, dash=dash)), **coords)
        if metric == "error":
            fig.add_hline(y=0, line_width=1, line_color="#7E8990", **coords)
    title = {"crps": "Daily CRPS trajectories", "error": "Daily signed median errors"}[metric]
    bound = max(1., float(subset[metric].abs().max())) if len(subset) else 1.
    fig.update_yaxes(title_text="CRPS (°F)" if metric == "crps" else "Signed error (°F)", matches="y",
                    range=[0 if metric == "crps" else -bound * 1.03, bound * 1.03])
    style(fig, title, height=rows * 235 + 120)
    for r in range(1, rows):
        fig.update_xaxes(title_text=None, row=r)
    fig.update_layout(legend_y=-.09)
    return fig


def weight_area(weights, manifest, labels, colors, *, day=None):
    choices = ["static", "issuance", "regime", "dynamic"]
    models = list(manifest["constituents"].values())
    weights = weights.loc[weights.split.eq("test")].copy()
    if day:
        weights = weights.loc[weights.day.eq(day)].copy()
    weights["slot"] = clock_slot(weights)
    fig = make_subplots(rows=2, cols=2, shared_yaxes=True, shared_xaxes=True,
                        subplot_titles=[labels[f"ensemble_{name}"] for name in choices], vertical_spacing=.17)
    for j, name in enumerate(choices):
        grouped = weights.loc[weights.variant.eq(name)].groupby("slot")[models].mean()
        for model in models:
            fig.add_trace(go.Scatter(x=grouped.index, y=grouped[model], mode="lines", stackgroup=name,
                name=labels[model], line=dict(color=colors[model], width=.5), fillcolor=colors[model],
                showlegend=j == 0, hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>"),
                row=j // 2 + 1, col=j % 2 + 1)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="Distribution weight")
    style(fig, f"Actual blend weights · {day}" if day else "Mean blend weights · full test year", height=685)
    fig.update_layout(legend_y=-.17)
    fig.update_xaxes(title_text=None, row=1)
    return fig


def weight_heatmap(weights, manifest, labels):
    models = list(manifest["constituents"].values())
    selected = weights.loc[weights.split.eq("test") & weights.variant.eq("dynamic")]
    means = selected.groupby(["available_regime", "day"])[models].mean().groupby("available_regime").mean()
    count = selected.groupby("available_regime").day.nunique()
    fig = px.imshow(means.to_numpy(), x=[labels[m] for m in models],
        y=[f"{r.replace('_', ' ')} ({count[r]} days)" for r in means.index],
        color_continuous_scale="Teal", zmin=0, zmax=1, text_auto=".0%",
        labels=dict(color="Average weight", y="Issuance-time regime"))
    return style(fig, "Joint dynamic pool by issuance-time regime", time=False, height=410)


def incremental(skill, manifest, labels, colors):
    fig = go.Figure()
    table = skill.loc[skill.grouping.eq("slot")].copy()
    table["slot"] = pd.to_numeric(table.window)
    for model in [manifest["best_individual"], "ensemble_equal", "ensemble_static", "ensemble_issuance"]:
        rows = table.loc[table.reference.eq(model)].sort_values("slot")
        if rows.empty:
            continue
        if model == manifest["best_individual"]:
            band(fig, rows.slot, rows.low, rows.high, colors[model])
        fig.add_scatter(x=rows.slot, y=rows.improvement, name=labels[model], mode="lines+markers",
                        marker_size=3, line_color=colors[model], customdata=rows[["pct", "dates"]],
                        hovertemplate="%{y:+.2f} °F · %{customdata[0]:+.1f}%<br>%{customdata[1]} days<extra>%{fullData.name}</extra>")
    fig.add_hline(y=0, line_color="#7E8990", line_dash="dot")
    fig.update_yaxes(title_text="CRPS reduction from reference (°F)")
    return style(fig, "Incremental skill of the selected ensemble")


def calibration(scores, models, labels, colors):
    levels = [50, 80, 90, 95]
    fig = go.Figure(go.Scatter(x=np.array(levels) / 100, y=np.array(levels) / 100,
        mode="lines", name="Nominal coverage", line=dict(color="#7E8990", dash="dot")))
    coverage = [f"covered_{n}" for n in levels]
    daily = scores.loc[scores.model.isin(models)].groupby(["model", "day"])[coverage].mean()
    for model, group in daily.groupby(level="model"):
        fig.add_scatter(x=np.array(levels) / 100, y=group[coverage].mean(), mode="lines+markers", marker_size=6,
                        name=labels.get(model, model), line_color=colors.get(model, "#737981"),
                        hovertemplate="Nominal %{x:.0%}<br>Observed %{y:.1%}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title="Nominal interval coverage", tickformat=".0%", range=[.46, .99])
    fig.update_yaxes(title="Empirical coverage", tickformat=".0%", range=[0, 1.02])
    return style(fig, "Prediction interval calibration", time=False, height=425)


def distributions(root, day, models, labels, colors, target="max"):
    data = [archived_day(root, day, m) for m in models]
    populated = [table.loc[table.available] for table in data if len(table) and table.available.any()]
    if not populated:
        raise ValueError("No distributions for the selected date and models")
    bounds = np.concatenate([np.concatenate(table.pmf_outcomes.to_numpy()) for table in populated])
    actuals = pd.concat(populated).actual.dropna()
    measured = pd.concat(populated).observed_extreme.dropna()
    values = np.r_[bounds, actuals, measured]
    low, high = math.floor(values.min()) - 1, math.ceil(values.max()) + 1
    grid = np.arange(low, high + 1)
    fig = make_subplots(rows=2, cols=len(models), shared_xaxes=True, shared_yaxes=True,
                        subplot_titles=[labels.get(m, m) for m in models], vertical_spacing=.12)
    fig.layout.coloraxis = dict(colorscale="Teal", cmin=0, cmax=1, colorbar=dict(title="Mass", len=.44, y=.78))
    for j, (model, table) in enumerate(zip(models, data)):
        if table.empty:
            continue
        x = clock_slot(table).to_numpy(copy=True)
        # Display both fall-back issues at distinct positions around the same Eastern hour.
        repeated = pd.Series(x).duplicated(keep=False).to_numpy()
        if repeated.any():
            for slot in np.unique(x[repeated]):
                positions = np.flatnonzero(x == slot)
                x[positions] += np.linspace(-.21, .21, len(positions))
        c = colors.get(model, COLORS[0])
        z = np.full((len(table), len(grid)), np.nan)
        for i, row in enumerate(table.itertuples()):
            if row.available:
                z[i] = 0
                z[i, np.asarray(row.pmf_outcomes) - low] = row.pmf_probabilities
        clock = table.issue_at.dt.tz_convert("America/New_York").dt.strftime("%b %d %H:%M %Z")
        fig.add_trace(go.Heatmap(x=x, y=grid, z=z.T, coloraxis="coloraxis",
            customdata=np.broadcast_to(clock.to_numpy(), z.T.shape),
            hovertemplate="%{customdata}<br>%{y} °F · %{z:.1%}<extra></extra>"), row=1, col=j + 1)
        for p, a in ((90, .15), (80, .23), (50, .29)):
            band(fig, x, table[f"lower_{p}"], table[f"upper_{p}"], c, a,
                 f"{p}% prediction interval" if j == 0 else None, dict(row=2, col=j + 1))
        for r in (1, 2):
            for column, label, lc, dash in (("actual", "Official CLINYC", "#15191C", "dash"),
                ("observed_extreme", f"Running {'maximum' if target == 'max' else 'minimum'}", "#D96A3C", "solid"),
                ("median", "Predictive median", "#593373" if r == 1 else c, "solid")):
                fig.add_trace(go.Scatter(x=x, y=table[column], name=label, showlegend=j == 0 and r == 2,
                    mode="lines", line=dict(color=lc, dash=dash, width=2),
                    customdata=table.issue_at.dt.tz_convert("America/New_York").dt.strftime("%b %d %H:%M %Z"),
                    hovertemplate="%{customdata}<br>%{y:.1f} °F<extra>%{fullData.name}</extra>"),
                    row=r, col=j + 1)
    fig.update_yaxes(range=[low, high], title_text="Temperature (°F)", col=1)
    style(fig, f"Settlement distribution · {day}", height=720)
    fig.update_xaxes(title_text=None, row=1)
    fig.update_layout(legend_y=-.16)
    return fig


def regime_heatmap(regime, models, labels):
    filtered = regime.loc[regime.regime.isin(REGIMES) & regime.model.isin(models)].copy()
    def detail(row):
        bounds = (f"95% interval for reduction [{row.low:+.2f}, {row.high:+.2f}] °F"
                  if np.isfinite(row.low) else "Too few dates for a 95% interval")
        return f"{row.dates} matched days · {row.forecasts} issues<br>CRPS {row.crps:.2f} °F<br>{bounds}"

    filtered["hover"] = filtered.apply(detail, axis=1)
    matrix = filtered.pivot(index="regime", columns="model", values="pct").reindex(index=REGIMES, columns=models)
    hover = filtered.pivot(index="regime", columns="model", values="hover").reindex(index=REGIMES, columns=models)
    bound = max(3, float(np.nanmax(np.abs(matrix))))
    fig = go.Figure(go.Heatmap(x=[labels[m] for m in models], y=[REGIMES[i] for i in matrix.index], z=matrix,
        customdata=hover, texttemplate="%{z:+.1f}%", colorscale="BrBG", zmin=-bound, zmax=bound,
        colorbar=dict(title="CRPS skill (%)"),
        hovertemplate="%{y}<br>%{x}<br>%{z:+.1f}%<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, "Weather regime skill relative to the validation-selected individual", time=False, height=470)


def leaderboard(leaderboard, windows, regime):
    columns = ["model", "crps", "mae", "rmse", "bias", "coverage_90", "width_90", "availability", "dates", "single_ms", "batch_ms"]
    titles = ["Model", "CRPS °F", "MAE °F", "RMSE °F", "Bias °F", "90% cover", "90% width °F",
              "Available", "Dates", "Single ms", "Batch ms"]
    def cells(table):
        shown = table.reindex(columns=columns).sort_values("crps").copy()
        for key in columns[1:]:
            fmt = "{:.1%}" if key in ("coverage_90", "availability") else "{:.0f}" if key == "dates" else "{:.2f}"
            shown[key] = shown[key].map(lambda value: "—" if pd.isna(value) else fmt.format(value))
        return [shown[c].tolist() for c in columns]
    overall = leaderboard.loc[leaderboard.family.ne("raw_nwp")]
    windows = windows.loc[windows.family.ne("raw_nwp")]
    regime = regime.loc[regime.family.ne("raw_nwp")]
    options = {"Overall": overall}
    options.update({name: rows for name, rows in windows.groupby("stage")})
    options.update({f"Regime · {text}": regime.loc[regime.regime.eq(key)] for key, text in REGIMES.items()})
    options["Initialized NWP · own coverage"] = leaderboard.loc[leaderboard.family.eq("raw_nwp")]
    fig = go.Figure(go.Table(columnwidth=[3, *([1] * (len(columns) - 1))], header=dict(values=titles,
        fill_color="#173944", font=dict(color="white"), align="left", height=30),
        cells=dict(values=cells(overall), fill_color=[["#F3F7F7", "#FFFFFF"] * (len(leaderboard) // 2 + 1)],
                   align="left", height=24)))
    fig.update_layout(updatemenus=[dict(x=0., y=1.07, xanchor="left",
        buttons=[dict(label=name, method="restyle", args=[{"cells.values": [cells(table)]}])
                 for name, table in options.items()])])
    return style(fig, time=False, height=max(550, 24 * len(leaderboard) + 100))
