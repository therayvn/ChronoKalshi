"""Plotly views of matched market verification and exchange audit data."""

from zlib import crc32

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .market_evaluation import MARKET
from .market_models import CORE

COLORS = {MARKET: "#171f32", **dict(zip(CORE,
    ["#146fbd", "#a54c22", "#7b43a5", "#008879", "#b52e5f", "#976920", "#58667a", "#2e8a34", "#cf651f"]))}
PALETTE = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24


def color(model):
    return COLORS.get(model, PALETTE[crc32(model.encode()) % len(PALETTE)])


def hour_label(hour):
    day, clock = divmod(int(hour), 24)
    prefix = "Prev " if day == -1 else "Next " if day == 1 else ""
    return f"{prefix}{clock:02d}:00"


def layout(fig, title, y=None, *, height=500, hourly=False):
    fig.update_layout(title=title, template="plotly_white", height=height,
                      margin=dict(l=58, r=24, t=70, b=58),
                      font=dict(size=13, color="#202838"), yaxis_title=y,
                      legend=dict(groupclick="togglegroup", itemsizing="constant"))
    if hourly:
        hours = list(range(-24, 27, 3))
        fig.update_xaxes(title="Issue hour in New York", tickmode="array", tickvals=hours,
                         ticktext=[hour_label(h) for h in hours], tickangle=-28)
    return fig


def hourly_lines(hourly, metric, title, *, reference=False):
    fig = go.Figure()
    if hourly.empty:
        return layout(fig, title)
    for name, data in hourly.groupby("model", sort=False):
        data = data.sort_values("hour")
        visible = True if name in CORE else "legendonly"
        baseline = "kalshi_" + metric
        lo, hi = metric + "_lo", metric + "_hi"
        errors = dict(type="data", array=(data[hi] - data[metric]).clip(lower=0),
                      arrayminus=(data[metric] - data[lo]).clip(lower=0), thickness=1, width=2) if hi in data and visible is True else None
        custom = data[["n_days", "n_issues", baseline if reference else "crps_gain"]].to_numpy()
        extra = "Matched Kalshi %{customdata[2]:.3f}" if reference else "CRPS gain %{customdata[2]:.3f} °F"
        fig.add_scatter(x=data.hour, y=data[metric], name=name, legendgroup=name, visible=visible,
                        mode="lines+markers", line=dict(color=color(name), width=2),
                        marker=dict(size=4), error_y=errors, customdata=custom,
                        hovertemplate="%{y:.3f}<br>%{customdata[0]} dates · %{customdata[1]} issues<br>" + extra)
    if reference:
        # Only add a global line if all model curves are scored on the same hour-by-hour keys.
        if hourly.groupby("hour")[baseline].nunique().max() == 1:
            market = hourly.drop_duplicates("hour").sort_values("hour")
            fig.add_scatter(x=market.hour, y=market[baseline], name=MARKET, mode="lines+markers",
                            line=dict(color=color(MARKET), width=3), marker=dict(size=4))
        else:
            for name in [n for n in CORE if n in set(hourly.model)]:
                data = hourly.loc[hourly.model.eq(name)].sort_values("hour")
                fig.add_scatter(x=data.hour, y=data[baseline], name=f"Kalshi on {name} dates", legendgroup=name,
                                showlegend=False, mode="lines", line=dict(color=color(name), width=1, dash="dot"),
                                hovertemplate="Matched Kalshi %{y:.3f}")
    else:
        fig.add_hline(y=0, line_dash="dot", line_color="#636e82")
    suffix = " (%)" if metric == "pct_days_win" else " (°F)" if metric == "crps" else ""
    return layout(fig, title, metric.replace("_", " ").capitalize() + suffix, hourly=True)


def heatmap(table, *, value, rows="model", cols="hour", title, minimum=20, page_size=25):
    fig = go.Figure()
    if table.empty:
        return layout(fig, title)
    groups = list(dict.fromkeys(table[rows]))
    if rows == "model":
        groups = [name for name in CORE if name in groups] + [name for name in groups if name not in CORE]
    pages = [groups[i:i + page_size] for i in range(0, len(groups), page_size)]
    bins = list(dict.fromkeys(table[cols])) if cols != "hour" else sorted(table.hour.unique())
    limit = table.loc[table.n_days.ge(minimum), value].abs().quantile(.9)
    limit = max(.05, limit) if pd.notna(limit) else .5
    for idx, names in enumerate(pages):
        take = table.loc[table[rows].isin(names)]
        pivot = take.pivot(index=rows, columns=cols, values=value).reindex(index=names, columns=bins)
        count = take.pivot(index=rows, columns=cols, values="n_days").reindex_like(pivot)
        issues = take.pivot(index=rows, columns=cols, values="n_issues").reindex_like(pivot)
        scales = dict(colorscale="Blues", zmin=0, zmax=100) if value == "pct_days_win" else dict(
            colorscale="RdBu", zmid=0, zmin=-limit, zmax=limit)
        fig.add_heatmap(x=[hour_label(x) for x in bins] if cols == "hour" else bins, y=names,
                        z=pivot.where(count.ge(minimum)).to_numpy(), customdata=np.stack([count, issues], axis=-1),
                        visible=idx == 0, colorbar=dict(title=value.replace("_", " ")), **scales,
                        hovertemplate="%{y}<br>%{x}<br>%{z:.3f}<br>%{customdata[0]} dates · %{customdata[1]} issues<extra></extra>")
    if len(pages) > 1:
        buttons = [dict(label=f"Models {i * page_size + 1}–{i * page_size + len(names)}", method="update",
                        args=[{"visible": [i == j for j in range(len(pages))]}]) for i, names in enumerate(pages)]
        fig.update_layout(updatemenus=[dict(buttons=buttons, x=1., xanchor="right", y=1.13)])
    fig.update_yaxes(autorange="reversed", automargin=True)
    return layout(fig, title, height=max(420, 26 * min(len(groups), page_size) + 135))


def cumulative(frame):
    daily = frame.groupby(["model", "day"], as_index=False).agg(gain=("crps_gain", "mean"), n_issues=("hour", "size"))
    daily = daily.sort_values("day")
    daily["cumulative_gain"] = daily.groupby("model").gain.cumsum()
    fig = go.Figure()
    for name, group in daily.groupby("model"):
        fig.add_scatter(x=group.day, y=group.cumulative_gain, name=name, mode="lines",
                        visible=True if name in CORE else "legendonly", line=dict(color=color(name)),
                        customdata=group.n_issues, hovertemplate="%{y:.2f} °F · %{customdata} matched issues that day")
    fig.add_hline(y=0, line_dash="dot", line_color="#636e82")
    return layout(fig, "Cumulative CRPS gain over Kalshi", "Sum of daily mean gains (°F)")


def reliability(table):
    fig = go.Figure()
    if table.empty:
        return layout(fig, "Contract probability calibration")
    available = sorted(table.hour.unique())
    initial = min(available, key=lambda h: abs(h - 12))
    models = list(dict.fromkeys(table.model))
    for hour in available:
        for name in models:
            data = table.loc[table.model.eq(name) & table.hour.eq(hour)]
            if data.empty:
                continue
            selected = name == MARKET or name in CORE
            fig.add_scatter(x=data.predicted, y=data.observed, name=name, legendgroup=name,
                            visible=(True if selected else "legendonly") if hour == initial else False,
                            mode="lines+markers", line=dict(color=color(name)), marker=dict(size=5),
                            meta=[hour, selected], customdata=data[["n_contracts", "n_days"]],
                            hovertemplate="Forecast %{x:.2f}<br>Observed %{y:.2f}<br>%{customdata[0]} contracts · %{customdata[1]} dates")
    n_data = len(fig.data)
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False, line=dict(color="#748092", dash="dot"))
    buttons = [dict(label=hour_label(h), method="update", args=[{
        "visible": [((True if trace.meta[1] else "legendonly") if trace.meta[0] == h else False)
                    for trace in fig.data[:n_data]] + [True]}]) for h in available]
    fig.update_layout(updatemenus=[dict(buttons=buttons, active=available.index(initial), x=.2, y=1.1)])
    fig.update_xaxes(title="Predicted YES probability", range=[0, 1])
    fig.update_yaxes(range=[0, 1])
    return layout(fig, "Contract probability calibration by issuance hour", "Observed YES frequency")


def case_figures(frame, market, contract_prices, day):
    base = market.loc[market.day.eq(day)].sort_values("issue_at")
    select = frame.loc[frame.day.eq(day) & frame.model.isin(CORE)].sort_values("issue_at")
    if base.empty:
        raise ValueError(f"No complete market data for {day}")
    base_local = base.issue_et.dt.strftime("%m-%d %H:%M %z")
    actual = base.actual.iat[0]
    fig = go.Figure()
    fig.add_scatter(x=base_local, y=base["mean"], name=MARKET, line=dict(color=color(MARKET), width=3))
    for name, data in select.groupby("model"):
        local = data.issue_at.dt.tz_convert("America/New_York").dt.strftime("%m-%d %H:%M %z")
        fig.add_scatter(x=local, y=data["mean"], name=name, line=dict(color=color(name)))
    fig.add_hline(y=actual, line_dash="dot", annotation_text=f"Official high {actual:g} °F")
    fig.update_xaxes(tickangle=-35, nticks=12)
    trajectories = layout(fig, f"Expected high on {day}", "Degrees Fahrenheit")

    prominent = [model for model in CORE if model in select.model.unique()][:3]
    probs = make_subplots(rows=len(prominent) + 1, cols=1, shared_xaxes=True,
                          subplot_titles=[MARKET, *prominent], vertical_spacing=.09)
    for i, name in enumerate([MARKET, *prominent], start=1):
        part = base if name == MARKET else select.loc[select.model.eq(name)]
        local = part.issue_at.dt.tz_convert("America/New_York").dt.strftime("%m-%d %H:%M %z")
        z = np.stack(part.p).T
        probs.add_heatmap(x=local, y=base.tickers.iat[0], z=z, coloraxis="coloraxis",
                          hovertemplate="%{x}<br>%{y}<br>Probability %{z:.2f}<extra></extra>", row=i, col=1)
    probs.update_layout(coloraxis=dict(colorscale="Blues", cmin=0, cmax=1, colorbar=dict(title="Probability")))
    probs.update_xaxes(tickangle=-30, nticks=12)
    distributions = layout(probs, f"Forecast distributions on {day}", height=210 * (1 + len(prominent)) + 100)

    prices = contract_prices.loc[contract_prices.day.eq(day)].sort_values(["issue_at", "low"])
    ladder = make_subplots(rows=1, cols=2, column_widths=[.79, .21],
                           subplot_titles=["Pre-close archived prices", "Official YES payout"])
    for ticker, group in prices.groupby("ticker", sort=False):
        local = group.issue_at.dt.tz_convert("America/New_York").dt.strftime("%m-%d %H:%M %z")
        shade = color(ticker)
        ladder.add_scatter(x=local, y=100 * group.bid_ask_midpoint, name=ticker, legendgroup=ticker,
                           line=dict(color=shade), row=1, col=1)
        ladder.add_scatter(x=local, y=100 * group.last_traded_price, name=f"{ticker} last trade",
                           legendgroup=ticker, showlegend=False, line=dict(color=shade, dash="dot"), row=1, col=1)
        ladder.add_bar(x=[ticker], y=[100 * group.terminal_yes_payout.iat[0]], name=ticker, legendgroup=ticker,
                       showlegend=False, marker_color=shade, row=1, col=2)
    ladder.update_xaxes(tickangle=-35, nticks=10)
    ladder.update_yaxes(title="YES price (¢)", range=[0, 103], row=1, col=1)
    ladder.update_yaxes(title="Settlement payout (¢)", range=[0, 103], row=1, col=2)
    return trajectories, distributions, layout(ladder, f"Hourly prices and separate settlement cash values on {day}", height=560)


def weight_lines(weights):
    fig = go.Figure()
    if weights.empty:
        return layout(fig, "Model weights fitted by issuance hour")
    frame = weights.loc[weights.strategy.eq("Hour")].assign(group=lambda x: x.group.astype(int))
    for name, data in frame.groupby("model"):
        data = data.sort_values("group")
        fig.add_scatter(x=data.group, y=data.weight, name=name, line=dict(color=color(name)),
                        customdata=data.fit_dates, hovertemplate="%{y:.2f} model weight · %{customdata} fit dates")
    fig.update_yaxes(range=[0, 1])
    return layout(fig, "Model weights fitted by issuance hour", "Weight on model", hourly=True)


def quality_plots(anomalies, hourly):
    by_reason = anomalies.groupby("anomaly", as_index=False).agg(
        rows=("occurrences", "sum"), events=("event_ticker", "nunique")).sort_values("rows")
    audit = px.bar(by_reason, x="rows", y="anomaly", orientation="h", hover_data=["events"],
                   color_discrete_sequence=["#28668a"], log_x=True)
    audit.update_xaxes(title="Occurrences (log scale)")
    audit.update_yaxes(title="", automargin=True)
    frame = hourly.assign(complete=hourly.complete.astype(int),
                          missing=hourly.missing_contracts.gt(0).astype(int),
                          stale=hourly.stale_contracts.gt(0).astype(int),
                          wide=hourly.wide_or_empty.gt(0).astype(int),
                          fallback=hourly.trade_fallbacks.gt(0).astype(int))
    quality = frame.groupby("hour", as_index=False)[["complete", "missing", "stale", "wide", "fallback"]].mean()
    plot = px.line(quality, x="hour", y=["complete", "missing", "stale", "wide", "fallback"])
    plot.update_yaxes(tickformat=".0%")
    plot.update_layout(legend_title_text="")
    return layout(audit, "Settlement and historical price audit", height=550), layout(
        plot, "Market data quality by issuance hour", "Fraction of eligible hours", hourly=True)
