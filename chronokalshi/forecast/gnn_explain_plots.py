"""Plotly figures used by the GNN explainability notebook."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .gnn_diagnostics import EVENTS
from .gnn_explainability import KEY, archive_mass


COLORS = {"tcn_knyc": "#777777", "tcn_network": "#7554a3", "stgnn_static": "#36679b",
          "stgnn_dynamic": "#07857b", "stgnn_stitched": "#d27c21", "mos_stgnn_stitched": "#ac5152",
          "matched_tcn": "#7554a3", "matched_dynamic": "#07857b", "matched_nwp": "#d27c21",
          "matched_static": "#36679b", "raw_initialized_blend": "#777777",
          "xgboost_full_extended": "#ac5152"}
REGIMES = {
    "Sea-breeze proxy": "sea_breeze_proxy", "Cold front proxy": "cold_front_proxy",
    "Warm front proxy": "warm_front_proxy", "Radiational heating": "clear_radiational_heating",
    "Surface inversion proxy": "inversion_proxy",
}
SCORED = ("crps", "mean", "median", "variance", "entropy", "upper_tail", "lower_tail", "width_90", "actual_mass")


def architecture():
    fig = go.Figure()
    boxes = [(0, 2, "24 hourly steps per station<br>11 observations + 11 presence flags"),
             (2, 2, "Shared causal TCN<br>Dilations 1 and 2 · width 24"),
             (4, 2, "Station state · width 24<br>TCN + geography + optional NWP"),
             (6, 2, "Directed attention pool<br>Station → KNYC · one layer"),
             (8, 2, "KNYC decoder<br>Local state + pooled state + 5 auxiliaries"),
             (4, .5, "Edge input · 10 static + 3 dynamic<br>Hidden layer 12 → scalar edge bias"),
             (8, .5, "11 quantiles → 101 samples<br>Running-extreme bound → integer PMF")]
    for x, y, label in boxes:
        fig.add_shape(type="rect", x0=x-.89, x1=x+.89, y0=y-.32, y1=y+.32,
                      fillcolor="#e4f2ef", line_color="#07857b")
        fig.add_annotation(x=x, y=y, text=label, font_size=10, showarrow=False)
    for ox, oy, dx, dy in [(0, 2, 2, 2), (2, 2, 4, 2), (4, 2, 6, 2), (6, 2, 8, 2),
                           (4.89, .5, 6, 1.67), (8, 1.67, 8, .82)]:
        horizontal = oy == dy
        fig.add_annotation(x=dx-.90 if horizontal else dx, y=dy, ax=ox+.90 if horizontal else ox,
                           ay=oy, xref="x", yref="y", axref="x", ayref="y",
                           text="", showarrow=True, arrowhead=3, arrowcolor="#36679b")
    return fig.update_layout(height=290, title="Archived dynamic GNN forward pass", template="plotly_white",
                             xaxis=dict(range=[-1, 9], visible=False), yaxis=dict(range=[0, 2.6], visible=False),
                             margin=dict(l=5, r=5, b=10, t=45))


def error_bar(rows, title, *, label="model"):
    data = rows.dropna(subset=["delta"]).sort_values("delta")
    fig = go.Figure(go.Bar(x=data.delta, y=data[label], orientation="h",
        marker_color=np.where(data.delta < 0, "#07857b", "#d27c21"),
        error_x=dict(type="data", symmetric=False, array=(data.high-data.delta).clip(lower=0),
                     arrayminus=(data.delta-data.low).clip(lower=0)),
        customdata=data[["dates", "issues"]], hovertemplate="%{y}<br>%{x:.3f}°F<br>"
        "%{customdata[0]} dates / %{customdata[1]} forecasts<extra></extra>"))
    fig.add_vline(x=0, line_color="#536677")
    return fig.update_layout(template="plotly_white", title=title, xaxis_title="Paired CRPS change (°F)",
                             height=max(320, 30*len(data)+80), margin=dict(l=10, r=15, b=35, t=55))


def skill_evolution(scores, metadata, names, *, title):
    tables = []
    for name in names:
        if name not in scores:
            continue
        rows = (scores[name][[*KEY, "crps"]].merge(metadata[[*KEY, "slot"]], on=KEY)
                .groupby(["slot", "day"]).crps.mean().reset_index())
        tables.append(rows.groupby("slot").crps.agg(["mean", "count"]).reset_index().assign(model=name))
    fig = px.line(pd.concat(tables), x="slot", y="mean", color="model", markers=True, hover_data=["count"],
                  color_discrete_map=COLORS, labels={"mean": "CRPS (°F)", "slot": "Eastern issuance slot"},
                  title=title, template="plotly_white")
    return slot_ticks(fig)


def slot_ticks(fig):
    return fig.update_xaxes(tickmode="array", tickvals=[-14, -8, 0, 6, 12, 18, 25],
        ticktext=["Prior 10 AM", "Prior 4 PM", "12 AM", "6 AM", "Noon", "6 PM", "Endpoint"])


def heatmap(table, index, column, value, title, *, signed=False, xslot=False):
    z = table.pivot(index=index, columns=column, values=value)
    counts = table.pivot(index=index, columns=column, values="dates").reindex_like(z) if "dates" in table else z*0
    fig = go.Figure(go.Heatmap(x=z.columns.tolist(), y=z.index.tolist(), z=z.to_numpy(),
        customdata=counts.to_numpy(), colorscale="BrBG" if signed else "Viridis",
        zmid=0 if signed else None, hovertemplate="%{y}<br>%{x}<br>%{z:.3f}"
        + ("<br>%{customdata} days" if "dates" in table else "") + "<extra></extra>"))
    fig.update_layout(title=title, template="plotly_white", height=max(340, 23*len(z)+110), xaxis_title=column)
    return slot_ticks(fig) if xslot else fig


def _geo_layout(fig, geo, title):
    lat, lon = geo.latitude, geo.longitude
    return fig.update_layout(template="plotly_white", title=title, height=540,
        xaxis=dict(title="Longitude (°E)", range=[lon.min()-.12, lon.max()+.12]),
        yaxis=dict(title="Latitude (°N)", range=[lat.min()-.12, lat.max()+.12],
                   scaleanchor="x", scaleratio=1/np.cos(np.deg2rad(lat.mean()))),
        margin=dict(l=45, r=20, t=90, b=65), showlegend=False)


def _nodes(geo):
    target = geo.station.eq("KNYC")
    return go.Scatter(x=geo.longitude, y=geo.latitude, text=geo.station, mode="markers+text",
        textposition="top center", marker=dict(color=np.where(target, "#a43e45", "#183b57"),
        size=np.where(target, 15, 9), symbol=np.where(target, "diamond", "circle")),
        hovertemplate="%{text}<extra></extra>")


def importance_map(geo, table):
    fig = go.Figure()
    stations = geo.loc[geo.station.ne("KNYC")]
    fig.add_trace(_nodes(geo.loc[geo.station.eq("KNYC")]))
    groups = list(table.groupby("cohort", sort=False))
    for idx, (label, rows) in enumerate(groups):
        m = stations.merge(rows, on="station")
        fig.add_trace(go.Scatter(x=m.longitude, y=m.latitude, text=m.station, mode="markers+text",
            textposition="top center", visible=idx == 0, customdata=m[["delta", "dates", "low", "high"]],
            marker=dict(size=10+52*np.sqrt(abs(m.delta)), color=np.where(m.delta > 0, "#07857b", "#d27c21"),
                        line=dict(color="white", width=1)),
            hovertemplate="%{text}<br>ΔCRPS %{customdata[0]:.3f}°F<br>%{customdata[1]} dates"
                         "<br>95% CI [%{customdata[2]:.3f}, %{customdata[3]:.3f}]<extra></extra>"))
    buttons = [dict(label=label, method="update", args=[{"visible": [True, *[j == i for j in range(len(groups))]]}])
               for i, (label, _) in enumerate(groups)]
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.16, xanchor="left")])
    return _geo_layout(fig, geo, "Station removal at inference · marker area increases with |ΔCRPS|")


def _arrows(data, geo, strength="attention"):
    stations = geo.set_index("station")
    arrows = []
    for edge in data.loc[data.origin.ne(data.destination)].itertuples():
        x0, y0 = stations.loc[edge.origin, ["longitude", "latitude"]]
        x1, y1 = stations.loc[edge.destination, ["longitude", "latitude"]]
        value = getattr(edge, strength)
        influence = edge.signed_median_influence_f
        color = "#a2aab1" if not np.isfinite(influence) or abs(influence) < .01 else (
            "#07857b" if influence > 0 else "#c76629")
        dx, dy = (x1-x0)*.82, (y1-y0)*.82
        angle = np.degrees(np.arctan2(dx*np.cos(np.deg2rad(y0)), dy))
        arrows.append(go.Scatter(x=[x0, x0+dx], y=[y0, y0+dy], mode="lines+markers",
             line=dict(width=1 + 15 * max(0., value), color=color),
             marker=dict(size=[0, 10], symbol="arrow", angle=angle, color=color),
             text=[f"{edge.origin} → {edge.destination}<br>{strength} {value:.3f}<br>"
                   f"Median influence {influence:+.2f}°F"]*2, hovertemplate="%{text}<extra></extra>"))
    return arrows


def graph_regimes(geo, edge, metadata):
    active = edge.merge(metadata[[*KEY, *EVENTS]], on=KEY, validate="many_to_one")
    cohorts = {label: active.loc[active.wind.eq(label)] for label in
               ("Westerly", "Easterly", "Northerly", "Southerly", "Calm")}
    cohorts.update({label: active.loc[active[field]] for label, field in REGIMES.items()})
    fig = go.Figure(data=[_nodes(geo)])
    blocks = []
    for label, rows in cohorts.items():
        if rows.empty:
            continue
        metrics = ["attention", "distance_weight", "wind_weight", "signed_median_influence_f"]
        aggregate = rows.groupby(["day", "origin", "destination"])[metrics].mean().groupby(
            ["origin", "destination"])[metrics].mean().reset_index()
        for method in ("attention", "wind_weight", "distance_weight"):
            arrows = _arrows(aggregate, geo, method)
            if method != "attention":
                for arrow in arrows:
                    arrow.line.color = "#6b7882"
                    arrow.marker.color = "#6b7882"
            begin = len(fig.data)
            for arrow in arrows:
                arrow.visible = not blocks
                fig.add_trace(arrow)
            blocks.append((f"{label} · {method} · {rows.day.nunique()} dates", begin, len(fig.data)))
    fig.update_layout(updatemenus=[dict(x=0, y=1.18, buttons=[
        dict(label=label, method="update", args=[{"visible": [True, *[a <= j < b for j in range(1, len(fig.data))]]}])
        for label, a, b in blocks])])
    return _geo_layout(fig, geo, "Directed weather graph · green raises median, orange lowers it")


def graph_day(geo, edge, day):
    rows = edge.loc[edge.day.eq(day)]
    if rows.empty:
        raise ValueError(f"No graph data for {day}")
    groups = list(rows.groupby("issue_at"))
    labels = [stamp.tz_convert("America/New_York").strftime("%b %d %H:%M %Z") for stamp, _ in groups]
    frames = [go.Frame(name=label, data=_arrows(part, geo), traces=list(range(len(geo)-1)))
              for label, (_, part) in zip(labels, groups)]
    fig = go.Figure(data=[*frames[0].data, _nodes(geo)], frames=frames)
    fig.update_layout(sliders=[dict(currentvalue={"prefix": "Issuance "}, steps=[
        dict(label=label, method="animate", args=[[label], {"mode": "immediate",
                            "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}])
        for label in labels])])
    return _geo_layout(fig, geo, f"{day} · KNYC attention and signed station-removal influence")


def projections(rows):
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        "Edge scorer · PCA", "Edge scorer · UMAP", "Weighted messages · PCA", "Weighted messages · UMAP"])
    for i, field in enumerate(("edge_hidden", "messages"), start=1):
        selected = rows.loc[rows.field.eq(field)]
        for j, method in enumerate(("PCA", "UMAP"), start=1):
            for station, part in selected.groupby("origin"):
                custom = part[["day", "wind", "wind_alignment_ms", "temperature_gradient_f", "stability_proxy"]]
                fig.add_trace(go.Scattergl(x=part[f"{method} 1"], y=part[f"{method} 2"], mode="markers",
                    name=station, legendgroup=station, showlegend=i == j == 1, customdata=custom,
                    marker=dict(size=4, opacity=.59, color=px.colors.qualitative.Safe[
                        sorted(selected.origin.unique()).index(station)]),
                    hovertemplate="%{fullData.name} %{customdata[0]}<br>%{customdata[1]}"
                    "<br>Wind alignment %{customdata[2]:.2f} m/s<br>Temperature gradient %{customdata[3]:.1f}°F"
                    "<br>Stability proxy %{customdata[4]:.1f}°C<extra></extra>"), row=i, col=j)
    return fig.update_layout(template="plotly_white", height=670, title="Edge representations by origin station")


def projection_by_weather(rows):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Message PCA", "Message UMAP"])
    selected = rows.loc[rows.field.eq("messages")]
    colors = {"Wind alignment (m/s)": "wind_alignment_ms", "Temperature gradient (°F)": "temperature_gradient_f",
              "Dew point gradient (°F)": "dewpoint_gradient_f", "Distance (km)": "distance_km",
              "Stability proxy (°C)": "stability_proxy", "KNYC forecast error (°F)": "forecast_error_f"}
    for j, method in enumerate(("PCA", "UMAP"), start=1):
        fig.add_trace(go.Scattergl(x=selected[f"{method} 1"], y=selected[f"{method} 2"],
            mode="markers", marker=dict(size=5, color=selected.wind_alignment_ms, coloraxis="coloraxis"),
            customdata=selected[["day", "origin"]], hovertemplate="%{customdata[0]} · %{customdata[1]}<extra></extra>"),
            row=1, col=j)
    buttons = [dict(label=label, method="update",
                    args=[{"marker.color": [selected[field].to_numpy()]*2}, {"coloraxis.colorbar.title": label}])
               for label, field in colors.items()]
    return fig.update_layout(template="plotly_white", title="Message representations by physical characteristics",
        coloraxis=dict(colorscale="RdBu", colorbar_title="Wind alignment (m/s)"),
        updatemenus=[dict(buttons=buttons, x=.05, y=1.15)], height=450)


def nwp_spaghetti(use):
    daily = use.groupby("day").delta.mean().sort_values()
    # Fixed quantile-spaced days from all seasons, plus the full-calendar median.
    sample = daily.index[np.linspace(0, len(daily)-1, 54).astype(int)]
    shown = use.loc[use.day.isin(sample)].groupby(["day", "slot"]).delta.mean().reset_index()
    fig = px.line(shown, x="slot", y="delta", line_group="day", hover_data=["day"],
                  title="NWP-conditioned minus observational GNN CRPS across target days", template="plotly_white")
    fig.update_traces(line=dict(color="#648f9b", width=1), opacity=.27)
    curve = use.groupby(["slot", "day"]).delta.mean().groupby("slot").median()
    fig.add_scatter(x=curve.index, y=curve, line=dict(color="#ad522d", width=3), name="All-day median")
    fig.add_hline(y=0, line_color="#777")
    return slot_ticks(fig).update_yaxes(title="ΔCRPS (°F)")


def case_dashboard(run, inputs, scores, edge, interventions, day, settings):
    rows = inputs.frame.loc[inputs.frame.day.eq(day)].sort_values("issue_at")
    date = rows.issue_at.dt.tz_convert("America/New_York")
    fig = make_subplots(rows=4, cols=2,
        subplot_titles=["Station temperatures and NWP trajectories", "KNYC wind and cloud",
                        "Station minus KNYC temperature", "Message magnitude",
                        "Predictive distribution evolution", "CRPS at each issuance",
                        "Station observations masked", "NWP feature groups masked"],
        specs=[[{}, {"secondary_y": True}], [{}, {}], [{}, {}], [{}, {}]],
        vertical_spacing=.075, horizontal_spacing=.1)
    real = np.stack(rows.verification.iloc[:1]).reshape(-1, len(inputs.geo))
    timestamps = pd.date_range(rows.start_at.iloc[0], periods=len(real), freq=f"{settings['trajectory_minutes']}min")
    for j, station in enumerate(inputs.geo.station):
        color = px.colors.qualitative.Safe[j]
        fig.add_trace(go.Scatter(x=date, y=rows[f"{station}__temp_f"], name=station,
            mode="lines", line=dict(color=color, width=3 if j == 0 else 1)), row=1, col=1)
        if j:
            fig.add_trace(go.Scatter(x=date, y=rows[f"{station}__temp_f"]-rows.KNYC__temp_f,
                name=station, line_color=color, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=timestamps.tz_convert("America/New_York"), y=real[:, 0],
        name="KNYC verified hourly", line=dict(color="#172631", dash="dot", width=2)), row=1, col=1)
    paths = run / "archive/raw_initialized_blend" / day[:7] / "trajectories.parquet"
    if paths.exists():
        raw = pd.read_parquet(paths)
        pick = raw.loc[raw.target_date.eq(day)].copy()
        if len(pick):
            trajectory = pick.loc[pick.valid_utc_ns.map(len).idxmax()]
            valid = pd.to_datetime(trajectory.valid_utc_ns, unit="ns", utc=True).tz_convert("America/New_York")
            issued = trajectory.issue_at.tz_convert("America/New_York").strftime("%b %d %H:%M %Z")
            fig.add_trace(go.Scatter(x=valid, y=np.stack(trajectory.temperature_f)[0],
                name=f"Initialized NWP · {issued}", line=dict(dash="dot", color="#d27c21")), row=1, col=1)
    for model in ("hrrr", "gfs", "ifs"):
        column = f"nwp__{model}_temp_f"
        if column in rows:
            fig.add_trace(go.Scatter(x=date, y=rows[column], name=f"{model.upper()} lagged NWP",
                line=dict(dash="dash", width=1)), row=1, col=1)
    for field, name in (("KNYC__wind_kt", "Speed (kt)"), ("KNYC__cloud", "Cloud fraction"),
                        ("KNYC__wind_from_deg", "Wind from (°)")):
        fig.add_trace(go.Scatter(x=date, y=rows[field], name=name), row=1, col=2, secondary_y=field.endswith("deg"))
    traces = edge.loc[edge.day.eq(day) & edge.origin.ne("KNYC")]
    for station, part in traces.groupby("origin"):
        fig.add_trace(go.Scatter(x=part.issue_at.dt.tz_convert("America/New_York"), y=part.message_norm,
            name=station, legendgroup=station, showlegend=False,
            line_color=px.colors.qualitative.Safe[inputs.geo.station.tolist().index(station)]), row=2, col=2)
    mass = archive_mass(run, "stgnn_stitched", rows, settings)
    support = np.arange(settings["outcome_min"]-1, settings["outcome_max"]+2)
    used = mass.sum(axis=0) > 0
    fig.add_trace(go.Heatmap(x=date, y=support[used], z=mass[:, used].T, colorscale="Viridis",
        showscale=False, hovertemplate="%{x}<br>%{y}°F<br>Probability %{z:.2f}<extra></extra>"), row=3, col=1)
    fig.add_hline(y=rows.actual.iloc[0], row=3, col=1, line_color="#c76629",
                  annotation_text=f"Official settlement {rows.actual.iloc[0]:g}°F")
    for name in ("stgnn_dynamic", "stgnn_static", "stgnn_stitched", "tcn_network", "raw_initialized_blend",
                 "xgboost_full_extended"):
        s = scores[name].loc[scores[name].day.eq(day)]
        fig.add_trace(go.Scatter(x=s.issue_at.dt.tz_convert("America/New_York"), y=s.crps,
            name=name, line_color=COLORS.get(name)), row=3, col=2)
    for col, (method, key) in enumerate([("station_observations", "station"), ("feature_mask", "feature_group")], 1):
        subset = interventions.loc[interventions.day.eq(day) & interventions.method.eq(method)
            & interventions.reference.eq("stgnn_stitched")]
        if col == 2:
            subset = subset.loc[subset.feature_group.str.startswith("NWP")]
        z = subset.pivot(index=key, columns="issue_at", values="delta")
        fig.add_trace(go.Heatmap(x=z.columns.tz_convert("America/New_York"), y=z.index, z=z,
            colorscale="BrBG", zmid=0, showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Mask ΔCRPS %{z:.2f}°F<extra></extra>"), row=4, col=col)
    fig.update_yaxes(title="°F", row=1, col=1)
    fig.update_yaxes(title="kt / fraction", row=1, col=2, secondary_y=False)
    fig.update_yaxes(title="°", row=1, col=2, secondary_y=True)
    fig.update_yaxes(title="°F", row=2, col=1)
    fig.update_yaxes(title="Norm", row=2, col=2)
    fig.update_yaxes(title="Settlement °F", row=3, col=1)
    fig.update_yaxes(title="CRPS (°F)", row=3, col=2)
    return fig.update_layout(height=1100, title=f"Target day {day}", template="plotly_white",
                             legend=dict(orientation="h", y=-.04), margin=dict(l=70, r=40, b=145, t=75))

