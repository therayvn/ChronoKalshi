"""Generate the Plotly-first NBM audit notebook from its source cells."""

from pathlib import Path
from textwrap import dedent

import nbformat as nb


def cell(source):
    return nb.v4.new_code_cell(dedent(source).strip())


def heading(source):
    return nb.v4.new_markdown_cell(dedent(source).strip())


notebook = nb.v4.new_notebook(cells=[
    heading("""
        # NBM archive and forecast readiness

        Audit NOAA's initialized forecasts for KNYC and the surrounding station network. The notebook reads
        normalized and prepared Parquet files in the lake. Run `python -m chronokalshi.nbm prepare`
        for the dates of interest before opening it. The source guide lists ingestion and preparation commands.

        Native maximum temperatures verify against a sampled maximum from the native observation window.
        Settlement diagnostics use CLI or audited Kalshi outcomes. A proxy is explicitly labeled whenever its
        forecast window and the settlement day differ. The pilot is suitable for checking data and scores.
        Aggregate skill comparisons require a substantially larger chronological sample.
    """),
    cell("""
        import os
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go
        import plotly.io as pio
        from IPython.display import display

        from chronokalshi.features import read_files
        from chronokalshi.nbm.archive import coverage
        from chronokalshi.nbm.datasets import read_prepared, sample_counts

        root = Path(os.environ.get("NBM_LAKE", "data"))
        first = os.environ.get("NBM_AUDIT_START", "2020-05-08")
        last = os.environ.get("NBM_AUDIT_END", "2026-12-27")
        pio.renderers.default = "plotly_mimetype"
        px.defaults.template = "plotly_white"

        def table(name):
            return read_prepared(root, name, first, last)

        def show(figure=None, unavailable="No usable records in this period"):
            if figure is None:
                print(unavailable)
            else:
                figure.show()

        def hourly(frame, value, title, *, label=None):
            if frame.empty or value not in frame:
                return show()
            hours = (frame.dropna(subset=[value, "clock_slot"]).groupby(
                ["clock_slot", "product"], as_index=False).agg(metric=(value, "mean"), n_days=("day", "nunique"),
                                                             n_issues=(value, "size")))
            hours = hours.sort_values("clock_slot")
            if hours.empty:
                return show()
            ticks = np.arange(-14, 26, 2)
            fig = px.line(hours, x="clock_slot", y="metric", color="product", markers=True,
                          hover_data=["n_days", "n_issues"], title=title,
                          labels={"clock_slot": "Local issue clock (ET)", "metric": label or value})
            fig.update_xaxes(tickvals=ticks, ticktext=[f"{h % 24:02d}:00" for h in ticks])
            show(fig)

        schedule = table("schedule")
        issue = table("samples")
        stations = table("station_features")
        tracks = table("trajectories")
        observations = table("observations")
        distributions = table("distributions")
        scores = table("probability_scores")
        deterministic = table("deterministic_scores")
        buckets = table("market_buckets")
        cross = table("cross_model_trajectories")
        lookup = schedule[["day", "issue_at", "clock_slot"]] if not schedule.empty else pd.DataFrame()
        test = scores.loc[scores.split.eq("test")] if not scores.empty else scores
        display(coverage(root))
    """),
    heading("## Historical availability by product, station, variable, and version"),
    cell("""
        fields = ["product", "model_version", "station", "variable", "init_at"]
        lower, upper = first.replace("-", ""), last.replace("-", "")
        paths = sorted(p for p in root.glob("normalized/nbm/product=*/month=*/*.parquet")
                       if lower <= p.name[:8] < upper)
        normalized = read_files(paths, fields)
        if not normalized.empty:
            normalized["month"] = normalized.init_at.dt.strftime("%Y-%m")
            normalized = normalized.loc[normalized.init_at.dt.strftime("%Y-%m-%d").between(first, last, inclusive="left")]
            for field in ["model_version", "station", "variable"]:
                counts = normalized.groupby(["month", "product", field]).init_at.nunique().rename("runs").reset_index()
                counts["series"] = counts["product"] + " / " + counts[field]
                heatmap = counts.pivot(index="series", columns="month", values="runs")
                show(px.imshow(heatmap, aspect="auto", labels={"color": "Native runs"}, title=f"Product / {field}"))
        else:
            show()
    """),
    heading("## Initialization frequency and missing runs"),
    cell("""
        manifest = read_files(root.glob("nbm/manifest/product=*/month=*/*.parquet"))
        if not manifest.empty:
            manifest["day"] = manifest.init_at.dt.strftime("%Y-%m-%d")
            manifest = manifest.loc[manifest.day.between(first, last, inclusive="left")]
            runs = manifest.groupby(["day", "product", "status"]).init_at.nunique().rename("runs").reset_index()
            show(px.bar(runs, x="day", y="runs", color="status", facet_row="product", barmode="group"))
        else:
            show()
    """),
    heading("## Point-in-time availability by local issuance hour"),
    cell("""
        if not issue.empty:
            available = issue.merge(lookup, on=["day", "issue_at"]).melt(
                id_vars=["day", "clock_slot"], value_vars=["hourly", "short_term", "probabilistic", "core"],
                var_name="product", value_name="available")
            hourly(available, "available", "Share of issue times with usable NBM guidance", label="Availability rate")
        else:
            show()
    """),
    heading("## Native hourly trajectories and observations"),
    cell("""
        if not tracks.empty:
            temperature = tracks.loc[tracks.station.eq("KNYC") & tracks.variable.eq("temperature_2m")
                                     & tracks.statistic.isin(["deterministic", "mean"])]
            dates = temperature.loc[temperature["product"].eq("NBH"), "day"]
            example_day = os.environ.get("NBM_EXAMPLE_DAY", dates.max() if len(dates) else temperature.day.max())
            example = temperature.loc[temperature.day.eq(example_day)]
            examples = example.sort_values("issue_at").drop_duplicates(["init_at", "valid_at", "product"])
            fig = px.line(examples.sort_values("valid_at"), x="valid_at", y="value", color="product",
                          line_group="init_at", title=f"KNYC native trajectories on {example_day}")
            if not observations.empty:
                start = schedule.loc[schedule.day.eq(example_day), "start_at"].min()
                obs = observations.loc[observations.observed_at.between(start, start + pd.Timedelta(days=1))]
                fig.add_scatter(x=obs.observed_at, y=obs.temp_f, mode="markers", marker_size=3, name="Observed")
            fig.update_yaxes(title="Temperature (°F)")
            show(fig)
        else:
            example_day = None
            show()
    """),
    heading("## Probabilistic maximum-temperature fan and distribution evolution"),
    cell("""
        if not distributions.empty:
            maxima = distributions.loc[distributions.station.eq("KNYC")
                                      & distributions.variable.eq("maximum_temperature_2m")
                                      & distributions.native_quantiles.ge(2)]
        else:
            maxima = distributions
        probability_day = example_day if not maxima.empty and maxima.day.eq(example_day).any() else (
            maxima.day.max() if not maxima.empty else None)
        if probability_day:
            day_max = maxima.loc[maxima.day.eq(probability_day)].sort_values("issue_at")
            fan = go.Figure()
            for product, group in day_max.groupby("product"):
                group = group.drop_duplicates("issue_at", keep="last")
                for low, high in [("p10", "p90"), ("p25", "p75")]:
                    fan.add_scatter(x=group.issue_at, y=group[low], mode="lines", line_width=0,
                                    showlegend=False, legendgroup=product)
                    fan.add_scatter(x=group.issue_at, y=group[high], mode="lines", line_width=0,
                                    fill="tonexty", name=f"{product} {low}–{high}", legendgroup=product)
                fan.add_scatter(x=group.issue_at, y=group.p50, name=f"{product} P50", legendgroup=product)
            fan.update_layout(title=f"KNYC native maximum-temperature fan on {probability_day}",
                              yaxis_title="Temperature (°F)", xaxis_title="Issuance (UTC)")
            show(fan)
            if not scores.empty and "native_integer_pmf" in scores:
                evolution = scores.loc[scores.day.eq(probability_day)].dropna(subset=["native_integer_pmf"])
                if not evolution.empty:
                    evolution = evolution.explode(["integer_support", "native_integer_pmf"])
                    evolution = evolution.astype({"integer_support": "int64", "native_integer_pmf": "float64"})
                    evolution = evolution.loc[evolution.native_integer_pmf.gt(0)]
                    show(px.scatter(evolution, x="issue_at", y="integer_support", size="native_integer_pmf",
                                    color="product", labels={"integer_support": "Temperature (°F)",
                                                            "issue_at": "Issuance (UTC)"}))
        else:
            show()
    """),
    heading("## Forecast revisions as native cycles become available"),
    cell("""
        changed = []
        if not stations.empty and "mean_forward_revision_f" in stations:
            changed.append(stations.loc[stations.station.eq("KNYC")].assign(
                revision_f=stations.mean_forward_revision_f, forecast="Temperature trajectory"))
        if not maxima.empty and "revision_p50" in maxima:
            changed.append(maxima.assign(revision_f=maxima.revision_p50, forecast="Maximum temperature P50"))
        if changed:
            revisions = pd.concat(changed, ignore_index=True).dropna(subset=["revision_f"])
            revisions = revisions.sort_values("issue_at").drop_duplicates(["day", "product", "init_at", "forecast"])
            show(px.scatter(revisions, x="issue_at", y="revision_f", color="product", facet_row="forecast",
                            hover_data=["day", "init_at"], labels={"revision_f": "Revision (°F)"}))
        else:
            show()
    """),
    heading("## NBM versus initialized IFS HRES, HRRR, RRFS, and GFS"),
    cell("""
        if cross.empty:
            show(unavailable="No eligible cross-model matches were found.")
        else:
            matched = cross.loc[cross.station.eq("KNYC")]
            case = matched.loc[matched.day.eq(example_day if matched.day.eq(example_day).any() else matched.day.max())]
            if not case.empty:
                case = case.loc[case.issue_at.eq(case.issue_at.max())]
                long = case.melt(id_vars=["valid_at", "product", "comparison_model"],
                                 value_vars=["value_nbm", "value_comparison"], var_name="trace", value_name="temp_f")
                long["model"] = long.comparison_model.where(long.trace.eq("value_comparison"), long["product"])
                show(px.line(long.drop_duplicates().sort_values("valid_at"), x="valid_at", y="temp_f",
                             color="model", facet_row="product", labels={"temp_f": "Temperature (°F)"}))
            display(matched.groupby(["product", "comparison_model"]).agg(
                issues=("issue_at", "nunique"), days=("day", "nunique"), mean_difference_f=("difference_f", "mean")))
    """),
    heading("## Native forecast windows and the Central Park climate day"),
    cell("""
        if probability_day and not schedule.empty:
            weather_day = schedule.loc[schedule.day.eq(probability_day)].iloc[0]
            windows = day_max[["product", "window_start", "window_end", "window_relation"]].drop_duplicates()
            windows = pd.concat([windows, pd.DataFrame([{
                "product": "Central Park CLI", "window_start": weather_day.start_at,
                "window_end": weather_day.end_at, "window_relation": "Settlement day"
            }])], ignore_index=True)
            show(px.timeline(windows, x_start="window_start", x_end="window_end", y="product",
                             color="window_relation", labels={"window_relation": "Window relationship"}))
        else:
            show()
    """),
    heading("## Overlap with Crazy 8 and Kalshi prices"),
    cell("""
        if not issue.empty:
            inputs = ["any_nbm", "hourly", "probabilistic", "crazy8", "market_prices"]
            monthly = issue.assign(month=issue.day.str[:7]).groupby("month")[inputs].sum().reset_index()
            long = monthly.melt(id_vars=["month"], var_name="input", value_name="issues")
            show(px.bar(long, x="month", y="issues", color="input", barmode="group"))
        else:
            show()
    """),
    heading("## Native quantile calibration and Kalshi bucket reliability"),
    cell("""
        if not test.empty and not maxima.empty:
            covered = test.dropna(subset=["sampled_native_max_f"]).merge(maxima, on=[
                "day", "issue_at", "station", "product", "source_object"], suffixes=("", "_native"))
            empirical = []
            for row in covered.itertuples(index=False):
                empirical.extend((row.product, row.day, q, row.sampled_native_max_f <= x)
                                 for q, x in zip(row.levels, row.temperatures_f))
            if empirical:
                reliability = pd.DataFrame(empirical, columns=["product", "day", "percentile", "below"])
                line = reliability.groupby(["product", "percentile"]).below.mean().reset_index()
                fig = px.line(line, x="percentile", y="below", color="product", markers=True,
                              title="Native maximum temperature, observed quantile coverage")
                fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line_dash="dot", name="Nominal")
                show(fig)
        if not buckets.empty:
            observed = buckets.loc[buckets.split.eq("test")].assign(
                bin=lambda rows: np.minimum(9, (10 * rows.probability).astype(int)))
            reliability = observed.groupby(["product", "settlement_basis", "bin"], as_index=False).agg(
                forecast=("probability", "mean"), observed=("actual_outcome", "mean"), n=("ticker", "size"))
            fig = px.scatter(reliability, x="forecast", y="observed", color="product", size="n",
                             hover_data=["settlement_basis"], title="Kalshi bucket reliability")
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line_dash="dot", name="Nominal")
            show(fig)
        if test.empty and buckets.empty:
            show()
    """),
    heading("## Raw native CRPS and implied Kalshi bucket Brier scores by issue hour"),
    cell("""
        if not test.empty:
            hourly(test.merge(lookup, on=["day", "issue_at"]), "raw_native_crps",
                   "Held-out raw native-window CRPS", label="Integer CRPS (°F)")
        else:
            show()
        if not buckets.empty:
            issue_brier = buckets.loc[buckets.split.eq("test")].groupby(
                ["day", "issue_at", "product", "source_object", "settlement_basis"], as_index=False).brier.sum()
            hourly(issue_brier.merge(lookup, on=["day", "issue_at"]), "brier",
                   "Held-out listed-bucket Brier score", label="Sum of bucket Brier losses")
        else:
            show()
    """),
    heading("## Maximum-temperature MAE and bias by forecast horizon"),
    cell("""
        error = []
        if not deterministic.empty:
            error.append(deterministic.loc[deterministic.split.eq("test"), [
                "product", "horizon_hours", "error_f", "day"]].assign(target="CLI sampled trajectory maximum"))
        if not test.empty:
            error.append(test.rename(columns={"native_error_f": "error_f"})[
                ["product", "horizon_hours", "error_f", "day"]].assign(target="Native sampled window"))
        if error:
            errors = pd.concat(error, ignore_index=True).dropna(subset=["error_f"])
            errors["abs_error_f"] = errors.error_f.abs()
            binning = errors.groupby(["product", "target", "horizon_hours"], as_index=False).agg(
                MAE=("abs_error_f", "mean"), Bias=("error_f", "mean"), n_days=("day", "nunique"))
            long = binning.melt(id_vars=["product", "target", "horizon_hours", "n_days"],
                                value_vars=["MAE", "Bias"], var_name="metric", value_name="error")
            show(px.line(long, x="horizon_hours", y="error", color="product", facet_row="target",
                         line_dash="metric", hover_data=["n_days"], labels={"error": "Error (°F)"}))
        else:
            show()
    """),
    heading("## Forecast uncertainty and realized native-window error"),
    cell("""
        if not test.empty:
            pairing = test.dropna(subset=["native_error_f", "p90_p10"]).assign(
                abs_error_f=lambda rows: rows.native_error_f.abs())
            if not pairing.empty:
                show(px.scatter(pairing, x="p90_p10", y="abs_error_f", color="product",
                                hover_data=["day", "clock_et"], labels={"p90_p10": "P90 – P10 (°F)",
                                                                       "abs_error_f": "Absolute error (°F)"}))
            else:
                show()
        else:
            show()
    """),
    heading("## Training, validation, test and common-sample counts"),
    cell("""
        if not issue.empty:
            counts = sample_counts(issue)
            show(px.bar(counts, x="issues", y="experiment", color="split", orientation="h", barmode="group"))
            display(counts)
        else:
            show()
    """),
], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})

if __name__ == "__main__":
    nb.write(notebook, Path("24_nbm_data_audit.ipynb"))
