"""Build the standalone Plotly research notebook from its source cells."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def md(source):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    return nbf.v4.new_code_cell(dedent(source).strip())


cells = [
    md("""
    # Crazy 8 probability models

    The primary comparison uses settlement Brier and ranked probability scores on the same
    operational issuances. CRPS measures errors on an integer Fahrenheit grid. Kalshi
    needs a within-bucket allocation to enter that comparison. The raw settlement distribution
    stays the same across allocation methods.

    This notebook reads saved results and fits no models. From the repository root, generate the
    results with `python -m chronokalshi.forecast.crazy8_pmf_run`. Change `result_dir` below to
    inspect another completed run. All charts use Eastern issuance hours for the target date.
    """),
    code("""
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from IPython.display import display
    from plotly.subplots import make_subplots

    from chronokalshi.forecast import crazy8_pmf as pmf
    from chronokalshi.forecast.clock_blend import CRAZY8
    from chronokalshi.forecast.crazy8_pmf_experiment import CORE, KALSHI
    from chronokalshi.forecast.market_plots import color, layout

    pio.renderers.default = "notebook"
    result_dir = Path("data/forecast/crazy8_pmf")
    if not (result_dir / "summary.parquet").is_file():
        raise FileNotFoundError("Generate the artifacts with python -m chronokalshi.forecast.crazy8_pmf_run")

    def read(name):
        return pd.read_parquet(result_dir / f"{name}.parquet")

    configuration = json.loads((result_dir / "training_configuration.json").read_text())
    support = np.array(configuration["integer_support"])
    summary, hourly, intervals = map(read, ["summary", "hourly", "paired_intervals"])
    scores = read("scores")
    common = scores[scores.model.eq(KALSHI)]
    reference = [KALSHI, CRAZY8, pmf.PMF, pmf.SETTLEMENT, pmf.SIMPLE, pmf.MARKET, pmf.MARKET_PLUS]
    print(f"{len(common):,} common forecasts on {common.day.nunique()} test dates, "
          f"{common.day.min()} through {common.day.max()}")
    display(summary[summary.model.isin(CORE)].set_index("model").round(4))
    """),
    md("""
    ## Issuance coverage

    The hourly archive starts the previous afternoon. Quotes can be missing, stale, or unavailable
    after closing. The coverage table includes each requested hour, even when no common market and
    weather comparison is possible. The market audit tracks price age, partial bucket coverage,
    trading-window exclusions and missing observations. The fold audit shows the last eligible
    label timestamp against each fold's first issue.
    """),
    code("""
    coverage = read("market_coverage")
    test_coverage = coverage[coverage.split.eq("test")]
    display(test_coverage.groupby("hour").agg(
        scheduled=("day", "size"), complete_market=("complete", "sum"),
        open_market=("market_window", "sum"), stale_contracts=("stale_count", "sum"),
        complete_1h_history=("history_1h_complete", "sum"), complete_3h_history=("history_3h_complete", "sum"),
        missing_observation=("observation_missing", "sum"),
        median_price_age=("max_price_age", "median"),
    ).join(common.groupby("hour").size().rename("common")).fillna({"common": 0}))
    display(read("point_in_time_checks"), read("walk_forward_audit"))
    """),
    md("""
    ## Hourly performance

    Positive skill means lower loss than Kalshi. The paired intervals resample whole dates
    with replacement, using the same forecast keys for both models. Each date has equal weight,
    including dates with two instances of the Eastern fall-back hour. Hourly intervals
    are pointwise. Overall comparisons also report a seven-date block bootstrap sensitivity.
    The previous afternoon and midnight may have very few quotes.
    """),
    code("""
    def hourly_plot(metric, title, models=reference):
        fig = go.Figure()
        for model in models:
            s = hourly[hourly.model.eq(model)].sort_values("hour")
            fig.add_scatter(x=s.hour, y=s[metric], name=model, mode="lines+markers",
                            line=dict(color=color(model), width=3 if model == KALSHI else 2),
                            marker=dict(size=4), customdata=s[["n_days", "n_issues"]],
                            hovertemplate="%{y:.4f}<br>%{customdata[0]} dates · %{customdata[1]} issues")
        if metric.endswith("_skill"):
            fig.add_hline(y=0, line_dash="dot", line_color="#636e82")
        return layout(fig, title, metric.replace("_", " ").capitalize(), hourly=True)

    for metric, title in [
        ("crps", "Integer temperature CRPS (°F)"),
        ("brier", "Multiclass settlement Brier score"),
        ("rps", "Settlement ranked probability score"),
        ("log_loss", "Settlement log loss (cross-entropy)"),
        ("brier_skill", "Settlement Brier skill versus Kalshi"),
        ("rps_skill", "Settlement RPS skill versus Kalshi"),
    ]:
        hourly_plot(metric, title).show()
    """),
    code("""
    def interval_plot(metric, benchmark=KALSHI):
        fig = go.Figure()
        keep = intervals[intervals.metric.eq(metric) & intervals.reference.eq(benchmark)
                         & intervals.hour.notna() & intervals.model.isin(reference)]
        for model, s in keep.groupby("model", sort=False):
            s = s.sort_values("hour")
            fig.add_scatter(x=s.hour, y=s.delta, name=model, mode="lines+markers",
                            line=dict(color=color(model), width=2), marker=dict(size=4),
                            error_y=dict(type="data", symmetric=False,
                                         array=(s.hi - s.delta).clip(lower=0),
                                         arrayminus=(s.delta - s.lo).clip(lower=0)))
        fig.add_hline(y=0, line_dash="dot")
        return layout(fig, f"Paired 95% intervals against {benchmark}", f"Difference in {metric}", hourly=True)

    for metric in ["brier", "rps"]:
        interval_plot(metric).show()
    display(intervals[intervals.hour.isna() & intervals.model.isin(reference)].round(4))
    """),
    md("""
    ### Temperature CRPS sensitivity

    **Midpoint** splits half-degree centers between adjacent integers. Open tails get a virtual
    width equal to the adjacent finite bucket. **Uniform** distributes over the integers in each
    finite bucket and over the same virtual tail widths. **Wide tails** triples the virtual tail
    widths and uses the uniform allocation. These are research representations of the posted
    prices, with no weather input or physical truncation applied to the raw market.
    """),
    code("""
    allocations = ["Kalshi (midpoint)", "Kalshi (uniform)", "Kalshi (wide_tails)"]
    hourly_plot("crps", "CRPS under alternative Kalshi allocations",
                [CRAZY8, pmf.PMF, pmf.SETTLEMENT, *allocations]).show()
    display(summary[summary.model.isin([CRAZY8, pmf.PMF, pmf.SETTLEMENT, *allocations])]
            [["model", "crps", "mae", "rmse", "brier", "rps"]].round(4))
    """),
    md("""
    ## Settlement calibration and sharpness

    Reliability pools binary outcomes for each listed contract. Circles scale with the number of
    contract forecasts in each probability bin. The Brier decomposition pools by bucket count
    and ordinal bucket position. Its binning remainder captures information lost when forecasts are
    averaged within a bin. Entropy and sharpness use the listed settlement buckets. Variance
    describes the integer temperature distribution.
    """),
    code("""
    reliability, by_hour, decomposition = map(read, ["reliability", "reliability_hourly", "brier_decomposition"])
    fig = px.scatter(reliability[reliability.model.isin(CORE)], x="predicted", y="observed",
                     size="count", facet_col="model", facet_col_wrap=4, hover_data=["count", "bin"],
                     range_x=[0, 1], range_y=[0, 1])
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dot", row="all", col="all")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    layout(fig, "Predicted versus realized settlement probability", "Realized probability", height=880).show()
    cal = by_hour[by_hour.model.isin(reference)].assign(weighted=lambda d: d.calibration_error * d["count"])
    cal = cal.groupby(["model", "hour"])[["weighted", "count"]].sum().reset_index()
    cal["ece"] = cal.weighted / cal["count"]
    layout(px.line(cal, x="hour", y="ece", color="model", markers=True), "Calibration error by issue hour",
           "Expected calibration error", hourly=True).show()
    coverage_by_bin = by_hour[(by_hour.model.eq(pmf.MARKET)) & by_hour["count"].ge(10)]
    layout(px.scatter(coverage_by_bin, x="hour", y="bin", size="count", color="calibration_error"),
           "Market correction calibration by hour and probability decile", "Probability decile", hourly=True).show()
    for metric in ["entropy", "variance", "sharpness", "completion_brier", "completion_accuracy"]:
        hourly_plot(metric, metric.replace("_", " ").capitalize(),
                    [KALSHI, CRAZY8, pmf.PMF, pmf.SETTLEMENT, pmf.MARKET, pmf.MARKET_PLUS, pmf.WEATHER_PLUS]).show()
    display(decomposition[decomposition.model.isin(CORE)].round(4))
    """),
    md("""
    ## Intraday cases

    Cases are selected after scoring to illustrate the distributions. The weather plots show
    the archived hourly observations, the observed running high as known at issue time, and the
    trajectories from the individual eligible IFS runs used at the comparison issuances.
    The observed peak hour is inferred from the hourly weather record.
    """),
    code("""
    cases, daily, paths = map(read, ["case_dates", "daily_weather", "issue_trajectories"])
    display(cases)

    def case_figures(day):
        result = scores[scores.day.eq(day)].sort_values("issue_at")
        market = result[result.model.eq(KALSHI)]
        hours = market.issue_at.dt.tz_convert("America/New_York")
        weather = daily[daily.day.eq(day)].iloc[0]
        valid = pd.date_range(weather.start_at, periods=len(weather.retro_temp_f), freq="h").tz_convert("America/New_York")
        lines = go.Figure()
        lines.add_scatter(x=valid, y=weather.retro_temp_f, name="Realized temperature", mode="lines+markers")
        lines.add_scatter(x=hours, y=market.observed_extreme, name="Observed running high", mode="lines")
        lines.add_hline(y=market.actual.iat[0], line_dash="dot", annotation_text="Official daily high")
        saved_paths = paths[paths.day.eq(day)].sort_values("issue_at")
        selected_paths = saved_paths.dropna(subset=["initialization_time_utc"]).drop_duplicates("initialization_time_utc")
        for row in selected_paths.itertuples(index=False):
            trajectory = [getattr(row, f"nwp_path_{lead:02d}") for lead in range(1, 25)]
            stamp = row.issue_at.tz_convert("America/New_York")
            times = stamp + pd.to_timedelta(np.arange(1, 25), unit="h")
            lines.add_scatter(x=times, y=trajectory, mode="lines+markers",
                              name=f"IFS as of {stamp:%m/%d %H:%M %Z}", opacity=.65)
        layout(lines, f"{day} temperature trajectory", "°F").show()

        figure = make_subplots(rows=1, cols=3, shared_yaxes=True,
                               subplot_titles=[pmf.PMF, pmf.SETTLEMENT, pmf.MARKET_PLUS])
        for j, model in enumerate([pmf.PMF, pmf.SETTLEMENT, pmf.MARKET_PLUS], start=1):
            rows = result[result.model.eq(model)]
            mass = np.stack(rows.mass)
            useful = (mass > .005).any(axis=0)
            bound = np.flatnonzero(useful | (support == market.actual.iat[0]))
            idx = slice(max(0, bound[0] - 2), min(len(support), bound[-1] + 3))
            figure.add_heatmap(x=rows.issue_at.dt.tz_convert("America/New_York"), y=support[idx],
                               z=mass[:, idx].T, coloraxis="coloraxis", row=1, col=j)
        figure.update_layout(coloraxis=dict(colorscale="Viridis", colorbar=dict(title="Probability")))
        layout(figure, f"{day} integer PMF evolution", "°F").show()

        figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                               subplot_titles=["Settlement probabilities", "Daily maximum completion"])
        for model, dash in [(KALSHI, "dot"), (pmf.MARKET, "solid"), (pmf.MARKET_PLUS, "dash")]:
            rows = result[result.model.eq(model)]
            for j, ticker in enumerate(market.tickers.iat[0]):
                figure.add_scatter(x=hours, y=np.stack(rows.p)[:, j], name=f"{ticker} · {model}",
                                   line=dict(dash=dash, color=color(ticker)), row=1, col=1)
        for model in [pmf.SETTLEMENT, pmf.MARKET, pmf.MARKET_PLUS, pmf.WEATHER_PLUS]:
            rows = result[result.model.eq(model)]
            figure.add_scatter(x=hours, y=rows.completion_probability, name=model,
                               line=dict(color=color(model)), row=2, col=1)
        layout(figure, f"{day} settlement and completion probabilities", height=680).show()

    for case in cases.itertuples(index=False):
        print(case.case)
        case_figures(case.day)
    """),
    md("""
    ## Market corrections

    Negative score differences favor the weather-informed model. The disagreement and market
    entropy groups divide the common test issues into thirds for descriptive comparisons. The
    weather regimes are issue-time proxies. Attribution permutes feature groups within the same
    issue hour on the held-out sample. Individual correction diagnostics show whether a
    contract moved toward its realized outcome and the size of any deterioration.
    """),
    code("""
    conditionals, corrections, attribution = map(read, ["conditional", "market_corrections", "attribution"])
    for group in ["disagreement_group", "entropy_group", "weather_regime", "time_group", "quote_group"]:
        panel = conditionals[conditionals.condition.eq(group) & conditionals.metric.eq("brier")].copy()
        panel["minus"] = (panel.delta - panel.lo).clip(lower=0)
        panel["plus"] = (panel.hi - panel.delta).clip(lower=0)
        fig = px.scatter(panel, x="group", y="delta", color="model", error_y="plus", error_y_minus="minus",
                         hover_data=["n_days", "n_issues"])
        fig.add_hline(y=0, line_dash="dot")
        layout(fig, group.replace("_", " ").capitalize(), "Brier difference versus Kalshi").show()
    layout(px.bar(attribution, y="feature_group", x="brier_increase", orientation="h",
                  hover_data=["permutation_sd", "mean_probability_shift"]),
           "Held-out grouped permutation attribution").show()
    corr_hour = corrections.assign(harmful_adjustment=lambda d: d.absolute_adjustment.where(d.harmful))
    corr_hour = corr_hour.groupby(["hour", "realized"]).agg(
        mean_adjustment=("adjustment", "mean"), mean_abs_adjustment=("absolute_adjustment", "mean"),
        harmful_frequency=("harmful", "mean"), harmful_magnitude=("harmful_adjustment", "mean")).reset_index()
    corr_hour["outcome"] = corr_hour.realized.map({0: "Other buckets", 1: "Winning bucket"})
    for measure in ["mean_adjustment", "mean_abs_adjustment", "harmful_frequency", "harmful_magnitude"]:
        layout(px.line(corr_hour, x="hour", y=measure, color="outcome", markers=True),
               measure.replace("_", " ").capitalize(), hourly=True).show()
    """),
    md("""
    ## Ablations

    Original Crazy 8 versus PMF changes the model heads, training calendar and NWP eligibility.
    The matched quantile control uses the PMF training rows, inputs, graph and clock blend.
    Standalone new components and the constant-weight blend show the effect of the eight-hour
    handoff. Settlement calibration uses the same direct PMF input. The no-price residual
    uses the weather distribution as its offset. The market-only correction uses prices and
    market metadata with no weather features. Removing explicit NWP error or GNN embeddings
    leaves the base weather forecasts available. Weather-only completion uses the same
    completion target and weather inputs with no market distribution.
    """),
    code("""
    ablations = summary[~summary.model.str.startswith("Kalshi (")].sort_values("brier")
    display(ablations[["model", "brier", "rps", "log_loss", "crps", "mae", "rmse", "ece",
                       "completion_accuracy", "brier_skill", "rps_skill"]].round(4))
    layout(px.bar(ablations, y="model", x="brier", orientation="h", color="model"),
           "Ablations on the common operational test sample", height=730).show()
    """),
]

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
)
nbf.write(notebook, Path(__file__).resolve().parents[1] / "16_crazy8_probability_evaluation.ipynb")
