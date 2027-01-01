"""Build the interactive notebook for the alternative distributional study."""

import argparse
from pathlib import Path
from textwrap import dedent

import nbformat as nbf


cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))


def code(source):
    cells.append(nbf.v4.new_code_cell(dedent(source).strip()))


md("""
    # Alternative distributional forecasting for KNYC

    Can a better conditional temperature distribution allocate probability across Kalshi settlement buckets while preserving CRPS?

    The study uses the Celsius METAR running-high checkpoint, CLINYC verification, the fixed UTC−05 climate day, archived timestamped observations, and eligible initialized HRRR runs. The headline weather comparison contains every issue with a settled and open contract partition. The Kalshi comparison additionally requires complete price snapshots. The hourly trajectory comparison uses a third, smaller common-support cohort. Each score averages issuances within climate date and then averages dates.

    The prior [running-high](29_running_high_evaluation.ipynb) and [ordinal and joint-loss](ordinal_bucket_valuation_engine.ipynb) studies supply incumbent predictions and historical context. See the [research summary](docs/alternative_distributional_forecasting.md) for findings and scope.
""")
code("""
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
    from IPython.display import display

    from chronokalshi.alternative_distributional.inputs import BASE, MARKET, XGB
    from chronokalshi.forecast.settlement_prices import archived_contracts
    from chronokalshi.alternative_distributional.settlement import bucket_membership

    pio.renderers.default = "plotly_mimetype"
    lake = Path("data")
    root = lake / "forecast/alternative_distributional/runs/stable_features"
    def read(name):
        return pd.read_parquet(root / f"{name}.parquet")

    metrics, selected, paired = read("metrics"), read("selection"), read("paired_intervals")
    coverage, cost, issues = read("coverage"), read("computational_performance"), read("issues")
    hours, regimes, reliability, pits = [read(name) for name in (
        "hourly", "conditional_regimes", "reliability", "pit")]
    labels = {"crps": "CRPS (°F)", "bucket_brier": "Bucket Brier", "bucket_log_loss": "Bucket log-loss"}
    main = metrics.query("cohort == 'independent_ladders' and phase == 'test'")
    validation = metrics.query("cohort == 'independent_ladders' and phase == 'selection' and not oracle")
    weather_pick = selected.query("cohort == 'independent_ladders' and tolerance_pct == 1").selected.iloc[0]
    market_pick = selected.query("cohort == 'market_matched' and tolerance_pct == 1").selected.iloc[0]
    noncontrol = validation.loc[~validation.family.isin(["Incumbent", "Hurdle attribution"])]
    alternative = weather_pick if weather_pick != BASE else noncontrol.sort_values("bucket_brier").model.iloc[0]
    report = ["model", "days", "issues", "crps", "bucket_brier", "bucket_log_loss", "threshold_brier",
              "rps", "mae", "rmse", "ece", "entropy"]
    display(coverage)
""")
md("""
    ## A. Existing model performance

    The independent forecasts use their original saved PMFs. Kalshi quotes identify bucket probabilities. Market CRPS here uses uniform finite buckets and geometric open tails with successive-cell ratio 0.65. Its bucket Brier and log-loss are invariant to that reconstruction.
""")
code("""
    existing = [BASE, XGB, MARKET]
    matched = metrics.query("cohort == 'market_reproduction' and phase == 'test' and not oracle")
    display(matched.loc[matched.family.eq("Incumbent") | matched.model.eq(MARKET), report]
            .sort_values("bucket_brier").round(4))
    historical = pd.DataFrame([
        ("LightGBM threshold head, selected", .9063, .5502),
        ("XGBoost threshold head, selected", .8784, .5372),
        ("LightGBM residual and clock blend, exploratory", .8417, .5299),
        ("XGBoost residual and clock blend, exploratory", .8455, .5284),
        ("Joint weather backbone, selected", 1.0673, .6007),
        ("LightGBM hurdle joint, selected", .8562, .5245),
        ("XGBoost hurdle joint, selected", .8696, .5335),
        ("LightGBM replacement classifier, binary cross-entropy", .8382, .5215),
        ("XGBoost replacement classifier, binary cross-entropy", .8417, .5217),
    ], columns=["historical configuration", "crps", "bucket_brier"])
    display(historical)
""")
md("""
    ## B. Distribution reconstruction

    The conditional quantile anchors come from cached chronological hurdle draws. The published PMFs retain their original calibration. Tied quantiles can contribute atoms, and both overflow cells retain tail mass. Empirical tail offsets use only the early training window.
""")
code("""
    cols = ["model", "crps", "bucket_brier", "bucket_log_loss", "boundary_mass", "entropy", "width_90"]
    reconstruction = main.query("family == 'Reconstruction' or model in @existing")[cols].copy()
    reconstruction["control"] = np.where(reconstruction.model.str.contains("xgboost"), XGB, BASE)
    reference = main.set_index("model")["bucket_brier"]
    reconstruction["brier_skill_pct"] = 100 * (1 - reconstruction["bucket_brier"] /
                                                reconstruction.control.map(reference))
    display(reconstruction.sort_values(["control", "bucket_brier"]).round(4))
""")
md("""
    ## C. Architecture comparison and hurdle attribution

    The table shows absolute performance on listed issues. Frequency-weighted, distance-weighted, kernel-smoothed, and leaf-weighted residual forecasts use OOF centers. For attribution the low branch remains the incumbent non-exceedance distribution, including outcomes below the nominal sampled high. The positive branch predicts official integer upside strictly above the nominal threshold. Compare the raw incumbent mixture with its calibrated production PMF before attributing changes to either branch.

    The cohort selector exposes the independent forecasts, Kalshi-conditioned forecasts, and trajectory experiments separately.
""")
code("""
    ranking = main.loc[~main.oracle, report + ["family", "effective_size"]].sort_values("bucket_brier")
    ranking["brier_skill_pct"] = 100 * (1 - ranking.bucket_brier / reference[BASE])
    display(ranking.round(4))
    matched_features = ["controlled_quantiles_lightgbm", "controlled_empirical_hrrr",
                        "boost_gaussian", "boost_student", "gaussian_mixture_2_seed19", "student_mixture_2_seed19"]
    display(main.loc[main.model.isin(matched_features), report].sort_values("bucket_brier").round(4))
    attribution = main.loc[main.family.isin(["Hurdle attribution", "Hurdle classifier", "Hurdle upside"]),
                           ["model", "family", "crps", "bucket_brier", "branch_brier", "branch_log_loss", "at_high"]]
    display(attribution.sort_values(["family", "bucket_brier"]).round(4))
    display(metrics.query("cohort == 'market_matched' and phase == 'test'")[report].round(4)
            .sort_values("bucket_brier"))
    trajectory = metrics.query("cohort == 'trajectory_matched' and phase == 'test'")
    display(trajectory[report].sort_values("bucket_brier").round(4))
    latest_quantile = "hrrr_lightgbm_latest_quantile"
    weather_controls = [BASE, latest_quantile]
    display(metrics.query("phase == 'test' and model in @weather_controls and "
                          "cohort in ['independent_ladders', 'trajectory_matched']")[
        ["cohort", *report]].round(4))
    display(paired.query("cohort == 'trajectory_matched' and model == @latest_quantile")[
        ["metric", "delta", "lower", "upper", "days", "issues"]].round(4))
    issue_keys = ["day", "issue_at"]
    trajectory_models = cost.loc[cost.scope.eq("trajectory"), "model"]
    if len(trajectory_models):
        supported = None
        for model in trajectory_models:
            keys = read(f"scores/{model}").query("phase == 'test' and listed")[issue_keys]
            supported = keys if supported is None else supported.merge(keys, on=issue_keys, validate="one_to_one")
        high = read(f"scores/{BASE}").query("phase == 'test' and listed").copy()
        same_dates = high.loc[high.day.isin(supported.day)]
        standard_hours = (supported.issue_at.dt.hour - 5) % 24
        same_hours = same_dates.loc[((same_dates.issue_at.dt.hour - 5) % 24).isin(standard_hours)]
        bridge = [("All listed issues", high), ("Trajectory dates", same_dates),
                  ("Trajectory dates and standard-time issuance hours", same_hours),
                  ("Exact trajectory support", high.merge(supported, on=issue_keys, validate="one_to_one"))]
        display(pd.DataFrame([
            {"support": label, "days": frame.day.nunique(), "issues": len(frame),
             **frame.groupby("day")[["crps", "bucket_brier"]].mean().mean().to_dict()}
            for label, frame in bridge]).round(4))
    convergence = trajectory.loc[trajectory.family.str.startswith(("Trajectory", "Stochastic"))].copy()
    if len(convergence):
        count = convergence.model.str.extract(r"_(100|500|5000)$")[0]
        convergence["paths"] = count.fillna("1000").astype(int)
        convergence["simulation"] = convergence.model.str.replace(r"_(100|500|5000)$", "", regex=True)
        px.line(convergence.sort_values("paths"), x="paths", y="bucket_brier", color="simulation",
                log_x=True, markers=True, labels=labels, title="Trajectory convergence on the same test issues").show()
    path_results = []
    for path in sorted(root.glob("trajectory_*_path_scores.parquet")):
        table = pd.read_parquet(path).query("phase == 'test'")
        path_results.append(table.groupby("day").mean(numeric_only=True).mean().rename(
            path.stem.removesuffix("_path_scores")))
    if path_results:
        display(pd.DataFrame(path_results).round(4))
""")
md("""
    ## D. Intraday performance

    Hours use the checkpoint's elapsed New York clock position, with 25 identifying the endpoint. Market-relative curves use complete snapshots. Fundamental-relative skill uses the same issues as the relevant control.
""")
code("""
    names = list(dict.fromkeys([BASE, XGB, MARKET, alternative, market_pick, "hurdle_classifier_mlp",
                                "market_temperature", "market_correction_linear"]))
    hourly_weather = hours.query("cohort == 'independent_ladders' and model in @names")
    hourly_market = hours.query("cohort == 'market_matched' and model in @names")
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        "CRPS", "Bucket Brier", "Bucket log-loss", "Probability of additional warming"])
    for model, group in hourly_weather.groupby("model"):
        for i, value in enumerate(["crps", "bucket_brier", "bucket_log_loss", "p_up"]):
            fig.add_trace(go.Scatter(x=group.hour, y=group[value], name=model, legendgroup=model,
                                     showlegend=i == 0), row=i // 2 + 1, col=i % 2 + 1)
    fig.update_xaxes(title_text="Issuance hour")
    fig.update_layout(height=630)
    fig.show()

    for data, baseline in [(hourly_weather, BASE), (hourly_market, MARKET)]:
        ref = data.loc[data.model.eq(baseline)].set_index("hour").bucket_brier
        skill = data.assign(skill=100 * (1 - data.bucket_brier / data.hour.map(ref)))
        px.line(skill, x="hour", y="skill", color="model", labels={"hour": "Issuance hour", "skill": "Brier skill (%)"},
                title=f"Hourly bucket Brier skill against {baseline}").show()
""")
md("""
    ## E. Conditional regimes

    Feature cut points come from the head-training period. Realized upside and observed settlement discrepancies are retrospective slices. Low-support slices should be read with their climate-day counts.
""")
code("""
    slice_models = list(dict.fromkeys([BASE, XGB, alternative, "empirical_knn_100", "quantile_forest",
                                     "gaussian_mixture_2_seed19", "flow_1_seed19_stack"]))
    slices = regimes.query("cohort == 'independent_ladders' and model in @slice_models").copy()
    base_slices = slices.loc[slices.model.eq(BASE), ["dimension", "level", "bucket_brier"]]
    slices = slices.merge(base_slices.rename(columns={"bucket_brier": "control"}), on=["dimension", "level"])
    slices["Brier skill (%)"] = 100 * (1 - slices.bucket_brier / slices.control)
    display(slices[["model", "dimension", "level", "days", "crps", "bucket_brier", "Brier skill (%)"]]
            .sort_values(["dimension", "level", "model"]).round(3))
    show = slices.loc[slices.dimension.isin(["season", "nwp_disagreement", "settlement_ambiguity"]) &
                      slices.days.ge(12)]
    px.bar(show, x="level", y="Brier skill (%)", color="model", facet_col="dimension", barmode="group",
           hover_data=["days", "crps"], title="Skill by season, NWP disagreement and ASOS ambiguity").update_xaxes(
               matches=None, title=None).show()
""")
md("""
    ## F. Distribution shape

    Variance calibration compares mean predictive variance with the mean squared error of the predictive mean. Tail misses use the central 90% interval on the integer grid. A mode is a local peak with at least 4% probability and at least a 0.5 percentage-point rise on both sides. Randomized PIT uses common uniform fractions per issue. Bucket reliability and resolution use pooled binary outcomes and fixed probability bins. The bucket score is a sum across contracts, while decomposition components use the per-opportunity scale.
""")
code("""
    shape = main.loc[main.model.isin(slice_models), [
        "model", "mean_error", "variance", "rmse", "skew", "tail_miss", "lower_tail_miss", "upper_tail_miss",
        "at_high", "adjacent_mass", "modes", "multimodal", "boundary_mass", "entropy", "reliability",
        "resolution", "uncertainty"]].copy()
    shape["realized_mse"] = shape.pop("rmse") ** 2
    display(shape.round(4))
    rel = reliability.query("cohort == 'independent_ladders' and model in @slice_models")
    for kind, group in rel.groupby("kind"):
        fig = px.line(group, x="forecast", y="observed", color="model", markers=True,
                      hover_data=["opportunities"], title=f"Reliability of {kind}")
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot"})
        fig.show()
    pit = pits.query("cohort == 'independent_ladders' and model in @slice_models").copy()
    pit["fraction"] = pit["count"] / pit.groupby("model")["count"].transform("sum")
    fig = px.line(pit, x="lower", y="fraction", color="model", title="Randomized discrete PIT")
    fig.add_hline(y=.05, line_dash="dot")
    fig.show()
    if (root / "branch_and_component_diagnostics.parquet").exists():
        comp = read("branch_and_component_diagnostics").query(
            "cohort == 'independent_ladders' and quantity.str.startswith('weight_')", engine="python")
        if len(comp):
            comp["component"] = comp.model + " " + comp.quantity
            px.line(comp, x="hour", y="mean", color="component", facet_col="season",
                    title="Mixture utilization by issuance hour and season").show()
""")
md("""
    ## G. CRPS and bucket Brier Pareto frontier

    Candidate selection minimizes validation bucket Brier under each CRPS tolerance. The held-out scores and exploratory held-out frontier describe the outcome of that decision. Kalshi-conditioned results remain on their own frontier. Oracle forecasts are excluded.
""")
code("""
    def frontier_plot(cohort, phase):
        data = metrics.loc[metrics.cohort.eq(cohort) & metrics.phase.eq(phase) & ~metrics.oracle
                           & ~metrics.family.eq("Trajectory convergence")].merge(
            cost[["model", "parameters", "train_start", "train_end", "test_start", "test_end", "batch_ms_per_issue"]],
            on="model", validate="one_to_one")
        fig = px.scatter(data, x="crps", y="bucket_brier", color="family", symbol="model",
                         hover_name="model", hover_data=["days", "issues", "parameters", "train_start", "train_end",
                                                       "test_start", "test_end", "batch_ms_per_issue", "pareto"],
                         labels=labels, title=f"{phase.title()} frontier · {cohort.replace('_', ' ')}")
        points = data.loc[data.pareto].sort_values("crps")
        fig.add_trace(go.Scatter(x=points.crps, y=points.bucket_brier, mode="lines",
                                 line={"dash": "dot", "width": 1}, name="Pareto frontier"))
        families = set()
        for trace in fig.data:
            if trace.mode != "markers":
                continue
            family = trace.name.split(", ", 1)[0]
            trace.legendgroup = family
            trace.showlegend = family not in families
            trace.name = family
            trace.marker.size = 8
            families.add(family)
        return fig
    frontier_plot("independent_ladders", "selection").show()
    fig = frontier_plot("independent_ladders", "test")
    fig.show()
    fig.write_html(root / "pareto_frontier.html", include_plotlyjs=True)
    frontier_plot("market_matched", "test").show()
    display(selected.round(4))
""")
md("""
    ## H. Distribution case studies

    Examples use held-out issues with complete price snapshots. Score quadrants are selected within a validation-chosen alternative. The additional panels show an explicitly selected mixture, high-hurdle dominance, and a market disagreement.
""")
code("""
    key = ["day", "issue_at"]
    def series(name):
        return read(f"scores/{name}").set_index(key)

    score_base = series(BASE)
    candidate = series(alternative).query("phase == 'test' and quoted")
    delta = candidate[["crps", "bucket_brier"]] - score_base[["crps", "bucket_brier"]]
    cases = []
    for title, a, b in [("Both scores improve", -1, -1), ("Brier improves, CRPS deteriorates", 1, -1),
                        ("CRPS improves, Brier deteriorates", -1, 1), ("Both scores deteriorate", 1, 1)]:
        data = delta.loc[(delta.crps * a > 0) & (delta.bucket_brier * b > 0)]
        if len(data):
            cases.append((title, (data.crps * a + data.bucket_brier * b).idxmax(), alternative))
    if (root / "scores/gaussian_mixture_2_seed19.parquet").exists():
        mixture = series("gaussian_mixture_2_seed19").query("phase == 'test' and quoted and modes >= 2")
        if len(mixture):
            cases.append(("Multimodal mixture", mixture.modes.idxmax(), "gaussian_mixture_2_seed19"))
    dominant = score_base.query("phase == 'test' and quoted").at_high.idxmax()
    cases.append(("High hurdle dominates", dominant, alternative))
    disagreement = score_base.query("phase == 'test' and quoted").market_tv.dropna()
    cases.append(("Large market and fundamental divergence", disagreement.idxmax(), alternative))

    events, contracts = archived_contracts(lake)
    issue = issues.set_index(key)
    grid = np.arange(-51, 132)
    for title, stamp, model in cases:
        state = issue.loc[stamp]
        event = events.set_index("day").loc[stamp[0], "event_ticker"]
        ladder = contracts.loc[contracts.event_ticker.eq(event)].sort_values("low")
        member = bucket_membership(grid, ladder.low.to_numpy(), ladder.high.to_numpy())
        contract_labels = [f"≤{h:g}°F" if np.isneginf(l) else f"≥{l:g}°F" if np.isposinf(h)
                           else f"{l:g}–{h:g}°F" for l, h in zip(ladder.low, ladder.high)]
        fig = make_subplots(rows=2, cols=1, subplot_titles=["Integer settlement probabilities", "Listed contracts"])
        for name in dict.fromkeys([BASE, model, MARKET]):
            forecast = read(f"predictions/{name}").set_index(key).loc[stamp, "pmf"]
            if name != MARKET:
                fig.add_trace(go.Scatter(x=grid, y=forecast, mode="lines+markers", name=name), row=1, col=1)
            fig.add_trace(go.Bar(x=contract_labels, y=forecast @ member, name=name, showlegend=name == MARKET),
                          row=2, col=1)
        for value, label, color in [(state.actual, "CLINYC", "black"), (state.observed_extreme, "Inferred high", "gray"),
                                    (state.raw_hrrr, "Raw HRRR", "royalblue"), (state.raw_nbm, "Raw NBM", "teal")]:
            if np.isfinite(value):
                fig.add_vline(x=float(value), annotation_text=label, line_color=color, row=1, col=1)
        for upper in ladder.high.iloc[:-1]:
            fig.add_vline(x=upper + .5, line_dash="dot", line_color="gray", opacity=.6, row=1, col=1)
        fig.update_xaxes(range=[state.actual - 12, state.actual + 12], row=1, col=1)
        fig.update_layout(height=480, title=f"{title} · {stamp[0]} {stamp[1]:%H:%M} UTC")
        fig.show()

    if (root / "trajectory_cases.parquet").exists():
        paths = read("trajectory_cases").query("model == 'resample'")
        row = paths.iloc[-1]
        fig = go.Figure()
        lead = np.arange(1, len(row.raw) + 1)
        for count, sample in enumerate(row.trajectories):
            fig.add_scatter(x=lead, y=sample, name="Simulated", showlegend=count == 0,
                            line={"color": "royalblue"}, opacity=.20)
        fig.add_scatter(x=lead, y=row.raw, name="Issued HRRR", line={"color": "purple", "width": 3})
        fig.add_scatter(x=lead, y=row.observed, name="Hourly station verification", line={"color": "black", "width": 3})
        fig.update_layout(title=f"Coherent residual paths · {row.day} {row.issue_at:%H:%M} UTC",
                          xaxis_title="Lead time (hour)", yaxis_title="Temperature (°F)")
        fig.show()
""")
md("""
    ## I. Paired statistical significance and oracle bounds

    Intervals use 800 paired seven-date moving-block bootstrap draws after averaging within dates. Holm adjustment covers deployable model comparisons separately by cohort and score. Sensitivity slices and initialization comparisons are exploratory. The oracle rows use realized outcomes or retrospective proxies and are non-deployable.
""")
code("""
    chosen = selected.selected.unique()
    display(paired.loc[paired.model.isin(chosen) | paired.model.str.startswith("oracle_")].round(4))
    if (root / "robustness.parquet").exists():
        robust = read("robustness")
        display(robust.loc[~robust.slice.str.startswith("hour")].round(4))
        hour_intervals = robust.query("metric == 'bucket_brier' and slice.str.startswith('hour')", engine="python").copy()
        if len(hour_intervals):
            hour_intervals["hour"] = hour_intervals.slice.str.split().str[-1].astype(float)
            hour_intervals["plus"] = hour_intervals.upper - hour_intervals.delta
            hour_intervals["minus"] = hour_intervals.delta - hour_intervals.lower
            px.scatter(hour_intervals, x="hour", y="delta", color="model", error_y="plus", error_y_minus="minus",
                       facet_col="cohort", title="Paired hourly Brier differences for validation selections").show()
    display(main.loc[main.oracle, report].sort_values("bucket_brier").round(4))
    display(main.loc[main.model.str.contains("seed"), ["model", "crps", "bucket_brier", "modes"]].round(4))
""")
md("""
    ## J. Computational performance

    Latency is batch wall-clock time divided by issued forecasts. Trajectory timing includes the convergence simulation and trajectory scoring, and the common path fit is shared by all variants. Memory is the materialized PMF array in the scoring process. Serialized checkpoint size measures the local joblib artifact. Additional live dependencies are archived weather trajectories for path models and an as-of quote feed for market variants. Every model also needs the audited weather feature stream or the corresponding fundamental distribution.
""")
code("""
    fields = ["model", "family", "scope", "train_start", "train_end", "fit_s", "batch_ms_per_issue",
              "artifact_bytes", "pmf_working_mb", "parameters_count"]
    display(cost[fields].sort_values(["scope", "family", "model"]).round(3))
""")
md("""
    ## Research decision

    See the [research summary](docs/alternative_distributional_forecasting.md) for the eight research conclusions, implementation limits, and deployment recommendation.
""")


def execute_in_process(notebook):
    """Execute cells without kernel connection files on restricted Windows hosts."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    for count, cell in enumerate((item for item in notebook.cells if item.cell_type == "code"), start=1):
        print(f"Verifying notebook cell {count}", flush=True)
        with capture_output() as captured:
            result = shell.run_cell(cell.source)
        failure = result.error_before_exec or result.error_in_exec
        if failure:
            raise RuntimeError(f"Notebook code cell {count} failed: {captured.stdout}") from failure
        cell.execution_count = count
        cell.outputs = [nbf.v4.new_output("display_data", data=payload.data, metadata=payload.metadata)
                        for payload in captured.outputs]
        for name in ("stdout", "stderr"):
            content = getattr(captured, name)
            if content:
                cell.outputs.append(nbf.v4.new_output("stream", name=name, text=content))
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", type=Path, help="Write a separate executed notebook")
    args = parser.parse_args()
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    })
    nbf.validate(notebook)
    nbf.write(notebook, Path(__file__).resolve().parents[1] / "alternative_distributional_forecasting.ipynb")
    if args.execute:
        executed = execute_in_process(notebook)
        nbf.validate(executed)
        nbf.write(executed, args.execute)
