"""Build and execute the full-year GNN explainability notebook."""

import argparse
from pathlib import Path
import sys
from textwrap import dedent

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


CELLS = [
    md("""
    # GNN explainability and attribution

    The target is the official NWS CLINYC Central Park daily extreme. Target date and UTC issuance identify
    each forecast. Charts use Eastern time. The 10 a.m. preceding-day issue starts the schedule, and the
    official climate-window cutoff ends it. Scores weight target days equally after averaging within day.
    Confidence intervals resample seven-day calendar blocks. Positive changes in removal experiments
    indicate that the removed input helped. The study uses weather data and official outcomes.
    """),
    code("""
    import json
    import os
    from pathlib import Path

    from IPython.display import Markdown, display
    from joblib import load
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio

    from chronokalshi.forecast import gnn_diagnostics as analysis, gnn_explain_plots as plots
    from chronokalshi.forecast.data import NODE, STATIC
    from chronokalshi.forecast.extended import cached
    from chronokalshi.forecast.gnn_ablation import ablation_directory, designs, NWP_GROUPS, retrain
    from chronokalshi.forecast.gnn_attribution import GRAPH_MODELS, attribute, infer, interventions, write_table
    from chronokalshi.forecast.gnn_explainability import (
        ARCHIVE_MODELS, AUX, KEY, mass_from_quantiles, prepare, summarize_delta, trained_model,
        with_normal, workspace,
    )

    pio.renderers.default = "plotly_mimetype"
    pd.set_option("display.max_columns", 18)
    TARGET = os.environ.get("CHRONOKALSHI_TARGET", "max")
    LAKE = Path("data")
    RUN = LAKE / "forecast" / f"extended_probabilistic_{TARGET}"
    EPOCHS, TRAIN_STRIDE, IG_STEPS = 3, 6, 12
    RECOMPUTE_MISSING = os.environ.get("CHRONOKALSHI_BUILD_MISSING", "1") == "1"

    if not (RUN / "manifest.json").exists():
        raise FileNotFoundError(f"Run python -m chronokalshi.forecast.extended --target {TARGET} --resume")
    manifest = json.loads((RUN / "manifest.json").read_text())
    directory, settings = workspace(LAKE, RUN, LAKE / "forecast" / f"gnn_explainability_{TARGET}")
    source = prepare(LAKE, RUN, directory, settings)
    variants = designs(source)
    fit_cache = ablation_directory(directory, EPOCHS, TRAIN_STRIDE)
    if RECOMPUTE_MISSING:
        fit_cache = retrain(source, settings, directory, epochs=EPOCHS, stride=TRAIN_STRIDE)
    attribution_dir = attribute(RUN, source, directory, settings, steps=IG_STEPS)
    ledger = analysis.metadata(source)
    calendar = sorted(ledger.day.unique())
    scores, original_training, controlled_training = analysis.experiment_tables(RUN, fit_cache, variants)
    paired, architecture_summary = analysis.experiment_summary(scores, ledger, controlled_training, settings)
    if RECOMPUTE_MISSING:
        assert set(controlled_training.model) == {variant.name for variant in variants}
    assert len(ledger) == manifest["test_issuances"] and len(calendar) == manifest["test_days"]
    assert not ledger.duplicated(KEY).any()
    assert all(len(scores[name]) == len(ledger) for name in ARCHIVE_MODELS)

    def table(frame, digits=3):
        display(frame.reset_index(drop=True).round(digits))

    def stats(frame, keys, metric="delta"):
        return summarize_delta(frame, settings, keys, metric=metric, calendar=calendar)

    def read_attribution(name):
        return pd.read_parquet(attribution_dir / f"{name}.parquet")

    display(Markdown(f"**{TARGET.upper()} · {calendar[0]} to {calendar[-1]} · {len(calendar)} dates · "
                     f"{len(ledger):,} forecasts · {len(controlled_training)} retrained controls**"))
    table(pd.DataFrame([load(attribution_dir / f"{name}_completed.joblib") for name in GRAPH_MODELS]), 7)
    """),
    md("""
    ## Architecture and information paths

    The shared 24-channel TCN encodes 24 hourly steps with two causal three-tap convolutions at dilations
    one and two. The temporal summary weights the final state 70% and the mean 30%. Six geographic fields
    and optional NWP values and availability flags enter the station projection. KNYC's state has a direct
    path to the decoder and a second path through the attention pool.

    Each origin has ten static edge inputs (distance, unit direction, elevation difference, and six geographic
    differences). The dynamic model adds temperature spread, wind alignment and an advection term. A 12-unit
    MLP yields an edge bias for the station/target dot-product attention. Missing latest station temperature
    sets the corresponding logit to −12. Even static-geometry attention can vary with encoded observations.
    The archived graph pools **once**, directly into KNYC, and therefore has no intermediate paths.

    The decoder combines the 24-dimensional KNYC and pooled states with five target auxiliaries. Its 11 quantiles
    yield 101 samples after monotone rearrangement and interpolation. A running-extreme bound allows 2°F slack.
    Rounding and tabulating integer outcomes produces the settlement PMF scored by CRPS.
    """),
    code("""
    plots.architecture().show()
    table(pd.DataFrame({"branch": ["Observations", "Static geography", "Auxiliaries", "NWP state", "Station MOS"],
        "fields": [", ".join(NODE), ", ".join(STATIC), ", ".join(AUX), f"{len(source.nwp_fields)} values plus "
                   "presence flags", "Corrected station temperature, MOS correction, past NWP running extreme"]}))
    table(original_training.loc[original_training.model.isin(ARCHIVE_MODELS),
          ["model", "parameters", "epoch", "train_rows", "validation_rows"]])
    """),
    md("""
    ## Graph contribution to forecasting skill

    The archived NWP and MOS hybrids start from a pretrained observation encoder. Retrained controls start from scratch, share
    the chronological partitions, a rotating one-in-six training sample, three epochs and one seed, and score
    the entire calibration and test schedules. The multistation TCN uses a narrower width to bring its parameter
    count closer to the GNN. Uniform, distance and wind weights use the same direct star. Full, local and
    seeded-randomized connectivity uses two shared-parameter passes. Sparse controls cover the network within
    two hops, so local and randomized paths can relay information through intermediate stations.
    """),
    code("""
    plots.skill_evolution(scores, ledger, ARCHIVE_MODELS,
                          title="Archived model CRPS by Eastern issuance time").show()
    plots.skill_evolution(scores, ledger,
        ["matched_tcn", "matched_dynamic", "matched_static", "matched_nwp", "matched_nwp_tcn",
         "graph_uniform", "graph_distance", "graph_wind", "graph_fully_connected", "graph_local", "graph_randomized"],
        title="Controlled graph ablations on the same forecast schedule").show()
    architecture = architecture_summary.loc[architecture_summary.experiment.eq("Architecture")]
    table(architecture.sort_values("delta").merge(
        controlled_training[["model", "parameters", "train_rows", "epoch", "validation_crps"]], on="model", how="left"))
    plots.error_bar(architecture, "Matched and archived architecture contrasts").show()
    table(stats(paired.loc[paired.experiment.eq("Architecture")], ["model", "baseline", "period"]).loc[
        lambda d: d.model.isin(["stgnn_static", "stgnn_dynamic", "matched_dynamic", "matched_nwp"])])
    """),
    md("""
    ## Station importance

    Inference removal suppresses one incoming edge and renormalizes the existing checkpoint. Retraining
    removes the station node and refits the network. Wind, cloud and recent same-valid-hour NWP error come
    from issuance-time measurements. Frontal, precipitation and marine subsets use retrospective day-level
    proxies. Stability uses the lagged 850 hPa minus 2 m temperature contrast.
    """),
    code("""
    inter = pd.concat([read_attribution(f"{name}_interventions") for name in GRAPH_MODELS
                      if (attribution_dir / f"{name}_interventions.parquet").exists()], ignore_index=True)
    reference = pd.concat([read_attribution(f"{name}_reference").assign(reference=name) for name in GRAPH_MODELS])
    primary = inter.loc[inter.reference.eq("stgnn_stitched")]
    mask = inter.loc[inter.method.eq("station_mask")].merge(ledger, on=KEY, validate="many_to_one")
    masked = mask.loc[mask.reference.eq("stgnn_stitched")]
    removed = paired.loc[paired.experiment.eq("Retrained station removal")]
    table(pd.concat([stats(mask.assign(method=mask.reference), ["station", "method"]),
                     stats(removed.assign(method="Retrained without station"), ["station", "method"])]))
    station_regimes = analysis.overall_and_conditional(masked,
        ["wind", "speed", "season", "stage", "stability", "cloud", "precipitation_reported",
         "marine_influence", "cold_front_proxy", "warm_front_proxy", "recent_error"],
        settings, ["station"], calendar)
    write_table(attribution_dir, "station_conditional_crps", station_regimes)
    table(station_regimes.groupby("condition", as_index=False).agg(cohorts=("cohort", "nunique"),
        minimum_dates=("dates", "min"), maximum_dates=("dates", "max")))
    for condition in ("wind", "stability", "season", "recent_error"):
        plots.heatmap(station_regimes.loc[station_regimes.condition.eq(condition)], "station", "cohort", "delta",
                      f"Station-removal CRPS by {condition}", signed=True).show()
    map_tables = []
    for stage, rows in [("All", masked), *list(masked.groupby("stage"))]:
        for wind in ["All", *sorted(rows.wind.dropna().unique())]:
            subset = rows if wind == "All" else rows.loc[rows.wind.eq(wind)]
            map_tables.append(stats(subset, ["station"]).assign(cohort=f"{wind} flow / {stage}"))
    plots.importance_map(source.geo, pd.concat(map_tables, ignore_index=True)).show()
    for rows, label in [(masked, "Archived edge removal"), (removed, "Retrained station removal")]:
        plots.heatmap(stats(rows, ["station", "slot"]), "station", "slot", "delta",
                      label + " by issuance", signed=True, xslot=True).show()
    """),
    md("""
    ## Edge representations and graph dynamics

    Each trace parquet stores origin, destination, UTC issue, model, graph layer, weather, fixed geography,
    NWP context, actual edge inputs, edge-scorer activations, scalar bias, attention, node encoding and the
    weighted message vector. Signed influence is the change in settlement median when an edge is removed.
    PCA and UMAP use an origin-by-season sample. Correlations use the full test panel and compare pooled
    and within-origin variation. Geography, thermal gradients, wind alignment, marine setting and stability
    can describe the representations. Attention and embedding clusters alone cannot establish a mechanism.
    """),
    code("""
    edge = read_attribution("stgnn_stitched_edges")
    layout = pd.DataFrame(source.nwp_fields, columns=["provider", "variable"]).assign(
        vector_column="source_nwp", vector_index=np.arange(len(source.nwp_fields)))
    write_table(attribution_dir, "edge_nwp_schema", layout)
    edge["edge"] = edge.origin + " → " + edge.destination
    neighbors = edge.loc[edge.origin.ne("KNYC")]
    table(pd.DataFrame([{"model": name, "rows": len(ledger)*len(source.geo), "layer": "KNYC attention pool"}
                        for name in GRAPH_MODELS]))
    embeddings = analysis.embedding_projection(edge, attribution_dir, settings["seed"])
    plots.projections(embeddings).show()
    plots.projection_by_weather(embeddings).show()
    table(embeddings.groupby("field").pca_fraction.first().reset_index())
    associations = analysis.physical_associations(edge)
    table(associations.assign(magnitude=lambda t: t.spearman.abs()).sort_values("magnitude", ascending=False)
          .groupby(["representation", "scope"], sort=False).head(4).drop(columns="magnitude"))
    metrics = ["attention", "wind_weight", "distance_weight", "message_norm"]
    upstream = neighbors.groupby(["day", "wind", "upstream"])[metrics].mean().reset_index()
    table(upstream.groupby(["wind", "upstream"], as_index=False).agg(**{
        **{field: (field, "mean") for field in metrics}, "dates": ("day", "nunique")}))
    plots.graph_regimes(source.geo, edge, ledger).show()
    daily = neighbors.groupby(["edge", "slot", "day"])[["attention", "message_norm"]].mean().reset_index()
    evolution = daily.groupby(["edge", "slot"], as_index=False).agg(
        attention=("attention", "mean"), message_norm=("message_norm", "mean"), dates=("day", "nunique"))
    for field in ("attention", "message_norm"):
        plots.heatmap(evolution, "edge", "slot", field, field.replace("_", " ").capitalize()+" by issue", xslot=True).show()
    nwp = analysis.nwp_performance(scores, ledger)
    write_table(attribution_dir, "observational_vs_nwp_paired_crps", nwp[[*KEY, "stage", "season",
        "crps_obs", "crps_nwp", "delta", "point_delta", "log_delta", "width_delta", "coverage_delta"]])
    transitions, event_flags = analysis.event_response(ledger, neighbors, nwp, primary)
    px.line(transitions, x="hours", y="average", facet_row="metric", color="event", hover_data=["dates"],
        height=700, title="Evolution around first proxy crossing per target day",
        template="plotly_white").update_yaxes(matches=None).show()
    """),

    md("""
    ## Feature reliance and distributional sensitivity

    Group masking removes standardized inputs and their presence channels. Temporal masks remove continuous
    history windows. Block permutation exchanges synchronized station/time inputs with another day in the same
    month at matching lead. Analog substitution exchanges blocks from days with similar observed weather,
    chosen retrospectively. The rest of the tensor stays fixed. Integrated gradients use training mean values
    with fixed availability. Their differentiable sample-CRPS objective differs from the integer-PMF score
    used for all other experiments. The completeness residual measures numerical integration error.

    The archive has pressure history, solar elevation and model-specific NWP states. Pressure tendency,
    temperature acceleration, observed radiation, soil, boundary-layer state, and NWP disagreement have
    no stand-alone observation or auxiliary channel. Provider-specific fields may carry related information.
    Running-extreme masking preserves the independent physical probability bound.
    """),
    code("""
    feature = primary.loc[primary.method.isin(["feature_mask", "block_permutation", "analog_perturbation"])]
    feature_summary = stats(feature, ["method", "feature_group"])
    for method in ("feature_mask", "block_permutation", "analog_perturbation"):
        plots.error_bar(feature_summary.loc[feature_summary.method.eq(method)],
                        method.replace("_", " ").capitalize(), label="feature_group").show()
    ret_feature = paired.loc[paired.experiment.eq("Retrained features")]
    plots.error_bar(stats(ret_feature, ["feature_group"]), "Feature removal after retraining",
                    label="feature_group").show()
    plots.heatmap(stats(primary.loc[primary.method.eq("station_feature")], ["station", "feature_group"]),
                  "station", "feature_group", "delta", "Station-specific feature masking", signed=True).show()
    ig = read_attribution("integrated_gradients")
    ig_long = ig.drop(columns=["surrogate_difference", "completeness_residual"]).melt(KEY, var_name="feature", value_name="ig")
    plots.error_bar(stats(ig_long, ["feature"], metric="ig"),
                    "Integrated gradients · signed contribution to continuous CRPS", label="feature").show()
    table(ig.completeness_residual.abs().describe(percentiles=[.5, .9, .95]).rename("absolute_error").reset_index())
    """),
    code("""
    selected_metrics = [key for key in plots.SCORED if key != "crps"] + ["absolute_error", "covered_90"]
    distribution = primary.loc[primary.method.isin(["station_mask", "feature_mask", "nwp_mask"])].merge(
        reference.loc[reference.reference.eq("stgnn_stitched"), [*KEY, *selected_metrics]],
        on=KEY, suffixes=("", "_original"), validate="many_to_one")
    for key in selected_metrics:
        distribution[key] = distribution[key].astype(float) - distribution.pop(f"{key}_original").astype(float)
    distribution["input"] = distribution.station.mask(distribution.station.eq(""), distribution.feature_group)
    changes = distribution.melt([*KEY, "input", "method"], value_vars=[*selected_metrics, "delta"],
                                var_name="statistic", value_name="change")
    probability_summary = stats(changes, ["method", "input", "statistic"], metric="change")
    write_table(attribution_dir, "distribution_sensitivity", probability_summary)
    table(probability_summary.loc[probability_summary.input.isin(["KSMQ", "KLGA", "All stations", "Station temperature"])])
    spread = neighbors.groupby(KEY).source_temperature_f.std().rename("temperature_spread").reset_index()
    uncertainty = reference.loc[reference.reference.eq("stgnn_stitched")].merge(spread, on=KEY).merge(ledger, on=KEY)
    uncertainty["spread"] = pd.cut(uncertainty.temperature_spread, [0, 1, 2, 4, np.inf])
    variation = uncertainty.groupby(["stage", "spread", "day"], observed=True).width_90.mean().reset_index()
    variation = variation.groupby(["stage", "spread"], observed=True).width_90.agg(width="mean", dates="size").reset_index()
    px.line(variation.assign(spread=lambda t: t.spread.astype(str)), x="spread", y="width", color="stage",
            markers=True, hover_data=["dates"], template="plotly_white",
            title="90% interval width by observed station temperature spread").show()
    """),
    md("""
    ## NWP variable value and forecast conditions

    The Historical Forecast API supplies valid times. Main predictors use the benchmark's three-hour
    availability lag proxy, whereas the initialized raw benchmark uses a four-hour publication allowance.
    The future-valid stitched score below uses the entire target window retrospectively and is excluded
    from every forecast and attribution comparison.

    Addition contrasts add one group to observations. Removal contrasts use the extended multimodel control.
    The temperature-only and non-temperature models test independent predictive value; the latter also removes
    temperature tendencies and the derived stability contrast. The station MOS model uses cross-fitted
    corrections. The controlled residual model learns corrections to an as-of, lagged NWP baseline.
    """),
    code("""
    nwp_experiments = architecture_summary.loc[architecture_summary.experiment.isin(
        ["Retrained NWP removal", "Retrained NWP addition", "Single NWP provider"])]
    table(nwp_experiments.merge(controlled_training[["model", "feature_group"]], on="model").sort_values(["experiment", "delta"]))
    nwp_rows = paired.loc[paired.experiment.eq("Retrained NWP removal")]
    nwp_regimes = analysis.overall_and_conditional(nwp_rows, ["wind", "season", "cloud", "recent_error",
        "disagreement", "stability", "marine_influence", "cold_front_proxy", "stage"],
        settings, ["feature_group"], calendar)
    write_table(fit_cache, "nwp_variable_conditional_crps", nwp_regimes)
    for condition in ("wind", "stability", "recent_error"):
        plots.heatmap(nwp_regimes.loc[nwp_regimes.condition.eq(condition)], "feature_group", "cohort", "delta",
                      f"NWP feature removal by {condition}", signed=True).show()
    table(pd.DataFrame([{"feature": group, "providers_with_values": ", ".join(
        sorted({provider for j, (provider, field) in enumerate(source.extra_fields)
                if field in fields and np.isfinite(source.expanded[:, :, j]).any()}))}
        for group, fields in NWP_GROUPS.items()]))
    retrospective = analysis.future_stitched_diagnostic(LAKE, ledger, settings)
    if len(retrospective):
        table(retrospective.absolute_error.agg(["mean", "count"]).rename("Future-valid HRRR daily-extreme MAE").reset_index())
    """),
    code("""
    conditions = ["recent_error", "disagreement", "wind", "speed", "season", "cloud", "radiation",
                  "temperature_tendency", "cold_front_proxy", "warm_front_proxy", "marine_influence", "stage"]
    nwp_conditional = analysis.overall_and_conditional(nwp.assign(model="NWP − observations"),
                                                        conditions, settings, ["model"], calendar)
    table(nwp_conditional)
    plots.nwp_spaghetti(nwp).show()
    px.histogram(nwp, x="delta", color="skill_group", nbins=65, template="plotly_white",
                 labels={"delta": "NWP minus observational CRPS (°F)"},
                 title="Paired NWP improvement and degradation").show()
    error_phase = stats(nwp, ["recent_error", "stage"])
    plots.heatmap(error_phase.assign(recent_error=lambda t: t.recent_error.astype(str)), "recent_error", "stage",
                  "delta", "NWP CRPS impact by recent error and issuance phase", signed=True).show()
    for diagnostic in ("recent_error", "disagreement", "radiation"):
        curve = nwp_conditional.loc[nwp_conditional.condition.eq(diagnostic)].copy()
        px.line(curve, x="cohort", y="delta", markers=True, hover_data=["dates", "issues"],
                template="plotly_white", title=f"NWP response by {diagnostic.replace('_', ' ')}").show()
    calibration = analysis.calibration_table(nwp, settings, calendar)
    table(calibration)
    dependence = primary.loc[primary.method.eq("nwp_mask")].merge(ledger, on=KEY)
    plots.heatmap(stats(dependence.assign(group="All"), ["group", "slot"]), "group", "slot", "delta",
                  "Checkpoint NWP dependency by issuance", signed=True, xslot=True).show()
    fitted = reference.loc[reference.reference.eq("stgnn_stitched"), [*KEY, "mean", "variance"]]
    adaptation = dependence.merge(fitted, on=KEY, suffixes=("_masked", "_original"))
    adaptation["mean_movement"] = abs(adaptation.mean_masked-adaptation.mean_original)
    adaptation_table = stats(adaptation, ["stage", "recent_error"], metric="mean_movement")
    plots.heatmap(adaptation_table.assign(recent_error=lambda t: t.recent_error.astype(str)), "recent_error",
                  "stage", "delta", "Mean movement after masking NWP at comparable issuance phases").show()
    """),
    md("""
    The fixed-phase masking comparison measures reliance conditional on recent as-of errors. The strength of
    NWP inputs can change with horizon and regime, even within an issuance phase. The analysis can describe
    this behavior without identifying an internal error-discounting mechanism. Coverage errors use nominal
    90% intervals; log scores also reflect probability concentration at the observed settlement.
    """),
    md("""
    ## NWP → station → KNYC

    Provider temperatures are compared with station observations at the same valid hour. A training-only
    ridge probe measures the value of each station for KNYC temperature three hours later after adding
    current temperature and tendency to a KNYC baseline. For the official daily extreme, target-only and
    neighbor-only NWP controls separate direct conditioning from station-mediated transfer. The archived
    NWP checkpoint is also tested with NWP or observations removed from each station in turn.
    """),
    code("""
    station_nwp, station_probe = analysis.transfer_diagnostics(source, settings)
    table(station_nwp.sort_values(["station", "mae_f"]))
    table(station_probe.sort_values("delta"))
    table(architecture.loc[architecture.model.isin(["matched_direct_nwp", "matched_neighbor_nwp", "matched_nwp",
                                                     "matched_mos", "matched_direct_mos"])])
    transfer = stats(primary.loc[primary.method.isin(["station_nwp", "station_observations"])], ["station", "method"])
    plots.heatmap(transfer, "station", "method", "delta", "Station inputs to KNYC · paired CRPS change", signed=True).show()
    """),
    md("""
    ## Representative dates

    The raw NWP case requires at least 12 paired cutoffs. Physical-event proxies select a date near
    the median NWP effect in that cohort. The dashboard plots observed temperatures, spatial gradients,
    past-valid NWP, the longest available initialized trajectory, wind/cloud, messages, input attribution,
    forecast probability and CRPS. The graph slider uses the actual archived model state at each cutoff.
    Meteorological events coincide with changes in the displayed forecasts.
    """),
    code("""
    cases = analysis.select_cases(scores, nwp, ledger, event_flags)
    cases["mean_nwp_delta"] = cases.day.map(nwp.groupby("day").delta.mean())
    cases["mean_dynamic_crps"] = cases.day.map(scores["stgnn_dynamic"].groupby("day").crps.mean())
    table(cases)

    def view_case(day):
        plots.case_dashboard(RUN, source, scores, edge, inter, day, settings).show()
        plots.graph_day(source.geo, edge, day).show()

    for day, events in cases.groupby("day", sort=False):
        display(Markdown(f"### {day} · {' / '.join(events.selection)}"))
        weather = ledger.loc[ledger.day.eq(day)]
        step = nwp.loc[nwp.day.eq(day)].sort_values("delta", key=lambda x: x.abs(), ascending=False).iloc[0]
        change = weather.KNYC__temp_change_180.dropna()
        strongest = change.loc[change.abs().idxmax()] if len(change) else np.nan
        focus = neighbors.loc[neighbors.day.eq(day) & neighbors.issue_at.eq(step.issue_at)]
        lead = focus.loc[focus.attention.idxmax()]
        display(Markdown(f"Observed wind peaked at **{weather.KNYC__wind_kt.max():.0f} kt**. The largest "
                         f"three-hour change was **{strongest:+.1f}°F**. The largest paired NWP CRPS contrast was "
                         f"**{step.delta:+.2f}°F** at **{step.clock_et} Eastern**, with **{step.recent_nwp_error:.1f}°F** "
                         f"recent NWP error and **{step.KNYC__cloud:.0%}** cloud cover. At that issue "
                         f"**{lead.origin}** received the largest neighboring attention weight "
                         f"({lead.attention:.2f}) and removing it changed the forecast median by "
                         f"**{-lead.signed_median_influence_f:+.1f}°F**."))
        view_case(day)
    """),
    code("""
    issue = nwp.loc[nwp.delta.abs().idxmax()]
    position = np.flatnonzero(source.frame.day.eq(issue.day) & source.frame.issue_at.eq(issue.issue_at))
    model, saved, batch = trained_model(RUN, source, "stgnn_stitched", position)
    selected = with_normal(source.frame.iloc[position], source)
    _, q = infer(model, saved, batch, selected, settings)
    support = np.arange(settings["outcome_min"]-1, settings["outcome_max"]+2)
    scenarios = {"Original": mass_from_quantiles(q, selected, settings, saved["levels"])[0]}
    for method, station, group, change in interventions(source, selected, model, batch, "stgnn_stitched", settings["seed"]):
        if (method == "nwp_mask" or method == "station_mask" and station in ("KLGA", "KSMQ")
                or method == "feature_mask" and group in ("Station temperature", "NWP radiation")):
            _, q = infer(model, saved, batch, selected, settings, change)
            scenarios[f"{station} {group}".strip()] = mass_from_quantiles(q, selected, settings, saved["levels"])[0]
        if len(scenarios) >= 6:
            break
    used = np.stack(list(scenarios.values())).sum(axis=0) > 0
    fig = go.Figure()
    for label, pmf in scenarios.items():
        fig.add_scatter(x=support[used], y=pmf[used], mode="lines+markers", name=label)
    fig.add_vline(x=selected.actual.iat[0], line_color="#777", line_dash="dot")
    fig.update_layout(template="plotly_white", title=f"Probability sensitivity · {issue.day} {issue.clock_et} ET",
                      xaxis_title="Settlement temperature (°F)", yaxis_title="Probability").show()
    """),

    md("""
    ## Ensemble complementarity

    Both static pools refit simplex weights on the same May–August validation cutoffs and frozen constituent
    choices. The test comparison holds constituent availability and the scoring schedule fixed.
    """),
    code("""
    pools, weights = cached(directory, "refit_ensemble_without_gnn", lambda:
                            analysis.ensemble_without_graph(RUN, source, settings, manifest), True)
    ensemble = stats(analysis.compare(pools, "Refit ensemble with GNNs", "Refit ensemble without GNNs"),
                     ["model", "baseline"])
    table(ensemble)
    table(weights.sort_values(["pool", "weight"], ascending=[True, False]))
    """),
    md("## Conclusions"),
    code("""
    def claim(rows, name, label):
        group = rows.loc[rows.model.eq(name)]
        if group.empty:
            return f"- {label} · result unavailable."
        r = group.iloc[0]
        uncertainty = " The interval spans zero." if r.low <= 0 <= r.high else ""
        return (f"- {label} · **{r.delta:+.3f}°F** paired CRPS "
                f"(95% interval {r.low:+.3f} to {r.high:+.3f}; {r.dates} dates).{uncertainty}")

    summary = [
        claim(architecture, "stgnn_static", "Archived static GNN minus multistation TCN"),
        claim(architecture, "stgnn_dynamic", "Archived dynamic GNN minus multistation TCN"),
        claim(architecture, "matched_dynamic", "Matched dynamic graph minus parameter-comparable temporal model"),
        claim(architecture, "stgnn_stitched", "Saved NWP-conditioned minus observational graph"),
        claim(architecture, "matched_nwp vs observations", "Matched NWP-conditioned minus observational graph"),
        claim(architecture, "matched_direct_nwp", "Restricting NWP to KNYC after retraining"),
        claim(architecture, "matched_neighbor_nwp", "Restricting NWP to the neighboring stations after retraining"),
        claim(architecture, "matched_direct_mos", "Direct KNYC MOS minus station-network MOS GNN"),
        claim(ensemble, "Refit ensemble with GNNs", "Refitted ensemble with GNNs minus pool without GNNs"),
    ]
    rank = stats(removed, ["station"]).sort_values("delta", ascending=False)
    full = stats(masked, ["station"]).sort_values("delta", ascending=False)
    if len(rank):
        station, checkpoint = rank.iloc[0], full.iloc[0]
        summary.append(f"- **{station.station}** had the largest retrained removal penalty ({station.delta:+.3f}°F). "
                       f"**{checkpoint.station}** ranked first by checkpoint edge removal ({checkpoint.delta:+.3f}°F).")
    flows = station_regimes.loc[station_regimes.condition.eq("wind") & station_regimes.dates.ge(20)]
    if len(flows):
        leaders = flows.sort_values("delta", ascending=False).drop_duplicates("cohort")
        labels = ", ".join(f"{row.cohort.lower()} {row.station} ({row.delta:+.3f}°F)" for row in leaders.itertuples())
        summary.append(f"- The largest edge removal penalties by wind category were {labels}.")
    largest = nwp_conditional.loc[nwp_conditional.condition.ne("All") & nwp_conditional.dates.ge(32)].sort_values("delta")
    if len(largest):
        benefit, harm = largest.iloc[0], largest.iloc[-1]
        summary.append(f"- In cohorts with at least 32 dates, the strongest favorable NWP contrast was "
            f"**{benefit.condition} / {benefit.cohort}** ({benefit.delta:+.3f}°F), and the least favorable "
            f"was **{harm.condition} / {harm.cohort}** ({harm.delta:+.3f}°F).")
    for label, method in (("removal", "Retrained NWP removal"), ("addition", "Retrained NWP addition")):
        ranked = nwp_experiments.loc[nwp_experiments.experiment.eq(method)].sort_values(
            "delta", ascending=label == "addition")
        if len(ranked):
            row = ranked.iloc[0]
            group = controlled_training.set_index("model").loc[row.model, "feature_group"]
            summary.append(f"- Strongest NWP group {label} contrast · **{group}**, {row.delta:+.3f}°F "
                           f"(95% interval {row.low:+.3f} to {row.high:+.3f}).")
    simple = architecture.loc[architecture.model.isin(["graph_uniform", "graph_distance", "graph_wind"])]
    static = stats(analysis.compare(scores, "matched_static", "matched_dynamic"), ["model", "baseline"])
    best_simple = pd.concat([simple, static]).sort_values("delta").iloc[0]
    summary.append(claim(pd.DataFrame([best_simple]), best_simple.model, f"Best simplified graph ({best_simple.model})"))
    association = associations.loc[associations.scope.eq("Within origin") &
        associations.characteristic.eq("wind_alignment_ms")].sort_values("spearman", key=abs, ascending=False).iloc[0]
    summary.append(f"- The strongest within-station association with wind alignment was in "
                   f"**{association.representation}** (Spearman {association.spearman:+.2f}).")
    r = calibration.iloc[0]
    summary.append(f"- NWP shifted median MAE by **{r.point_delta:+.3f}°F**, 90% coverage error by "
                   f"**{r.coverage_error_delta*100:+.2f} percentage points**, and interval width by **{r.width_delta:+.2f}°F**.")
    phase = adaptation_table.loc[adaptation_table.stage.eq("Intraday") & adaptation_table.dates.ge(20)].sort_values("recent_error")
    if len(phase) > 1:
        a, b = phase.iloc[0], phase.iloc[-1]
        summary.append(f"- Intraday NWP masking changed the mean by **{a.delta:.2f}°F** at recent errors "
                       f"{a.recent_error} and **{b.delta:.2f}°F** at {b.recent_error}. This comparison provides "
                       "limited evidence about selective internal discounting because NWP informativeness also varies.")
    display(Markdown("\\n".join(summary)))
    """),
    md("""
    Trace parquets and retrained checkpoints are cached under `data/forecast/gnn_explainability_<target>`.
    Install the modeling and visualization dependencies with `uv pip install -e ".[forecast,explainability]"`.
    For a denser sensitivity run, set `TRAIN_STRIDE = 1` and `EPOCHS = 12` before rebuilding or executing.
    The displayed controlled effects use one training seed. Intervals describe the test calendar, and the
    many weather and feature comparisons are exploratory. Tail probabilities use thresholds 5°F above and
    below the training-period monthly mean official extreme.
    """),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("08_gnn_explainability_and_attribution.ipynb"))
    args = parser.parse_args()
    notebook = nbf.v4.new_notebook(cells=CELLS, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    if args.execute:
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable

        def progress(cell, cell_index, **kwargs):
            if cell.cell_type == "code":
                print(f"Executing cell {cell_index + 1}/{len(CELLS)}", flush=True)

        NotebookClient(notebook, km=manager, timeout=7200, on_cell_start=progress).execute(cleanup_kc=True)
    nbf.validate(notebook)
    nbf.write(notebook, args.output)


if __name__ == "__main__":
    main()

