"""Scores, chronological validation-only pools, and Plotly artifacts for Full GNN."""

import json
import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ..store import atomic
from .blending import fit_pool
from .distributions import settlement_bins
from .evaluate import INTERVALS
from .extended_metrics import KEY, block_indices, clock_slot, interval, paired
from .full_gnn import VARIANTS
from .full_gnn_nwp import HistoricalForecast, Schema, fill_grid, partitions, read_rows
from .gnn_explainability import archive_mass
from .nwp import future_grid
from .run import write

LOG = logging.getLogger(__name__)
ORIGINAL = "stgnn_stitched"
LABELS = dict(zip(VARIANTS, ("Full GNN", "Full GNN 12h", "Full GNN 6h", "Full GNN NWP Only",
                             "Full GNN Aggregated", "Full GNN Observation Only", "Full GNN Aggregated Matched")))
LABELS.update(stgnn_stitched="Original GNN", archived_pool="Original ensemble (archived)",
              refit_original="Original ensemble (same-cohort refit)",
              refit_full_added="Updated ensemble (Full GNN added)",
              refit_full_replaces="Updated ensemble (Full GNN replaces original GNN)")


def support(settings):
    return np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)


def mass_from_archive(table, settings):
    outcomes = support(settings)
    out = np.zeros((len(table), len(outcomes)), dtype="float32")
    for i, (values, probabilities) in enumerate(zip(table.pmf_outcomes, table.pmf_probabilities)):
        if isinstance(values, np.ndarray):
            out[i, values - outcomes[0]] = probabilities
    return out


def score(rows, mass, settings, *, fractions=None):
    grid = support(settings)
    actual = rows.actual.to_numpy()
    cdf = mass.cumsum(axis=1)
    truth = actual[:, None] <= grid[:-1]
    mean = mass @ grid
    q50 = grid[(cdf < .5).sum(axis=1).clip(max=len(grid) - 1)]
    result = rows.copy()
    result["crps"] = ((cdf[:, :-1] - truth) ** 2).sum(axis=1)
    result["error"] = q50 - actual
    result["absolute_error"] = abs(q50 - actual)
    result["square_error"] = (mean - actual) ** 2
    result["mean_error"] = mean - actual
    result["median"] = q50
    result["mean"] = mean
    result["std"] = np.sqrt((mass * (grid - mean[:, None]) ** 2).sum(axis=1))
    result["entropy"] = -(mass * np.log(np.where(mass > 0, mass, 1))).sum(axis=1)
    if fractions is not None:
        at = (np.floor(actual + .5).astype(int) - grid[0]).clip(0, len(grid) - 1)
        row = np.arange(len(at))
        result["pit"] = (cdf[row, at] - (1 - fractions) * mass[row, at]).clip(0, 1)
    for level in INTERVALS:
        lo = grid[(cdf < (1 - level) / 2).sum(axis=1).clip(max=len(grid) - 1)]
        hi = grid[(cdf < (1 + level) / 2).sum(axis=1).clip(max=len(grid) - 1)]
        tag = round(level * 100)
        result[f"covered_{tag}"] = (actual >= lo) & (actual <= hi)
        result[f"width_{tag}"] = hi - lo
    return result


def summarize(scores, *group):
    fields = ["crps", "absolute_error", "square_error", "mean_error", "std", "entropy",
              *[f"{name}_{round(level*100)}" for name in ("covered", "width") for level in INTERVALS]]
    dates = scores.groupby([*group, "day"], observed=True)[fields].mean()
    out = dates.groupby(list(group), observed=True).mean()
    out["days"] = dates.groupby(list(group), observed=True).size()
    out["issues"] = scores.groupby(list(group), observed=True).size()
    out["rmse"] = np.sqrt(out.pop("square_error"))
    return out.rename(columns={"mean_error": "bias", "absolute_error": "mae"}).reset_index()


def compare(scores, comparisons, days, settings):
    draws = block_indices(days, settings)
    names = {name: rows for name, rows in scores.groupby("model")}
    out = []
    for reference, candidate in comparisons:
        if reference not in names or candidate not in names:
            continue
        for group in (None, "slot", "physical_stage", "relative_to_peak"):
            for row in paired(names[reference], names[candidate], days, draws, group=group):
                row.update(reference=reference, candidate=candidate, group=group or "overall")
                out.append(row)
    result = pd.DataFrame(out)
    result["window"] = result.window.astype(str)
    return result


def historical_trajectory_crps(benchmark, lake, scores, models, settings):
    """Compare GNNs and stitched daily maxima on matched test issuances."""
    schedule = pd.read_parquet(benchmark / "schedule.parquet",
                               columns=[*KEY, "start_at", "actual"], filters=[("split", "==", "test")])
    calendar = schedule.drop_duplicates("day").sort_values("day").set_index("day")
    clock = pd.to_datetime(future_grid(calendar, 60).ravel(), utc=True)
    keys = [*KEY, "crps"]
    static = pd.read_parquet(benchmark / "scores.parquet", columns=keys,
                             filters=[("model", "==", "stgnn_static")])
    full = scores.loc[scores.model.eq("full_gnn"), keys]
    matched = static.rename(columns={"crps": "static"}).merge(
        full.rename(columns={"crps": "full"}), on=KEY, validate="one_to_one"
    ).dropna(subset=["static", "full"])
    matched = schedule[KEY].merge(matched, on=KEY, validate="one_to_one")
    daily = matched.groupby("day").agg(static=("static", "mean"), full=("full", "mean"),
                                       issuances=("issue_at", "size")).reindex(calendar.index)

    low, high = settings["outcome_min"], settings["outcome_max"]
    actual = settlement_bins(calendar.actual, low, high)
    schema = Schema(("KNYC",), tuple(models), ("temperature_2m",))
    draws = block_indices(calendar.index, settings)
    comparisons = {"Base static GNN": daily.static, "Full GNN": daily.full}
    for model in models:
        paths = partitions(lake, HistoricalForecast.source, model, clock.min(), clock.max())
        rows = read_rows(paths, schema)
        if rows.init_at.notna().any():
            raise ValueError(f"Initialized {model} rows in a stitched partition")
        temperatures = fill_grid(rows, clock, schema).reshape(len(calendar), 24)
        complete = np.isfinite(temperatures).all(axis=1)
        peak_f = temperatures[complete].max(axis=1).astype(float) * 1.8 + 32
        error = np.abs(settlement_bins(peak_f, low, high) - actual[complete])
        comparisons[f"{model} (stitched NWP)"] = pd.Series(error, index=calendar.index[complete])

    table = []
    for label, crps in comparisons.items():
        paired_rows = daily.join(crps.rename("crps")).dropna()
        gain = paired_rows.crps - paired_rows.full
        ci_low, ci_high = interval(gain, calendar.index, draws)
        table.append({"Model": label, "Dates": len(paired_rows), "Issuances": int(paired_rows.issuances.sum()),
                      "CRPS (°F)": paired_rows.crps.mean(), "Static GNN CRPS (matched)": paired_rows.static.mean(),
                      "Full GNN CRPS (matched)": paired_rows.full.mean(), "Full GNN gain (°F)": gain.mean(),
                      "95% CI lower": ci_low, "95% CI upper": ci_high})
    return pd.DataFrame(table).set_index("Model")


def blend(rows, mass, constituents, settings):
    """Train on the benchmark's blend-fit validation segment and freeze per-slot weights."""
    cutoff = rows.loc[rows.day.ge(settings["selection_start"]), "issue_at"].min()
    learned = (rows.split.eq("validation") & rows.day.ge(settings["blend_start"]) &
               rows.day.lt(settings["selection_start"]) & rows.label_at.lt(cutoff)).to_numpy()
    active = np.stack([mass[n].sum(axis=1) > .99 for n in constituents], axis=1)
    complete = active.all(axis=1)
    learn = learned & complete
    if rows.loc[learn, "day"].nunique() < settings["blend_min_days"]:
        raise ValueError("Insufficient validation dates with all blend constituents")
    truth = rows.actual.to_numpy()[:, None] <= support(settings)[:-1]
    slots = rows.slot.to_numpy()
    weight_rows, scores, pools = [], [], {}
    conditions = {
        "refit_original": constituents[:-1],
        "refit_full_added": constituents,
        "refit_full_replaces": [n for n in constituents if n != ORIGINAL],
    }
    for variant, names in conditions.items():
        selected = [constituents.index(n) for n in names]
        pmf = np.stack([mass[n] for n in names], axis=1)
        cdf = pmf.cumsum(axis=2)[:, :, :-1]
        uniform = np.full(len(names), 1 / len(names))
        anchor = fit_pool(cdf[learn], truth[learn], rows.day.to_numpy()[learn], uniform, 1e-6)
        weights = np.broadcast_to(anchor, (len(rows), len(names))).copy()
        for slot in sorted(np.unique(slots)):
            includes = slots == slot
            use = learn & includes
            n_days = rows.loc[use, "day"].nunique()
            selected_weights = anchor
            if n_days >= settings["blend_min_days"]:
                penalty = settings["blend_penalty"] * max(1, 90 / n_days)
                selected_weights = fit_pool(cdf[use], truth[use], rows.day.to_numpy()[use], anchor, penalty)
            weights[includes] = selected_weights
            weight_rows.extend(dict(model=name, variant=variant, slot=slot, fit_days=n_days,
                                    weight=float(weight), fit_split="validation")
                               for name, weight in zip(names, selected_weights))
        deploy = weights * active[:, selected]
        fallback = (deploy.sum(axis=1) <= 0) & active[:, selected].any(axis=1)
        deploy[fallback] = active[fallback][:, selected]
        total = deploy.sum(axis=1, keepdims=True)
        np.divide(deploy, total, out=deploy, where=total > 0)
        pools[variant] = np.einsum("nm,nmb->nb", deploy, pmf)
        selection = rows.split.eq("validation") & rows.day.ge(settings["selection_start"]) & complete
        if selection.any():
            scored = score(rows.loc[selection, KEY + ["actual"]], pools[variant][selection], settings)
            scores.append(dict(model=variant, crps=scored.groupby("day").crps.mean().mean(),
                               dates=scored.day.nunique(), forecast_count=len(scored)))
    return pools, pd.DataFrame(weight_rows), pd.DataFrame(scores)


def calibration(rows, mass, settings):
    """Use inclusive two-degree integer settlement brackets with explicit outer tails."""
    grid = support(settings)
    starts = np.arange(20, 101, 2)
    edges = np.r_[-np.inf, starts, np.inf]
    actual = rows.actual.to_numpy()
    brier, reliability = [], []
    for start, stop in zip(edges[:-1], edges[1:]):
        chosen = (grid >= start) & (grid < stop)
        outcomes = (actual >= start) & (actual < stop)
        probability = mass[:, chosen].sum(axis=1)
        label = f"≤{stop-1:g}" if not np.isfinite(start) else (
            f"≥{start:g}" if not np.isfinite(stop) else f"{start:g}–{stop-1:g}")
        delta = pd.Series((probability - outcomes) ** 2, index=rows.day)
        brier.append(dict(bracket=label, lower=start, upper_exclusive=stop, brier=delta.groupby(level=0).mean().mean(),
                          observed=outcomes.mean(), mean_probability=probability.mean(), forecasts=len(rows)))
        bins = np.minimum((probability * 10).astype(int), 9)
        for bin_id in np.unique(bins):
            selected = bins == bin_id
            reliability.append(dict(bracket=label, bin=bin_id, forecasts=int(selected.sum()),
                                    probability_sum=probability[selected].sum(), event_count=outcomes[selected].sum()))
    return pd.DataFrame(brier), pd.DataFrame(reliability)


def listed_brackets(lake, rows, forecasts, settings):
    path = lake / "normalized/kalshi/markets/series=KXHIGHNY/rows.parquet"
    if not path.is_file():
        return pd.DataFrame()
    cols = ["contract_day", "strike_type", "floor_strike_numeric", "cap_strike_numeric", "ticker",
            "subtitle", "created_time", "settlement_value_dollars_numeric"]
    contracts = pd.read_parquet(path, columns=cols)
    contracts = contracts.loc[contracts.contract_day.isin(rows.day) &
                              contracts.settlement_value_dollars_numeric.isin([0, 1])]
    grid = support(settings)
    data = []
    availability = {name: pmf.sum(axis=1) > .99 for name, pmf in forecasts.items()}
    by_day = rows.groupby("day", sort=False).indices
    for contract in contracts.itertuples(index=False):
        floor, cap = contract.floor_strike_numeric, contract.cap_strike_numeric
        if contract.strike_type == "between" and pd.notna(floor) and pd.notna(cap):
            bracket = (grid >= floor) & (grid <= cap)
        elif contract.strike_type == "greater" and pd.notna(floor):
            bracket = grid > floor
        elif contract.strike_type == "less" and pd.notna(cap):
            bracket = grid < cap
        else:
            continue
        ids = by_day[contract.contract_day]
        ids = ids[rows.issue_at.iloc[ids].ge(contract.created_time).to_numpy()]
        for name, pmf in forecasts.items():
            use = ids[availability[name][ids]]
            if not len(use):
                continue
            probability = pmf[use][:, bracket].sum(axis=1)
            truth = contract.settlement_value_dollars_numeric
            data.append(dict(day=contract.contract_day, ticker=contract.ticker, bracket=contract.subtitle,
                             model=name, observed=truth, brier=np.mean((probability - truth) ** 2),
                             forecasts=int(use.sum())))
    return pd.DataFrame(data)


def slot_axis(fig):
    slots = [-14, -10, -6, -2, 0, 4, 8, 12, 16, 20, 24, 25]
    labels = ["10 ET (−1d)", "14 ET (−1d)", "18 ET (−1d)", "22 ET (−1d)", "00 ET", "04 ET",
              "08 ET", "12 ET", "16 ET", "20 ET", "00 ET (+1d)", "Settlement"]
    fig.update_xaxes(tickvals=slots, ticktext=labels, title="Forecast issuance (Eastern time)")
    return fig


def decorate(fig, bias):
    if bias:
        fig.add_annotation(x=0, y=1.13, xref="paper", yref="paper", showarrow=False, xanchor="left",
                           text="Exploratory • Historical NWP stitching can expose future-initialized runs")
        fig.update_layout(margin={"t": 120})
    return fig


def spaghetti(hourly, bias):
    fig = go.Figure()
    highlighted = {"full_gnn": "#d62728", ORIGINAL: "#1f77b4"}
    for name, table in sorted(hourly.groupby("model"), key=lambda pair: pair[0] in highlighted):
        table = table.sort_values("slot")
        color = highlighted.get(name, "#8792a1")
        fig.add_scatter(x=table.slot, y=table.crps, mode="lines", line={"color": color, "width": 3.4 if name in highlighted else 1},
                        opacity=1 if name in highlighted else .38, name=LABELS.get(name, name),
                        customdata=table[["days", "issues"]], hovertemplate="%{y:.3f} °F<br>Dates %{customdata[0]} · Issues %{customdata[1]}")
    fig.update_layout(template="plotly_white", title="Central Park daily maximum · Test CRPS by issuance",
                      yaxis_title="Settlement CRPS (°F)", legend_title="Forecast model", hovermode="closest")
    return decorate(slot_axis(fig), bias)


def _save_plot(out, name, fig):
    atomic(out / f"{name}.html", lambda p: fig.write_html(p, include_plotlyjs=True))


def report(inputs, geo, benchmark, output, settings, baseline, config, lake=None):
    from .full_gnn_diagnostics import diagnose

    lake = lake if lake is not None else benchmark.parent.parent
    model_output = sorted(output.glob("full_gnn*_forecasts.parquet"))
    if not model_output or not (output / "full_gnn_forecasts.parquet").is_file():
        raise ValueError("Train and archive Full GNN forecasts before generating the report")
    frame = inputs.frame
    rows = frame.loc[frame.split.isin(["validation", "test"])].copy()
    rows["slot"] = clock_slot(rows)
    test = rows.split.eq("test").to_numpy()
    trows = rows.loc[test].copy()
    trows["physical_stage"] = np.select(
        [trows.slot.lt(-6), trows.slot.lt(0), trows.solar_elevation.lt(0) & trows.slot.lt(12), trows.slot.lt(11),
         trows.slot.lt(14), trows.slot.lt(17), trows.checkpoint.eq("endpoint")],
        ["Preceding afternoon", "Preceding evening", "Before sunrise", "Morning heating", "Midday",
         "Typical maximum hours", "Settlement"],
        default="Late day")
    daily = trows.drop_duplicates("day").set_index("day")
    temperatures = np.stack(daily.retro_temp_f)
    present = np.isfinite(temperatures)
    peak_hour = np.where(present, temperatures, -np.inf).argmax(axis=1)
    peak = (daily.start_at + pd.to_timedelta(peak_hour, unit="h")).where(present.sum(axis=1) >= 16)
    delta = (trows.issue_at - trows.day.map(peak)).dt.total_seconds() / 3600
    trows["relative_to_peak"] = pd.cut(delta, [-np.inf, -2, 2, np.inf],
                                       labels=["More than 2h before", "Within 2h", "More than 2h after"]).astype("string")
    groups = trows[KEY + ["actual", "slot", "physical_stage", "relative_to_peak", "season"]]
    days = pd.Index(trows.day.unique())
    fractions = np.random.default_rng(settings["seed"]).uniform(size=len(trows))
    bias = inputs.provider.bias
    mass = {}
    for path in model_output:
        raw = pd.read_parquet(path)
        ordered = rows[KEY].merge(raw, on=KEY, how="left", validate="one_to_one")
        mass[raw.model.iat[0]] = mass_from_archive(ordered, settings)
    constituents = list(baseline["constituents"].values())
    if ORIGINAL not in constituents:
        raise ValueError("Benchmark constituent archive must include the original GNN")
    for name in {*constituents, baseline["selected"]}:
        mass[name] = archive_mass(benchmark, name, rows, settings).astype("float32")
    pools, weights, selection = blend(rows, mass, [*constituents, "full_gnn"], settings)
    pools["archived_pool"] = mass[baseline["selected"]]
    mass.update(pools)
    write(output, "ensemble_weights", weights.assign(nwp_bias=np.where(weights.variant.str.contains("full"), bias, None)))
    write(output, "ensemble_validation", selection.assign(nwp_bias=np.where(selection.model.str.contains("full"), bias, None)))
    eval_names = [name for name in mass if name in VARIANTS or name in pools or name == ORIGINAL]
    scored, brier, reliable = [], [], []
    test_mass = {}
    for name in eval_names:
        pmf = mass[name][test]
        keep = pmf.sum(axis=1) > .99
        test_mass[name] = pmf
        mass_i = pmf[keep]
        features = groups.loc[keep]
        metadata = dict(model=name, nwp_bias=bias if name in VARIANTS and name != "full_gnn_observation_only"
                        or name.startswith("refit_full") else None)
        scored.append(score(features, mass_i, settings, fractions=fractions[keep]).assign(**metadata))
        table, rel = calibration(features, mass_i, settings)
        brier.append(table.assign(**metadata))
        reliable.append(rel.assign(**metadata))
    scores = pd.concat(scored, ignore_index=True)
    write(output, "scores", scores)
    write(output, "bracket_brier", pd.concat(brier, ignore_index=True))
    write(output, "reliability", pd.concat(reliable, ignore_index=True))
    correlations = {}
    for name, pmf in mass.items():
        if name not in constituents and name not in ("full_gnn", *pools):
            continue
        mean = pmf[test] @ support(settings)
        correlations[name] = np.where(pmf[test].sum(axis=1) > .99, mean - groups.actual.to_numpy(), np.nan)
    corr = pd.DataFrame(correlations, index=groups.index)
    daily = corr.assign(day=groups.day).groupby("day").mean()
    correlation_tables = [daily.corr().rename_axis("reference").reset_index().assign(slot=np.nan)]
    for slot, indices in groups.groupby("slot").groups.items():
        result = corr.loc[indices].corr().rename_axis("reference").reset_index()
        correlation_tables.append(result.assign(slot=slot))
    write(output, "error_correlations", pd.concat(correlation_tables, ignore_index=True))
    comparisons = [(ORIGINAL, name) for name in VARIANTS]
    comparisons += [(name, "full_gnn") for name in VARIANTS if name != "full_gnn"]
    comparisons += [(r, c) for r in ("archived_pool", "refit_original")
                    for c in ("refit_full_added", "refit_full_replaces")]
    skill = compare(scores, comparisons, days, settings)
    write(output, "paired_skill", skill.assign(nwp_bias=np.where(
        skill[["reference", "candidate"]].apply(lambda s: s.str.startswith(("full_gnn", "refit_full")) &
                                                s.ne("full_gnn_observation_only")).any(axis=1), bias, None)))
    leader = summarize(scores, "model").merge(skill.loc[skill.group.eq("overall") & skill.reference.eq(ORIGINAL),
                                                        ["candidate", "pct"]], left_on="model", right_on="candidate",
                                                   how="left").drop(columns="candidate").rename(columns={"pct": "crps_skill_pct"})
    leader = leader.merge(scores[["model", "nwp_bias"]].drop_duplicates(), on="model").sort_values("crps")
    write(output, "leaderboard", leader)
    existing = pd.read_parquet(benchmark / "scores.parquet", columns=[*KEY, "model", "crps"])
    existing = existing.loc[existing.model.ne(ORIGINAL)].merge(groups[KEY + ["slot"]], on=KEY, validate="many_to_one")
    hourly_rows = pd.concat([scores[KEY + ["model", "slot", "crps"]], existing], ignore_index=True)
    hourly = hourly_rows.groupby(["model", "slot", "day"]).crps.agg(["mean", "size"]).reset_index()
    hourly = hourly.groupby(["model", "slot"], as_index=False).agg(crps=("mean", "mean"), days=("day", "size"), issues=("size", "sum"))
    affected = (hourly.model.str.startswith(("full_gnn", "refit_full")) &
                hourly.model.ne("full_gnn_observation_only"))
    hourly["nwp_bias"] = np.where(affected, bias, None)
    write(output, "hourly", hourly)
    _save_plot(output, "crps_spaghetti", spaghetti(hourly, bias))
    ens = hourly.loc[hourly.model.isin(pools)]
    fig = px.line(ens.assign(model=ens.model.map(LABELS)), x="slot", y="crps", color="model", markers=True,
                  title="Original and updated ensembles · Test CRPS")
    _save_plot(output, "ensemble_crps", decorate(slot_axis(fig), bias))
    fig = px.area(weights, x="slot", y="weight", color="model", facet_row="variant",
                  title="Validation-fitted ensemble composition by issuance")
    _save_plot(output, "ensemble_weights", decorate(slot_axis(fig), bias))
    inc = skill.loc[skill.reference.eq("refit_original") & skill.group.eq("slot")].copy()
    inc["slot"] = inc.window.astype(float)
    inc["upper"] = inc.high - inc.improvement
    inc["lower"] = inc.improvement - inc.low
    fig = px.line(inc.sort_values("slot"), x="slot", y="improvement", color="candidate", error_y="upper",
                  error_y_minus="lower", title="Paired CRPS improvement from Full GNN")
    fig.add_hline(y=0)
    _save_plot(output, "ensemble_incremental_skill", decorate(slot_axis(fig), bias))
    timings = pd.concat([pd.read_parquet(benchmark / "training.parquet").query("model == @ORIGINAL"),
                         *[pd.read_parquet(p) for p in sorted(output.glob("full_gnn*_timing.parquet"))]],
                        ignore_index=True)
    timings["batch_ms_per_forecast"] = timings.batch_seconds * 1000 / timings.inference_rows
    write(output, "training", timings)

    if (lake / "normalized").is_dir():
        write(output, "listed_bracket_brier", listed_brackets(lake, groups, test_mass, settings))
    diagnose(inputs, geo, benchmark, output, trows, scores, test_mass, settings, config, lake)
    manifest = dict(bias=bias, provider=inputs.provider.source, variants=list(eval_names), test_days=len(days),
                    test_issuances=len(trows), first_test_day=str(days[0]), last_test_day=str(days[-1]),
                    first_training_day=frame.loc[frame.split.eq("train"), "day"].min(),
                    last_training_day=frame.loc[frame.split.eq("train"), "day"].max(),
                    original_gnn=ORIGINAL, archived_ensemble=baseline["selected"],
                    ensemble_fit="Chronological blend-fit validation segment only, common constituents")
    atomic(output / "manifest.json", lambda p: p.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    LOG.info("Completed Full GNN report for %s test dates", len(days))

