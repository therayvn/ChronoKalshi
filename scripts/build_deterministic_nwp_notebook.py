"""Build the deterministic NWP training and evaluation notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "26_deterministic_nwp_model_comparison.ipynb"
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Deterministic NWP model comparison

Forecast the official NWS daily maximum temperature at Central Park using causal station observations and initialized forecasts. Compare IFS HRES, NOAA HRRR, NOAA NBM’s deterministic hourly NBH bulletin, and all three together.

| Inputs | XGBoost Residual | Full GNN | Crazy 8 |
|---|---|---|---|
| IFS HRES | IFS Residual | IFS Full GNN | IFS Crazy 8 |
| HRRR | HRRR Residual | HRRR Full GNN | HRRR Crazy 8 |
| NBM NBH | NBM Residual | NBM Full GNN | NBM Crazy 8 |
| All three | Trio Residual | Trio Full GNN | Trio Crazy 8 |

XGBoost learns corrections to the Central Park forecast high and converts its point prediction to a PMF with chronological validation residuals. Full GNN keeps its 24-hour temporal encoder, station graph, and quantile head. The retrained Crazy 8 variants pool source-specific residual and Static GNN forecasts. Their Static GNNs receive station-level forecast summaries.

**Crazy 8 Prime** is the archived benchmark. It combines the calibrated IFS HRES XGBoost residual model with an observation-only Static GNN. All Crazy 8 variants use the same cubic handoff from 08:00 to 16:00 Eastern, during which the GNN weight rises from 25% to 75%. The saved checkpoints, weights, and timing assumptions for Prime are in [config/crazy8_prime.toml](config/crazy8_prime.toml)."""),
    md("""## Run the experiment

From the repository root, use the Python environment with the project's forecast dependencies. The local lake is read for these jobs and the experiment writes under `data/forecast/deterministic_nwp`. The NBM backfill continues on its own schedule.

```powershell
python -m chronokalshi.forecast.deterministic_run --phase inventory
python -m chronokalshi.forecast.deterministic_run --phase prepare
python -m chronokalshi.forecast.deterministic_run --phase all
```

The inventory step only reads Parquet metadata. Preparation indexes initialized runs, generates features, and audits point-in-time coverage. The full command trains configurations with sufficient coverage, resumes saved fits for the same input snapshot, and builds evaluation tables. Use `--phase report` to regenerate reports for the latest prepared snapshot, and `--model HRRR --family Residual` to run a subset. A revised archive produces a new run directory. The configuration is in [config/deterministic_nwp.toml](config/deterministic_nwp.toml).

Execute this notebook from the repository root to read available artifacts. Run the report phase to refresh tables from an existing set of matched predictions. Set `OUTPUT` below to inspect another experiment directory."""),
    code("""import json
import tomllib
from pathlib import Path

import pandas as pd
import plotly.express as px
from IPython.display import display

OUTPUT = Path("data/forecast/deterministic_nwp")
pointer = OUTPUT / "latest.json"
RUN = OUTPUT / json.loads(pointer.read_text(encoding="utf-8"))["run"] if pointer.exists() else None
MODEL_TYPES = {"Residual": "XGBoost Residual", "Full GNN": "Full GNN", "Crazy 8": "Crazy 8"}
INPUTS = {"IFS": "IFS HRES", "HRRR": "HRRR", "NBM": "NBM NBH", "Trio": "Trio"}
MODEL_LABELS = pd.DataFrame([
    {"model": f"{source} {family}", "model_type": name, "inputs": inputs}
    for family, name in MODEL_TYPES.items() for source, inputs in INPUTS.items()
])
PRIMARY = MODEL_LABELS.model.tolist()
with Path("config/crazy8_prime.toml").open("rb") as config:
    prime = tomllib.load(config)["model"]
FROZEN = prime["name"]

def read(name, *, output=RUN, **options):
    path = output / f"{name}.parquet" if output is not None else None
    return pd.read_parquet(path, **options) if path is not None and path.exists() else pd.DataFrame()


def matched(name):
    table = read(name)
    if table.empty:
        return table
    prime_label = {prime["archived_score_label"]: FROZEN}
    labels = {column: prime_label for column in ("model", "reference", "candidate") if column in table}
    return table.loc[table.cohort.eq("matched")].replace(labels)

def main_models(frame):
    return frame.loc[frame.model.isin([*PRIMARY, FROZEN]) | frame.model.str.startswith("Raw ")]

def show(table, message="This table is pending."):
    if table.empty:
        print(message)
    else:
        display(table)

print(f"Experiment snapshot {RUN.name}" if RUN else "No prepared experiment snapshot yet.")
"""),
    md("""## Coverage and release clocks

Each source uses the latest eligible initialization and its archived leads. Time alignment matches exact valid hours and leaves gaps in the observed input tensor. The IFS and HRRR archive delays are configurable proxies when release timestamps are unavailable. NBH uses the normalized publication clock, which retains recorded and estimated provenance. IFS retrospective runs use simulated release times. Unknown observation receipts are replayed with a 60-minute delay.

The default calendar follows the frozen IFS benchmark. Validation begins June 1, 2025, and the held-out test runs from December 1, 2025, through December 16, 2026, inclusive. Split boundaries use settlement dates and embargo earlier labels published at or after the next split’s first issue.

The run cache preserves the native hourly horizons. Each feature bundle includes the next 24 hours and the available hours of the target climate day. The availability gate requires at least one target-day Central Park temperature from each of the three sources. Every model also uses the same training and validation issues."""),
    code("""inventory = read("archive_inventory", output=OUTPUT)
if not inventory.empty:
    monthly = inventory.groupby(["source", "month"], as_index=False).rows.sum()
    px.bar(monthly, x="month", y="rows", color="source", facet_row="source",
           title="Local archive rows by month").update_yaxes(matches=None).show()
else:
    print("Run the inventory phase to inspect locally available NWP partitions.")

show(read("run_provenance"))
show(read("point_in_time_audit"))
coverage = matched("coverage")
if not coverage.empty:
    display(coverage.loc[coverage.configuration.eq("Trio")].drop(columns=["cohort", "configuration"]))
show(matched("training_status").drop(columns="cohort", errors="ignore"), "Training status is pending.")

evaluation = matched("evaluation_coverage")
if not evaluation.empty and FROZEN in evaluation.model.values:
    show(evaluation.loc[evaluation.model.eq(FROZEN), ["first_day", "last_day", "days", "issues"]])
"""),
    md("""## CRPS by model type

All model scores, raw controls, and ablation comparisons use the same held-out settlement dates and exact UTC issue times. Each issue must have an official label, all three NWP sources, and a Crazy 8 Prime forecast. The panels share a CRPS scale and use the same colors for forecast inputs. Lower scores are better.

Raw forecasts are deterministic point masses for CRPS and the Brier score. The raw controls use the maximum over a selected cycle’s archived target-day hours and can be partial. A complete-day control requires all 24 hours for every matched issue. Brier averages the configured exceedance events. MAE uses the PMF median and RMSE uses its mean. The raw references use their native point values for these two scores. Metrics give each represented settlement date equal weight."""),
    code("""report_ready = not evaluation.empty and FROZEN in evaluation.model.values
scores = matched("scores") if report_ready else pd.DataFrame()
metrics = matched("metrics") if report_ready else pd.DataFrame()
if not metrics.empty:
    overall = main_models(metrics.loc[metrics.group.eq("overall")])
    hourly = metrics.loc[metrics.group.eq("hour")].merge(MODEL_LABELS, on="model")
    hourly["issue_hour"] = hourly.slice.astype(float)
    if not hourly.empty:
        fig = px.line(hourly.sort_values("issue_hour"), x="issue_hour", y="crps", color="inputs",
                      facet_col="model_type", markers=True, hover_data=["days", "issues"],
                      category_orders={"model_type": list(MODEL_TYPES.values()), "inputs": list(INPUTS.values())},
                      labels={"issue_hour": "Eastern issuance hour", "crps": "CRPS (°F)", "inputs": "Forecast inputs"},
                      title="Hourly CRPS by model type")
        fig.for_each_annotation(lambda label: label.update(text=label.text.split("=", 1)[-1]))
        fig.update_xaxes(tickvals=[-12, -6, 0, 6, 12, 18, 24])
        fig.update_layout(height=430, legend=dict(orientation="h", y=1.16))
        fig.show()

    ranking = overall.merge(MODEL_LABELS, on="model")
    ranking["model_type"] = pd.Categorical(ranking.model_type, list(MODEL_TYPES.values()), ordered=True)
    ranking = ranking.sort_values(["model_type", "crps"])
    ranking["rank"] = ranking.groupby("model_type", observed=True).crps.rank(method="min").astype(int)
    performance = {"crps": "CRPS (°F)", "brier": "Brier score", "mae": "MAE (°F)", "rmse": "RMSE (°F)",
                   "days": "Test days", "issues": "Forecasts"}
    show(ranking[["model_type", "rank", "inputs", *performance]].rename(columns=performance | {
        "model_type": "Model type", "rank": "CRPS rank", "inputs": "Forecast inputs"
    }).round(3).reset_index(drop=True), "Model family scores are pending.")
    references = overall.loc[~overall.model.isin(PRIMARY)].sort_values("crps")
    if not references.empty:
        show(references[["model", *performance]].rename(columns=performance | {"model": "Reference forecast"})
             .round(3).reset_index(drop=True))
else:
    print("Run the report phase to generate the matched evaluation tables.")
"""),
    md("""## CRPS and Brier score from 06:00 through issuance hour 24

Compare XGBoost Residual and Crazy 8 on the same held-out forecasts, with Crazy 8 Prime as the archived benchmark. The window includes hour 6 (6 a.m. Eastern) through hour 24 (midnight after the target date). Each settlement date gets equal weight. Brier score averages the configured temperature exceedance events. Lower scores are better."""),
    code("""daytime_models = MODEL_LABELS.loc[MODEL_LABELS.model_type.isin(["XGBoost Residual", "Crazy 8"]), "model"]
daytime = (scores.loc[scores.hour.between(6, 24) & scores.model.isin([FROZEN, *daytime_models])]
           if not scores.empty else pd.DataFrame())
if not daytime.empty:
    score_labels = {"crps": "CRPS (°F)", "brier": "Brier score"}
    daily = daytime.groupby(["model", "day"])[list(score_labels)].mean()
    by_model = daily.groupby("model")
    daytime_summary = by_model.mean().assign(days=by_model.size(), forecasts=daytime.groupby("model").size())
    daytime_summary = daytime_summary.sort_values("crps")
    daytime_summary["brier_rank"] = daytime_summary.brier.rank(method="min").astype(int)
    show(daytime_summary.reset_index().rename(columns=score_labels | {
        "model": "Model", "brier_rank": "Brier rank", "days": "Test days", "forecasts": "Forecasts"
    }).round({"CRPS (°F)": 3, "Brier score": 5}))

    daily_hour = daytime.groupby(["model", "hour", "day"])[list(score_labels)].mean()
    by_hour = daily_hour.groupby(["model", "hour"])
    daytime_hourly = by_hour.mean().assign(days=by_hour.size()).reset_index().sort_values("hour")
    for metric, label in score_labels.items():
        figure = px.line(daytime_hourly, x="hour", y=metric, color="model", markers=True, hover_data=["days"],
                         category_orders={"model": daytime_summary.index.tolist()},
                         labels={"hour": "Eastern issuance hour", metric: label, "model": "Model", "days": "Test days"},
                         title=f"{label} by issuance hour · 6 to 24")
        figure.update_traces(line=dict(color="#444444", dash="dash"), marker=dict(color="#444444"),
                             selector=dict(name=FROZEN))
        figure.update_xaxes(range=[5.75, 24.25], tickvals=[6, 9, 12, 15, 18, 21, 24])
        figure.show()
else:
    print("Matched CRPS and Brier scores are pending for hours 6 through 24.")
"""),
    md("""## Reliability and probabilistic calibration

Reliability compares forecast exceedance probabilities with observed frequencies. Marker size shows sample counts in each probability bin. Threshold reliability, randomized PIT, and interval coverage use the same matched test issues as CRPS."""),
    code("""reliability = matched("reliability") if report_ready else pd.DataFrame()
if not reliability.empty:
    local = main_models(reliability)
    fig = px.scatter(local, x="mean_probability", y="observed_frequency", color="model", size="issues",
                     facet_col="threshold_f", facet_col_wrap=3,
                     title="Threshold reliability on matched test issues",
                     labels={"mean_probability": "Forecast probability", "observed_frequency": "Observed frequency",
                             "threshold_f": "Exceeds °F"})
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="gray", dash="dot"), row="all", col="all")
    fig.update_xaxes(range=[0, 1]).update_yaxes(range=[0, 1]).show()
if not scores.empty and not metrics.empty:
    selected = scores.loc[scores.model.isin([*PRIMARY, FROZEN])]
    if not selected.empty:
        px.histogram(selected, x="pit", color="model", histnorm="probability", facet_col="model",
                     facet_col_wrap=4, nbins=20, title="Randomized PIT by model").show()
    coverage = overall[["model", "covered_50", "covered_80", "covered_90", "covered_95"]]
    long = coverage.melt(id_vars="model", var_name="interval", value_name="empirical")
    long["nominal"] = long.interval.str.split("_").str[-1].astype(int) / 100
    figure = px.line(long.sort_values("nominal"), x="nominal", y="empirical", color="model", markers=True,
                     title="Settlement interval coverage")
    figure.add_shape(type="line", x0=.48, y0=.48, x1=1, y1=1, line=dict(color="gray", dash="dot"))
    figure.show()
else:
    print("Reliability, PIT, and interval coverage are pending.")
"""),
    md("""## Season, horizon, weather regime and NWP disagreement

Regime labels use observations available at issuance. The disagreement level is the mean hourly temperature range at Central Park across the 24-hour forecast window, using hours with all three values. Compare its relationship to realized error, predictive standard deviation, and 90% interval coverage. The retrained disagreement ablation below tests whether the engineered features add skill."""),
    code("""if not metrics.empty:
    for group in ("season", "horizon", "regime", "disagreement", "ifs_period"):
        view = main_models(metrics.loc[metrics.group.eq(group)])
        if not view.empty:
            px.bar(view, x="slice", y="crps", color="model", barmode="group", hover_data=["mae", "rmse", "brier", "issues"],
                   labels={"slice": group, "crps": "CRPS (°F)"}, title=f"CRPS by {group.replace('_', ' ')}").show()

    spread_scores = scores.loc[scores.disagreement_f.notna()
                               & scores.model.str.startswith(("Trio ", "Raw Trio"))]
    shown = spread_scores.groupby(["model", "disagreement"], observed=True).agg(
        issues=("day", "size"), days=("day", "nunique"), mean_disagreement_f=("disagreement_f", "mean"),
        mean_absolute_error_f=("absolute_error", "mean"), mean_predictive_sd_f=("std", "mean"),
        mean_crps=("crps", "mean"), coverage_90=("covered_90", "mean")).reset_index()
    if not shown.empty:
        px.scatter(shown, x="mean_disagreement_f", y="mean_absolute_error_f", color="model", size="issues",
                   hover_data=["disagreement", "days", "mean_predictive_sd_f", "coverage_90", "mean_crps"],
                   labels={"mean_disagreement_f": "Mean deterministic disagreement (°F)",
                           "mean_absolute_error_f": "Mean absolute error (°F)"},
                   title="Forecast error versus deterministic disagreement").show()
        show(shown)
"""),
    md("""## Retrained ablations and incremental skill

`Trio No Disagreement` retains the three individual forecast inputs and removes the engineered channels. The drop-one-source models retain only the other two sources and are compared with `Trio No Disagreement`. The residual comparison holds the input features fixed and changes the residual offset among IFS, HRRR, NBM, and the simple mean. The main Trio configuration uses the mean. Improvements are paired by settlement date and exact issuance; intervals resample blocks of seven settlement dates. Positive CRPS changes indicate lower loss."""),
    code("""skill = matched("paired_skill") if report_ready else pd.DataFrame()
if not skill.empty:
    view = skill.loc[skill.group.eq("overall")].copy()
    if not view.empty:
        view["interval_above"] = (view.high - view.improvement).clip(lower=0)
        view["interval_below"] = (view.improvement - view.low).clip(lower=0)
        px.scatter(view, x="improvement", y="candidate", color="study", hover_data=["reference", "dates", "forecasts", "pct"],
                   error_x="interval_above", error_x_minus="interval_below",
                   labels={"improvement": "Paired CRPS improvement (°F)"},
                   title="Trio, disagreement, source, and residual-baseline comparisons").add_vline(x=0).show()
    show(skill.loc[skill.study.eq("existing benchmark")])
    show(skill.loc[skill.group.eq("disagreement")])
else:
    print("Paired comparisons are pending trained forecasts on shared held-out keys.")
"""),
    md("""## Attribution

TreeSHAP measures the residual tree’s contributions on sampled test issues. Tree gain measures how much splits improve the fit. Full GNN occlusion records the paired change in CRPS on sampled test issues when forecast source channels or engineered disagreement channels are masked. Use the retrained ablations for the incremental-skill comparison."""),
    code("""def attribution(pattern):
    paths = sorted((RUN / "fits" / "matched").glob(pattern)) if RUN else []
    tables = [pd.read_parquet(path) for path in paths]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

shap = attribution("*/*_shap.parquet")
gain = attribution("*/*_gain.parquet")
occlusion = attribution("*/full_gnn_occlusion.parquet")
if not shap.empty:
    tree = "trio_residual" if "trio_residual" in shap.model.unique() else shap.model.iloc[0]
    top = (shap.loc[shap.model.eq(tree)].groupby("feature", as_index=False)
           .apply(lambda g: pd.Series({"mean_abs_shap": (g.mean_abs_shap * g.sample_count).sum() / g.sample_count.sum()}),
                  include_groups=False)
           .nlargest(20, "mean_abs_shap").sort_values("mean_abs_shap"))
    px.bar(top, x="mean_abs_shap", y="feature", orientation="h", title=f"TreeSHAP · {tree}").show()
    show(gain.loc[gain.model.eq(tree)].nlargest(20, "gain") if not gain.empty else gain)
else:
    print("TreeSHAP and split gain are pending residual model fits.")
if not occlusion.empty:
    px.bar(occlusion, x="group", y="mean_crps_increase", color="model", barmode="group",
           hover_data=["issues"], title="Full GNN source occlusion").show()
"""),
]

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbf.validate(notebook)
nbf.write(notebook, TARGET)
