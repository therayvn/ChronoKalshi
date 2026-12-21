"""Build the dedicated Full GNN research notebook from a completed or local run."""

import argparse
from pathlib import Path

import nbformat as nb


def build():
    md = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md("""# Full GNN research
Central Park daily maximum temperature settlement probabilities.

Open-Meteo Historical Forecast stitches the first hours of successive model runs into a continuous series. Forward valid hours can therefore originate in runs initialized after issuance. Results using stitched forward NWP, including the updated ensembles, may overstate live skill. The original GNN uses the archived past-valid features. All observation inputs use the existing as-of reports and cutoffs.

The two summary controls receive weather from the same 24-hour window as Full GNN. Comparing them with Full GNN measures how much the learned temporal representation adds within this exploratory data source. The capacity-matched summary control adjusts its hidden width to approximate Full GNN's parameter count.

Run the experiment from the repository root with `python -m chronokalshi.forecast.full_gnn_run --resume`. Set `FULL_GNN_RUN` to read a different completed run."""),
        code("""import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import HTML, display

from chronokalshi.forecast.full_gnn_report import LABELS, decorate, slot_axis, spaghetti

repo = next((d for d in (Path.cwd(), *Path.cwd().parents) if (d / "chronokalshi").is_dir()), Path.cwd())
root = Path(os.environ.get("FULL_GNN_RUN", repo / "data/forecast/full_gnn_max"))
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
bias = manifest["bias"]
read = lambda table: pd.read_parquet(root / f"{table}.parquet")
def names(rows, column="model"):
    return rows.assign(**{column: rows[column].map(lambda model: LABELS.get(model, model))})
def show(fig):
    decorate(fig, bias).show()
display(pd.Series(manifest).to_frame("Experiment"))"""),
        md("""## Forecast performance and ablations
CRPS uses the same discrete settlement support as the benchmark. MAE uses the distribution median. RMSE and bias use the predictive mean. The leaderboard averages issuances within each settlement date and weights dates equally. CRPS skill compares paired issuances with the original GNN. Confidence intervals resample contiguous seven-day blocks of settlement dates.

The NWP-only variant derives its settlement probabilities entirely from NWP, geography, and calendar inputs. Variants with station history use the observed running maximum and the benchmark's 2 °F measurement slack."""),
        code("""scores = read("scores")
overall = read("leaderboard")
display(names(overall).round(4))
display(names(read("training"))[["model", "parameters", "train_days", "train_rows", "epoch",
                                  "train_seconds", "single_ms", "batch_ms_per_forecast"]].round(3))
skill = read("paired_skill")
ablations = skill[(skill.group == "overall") & skill.reference.isin(
    ["stgnn_stitched", "full_gnn_aggregated", "full_gnn_aggregated_matched"])]
display(names(names(ablations, "reference"), "candidate")[
    ["reference", "candidate", "dates", "crps", "improvement", "low", "high", "pct"]].round(4))"""),
        md("""## Base static GNN, Full GNN, and stitched NWP trajectories
Each NWP model contributes its highest hourly Central Park temperature across the entire 24-hour settlement window. The hourly path comes from the stitched Open-Meteo Historical Forecast archive. Its rounded maximum is scored as a point mass on the GNNs' integer-degree settlement grid and reused at every issuance for that date.

Each row uses dates with complete coverage for that model and matches the two GNNs on the same issuances. CRPS is averaged within each date, then across dates. A positive gain means Full GNN had lower CRPS. The 95% interval uses the same seven-day block bootstrap as the ablations. The capacity-matched summary ablation above shows the effect of the temporal encoder when both models receive the same historical NWP inputs."""),
        code("""from chronokalshi.forecast.full_gnn_report import historical_trajectory_crps

configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
benchmark = Path(configuration["benchmark"])
lake = Path(os.environ.get("FULL_GNN_LAKE", repo / "data"))
trajectory_crps = historical_trajectory_crps(
    benchmark, lake, scores, configuration["config"]["models"], configuration["settings"]
)
display(trajectory_crps.style.format(precision=3, na_rep="—"))"""),
        md("""## Issuance-hour CRPS
Every archived forecasting model with test scores appears in the plot. Sparse model lines use the forecasts they actually issued. Use the paired tables for comparisons on the same dates and issuance rows. The peak-relative breakdown uses the retrospective observed hourly peak, with at least 16 observed hours per date."""),
        code("""spaghetti(read("hourly"), bias).show()
primary = skill[(skill.reference == "stgnn_stitched") & (skill.candidate == "full_gnn")]
display(primary[primary.group.isin(["physical_stage", "relative_to_peak"])][
    ["group", "window", "dates", "forecasts", "baseline_crps", "crps", "improvement", "low", "high"]].round(4))
paired_hours = primary[primary.group == "slot"].assign(slot=lambda d: d.window.astype(float)).sort_values("slot")
show(slot_axis(px.line(paired_hours.assign(upper=lambda d: d.high-d.improvement,
                                           lower=lambda d: d.improvement-d.low),
                       x="slot", y="improvement", error_y="upper", error_y_minus="lower",
                       title="Full GNN improvement over the original GNN").add_hline(y=0)))"""),
        md("""## Calibration and sharpness
Randomized PIT is uniform for a calibrated discrete distribution. Coverage and interval width show calibration and sharpness together. Bracket reliability combines bracket events into bins of forecast probability. The fixed brackets use successive two-degree Fahrenheit intervals and outer tails. The listed-market table uses archived KXHIGHNY bounds and settled outcomes for contracts already listed at issuance."""),
        code("""focus = ["stgnn_stitched", "full_gnn", "full_gnn_aggregated", "refit_full_added"]
subset = names(scores[scores.model.isin(focus)])
show(px.histogram(subset, x="pit", color="model", histnorm="probability", barmode="overlay",
                  opacity=.5, nbins=20, title="Randomized probability integral transform"))
reliability = read("reliability").query("model in @focus").groupby(["model", "bin"], as_index=False)[
    ["forecasts", "probability_sum", "event_count"]].sum()
reliability["forecast_probability"] = reliability.probability_sum / reliability.forecasts
reliability["frequency"] = reliability.event_count / reliability.forecasts
fig = px.scatter(names(reliability), x="forecast_probability", y="frequency", color="model",
                 size="forecasts", title="Reliability of settlement bracket probabilities")
fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration")
show(fig)
brackets = read("bracket_brier").query("model in @focus")
show(px.line(names(brackets), x="bracket", y="brier", color="model", markers=True,
             title="Test Brier score by temperature bracket"))
listed = read("listed_bracket_brier")
if len(listed):
    daily = listed.groupby(["model", "day"], as_index=False).brier.mean()
    display(names(daily.groupby("model", as_index=False).agg(brier=("brier", "mean"), dates=("day", "size"))).round(4))"""),
        md("""## Temporal and variable attribution
The heatmap shows the model's learnable temporal pooling weights. The spatially weighted view averages station-specific temporal attention using the graph's station pooling weights. Attribution uses forward-hour and individual-variable occlusion, whole-model masking, and permutation of entire meteorological paths among sample dates in the same season and issuance slot. Positive CRPS change means the intervention worsened the forecast.

Compare the temperature interventions with cloud, radiation, wind and moisture groups to see whether the fitted model uses the broader trajectory. Attention and perturbations describe model behavior on these historical inputs. Closely correlated variables can substitute for each other, and occlusion can create inputs rarely seen in training."""),
        code("""temporal = read("temporal_attention").query("scope == 'Spatial-weighted'")
heat = temporal.pivot(index="slot", columns="forecast_hour", values="attention")
show(px.imshow(heat, aspect="auto", labels={"x": "Hours ahead", "y": "Eastern issuance slot"},
               title="Spatially weighted temporal attention"))
effects = read("intervention_summary")
hours = effects[effects.experiment.eq("Forecast hour occlusion")].assign(
    forecast_hour=lambda d: d.feature.astype(int), upper=lambda d: d.high-d.delta, lower=lambda d: d.delta-d.low)
show(px.line(hours.sort_values("forecast_hour"), x="forecast_hour", y="delta", error_y="upper",
             error_y_minus="lower", title="Forecast-hour occlusion · Increase in test CRPS"))
perturbations = read("interventions")
occlusion = perturbations[perturbations.experiment.eq("Forecast hour occlusion")].assign(
    forecast_hour=lambda d: d.feature.astype(int))
by_hour = occlusion.groupby(["slot", "forecast_hour", "day"]).crps_change.mean().groupby(level=(0, 1)).mean()
show(px.imshow(by_hour.unstack(), aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
               title="Forecast-hour occlusion by issuance · CRPS change (°F)"))
display(effects[effects.experiment.ne("Forecast hour occlusion")].sort_values(
    ["experiment", "delta"], ascending=[True, False]).round(4))
coverage = read("trajectory_coverage")
display(coverage.groupby(["model", "variable"], as_index=False).availability.mean().pivot(
    index="variable", columns="model", values="availability").round(3))"""),
        md("""## Spatial attribution
The maps locate the nine stations by latitude and longitude. Heatmaps compare how station attention changes with issuance hour, observed wind, next-hour NWP wind and retrospective weather regimes. PCA is fit separately to each model's station embeddings. Station removal drops one neighbor from the spatial pool at inference; the Central Park target embedding remains available. Compare removal effects with attention before interpreting a station's role."""),
        code("""display(HTML((root / "station_attention_map.html").read_text(encoding="utf-8")))
station = read("station_attention")
for label in ["Issuance hour", "Observed wind", "Forecast +1h wind", "Weather regime"]:
    chosen = names(station[station.condition.eq(label)])
    if label == "Issuance hour":
        chosen["group"] = chosen.group.astype(float)
        chosen = chosen.sort_values("group")
    show(px.density_heatmap(chosen, x="group", y="station", z="attention", histfunc="avg",
                           facet_row="model", labels={"group": label},
                           title=f"Station attention by {label.lower()}"))
embedding = names(read("station_pca"))
show(px.scatter(embedding, x="pc1", y="pc2", color="station", facet_col="model", opacity=.35,
                title="Station embeddings projected with PCA"))
display(effects[effects.experiment.eq("Station removal")].sort_values("delta", ascending=False).round(4))
conditional = read("station_removal_regimes").query("dates >= 8")
if len(conditional):
    show(px.imshow(conditional.pivot(index="regime", columns="feature", values="delta"), aspect="auto",
                   color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                   title="Station removal by weather regime · CRPS change (°F)"))"""),
        md("""## Meteorological regimes and case studies
Weather categories can overlap. The frontal and marine labels are proxies from archived observation diagnostics. Unexpected maximum timing is a difference of at least four hours between observed and stitched forecast peak. The raw initialized forecast error table uses only covered dates; the day-ahead stitched forecast error and model disagreement use the forward trajectory. Case studies select the largest average daily gain and loss over the original GNN, then show the strongest corresponding issuance on each date."""),
        code("""regime = read("regime_skill").sort_values("improvement", ascending=False)
display(regime.round(4))
regime = regime.assign(upper=lambda d: d.high-d.improvement, lower=lambda d: d.improvement-d.low)
show(px.scatter(regime, x="improvement", y="regime", error_x="upper", error_x_minus="lower",
                size="dates", title="Full GNN paired CRPS improvement across weather regimes").add_vline(x=0))
case = read("cases")
display(case)
for artifact in case.artifact:
    display(HTML((root / artifact).read_text(encoding="utf-8")))"""),
        md("""## Probabilistic ensemble
The archived original ensemble is shown alongside a same-cohort refit, a pool adding Full GNN, and a pool replacing the original GNN with Full GNN. Each refit uses the chronological blend-fit validation segment only. Each issuance slot uses constrained probability-mass weights with shrinkage toward the static validation fit. Test scores and forecast-error correlations describe the frozen weights on the held-out period."""),
        code("""hourly = read("hourly")
ensemble = hourly[hourly.model.str.startswith(("archived_pool", "refit_"))]
show(slot_axis(px.line(names(ensemble), x="slot", y="crps", color="model", markers=True,
                       title="Original and updated ensembles · Test CRPS")))
weights = read("ensemble_weights")
show(slot_axis(px.area(weights, x="slot", y="weight", color="model", facet_row="variant",
                       title="Validation-fitted weight by issuance hour")))
delta = skill[(skill.reference == "refit_original") & (skill.group == "slot")].assign(
    slot=lambda d: d.window.astype(float), upper=lambda d: d.high-d.improvement,
    lower=lambda d: d.improvement-d.low).sort_values("slot")
show(slot_axis(px.line(names(delta, "candidate"), x="slot", y="improvement", color="candidate",
                       error_y="upper", error_y_minus="lower",
                       title="Incremental CRPS gain from including Full GNN").add_hline(y=0)))
display(read("ensemble_validation").round(4))
corr = read("error_correlations").query("slot.isna()", engine="python").set_index("reference").drop(columns="slot")
show(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
               title="Test forecast-error correlations · Target-date averages"))"""),
        md("""## Operational validation
The provider interface can read publication-gated Single Runs without changing the model architecture. Retrain with adequate initialized-run coverage, validate on an untouched calendar, and refit the blends before using the results operationally. See `docs/full_gnn.md` for configuration and replay.

[Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) · [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)"""),
    ])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("09_full_gnn_research.ipynb"))
    parser.add_argument("--execute", type=Path, metavar="EXECUTED_NOTEBOOK")
    parser.add_argument("--kernel", default="python3")
    options = parser.parse_args()
    notebook = build()
    nb.write(notebook, options.output)
    if options.execute:
        from nbclient import NotebookClient

        NotebookClient(notebook, timeout=240, kernel_name=options.kernel,
                       resources={"metadata": {"path": str(Path.cwd())}}).execute()
        nb.write(notebook, options.execute)


if __name__ == "__main__":
    main()
