"""Build and execute the report from a completed full-year prediction archive."""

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
    # Central Park temperature forecasts
    ### Full-year probabilistic model evaluation

    Every forecast targets the official NWS CLINYC extreme for the same target date. The schedule opens
    at 10 a.m. Eastern the previous day and closes at midnight local standard time. Each test date
    receives equal weight and each issuance within a date receives equal weight. The primary score is
    CRPS over integer settlement distributions, in °F.
    """),
    code("""
    import json
    import os
    from pathlib import Path
    import pandas as pd
    import plotly.io as pio
    from IPython.display import Markdown, display
    from chronokalshi.forecast import extended_plots as plots

    pio.renderers.default = "plotly_mimetype"
    default = Path(os.environ.get("CHRONOKALSHI_LAKE", "data")) / "forecast/extended_probabilistic_max"
    run = Path(os.environ.get("CHRONOKALSHI_EVALUATION_RUN", default))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    read = lambda name: pd.read_parquet(run / f"{name}.parquet")
    leaderboard = read("leaderboard")
    best, selected = manifest["best_individual"], manifest["selected"]
    labels, colors = plots.names(manifest, leaderboard)
    members = list(manifest["constituents"].values())
    headline = [*members, selected]
    settings = manifest["settings"]
    lo, hi = manifest["paired_ci_f"]
    conclusion = ("The interval supports an ensemble improvement." if lo > 0 else
                  "The interval favors the individual model." if hi < 0 else
                  "The interval includes zero, so the year does not establish a clear ensemble improvement.")
    display(Markdown(
        f"**{manifest['test_days']} consecutive target dates · {manifest['test_issuances']:,} hourly issuances**. "
        f"**{labels[selected]}** scored **{manifest['test_crps']:.2f}°F CRPS**. "
        f"The paired CRPS reduction relative to **{labels[best]}**, the strongest individual on validation, "
        f"was **{manifest['paired_improvement_f']:+.3f}°F ({manifest['paired_improvement_pct']:+.1f}%)** "
        f"with a 95% interval of **[{lo:+.3f}, {hi:+.3f}]°F**. {conclusion}"
    ))
    """),
    md("""
    ## A. Evaluation summary

    Open-Meteo stitches short leads into a continuous series. Predictors use values valid at least three
    hours before issuance, with a forward hold restricted to the model's native cadence. Release
    timestamps are unavailable, so the lag approximates availability. Live operation needs a receipt
    ledger to enforce actual arrival times. ASOS predictors use causal report availability. Future
    stitched values and market prices are excluded. IFS 0.25° acquisition stopped at the API's daily
    request limit. Availability uses the full evaluation calendar as the denominator.

    [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) ·
    [NWS daily climate observation period](https://www.weather.gov/media/directives/010_pdfs_archived/pd01010004e.pdf#page=9)
    """),
    code("""
    splits = read("splits")
    reported = splits.split.ne("excluded") & (splits.split.ne("validation") | splits.validation_role.ne(""))
    display(splits.loc[reported].sort_values("first_day").reset_index(drop=True)
            .rename(columns={"labels": "labeled_issuances"}))
    display(Markdown(f"The independent outcome reconciliation matched CLINYC on "
                     f"{manifest['reconciled_days'] - manifest['reconciliation_differences']} of "
                     f"{manifest['reconciled_days']} test dates with an archived settlement temperature."))
    coverage = read("nwp_coverage")
    variables = read("nwp_variables")
    finite = variables.loc[variables.finite_values.gt(0)].groupby("model").variable.nunique()
    coverage = coverage.groupby(["model", "provider_model", "native_minutes"], as_index=False).agg(
        stations=("station", "nunique"), first_valid=("first_valid", "min"), last_valid=("last_valid", "max"),
        native_hours=("observed_native_hours", "sum"), requested_hours=("requested_native_hours", "sum"))
    coverage["variables_with_data"] = coverage.model.map(finite)
    coverage["native_coverage"] = coverage.native_hours / coverage.requested_hours
    display(coverage.drop(columns=["native_hours", "requested_hours"]).style.format({"native_coverage": "{:.1%}"}))
    available = leaderboard.loc[leaderboard.model.isin(headline) | leaderboard.family.eq("raw_nwp"),
        ["model", "family", "forecasts", "dates", "availability"]]
    display(available.style.format({"availability": "{:.2%}", "forecasts": "{:,.0f}", "dates": "{:.0f}"}, na_rep="—"))
    """),
    md("""
    ## B. CRPS through the forecast window

    Each point pools the corresponding local issuance hour. The final point pools observation-window
    closes at midnight or 1 a.m. Eastern. Shading gives 95% intervals for the validation-selected
    individual and ensemble using seven-day calendar blocks. The matched panel shows initialized NWP
    after a four-hour release allowance. Intraday comparisons for remaining-window paths incorporate
    the running extreme known at issuance. A full initialized climate window can also score independently.
    """),
    code("""
    hourly, skill = read("hourly"), read("incremental_skill")
    plots.evolution(hourly, manifest, labels, colors).show()
    if leaderboard.loc[leaderboard.family.eq("raw_nwp"), "forecasts"].fillna(0).gt(0).any():
        plots.raw_evolution(hourly, skill, manifest, labels, colors).show()
    """),
    md("""
    ## C. Daily forecast trajectories

    Each translucent trace follows one target date. Darker curves and ribbons summarize the daily
    distributions. Signed error is the predictive median minus the official outcome. Change the
    optional filters and rerun the cell to inspect a season, regime, or date range.
    """),
    code("""
    scores = read("scores")
    filters = dict(season=None, regime=None, start=None, end=None)
    plots.spaghetti(scores, headline, labels, colors, "crps", **filters).show()
    plots.spaghetti(scores, headline, labels, colors, "error", **filters).show()
    """),
    md("""
    ## D. How the ensemble pools distributions

    Static optimization minimizes CRPS on the simplex. Issuance and regime fits shrink toward static
    weights. The joint variant conditions on both groups and predictive median disagreement, with
    fallback to the mean of the two simpler group weights. The archive stores actual weights after
    availability renormalization for every issuance.
    """),
    code("""
    weights = read("ensemble_weights")
    date = "2026-07-08"
    plots.weight_area(weights, manifest, labels, colors).show()
    plots.weight_area(weights, manifest, labels, colors, day=date).show()
    plots.weight_heatmap(weights, manifest, labels).show()
    """),
    md("""
    ## E. Incremental ensemble skill

    Positive values favor the selected ensemble. Differences use paired dates and the same issuances
    within each date. Raw comparisons retain their matched sample sizes.
    """),
    code("""
    comparison = skill.loc[skill.grouping.eq("overall"),
        ["reference", "dates", "forecasts", "baseline_crps", "crps", "improvement", "pct", "low", "high",
         "pct_low", "pct_high"]].copy()
    comparison["reference"] = comparison.reference.map(lambda x: labels.get(x, x))
    display(comparison.style.format(precision=3, na_rep="—"))
    plots.incremental(skill, manifest, labels, colors).show()
    """),
    md("""
    ## F. Forecast distribution by target date

    Change the date and model to inspect any archived pairing. Hover over a temperature and issuance
    to inspect its exact settlement probability. Panels share their temperature scale.
    """),
    code("""
    model = best
    plots.distributions(run, date, [model, selected], labels, colors, target=settings["target"]).show()
    """),
    code("""
    import ipywidgets as widgets

    archived_dates = sorted(read("schedule").day.unique())
    date_choice = widgets.Dropdown(options=archived_dates, value=date, description="Date")
    model_choice = widgets.Dropdown(options=sorted(leaderboard.model), value=model, description="Model",
                                    layout=widgets.Layout(width="430px"))
    inspect = widgets.Button(description="Inspect distributions")
    detail = widgets.Output()

    def inspect_date(_):
        with detail:
            detail.clear_output(wait=True)
            try:
                plots.distributions(run, date_choice.value, [model_choice.value, selected], labels, colors,
                                    target=settings["target"]).show()
            except ValueError as error:
                print(error)

    inspect.on_click(inspect_date)
    display(widgets.HBox([date_choice, model_choice, inspect]), detail)
    """),
    md("""
    ## G. Performance in weather regimes

    These overlapping regimes describe the verified day and support reporting. Frontal passages,
    sea-breeze days, and inversions are proxy cohorts. The inversion proxy uses observed nighttime
    cooling, low cloud, and weak surface winds. Blending uses issuance-time conditions. Hover for
    pairwise counts and intervals.
    """),
    code("""
    regime = read("regime_skill")
    plots.regime_heatmap(regime, headline, labels).show()
    main = regime.loc[regime.model.isin(headline) & regime.regime.isin(plots.REGIMES)].copy()
    winners = main.loc[main.groupby("regime").crps.idxmin(), ["regime", "model", "dates", "crps", "low", "high"]]
    winners["regime"] = winners.regime.map(plots.REGIMES)
    winners["model"] = winners.model.map(labels)
    display(winners.reset_index(drop=True).style.format(precision=3, na_rep="—"))
    adaptation = read("regime_dynamic_skill")
    adaptation = adaptation.loc[adaptation.regime.isin(plots.REGIMES),
        ["regime", "dates", "improvement", "pct", "low", "high"]].rename(columns={"improvement": "dynamic_minus_static_skill"})
    adaptation["regime"] = adaptation.regime.map(plots.REGIMES)
    display(Markdown("**Joint dynamic vs. static pool.** Positive paired CRPS reductions favor joint weights."))
    display(adaptation.reset_index(drop=True).style.format(precision=3, na_rep="—"))
    """),
    md("""
    ## H. Leaderboard and deployment choice

    The selector filters the CRPS-sorted table to a forecast window or regime. MAE and bias use the
    median. RMSE uses the mean. Latencies cover loaded single-case and bulk per-case inference where
    measured. Ensemble timing covers pooling from precomputed base-model distributions.
    """),
    code("""
    plots.leaderboard(leaderboard, read("windows"), read("regime_leaderboard")).show()
    validation = read("ensemble_validation").sort_values("selection_loss")
    display(validation.style.format(precision=3))
    training = read("training")
    chronos = leaderboard.loc[leaderboard.family.eq("chronos") & leaderboard.distribution.ne("point"),
        ["model", "crps", "mae", "rmse", "coverage_90", "availability", "batch_ms"]]
    if len(chronos):
        display(chronos.style.format(precision=3))
        chart_models = list(dict.fromkeys([best, selected, "chronos3_knyc", manifest["constituents"].get("Chronos 3")]))
        plots.calibration(scores, chart_models, labels, colors).show()
        display(Markdown("The primary KNYC Chronos 3 model uses hourly context. The external-covariate "
                         "variants use two-hour context and grouped coastal and inland station signals "
                         "with hourly issuance on the same test calendar."))
        comparisons = read("chronos_incremental")
        if len(comparisons):
            display(comparisons[["model", "reference", "dates", "improvement", "pct", "low", "high"]]
                    .style.format(precision=3, na_rep="—"))
    runtimes = training.loc[training.model.isin(headline)].reindex(columns=[
        "model", "train_days", "train_rows", "train_seconds", "epoch", "batch_seconds", "inference_rows"])
    display(runtimes.style.format(precision=1, na_rep="—"))
    asos = training.loc[training.model.eq("tcn_asos_pretrained")].reindex(columns=[
        "asos_pretrain_start", "asos_pretrain_end", "asos_pretrain_windows", "asos_pretrain_seconds"])
    if len(asos):
        display(asos.reset_index(drop=True))
    ft = manifest["chronos2"]
    chosen_weights = manifest["parameters"][selected.removeprefix("ensemble_")]
    if "all" in chosen_weights:
        display(pd.Series(dict(zip(manifest["constituents"], chosen_weights["all"])),
                          name="Frozen validation weight").to_frame().style.format("{:.1%}"))
    display(Markdown(
        f"**Selected configuration:** {labels[selected]}. Weight fitting uses May–August 2025, "
        "and architecture selection uses September–November 2025. The selection objective adds "
        "0.15 times absolute 90% coverage error to CRPS and prefers simpler fits within 0.005°F. "
        f"Conditional fits require {manifest['minimum_days']} distinct dates and use a scaled "
        f"squared weight penalty with base coefficient {manifest['regularization']}. "
        "The frozen pool can use arbitrary issuance timestamps. Live end-to-end timing requires "
        "feature assembly and constituent inference. "
        f"Chronos 3 status: **{manifest['chronos3']}**. Chronos 2 fine-tuning was skipped. A prior "
        f"{ft['cpu_benchmark_steps']}-step CPU run took {ft['cpu_benchmark_seconds']:.1f}s and projects to "
        f"**{ft['projection_seconds'] / 3600:.2f} hours** including overhead for the proposed run."
    ))
    """),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("07_extended_probabilistic_model_evaluation.ipynb"))
    args = parser.parse_args()
    notebook = nbf.v4.new_notebook(cells=CELLS, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    if args.execute:
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable
        NotebookClient(notebook, km=manager, timeout=240).execute(cleanup_kc=True)
    nbf.write(notebook, args.output)


if __name__ == "__main__":
    main()
