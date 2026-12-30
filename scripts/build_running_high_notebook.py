"""Build the daily-high gradient boosting evaluation notebook."""

import argparse
from pathlib import Path
from textwrap import dedent

import nbformat


def build():
    nbf = nbformat.v4

    def prose(source):
        return nbf.new_markdown_cell(dedent(source).strip())

    def code(source):
        return nbf.new_code_cell(dedent(source).strip())

    return nbf.new_notebook(cells=[
        prose("""
            # Central Park daily-high forecast evaluation

            CRPS is the primary distribution score. The notebook scores listed Kalshi buckets on their
            inclusive settlement ranges and uses complete quotes available at issuance for market comparisons.
            Every ranked active model uses the same held-out issue keys. Each benchmark and retirement delta
            uses the intersection of the two forecast archives, weighted equally by settlement day.
        """),
        code("""
            import json
            import os
            from pathlib import Path

            import pandas as pd
            import plotly.express as px
            from IPython.display import display
            from chronokalshi.forecast.consolidated_evaluation import report
            from chronokalshi.forecast.remaining_upside_run import DEFAULT_OUTPUT, read_pointer

            lake = Path(os.getenv("CHRONOKALSHI_LAKE", "data"))
            results = Path(os.environ["CHRONOKALSHI_RUN"]) if "CHRONOKALSHI_RUN" in os.environ else read_pointer(lake / DEFAULT_OUTPUT)
            if os.getenv("CHRONOKALSHI_REFRESH_EVALUATION") == "1" or not (results / "metrics.parquet").exists():
                report(lake, results, retrospective=os.getenv("CHRONOKALSHI_RETROSPECTIVE") == "1")

            def table(name):
                return pd.read_parquet(results / f"{name}.parquet")

            settings = json.loads((results / "configuration.json").read_text(encoding="utf-8"))["settings"]
            display(pd.DataFrame({"split": ["training", "validation", "test"],
                                  "start": [settings["start"], settings["validation_start"], settings["test_start"]],
                                  "end_exclusive": [settings["validation_start"], settings["test_start"], settings["end"]]}))
            display(table("coverage"))
            display(table("nwp_release_coverage"))
        """),
        prose("""
            ## Common-sample performance

            Point MAE uses the predictive median. RMSE and signed bias use the predictive mean.
            Positive market skill means lower model bucket loss on issues with contemporaneous complete quotes.
            Metrics include the number of bucket and market issues used. The second table restricts
            market comparisons to shared issues with eligible non-retrospective NWP initializations.
        """),
        code("""
            metrics = table("metrics").sort_values("crps")
            columns = ["model", "days", "issues", "crps", "mae", "rmse", "bias", "bucket_issues",
                       "bucket_brier", "bucket_log_loss", "market_issues", "brier_vs_market", "log_loss_vs_market"]
            display(metrics[columns].round(4))
            market = table("operational_market")
            if not market.empty:
                display(market[["model", "market_issues", "bucket_brier", "market_brier", "brier_vs_market",
                                "bucket_log_loss", "market_log_loss", "log_loss_vs_market"]].round(4))
            hourly = table("hourly")
            if not hourly.empty:
                for metric in ("crps", "bucket_brier", "brier_vs_market"):
                    px.line(hourly.sort_values("hour"), x="hour", y=metric, color="model",
                            facet_col="configuration", facet_col_wrap=2, height=640,
                            hover_data=["issues", "bucket_issues", "market_issues"],
                            labels={"hour": "Eastern issue hour relative to settlement date"}).show()
        """),
        prose("""
            ## Remaining upside and settlement boundaries

            Upside and exceedance use the inferred high available at issue. Negative realized upside can occur
            when the official CLI value is below an observation-derived estimate. A settlement is adjacent to
            a bucket boundary when it lies within half a degree of the cut between two listed integer ranges.
        """),
        code("""
            display(table("upside")[["model", "upside_regime", "issues", "crps", "exceedance_brier"]].round(4))
            display(table("boundary")[["model", "bucket_boundary", "bucket_issues", "crps", "bucket_brier",
                                       "bucket_log_loss"]].round(4))
            remaining = table("upside_reliability")
            if not remaining.empty:
                fig = px.scatter(remaining, x="predicted_upside", y="realized_upside", color="model",
                                 size="issues", hover_data=["upside_bin"],
                                 labels={"predicted_upside": "Mean forecast upside (°F)",
                                         "realized_upside": "Mean realized upside (°F)"})
                fig.add_shape(type="line", x0=0, y0=0, x1=15, y1=15, line_dash="dot")
                fig.show()
            for name in ("exceedance_reliability", "bucket_reliability"):
                reliability = table(name)
                if not reliability.empty:
                    facets = {"facet_col": "bucket"} if "bucket" in reliability else {}
                    fig = px.scatter(reliability, x="forecast", y="observed", color="model", size="count",
                                     hover_data=["probability_bin"], range_x=[0, 1], range_y=[0, 1], **facets)
                    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dot",
                                  **({"row": "all", "col": "all"} if facets else {}))
                    fig.show()
        """),
        prose("""
            ## Controlled benchmarks

            The METAR ablation keeps issue keys, tree engine, model formulation and NWP inputs fixed while
            switching between provider-reported and precision-corrected high features, targets and support.
            Direct point with and without running-high inputs isolates conditioning. Latest versus High compares
            the upside anchor. Hurdle versus quantiles, XGBoost versus LightGBM, single NWP versus Trio, Trio
            disagreement features and before/after calibration each have paired comparisons. Positive
            differences favor the candidate. Intervals use seven-day calendar blocks.
        """),
        code("""
            pairs = table("paired_benchmarks")
            if not pairs.empty:
                display(pairs.sort_values(["study", "crps_improvement"], ascending=[True, False]).round(4))
        """),
        prose("""
            ## Retirement retrospective

            The static GNN and Crazy 8 handoff is evaluated at 08–15 ET and 16–23 ET, with hourly results
            available for individual windows. The historical IFS comparison isolates 13-23 ET,
            when the frozen Static GNN beat the original IFS residual tree. Other slices cover realized upside, METAR precision,
            verified afternoon stabilization and settlement boundaries. Historical edge windows identify clock
            hours where saved Static GNN forecasts beat the corresponding frozen XGBoost point forecasts.
            Narrow or absent forecast overlap appears in the counts. The historical validation-selected
            Boosted GNN has issue-level CRPS and point errors. Its bucket and exceedance scores use the
            subset with saved case PMFs.
        """),
        code("""
            retirement = table("retirement") if (results / "retirement.parquet").is_file() else pd.DataFrame()
            historical_edge = table("historical_edge") if (results / "historical_edge.parquet").is_file() else pd.DataFrame()
            if not historical_edge.empty:
                display(historical_edge.loc[historical_edge.crps_improvement.gt(0)].round(4))
            if not retirement.empty:
                display(retirement.loc[retirement.group.isin(["overall", "handoff", "historical_ifs_edge", "afternoon_regime",
                                                              "upside_regime", "rounding_regime"])].round(4))
                focus = retirement.loc[retirement.group.eq("hour") & retirement.candidate.str.endswith("_high_hurdle")]
                if not focus.empty:
                    focus = focus.assign(hour=focus.window.astype(float)).sort_values("hour")
                    px.line(focus, x="hour", y="crps_improvement", color="candidate", line_dash="reference",
                            hover_data=["issues", "days", "brier_improvement", "bucket_issues"]).show()
        """),
        prose("""
            ## Computational cost

            Active timing measures fitting and calibration plus warm scoring on prepared features. Historical
            timing uses the archived benchmark protocols, which can differ in hardware, batching and scope.
        """),
        code("""
            timing = table("timing")
            display(timing.reindex(columns=["model", "source", "scope", "training_seconds", "batch_ms_per_issue",
                                           "single_issue_p50_ms", "single_issue_p95_ms"]).round(3))
        """),
    ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


def execute(notebook):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from plotly.io import renderers

    shell = InteractiveShell.instance()
    renderers.default = "plotly_mimetype"
    for index, cell in enumerate((cell for cell in notebook.cells if cell.cell_type == "code"), start=1):
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
        cell.execution_count = index
        cell.outputs = [nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata)
                        for output in captured.outputs]
        for channel in ("stdout", "stderr"):
            value = getattr(captured, channel)
            if value:
                cell.outputs.append(nbformat.v4.new_output("stream", name=channel, text=value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("29_running_high_evaluation.ipynb"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    notebook = build()
    nbformat.validate(notebook)
    if args.execute:
        execute(notebook)
    nbformat.write(notebook, args.output)


if __name__ == "__main__":
    main()
