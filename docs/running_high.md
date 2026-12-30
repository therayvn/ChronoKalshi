# KNYC daily-high forecast workflow

The active forecast registry has three categories.

| Category | Models and use |
| --- | --- |
| Primary | XGBoost and LightGBM Latest and High models. Latest learns remaining upside relative to the latest available KNYC temperature. High learns upside relative to the inferred running high. The existing hurdle method predicts exceedance and fits conditional upside. |
| Benchmark | Retrained direct and residual point forecasts, matched model and feature ablations, and frozen historical direct and residual forecasts. |
| Retired | Boosted, Full, and Static GNNs, Crazy 8 and Trio Crazy 8, other GNN blends, and standalone checkpoint-based forecasts. Saved forecasts are available for retrospective verification. |

All four NWP configurations share the observation pipeline. Trio combines IFS HRES, HRRR, and NBM NBH using aligned available runs, source-specific predictors, inter-model differences, and recent errors from already-published labels.

## Observation and settlement definitions

- **Observed high** is the maximum of the provider-reported temperatures eligible at the issue's observation cutoff. The historical observation policy uses receipt timestamps when available and the configured feed delay when receipt is missing.
- **Inferred high** uses the available METAR body and tenths-of-Celsius remarks. Each Celsius report maps to its quantization cell on the whole-Fahrenheit ASOS storage grid. Later reports can narrow or revise earlier evidence only after their own arrival. The fixed UTC−05 climate day defines which reports qualify.
- **Official high** is the published CLINYC label. The report uses it to verify temperature outcomes and uses matching settled contract definitions for bucket scores. A label enters historical features only after publication.

The primary models enforce the supported lower bound. For two compatible Fahrenheit highs, their distributions mix the two feasible floors with equal weights. Unknown precision leaves the physical floor unspecified. The model keeps observed-vs-official discrepancies in the held-out metrics. Estimated probability of exceeding the inferred high is derived from the integer settlement PMF, including after calibration. The legacy ablation uses the as-of provider-reported high and its dependent feature and target paths.

## Training and historical evaluation

Run from the repository root with the forecast dependencies installed. The first command builds an audited feature snapshot from the normalized lake. An existing compatible station-feed snapshot can be reused through its pointer or supplied with `--benchmark`. The trainer regenerates the high-derived fields from the source reports before fitting.

```powershell
python -m pip install -e '.[forecast]'
python -m chronokalshi.forecast.deterministic_run --phase prepare
python -m chronokalshi.forecast.remaining_upside_run --phase train
python -m chronokalshi.forecast.remaining_upside_run --phase train --configuration Trio --ablation legacy --ablation unconditioned --ablation no_disagreement --resume
python -m chronokalshi.forecast.remaining_upside_run --phase report --retrospective
```

A run stores its configuration, feature snapshot, held-out predictions, validation calibration, models, coverage, and evaluation tables under `data/forecast/running_high/runs/`. The `latest.json` pointer identifies the latest published run. Use `--phase report` to rescore its saved forecasts. The default fit includes Latest point and quantile forecasts and High Hurdle for each NWP setup. Trio also fits High point and quantile controls for the anchor and hurdle comparisons. The split dates and feed policy are in [config/running_high.toml](../config/running_high.toml). The point-spread and distribution calibration windows independently precede the test window.

Open [29_running_high_evaluation.ipynb](../29_running_high_evaluation.ipynb). Set `CHRONOKALSHI_RUN` to evaluate a specific run, or set `CHRONOKALSHI_REFRESH_EVALUATION=1` to refresh tables. CRPS uses the discrete official high distribution. Market probability comparisons use the same complete contemporaneous quotes and contract partition for both forecasts. The common-sample leaderboard ranks primary models, and pairwise tables retain the eligible intersections for frozen archives, market comparisons, and ablations.

## Issue a forecast

The replay command builds features from the normalized local feeds up to the stated issue. It requires a target-day KNYC observation and an available initialized run for every source the selected model uses.

```powershell
python -m chronokalshi.forecast.running_high_inference --model trio_lightgbm_high_hurdle --day 2026-07-15 --issue 2026-07-15T14:00:00-04:00
```

The response includes the observed and inferred highs, uncertainty bounds, source and timestamp, selected NWP clocks, and PMF. Live inference excludes retrospective IFS initializations. Explicit `--hindcast` enables their simulated availability for historical replay. The default historical training config allows those IFS initializations under the documented lag. Other provider series may have estimated release times. The local feed collectors and scheduler determine when newly issued observations and trajectories are present.

## Archive

The local [archive manifest](../data/archive/model_retirement/manifest.json) lists each preserved file, byte count and SHA-256. The archive includes frozen model weights, configurations, forecasts, historical score tables, and the source revision. Shared normalized inputs and historical readers keep their existing locations. The archive command verifies an existing snapshot when rerun.

```powershell
python scripts/archive_retired_forecasts.py
```

The [archived notebooks](../archive/notebooks/README.md) retain the original experiments. The consolidated evaluator reads their saved predictions only for historical comparisons. Run `--phase report --retrospective` to score those archived forecasts on common test issues. The full retrospective, including the earlier Static GNN advantage windows, is in the consolidated notebook and the [retirement results](gnn_retirement.md).

## Development priorities

1. Improve inferred running-high accuracy and quantify observation uncertainty.
2. Improve gradient-boosting features and target formulation.
3. Refine the existing Latest and High Hurdle models.
4. Improve the remaining-upside distribution.
5. Reduce CRPS and improve probabilistic calibration.
6. Reduce Kalshi bucket Brier score and improve skill relative to contemporaneous prices.
7. Improve computational efficiency and live reliability.
