# KNYC daily temperature forecasting

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

See the [full-year probabilistic evaluation](../archive/notebooks/07_extended_probabilistic_model_evaluation.ipynb) and [extended forecast guide](extended_forecast.md) for the updated benchmark.

The target is the NWS Central Park CLINYC maximum, or minimum when configured. The climate window runs from 05:00 UTC through 05:00 UTC the next day, with the right endpoint excluded from the observed extreme. Forecasts begin at 10 a.m. Eastern on the preceding day and include the climate-window endpoint. Offsets distinguish repeated Eastern clock hours across the fall daylight saving transition. A target date keeps the same outcome at every issuance. [NWS climate observation periods](https://www.weather.gov/lot/weather_observations_faq)

The most recent archived post-window CLINYC edition supplies the meteorological target. When available, the archive carries the reported settlement temperature, series, and settlement timestamp as a separate reconciliation. Model inputs, ranking, training, and calibration use weather data. The historical rules may disregard revisions issued after contract expiration. [Daily high contract terms](https://kalshi-public-docs.s3.amazonaws.com/contract_terms/NHIGH.pdf) · [Daily low contract terms](https://kalshi-public-docs.s3.amazonaws.com/contract_terms/COLDNYC.pdf)

## July 2024 findings

The forecast-horizon-weighted ensemble led the fully covered max-temperature candidates on point accuracy and CRPS. Its 1.40°F MAE, 1.92°F RMSE, and 1.07°F CRPS use all 240 held-out cutoffs. Its nominal 90% interval covered 100% of outcomes and averaged 10.06°F wide. Against observed-constrained IFS, its paired MAE difference was −0.10°F with a 95% target-day bootstrap interval of −1.19°F to +0.98°F. The six-day result leaves substantial uncertainty about the relative ranking.

| Issuance stage | Lowest CRPS among fully covered primary max candidates | CRPS |
| --- | --- | ---: |
| Day ahead | Regime-weighted ensemble | 1.37°F |
| Overnight | Regime-weighted ensemble | 1.22°F |
| Early morning | KNYC-only TCN | 1.14°F |
| Intraday | Running-extreme climatology | 0.58°F |
| Last three hours and endpoint | Running-extreme climatology | 0.26°F |

Chronos-2 network led CRPS on the nine-model complete-case subset at 1.09°F over 59 cutoffs on three dates. IFS was available at 234 of 240 primary test cutoffs and HRRR at 62. The 12-hour univariate Chronos context had the smallest reported interval calibration error, 4.5 percentage points across nominal 50%, 80%, 90%, and 95% intervals, with 2.21°F CRPS. The NWP-conditioned STGNN had 1.34°F CRPS and 87.6% empirical coverage for its nominal 90% interval over 234 cutoffs. The TCN and dynamic STGNN difference was just 0.03°F CRPS with a paired interval spanning zero.

On the separate KNYC-only history experiment, LightGBM quantile CRPS moved from 2.37°F with 17 training dates to 1.35°F with 8,197 training dates on the same 240 cutoffs and feature set. Chronos-2 KNYC-only zero-shot CRPS was 1.62°F at hourly trajectory resolution and 2.50°F at 15-minute resolution over the same 234 cutoffs. This changes both the model's sampling interval and how often the future extreme can be sampled. The 12-step CPU LoRA run produced 1.67°F over the same 234 cutoffs after training on 90 overlapping temperature windows from the 17 training dates.

For the min-temperature pilot, the NWP-conditioned STGNN reached 0.98°F CRPS on 234 cutoffs. The network TCN reached 1.11°F on all 240. The historical minimum-contract settlement record does not cover this July 2024 cohort, so the min pilot uses the official CLI for verification.

In a three-thread CPU profile, the KNYC-only TCN and the network TCN took roughly 1.5 ms per single cutoff with the model loaded. The dynamic graph took 2.1 ms. The smallest reported in-memory tree inference time was 30 ms for the KNYC-only XGBoost point and quantile bundle. The cached batch feature path processed 1,240 issue rows in 9.36 seconds. The cold one-minute inference smoke run took 15.8 seconds for archive-backed features and 4.0 seconds for model loading and distribution inference while other experiments were running.

## Extended max-temperature findings

The extended holdout spans July 26, 2024 through December 16, 2026, with official labels for 870 of 874 target dates. The dynamic STGNN led the near-complete probabilistic candidates at 2.20°F CRPS, 3.02°F MAE, and 4.38°F RMSE on 34,446 of 34,504 labeled cutoffs. Its paired CRPS difference against the matched network TCN was −0.22°F, with a 95% target-day bootstrap interval of −0.26°F to −0.18°F. The static STGNN scored 2.26°F CRPS and attained 87.7% coverage for its nominal 90% interval, compared with 85.3% for the dynamic graph. Persistence had the smallest mean interval calibration error among broad-coverage candidates at 1.9 percentage points, with 4.25°F CRPS and a 21.25°F mean 90% interval width. The horizon-weighted ensemble led the July study and scored 2.39°F over the extended calendar.

| Issuance stage | Lowest CRPS among extended candidates with at least 98% overall coverage | CRPS |
| --- | --- | ---: |
| Day ahead | Dynamic STGNN | 3.23°F |
| Overnight | Dynamic STGNN | 2.66°F |
| Early morning | Static STGNN | 2.32°F |
| Intraday | Running-extreme climatology | 1.02°F |
| Last three hours and endpoint | Running-extreme climatology | 0.62°F |

The NWP-conditioned neural cohort had 2,007 cutoffs on 87 dates. Its best CRPS was 2.02°F from the STGNN residual model. The plain NWP-conditioned graph scored 2.63°F, the graph initialized from observational encoder weights scored 2.87°F, and the station MOS graph scored 2.63°F. The residual configuration's 90% interval covered 74.3% of outcomes. Raw full remaining-window coverage was 722 cutoffs for HRRR, 570 for GFS, 496 for RRFS, 280 for IFS, and zero for member-level GEFS. The ensemble-member code remains available for a denser native archive.

Among the broad-coverage candidates at day-ahead issuance, the dynamic graph led on clear radiational heating (3.11°F CRPS over 360 dates), marine influence (2.82°F over 159 dates), and reported precipitation (3.69°F over 239 dates). The static graph led on the sea-breeze proxy (2.32°F over 79 dates) and cold-front proxy (3.84°F over 92 dates). The KNYC-only TCN led on persistent cloud (3.75°F over 169 dates). These are overlapping diagnostic cohorts. Relative skill and target-day intervals are available in the saved regime reports.

## Run and inspect

```powershell
python -m pip install -e ".[forecast]"
python -m chronokalshi.forecast.run --suite primary
python -m chronokalshi.forecast.run --suite primary --target min --skip-chronos
python -m chronokalshi.forecast.run --suite legacy-extended --skip-chronos
python -m chronokalshi.forecast.history
python -m chronokalshi.forecast.finetune --steps 12
python -m chronokalshi.forecast.finetune --compare-resolution 15
python -m chronokalshi.forecast.profile
python archive/notebooks/build_forecast_notebooks.py --execute
python -m unittest discover -s tests -v
```

Put the official [Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2) in a local directory and provide its path with `--chronos-checkpoint` for the main suite or `--checkpoint` for the fine-tuning experiment. The runner also discovers a Hugging Face Hub snapshot under `data/forecast/hf`. The run configuration is in [forecast.toml](../config/forecast.toml). The run manifest records the executed parameters, date coverage, and station ordering.

The primary calendar uses July 2024 for the longest sustained overlap of initialized IFS with the broader set of core predictors and intermittent HRRR. The fitted and calibrated subsets are chronological. The day immediately before each boundary is usually embargoed because its observation window overlaps the next subset's first issuance. A label also must have been published before that boundary. The held-out dates are July 26–31. Forecasts issued at the endpoint precede the next official report and never consume the target CLI.

The extended suite increases training history for observational models and evaluates additional seasons and later NWP availability on the same issuance definition. The separate equal-versus-longest experiment uses an identical sparse ASOS/METAR feature set, one fixed holdout, and official archived CLI labels starting in 2002. Raw GFS and RRFS have short initialized overlap in late 2026. The acquired GEFS member files have sparse leads through 24 hours and produced no complete remaining-window distributions in the primary calendar. The GEFS mean and retrospective provider history without initialization are ineligible as point-in-time ensemble distributions.

## Construction and evaluation

- Raw benchmarks select the latest eligible complete cycle for each model, or flag the latest partial cycle separately. The raw value is an extreme over the remaining climate-window grid. The observed variant combines the same raw trajectory with the running observation. At the endpoint the observed variant uses the sampled extreme. The initialized stitched benchmark fills individual slots in HRRR, IFS, GFS, RRFS order and retains the contributing source and initialization for each slot.
- The weather archive does not reconstruct provider publication latency. Model initialization is the point-in-time eligibility proxy for initialized products. When an observation has no archived receipt timestamp, the observation timestamp is the availability proxy. Temperature state expires after 5 minutes for native ASOS and after 75 minutes for summary reports.
- The boosting experiments use shared feature sets, fixed chronological splits, and median/mean summaries. Conditional forecast errors use the validation data. Quantile models sort quantiles before linear interpolation to predictive samples. The observed-temperature constraint uses a configurable 2°F tolerance for measurement and CLI differences. Raw and climate-only references have explicitly defined constraints.
- Raw ensembles take the extreme independently within each eligible member. Chronos-2 combines its marginal forecast scales with entire historical residual paths from other validation target dates. The path resampling retains within-trajectory temporal dependence. A separate short LoRA experiment keeps its evaluation independent of zero-shot model selection.
- Chronological MOS folds use only earlier verified station forecasts, and the KNYC model trains on those held-out, corrected future trajectories. The compact graph models learn directed weights into KNYC. Station masking and leave-one-station-out retraining complement the weight diagnostics.
- Evaluation uses predictive median for MAE and mean for RMSE. It reports CRPS in °F, discrete logarithmic score with a documented probability floor of (10^{-12}), Brier score averaged over integer thresholds, ranked probability score, calibration, interval width, and randomized PIT. Integer PMFs use nearest-degree bins, plus explicit lower and upper tail categories. The sample CDF can be reconstructed exactly from each `samples` array.
- Pairwise skill uses common `(day, issue_at)` rows and target-day bootstrap intervals. Complete-case coverage is reported together with model-specific availability. The hindsight oracle takes the best realized score after verification. Retrospective regimes can overlap and never enter predictive feature sets.

## Output layout

Each local run is under `data/forecast`. Forecast rows are partitioned by model and month at `archive/<model>/<YYYY-MM>/forecasts.parquet`, including missing rows. The primary key within a run is model, target date, and UTC issue time. Each available row stores samples, quantiles, a sparse PMF, interval bounds, the observed running extreme, available NWP provenance, diagnostics, and CLI provenance. A sibling `trajectories.parquet` provides temperature paths when generated, with UTC nanoseconds, scenario identifiers, and per-slot NWP provenance for stitched paths. `verified_trajectories.parquet` supplies retrospective station values for trajectory plots.

`training.parquet`, `splits.parquet`, and the `models/` directory describe the fitted artifacts. `scores.parquet`, `availability.parquet`, `paired.parquet`, `hourly.parquet`, `stages.parquet`, `regime_scores.parquet`, and `stability.parquet` preserve reproducible report data. `attention.parquet`, `sensitivity.parquet`, `shap.parquet`, and `mos_folds.parquet` contain diagnostic records. To regenerate scoring summaries from saved scores, run `python -m chronokalshi.forecast.replay data/forecast/primary_max`.

## Point-in-time inference

```powershell
python -m chronokalshi.forecast.inference --run data/forecast/primary_max --model lightgbm_network_matched.joblib --day 2024-07-28 --issue 2024-07-28T14:00:00Z
```

The single-cutoff command rebuilds causal predictors from the lake, selects initialized NWP if required, and returns a common distribution interface for the fitted tabular and direct temporal artifacts. An issuance interval of 1, 5, 15, or 60 minutes can be configured independently of the observation lookbacks and trajectory cadence. The historical experiment uses hourly issuance. A persistent live process can hold the fitted artifact and recent station and run state in memory. The CLI timings include model loading and the archived feature lookup. The historical MOS, Chronos and pooled variants use the batch research runner. A live market integration and scheduled external service are outside this phase.

## Coverage limits

The primary calendar has six held-out summer dates, so leading scores and regime names describe this sample. True analyzed vertical inversions, directly observed historical snow cover, and precise frontal boundaries are unavailable on a consistent station-network basis. Snow, mixing and frontal flags use explicit proxies where the source fields exist. The full network feature history begins in 2022 for the extended configuration. The 2002–2024 experiment uses a smaller comparable feature set. CPU timings depend on concurrent work and fixed thread counts. The fine-tuned Chronos checkpoint uses a short univariate LoRA run. Full-weight and longer multivariate fine-tunes and an auxiliary neighboring-station loss remain unmeasured.
