# Full-year Central Park forecast benchmark

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

The evaluation predicts the official post-window NWS CLINYC daily maximum. The same runner supports the minimum with the same calendar and a separate archive. The preceding day's first issue is 10 a.m. Eastern. The last cutoff is the observation-window close at 05:00 UTC on the next calendar day. Target day and UTC issuance uniquely identify a cutoff, including the fall clock change.

| Partition | Target calendar | Use |
| --- | --- | --- |
| Training | January 2022 to December 2024 | Fit boosted, convolutional, and graph models |
| Calibration | January to April 2025 | Select individual specifications and calibrate predictive distributions |
| Blending | May to August 2025 | Fit static and conditional simplex weights |
| Selection | September to November 2025 | Freeze the constituent reference and final blend architecture |
| Test | December 2025 to November 2026 | 365 consecutive dates and 14,473 hourly cutoffs |

Boundaries embargo overlapping windows and labels issued after the next partition's first cutoff. Model comparisons retain the same test schedule. Missing predictions stay in the denominator and raw-model skill uses paired cutoffs. Full-year scores weight each date equally. The seven-day bootstrap resamples calendar blocks and retains the dependence among forecasts of the same outcome.

## Central Park CLI calendar audit

For target date D, the CLINYC window is [05:00 UTC on D, 05:00 UTC on D+1). The close is midnight EST or 1 a.m. EDT. A forecast issued at the close can belong to both adjacent target dates with different leads and outcomes. The key is the target date plus the exact UTC issue. On spring-forward day the civil clock skips 02:00. On fall-back day both 01:00 issues have distinct UTC keys. Both climate windows still contain 24 elapsed hours. The label comes from the summary date inside the CLI archive and is eligible for fitting after publication. [NWS observation periods](https://www.weather.gov/lot/weather_observations_faq) ? [NWS CLI issuance and format](https://www.weather.gov/media/directives/010_pdfs/pd01010004curr.pdf)

The archived deterministic, single-run IFS, and extended probabilistic schedules passed the CLI boundary, issue clock, label timing, and split checks over 163,304 rows. All 95,193 labeled rows in the deterministic schedule also matched the current CLINYC value and publication time by summary date. In 2026, the March 7 and October 31 summaries were published on March 8 at 06:23 UTC and November 1 at 06:40 UTC, respectively. Their temperature outcomes stay attached to March 7 and October 31.

The deterministic NBM replay now uses the latest released cycle with an in-window KNYC temperature when its usual cycle has zero overlap. At the endpoint the usual 04:00 UTC cycle starts with a +1 h temperature, exactly at the excluded upper boundary. Replaying the archived cycles restored NBM endpoint coverage from 5 of 381 test dates to 381 of 381. The Remaining Upside label and observation checks leave 380 dates. Raw runs can still have partial-day coverage. Remaining Upside groups historical warming by elapsed lead to the close. The notebook uses the same lead and shows the date count at each point. Retrospective temperature trajectories use nearest observations within the same CLI day.

To reproduce the Remaining Upside station-feed refit, prepare its deterministic snapshot and train against it. KNYC uses METAR and SPECI reports. The eight nearby airport stations use one-minute ASOS, with METAR available for missing fields and minutes. The replay applies a two-minute delay to each report and honors later recorded receipts. The airport archives provide sample values for the simulated live feed. Archived KNYC minute data contributes to retrospective diagnostics such as peak timing. Earlier saved scores use their original station policy and cohort.

```powershell
python -m chronokalshi.forecast.deterministic_run --phase prepare --station-feed-delay-minutes 2
python -m chronokalshi.forecast.remaining_upside_run --phase all
```

## Weather inputs

The primary predictor uses Open-Meteo's continuous short-lead products. It retains source and model identity and never assigns a synthetic initialization timestamp. The archive records model grid coordinates, station identity, units, and missing values. Independent model groups expose coverage and their trailing atmospheric state, including temperature, wind, pressure, clouds, radiation, moisture, precipitation, and the available vertical and surface variables. IFS 0.25° is aligned to three-hour native grid hours. Current optional groups can have missing features at any cutoff.

Features use only valid times at least three hours before each issue. This lag is a publication allowance. The provider supplies valid times and omits historical receipt times and the stitched segments' original issuance times. Live deployment needs the same models and transformations, explicit provider and observation receipt timestamps, and a check of the lag against measured delivery. No future stitched experiment was included. GEFS and market prices are outside the benchmark.

Cached all-station HRRR, GFS, and IFS HRES provide the main multi-year coverage. The IFS 0.25° backfill returned February through early November 2024 before the API returned its daily limit. Additional ICON history can be acquired after the limit resets. The availability and variable tables record the actual archive used. Initialized runs are read only for genuine raw benchmark comparisons. Raw selection requires an initialization and a four-hour publication allowance. The initialized composite fills available forecast hours in configured priority order from genuinely initialized trajectories. The archive also preserves individual raw results. The IFS initialized runs in the lake do not cover the test year.

The remaining-window NWP benchmark combines the initialized forecast with the as-of running extreme to predict the final daily outcome. The full-trajectory benchmark uses the daily extreme over the initialized forecast alone wherever the cycle covers the full climate window.

## Models and inference

- XGBoost and LightGBM train deterministic regressors with an expanded estimator budget, choose depth using predictive CRPS, and estimate uncertainty from validation residuals by lead and weather regime. Both point and probabilistic outputs are archived.
- TCN and static and dynamic STGNN use the existing temporal encoder and graph architecture with quantile loss. A held-out CRPS criterion controls early stopping. Network hybrids use the past-valid NWP station state and an expanding-fold station MOS correction. The dynamic ASOS encoder initializes the hybrid temporal encoders. A KNYC TCN comparison initializes from self-supervised 6-, 12-, and 24-hour temperature targets using the available 2002–2021 Central Park ASOS record. The long official climate record supports the climatological reference.
- Chronos 3 Tiny runs zero-shot with up to 168 hours of causal history. Its aggregation head predicts the maximum or minimum over the remaining in-window steps and accounts for their joint evolution. The primary KNYC model uses hourly context. The covariate variants use two-hour context and coastal and inland station summaries to keep CPU inference practical. They still issue at every hourly cutoff. The pilot with eight separate neighboring covariate series took 8.63 seconds per 96 representative cutoffs and was discontinued. A separate validation-fitted residual correction uses Chronos 3 disagreement to shift the LightGBM distribution. Batch contexts are independent across forecast cutoffs.
- A prior 12-step CPU Chronos 2 LoRA run took 21.03 seconds. A proposed three passes over approximately 6,530 stride-four hourly windows at batch size four imply about 4,900 updates. At the prior measured step cost plus five minutes for preprocessing, validation, and checkpointing, the estimate is 2.47 hours even before increasing the context from 24 to 168 hours. The full-year run used Chronos 3 without fine-tuning.
- Blends apply nonnegative weights that sum to one to complete PMFs. The joint rule combines forecast window, issuance-time weather regime, and forecast disagreement. Sparse groups fall back to regularized simpler weights. The frozen lookup and PMF arithmetic accept arbitrary issuance times via the forecast-stage and regime inputs. Production feature acquisition and end-to-end minute latency require a separate live check.

## Reproduce and inspect

```powershell
python -m pip install -e ".[forecast]"
python -m chronokalshi nwp stitched --models hrrr gfs ifs ifs025 icon
hf download amazon/chronos-3-tiny config.json model.safetensors --local-dir data/forecast/chronos3_tiny
python -m chronokalshi.forecast.extended --resume
python archive/notebooks/build_extended_evaluation.py --execute
```

Use `--target min` for minimum temperatures. The default extended suite is also available through `chronokalshi-forecast`. When refreshing the lake or changing model configuration, write a new run directory to keep its inputs consistent. The legacy experiments remain available with `--suite primary` and `--suite legacy-extended`.

The archive is under `data/forecast/extended_probabilistic_max/archive/<model>/<YYYY-MM>/forecasts.parquet`. Test rows contain the observed extreme, official CLI product, predictive statistics, exact settlement PMF, signed and squared errors, CRPS, and availability. Chronos forecasts retain native aggregate quantiles. Ensemble weights are in `ensemble_weights.parquet`, keyed by variant, target date, and UTC issue time. `manifest.json` records chosen constituents, simplex parameters, held-out results, and Chronos status. `nwp_coverage.parquet` and `nwp_variables.parquet` reproduce the exact feature-source audit. These files support joining later market analyses to a fixed set of forecasts by target date and issuance time.

`settlement_reconciliation.parquet` compares the official CLINYC outcome with the archived settlement temperature where present. It is written after model fitting and accesses temperature outcomes only.
