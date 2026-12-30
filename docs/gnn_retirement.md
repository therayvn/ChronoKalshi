# GNN and Crazy 8 retirement retrospective

The original IFS-only handoff had a measurable benefit. On the current 381-date overlap, frozen Static GNN beat the frozen IFS residual XGBoost at every hourly issue from 13:00 through 23:00 ET. The hourly CRPS advantage ranged from 0.119°F at 13:00 to 0.409°F at 19:00. The frozen Trio High point tree had already reversed that daytime edge on the matched sample. The corrected tree models now beat both original IFS components and the frozen Crazy 8 distribution across the old handoff window.

| IFS forecast on common 13:00–23:00 ET issues | CRPS, °F | Kalshi bucket Brier |
| --- | ---: | ---: |
| Frozen Static GNN | 0.750 | 0.531 |
| Frozen Crazy 8 | 0.706 | 0.529 |
| XGBoost High Hurdle | 0.491 | 0.394 |
| LightGBM High Hurdle | 0.474 | 0.389 |
| LightGBM Latest Quantile | 0.441 | 0.345 |

The table covers 4,187 identical forecast issues on 381 days, with 4,165 verified bucket partitions. On all 9,139 shared issues, the IFS LightGBM Latest Quantile CRPS was 0.961°F versus 1.104°F for frozen Crazy 8.

The original IFS archive used a 60-minute observation cutoff. The corrected study uses the two-minute station-feed replay. This comparison measures both model changes and the change in observation availability.

## Trio without the GNN blend

The corrected historical Trio archive matches the two-minute station-feed policy and already used METAR precision correction. On 9,139 matched issues, the XGBoost High Hurdle CRPS was 0.789°F versus 0.829°F for the precision-corrected Trio Crazy 8 High blend. Bucket Brier was 0.536 versus 0.544 using 8,744 verified bucket partitions. Trio LightGBM High Hurdle scored 0.793°F CRPS and 0.539 Brier against the same reference. Frozen Trio Static GNN scored 1.239°F CRPS and 0.670 Brier on this sample. The XGBoost Hurdle CRPS gain against the Trio blend was 0.040°F with a 95% block interval from -0.005 to 0.086°F. The bucket Brier gain was 0.008 with a 95% interval from -0.020 to 0.038. Trio XGBoost High Quantile led the common-sample primary leaderboard at 0.769°F CRPS and 0.511 bucket Brier.

On the 4,336 issues with zero to one degree Fahrenheit of realized upside, Trio LightGBM High Hurdle reduced CRPS from 0.453°F to 0.408°F relative to the Trio High blend. Bucket Brier was 0.344 for the hurdle forecast and 0.342 for the blend. Exceedance Brier was 0.279 and 0.277, respectively. During afternoon stabilization the same Hurdle model had lower CRPS, at 0.537°F versus 0.568°F, and higher bucket Brier, at 0.429 versus 0.426. On the 96 ambiguous METAR issues, Trio XGBoost High Hurdle scored 0.854°F and the Trio blend scored 0.970°F. Trio LightGBM High Hurdle scored 1.006°F on that slice.

## Stabilization and METAR precision

On 1,286 afternoon stabilization issues, IFS LightGBM Latest Quantile improved CRPS from 0.669°F to 0.416°F and bucket Brier from 0.513 to 0.337 relative to Crazy 8. Exceedance Brier was similar, at 0.220 for the quantile model and 0.221 for Crazy 8. LightGBM High Hurdle improved CRPS and bucket Brier on the same cohort, with an exceedance Brier of 0.256. The chance of further warming remains a calibration target for the hurdle method.

The corrected running high differed from the provider-reported high on 97 held-out issues. On the 96 issues with two feasible Fahrenheit highs, the IFS LightGBM High Hurdle CRPS was 1.001°F versus 1.310°F for frozen Crazy 8. That slice spans 25 settlement dates and supports a narrower conclusion than the main comparison. There were 34 held-out issues whose official high was below the supported observation floor. The evaluation kept these discrepancies in the scores.

## Reproduction and computational cost

The comparisons join frozen predictions and active forecasts on settlement date and UTC issue time. Each statistic averages by date and reports its eligible issue count. The old IFS Crazy 8 is reconstructed by applying its documented fixed weights to the two saved component distributions. The archived validation-selected Boosted GNN provides full-period issue-level CRPS and point scores. Its bucket and exceedance verification use the case PMFs that were saved. The archive's original Boosted GNN V4 decision also recorded a −0.351°F operational CRPS gain against its blend reference, where positive gain favored V4.

The [evaluation notebook](../29_running_high_evaluation.ipynb) shows the matched remaining-upside, rounding, historical edge, and cost tables. The archived Full GNN run recorded 103 seconds of training and an 8.3 ms single-issue inference time under its own benchmark protocol. The current fits recorded these times on the local run. Fit time measures the work done for each entry, so a reused exceedance classifier is counted on its first fit.

| Active model | Fit and calibration, s | Batch scoring, ms per issue | Median single-issue PMF, ms |
| --- | ---: | ---: | ---: |
| IFS LightGBM Latest Quantile | 22.1 | 0.092 | 114 |
| IFS LightGBM High Hurdle | 22.5 | 0.145 | 173 |
| Trio LightGBM High Hurdle | 40.2 | 0.206 | 220 |
| Trio XGBoost High Hurdle | 70.5 | 0.091 | 376 |

Batch scoring measures prediction and calibration before PMF conversion. Single-issue PMF timing includes conversion and starts with prepared predictors. Live replay measures station and NWP feature preparation separately. These protocols support comparisons within the current run. The archived GNN timing uses its original protocol.

The measured CRPS and listed-bucket improvements support retiring the GNN blends from daily-high forecasting. The retained trees preserve the stronger distributional skill and leave room to improve exceedance calibration after afternoon stabilization.
