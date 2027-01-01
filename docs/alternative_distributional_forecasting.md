# KNYC alternative distributional forecasting

## Research decision

Retain the current forecasts. The validation-selected two-component Gaussian mixture reversed its gains on the final year. A calibrated logistic occurrence classifier and empirical-tail reconstruction improved the incumbent LightGBM hurdle on test, but the validated choice was the mixture and the improvements need a fresh period. The existing LightGBM Latest Quantile checkpoint scored better than both on the same test issues.

| Forecast | Cohort | Test CRPS (°F) | Test bucket Brier |
| --- | --- | ---: | ---: |
| LightGBM High Hurdle | Independent listed | 0.8455 | 0.5352 |
| XGBoost High Hurdle | Independent listed | 0.8514 | 0.5334 |
| Two-component Gaussian, selected on validation | Independent listed | 1.3344 | 0.7114 |
| Calibrated logistic occurrence, existing upside branch | Independent listed | 0.8361 | 0.5220 |
| LightGBM hurdle quantiles with empirical tails | Independent listed | 0.8428 | 0.5320 |
| Existing LightGBM Latest Quantile, test archive | Independent listed | 0.8204 | 0.5121 |
| LightGBM High Hurdle | Complete prices | 0.8682 | 0.5461 |
| Kalshi | Complete prices | 0.6748 | 0.3304 |
| Fresh-information correction, selected on validation | Complete prices | 0.6712 | 0.3287 |
| Linear market correction | Complete prices | 0.6690 | 0.3282 |
| LightGBM High Hurdle | Trajectory common support | 0.6553 | 0.4606 |
| Existing LightGBM Latest Quantile, test archive | Trajectory common support | 0.6375 | 0.4446 |
| Linear state-space, 1,000 paths | Trajectory common support | 1.0195 | 0.6053 |

### Answers to the research questions

1. **Source of the Brier gap.** Empirical tails improved LightGBM hurdle Brier by 0.0032, a small change beside the 0.2157 Brier gap to Kalshi on complete quotes. Of the non-deployable interventions, centering the incumbent distribution on the realized high reduced Brier to 0.3170. The dispersion and occurrence oracles scored 0.4025 and 0.4128 respectively. Forecast location and conditional uncertainty offer more headroom than reconstruction alone. The design cannot identify which information explains Kalshi's advantage.
2. **Running-high occurrence.** Keeping the existing positive-upside branch and fitting calibrated logistic occurrence lowered held-out Brier by about 2.5% and improved the CRPS point estimate by about 1.1%. The new positive-upside replacements did not match that result. The occurrence oracle supports further study of when the official high is already established. The sampled running high and the official value can differ, so an exact point mass is not appropriate on every issue.
3. **Empirical distributions.** The simple hour-only residual pool lowered Brier to 0.5290, with CRPS rising to 0.8535. The rolling, seasonal, KNN, leaf, KDE and forest variants offered no reliable improvement over the strongest existing quantile forecasts. On the shared compact-feature design, the residual pool beat the separately refit quantiles on bucket Brier, while both trailed the published checkpoints.
4. **Multimodality.** The two-component Gaussian improved validation Brier to 0.5092 versus the LightGBM hurdle's 0.5555. Validation selected it at all four CRPS tolerances. Test Brier increased to 0.7114 and CRPS to 1.3344. The second seed, Student-t mixtures, extra component and boosted gate did not recover incumbent skill. The stacked spline flow scored 0.6950 Brier and 1.1521 CRPS. These shapes did not deliver dependable settlement improvements.
5. **Physical trajectories.** On 1,888 matched issues, the linear state-space model was the strongest simulated variant by held-out bucket Brier. It trailed the same-cohort incumbent by 0.1447 Brier and 0.3642°F CRPS. More paths had little impact on that gap. Hourly verification and station-peak timing remain proxies for the official maximum process.
6. **Information beyond Kalshi.** The selected fresh-information offset and the broader linear offset produced small point improvements. Temperature-only calibration produced a 0.3292 Brier score, close to the corrections. These results do not establish durable added weather information beyond the market. The CRPS comparison also depends on the market's assumed allocation within buckets.
7. **Brier improvements under CRPS limits.** Validation chose the same weather mixture at 0%, 0.5%, 1%, and 2%, and it failed the held-out tolerance at every level. Among exploratory weather comparisons, logistic occurrence and empirical tails improved both point scores against the LightGBM hurdle. The market result and the trajectory result use their own matched cohorts.
8. **Shadow deployment.** This study does not justify replacing or shadow-deploying a new model. A new chronological evaluation can compare calibrated logistic occurrence, empirical-tail reconstruction, and the existing LightGBM Latest Quantile using identical issues and a prospectively specified decision rule.

The logistic occurrence replacement took about 0.09 seconds to fit and calibrate, and about 0.005 ms per issue for batch inference once features and incumbent branches were available. The two-component mixture took about 1.75 seconds to fit and 0.024 ms per issue. The state-space and autoregressive trajectory workflows took about 6.3 and 37.4 ms per issue, respectively, including the 5,000-draw convergence check and path scoring. Those timings exclude archive preparation and live data acquisition.

### Statistical checks

Paired seven-date moving blocks preserve the common issue sample within each climate date. The intervals below are nominal 95% intervals from 800 draws. Holm-adjusted p-values account for the architecture screen within each cohort and score.

| Comparison | Bucket Brier change | 95% interval | Holm p |
| --- | ---: | ---: | ---: |
| Selected Gaussian mixture vs LightGBM High Hurdle | +0.17620 | [+0.11877, +0.24055] | 0.120 |
| Logistic occurrence vs LightGBM High Hurdle | −0.01324 | [−0.02692, −0.00097] | 1.000 |
| Empirical tails vs LightGBM High Hurdle | −0.00318 | [−0.00535, −0.00129] | 0.120 |
| Selected fresh-information offset vs Kalshi | −0.00172 | [−0.00324, −0.00020] | 0.165 |
| Existing Latest Quantile vs matched LightGBM High Hurdle | −0.01602 | [−0.03579, +0.00101] | 0.185 |
| State-space trajectories vs matched LightGBM High Hurdle | +0.14466 | [+0.09957, +0.19424] | 0.037 |

The fresh-information offset improved reconstructed market CRPS by 0.00359°F with Holm p = 0.011. Its Brier estimate improved by 0.00252 outside extreme temperature days and deteriorated by 0.00066 on extreme days. The selected weather mixture had its largest losses in summer and on extreme temperature days. It also lost 0.10376 Brier outside extremes. Two Gaussian seeds produced multimodal forecasts on 8.8% and 3.7% of matched issues by the notebook's peak rule. The logistic classifier reduced the occurrence branch's binary Brier from 0.1321 to 0.1212. The official climate record fell below the inferred ASOS station bound on 34 test issues.

## Data and evaluation

The experiment uses the Celsius METAR running-high checkpoint and its audited HRRR feature snapshot, with CLINYC daily maxima as labels. HRRR issuance uses the archived publication-lag estimate. NBM fields, where used, come from archived modification times. The existing replay handles the station feed delay and fixed UTC−05 observation window. Independent weather models do not use Kalshi prices. All seven experiment families produce integer Fahrenheit PMFs, which are aggregated over the actual listed contract ladders.

| Window | First date | Last date | Climate days | Issues |
| --- | --- | --- | ---: | ---: |
| Estimator fit | 2024-09-10 | 2025-05-08 | 241 | 5,750 |
| Calibration | 2025-05-10 | 2025-08-17 | 96 | 2,304 |
| Configuration selection | 2025-08-19 | 2025-11-29 | 102 | 2,448 |
| Final test before contract availability filters | 2025-12-01 | 2026-12-16 | 381 | 9,139 |

Official labels must arrive before later windows begin. Existing stacked weather features come from expanding-window OOF predictions available for both backbones. The study retains the original test forecasts. The comparison of temperature and bucket metrics uses 8,744 test issues across 379 dates with an eligible listed ladder. The complete-price comparison uses 7,593 test issues across the same 379 dates. Trajectories use 1,888 listed test issues across 378 dates with aligned hourly station verification and HRRR paths. Their issuance grid is every three hours, with at least one future hourly sample. Each cohort has its own benchmark rows and ranking.

### Why the trajectory-support scores change

The exact trajectory comparison uses 09:00, 12:00, 15:00, 18:00 and 21:00 in fixed climate-day standard time. Holding the 378 dates fixed and restricting the incumbent to those five hours reproduces nearly the entire score change. The path availability and verification filters remove two more listed issues at those hours.

| High Hurdle test cohort | Climate days | Issues | CRPS (°F) | Bucket Brier |
| --- | ---: | ---: | ---: | ---: |
| All listed issues | 379 | 8,744 | 0.8455 | 0.5352 |
| Trajectory dates, all listed hours | 378 | 8,724 | 0.8470 | 0.5365 |
| Trajectory dates and same five issuance hours | 378 | 1,890 | 0.6550 | 0.4603 |
| Exact trajectory comparison | 378 | 1,888 | 0.6553 | 0.4606 |

On the exact common support, Latest Quantile lowered CRPS by 0.0179°F (2.7%) and bucket Brier by 0.0160 (3.5%) against High Hurdle. Their respective paired 95% intervals were [−0.0399, +0.0026] and [−0.0358, +0.0010]. The Brier gains concentrated at 15:00, 18:00 and 21:00. Latest Quantile's bucket log-loss was 1.1416 versus 1.0706 for High Hurdle. Latest Quantile reached the scoring floor of 10⁻¹² on the winning bucket for 29 issues, compared with 21 for High Hurdle. Those severe misses explain the log-loss disadvantage. Both checkpoints outscored the best trajectory variant on CRPS and Brier.

Two HRRR summary fields were missing or constant during the fit period and populated later. The final run zeros constant training columns at inference and bounds other standardized values at eight standard deviations. Both decisions use training statistics. The rerun prevents fields with no training variation from influencing neighborhoods, neural activations or trajectory-state distances.

Temperature distributions use integer cells with boundaries at half degrees, with underflow and overflow assigned to the end cells. The ASOS checkpoint can infer up to two compatible integer highs. For the experimental models that pool over these bounds, the chosen soft-evidence weight is 0.85. The official high occasionally falls below the inferred station lower bound. Hard masking requires a separately confirmed settlement floor. The trajectory simulator keeps the sampled running high in the physical forecast, with a fixed 2.5% allowance for station-to-official discrepancies. Market bucket scores use archived complete quote snapshots. Market temperature scores depend on within-bucket assumptions, here uniform interior allocation and geometric tails with ratio 0.65.

## Experiments and implementation limits

| Family | Implementation | Scope and limits |
| --- | --- | --- |
| Empirical residuals | Clock, seasonal and recent-window pools, KNN, XGBoost and LightGBM leaf kernels, hybrid kernels, in-leaf weighted random forest, adaptive conditional KDE | Leaf geometry uses lightweight refits with the incumbent tree engines before the OOF residual library begins. Analog effective sizes count issues. The training window contains 241 independent climate dates. |
| Enhanced hurdle | Calibrated logistic, LightGBM, XGBoost and MLP occurrence estimators. Quantile, empirical, categorical, gamma, log-normal, negative binomial, truncated Student-t, flow and two-component positive branches | The raw incumbent mixture provides a branch control alongside its separately calibrated production PMF. Branch attribution covers the LightGBM positive branch and both raw incumbent controls. The small MLP reached its iteration cap. |
| Conditional mixtures | Gaussian and df=3 Student-t mixtures, hurdle mixture, three Gaussian components, boosted gate over Gaussian experts | Fits use settlement-interval negative log-likelihood. Two-component Gaussian and Student-t models use multiple seeds. The learned components have no predetermined physical labels. |
| Distributional boosting | Joint stagewise tree gradients for Gaussian, Student-t, skew-normal and two-piece skew Student-t, with positive-family variants inside the hurdle | NGBoost, XGBoostLSS and LightGBMLSS are absent from the local environment. This run uses local SciPy and scikit-learn objectives and leaves project dependencies unchanged. The compact matched-feature experiment compares quantiles, residuals, parametric boosting and neural mixtures on the same weather features and raw HRRR anchor. |
| Stochastic trajectories | Whole HRRR residual paths, four Gaussian copula settings, linear residual state-space model and autoregressive XGBoost | Issued and verified trajectories are hourly. Between-hour maximum uncertainty uses the historical station-to-official maximum gap as a proxy. Sampling convergence uses 100, 500, 1,000 and 5,000 paths. The comparison covers a linear state-space model. |
| Conditional flows | Six-bin rational quadratic spline with interval likelihood, weather-only, residual-stack and positive-upside variants | Raw NWP paths enter the trajectory experiment. The flow uses audited trajectory summaries, remaining-peak features, and related weather covariates. |
| Market anchoring | Temperature calibration, fixed and regime-dependent blending, regularized linear, tree and small MLP offset corrections, and a fresh-information correction | The archive supplies timestamped prices, available midpoint spreads and one-hour changes. Standing order-book depth is unavailable. The fresh-information variant gates weather changes by station observation time or eligible NWP release after the latest archived price. Quote dust applies only to eligible buckets in learned corrections. |

Forecast amounts reuse the audited baseline inputs from the prior ordinal and joint-loss runs. Availability estimates, proxy peak timing, and the limited independent training-day count constrain claims about structural differences between architectures.

## Reproduce

Run from the repository root with the forecast dependencies, PyTorch, and the archived `data/` lake. The default output is ignored by Git.

```powershell
.venv/Scripts/python.exe -m chronokalshi.alternative_distributional.study
.venv/Scripts/python.exe -m chronokalshi.alternative_distributional.evaluation
.venv/Scripts/python.exe scripts/build_alternative_distributional_notebook.py
```

Use `--phases 1 2 3 4 5` to select stages and `--output` on both commands to isolate a run. Each phase saves intermediate Parquet forecasts and model artifacts under [the run directory](../data/forecast/alternative_distributional/runs/stable_features/). It also contains [performance tables](../data/forecast/alternative_distributional/runs/stable_features/metrics.csv), [validation decisions](../data/forecast/alternative_distributional/runs/stable_features/selection.csv), [paired intervals](../data/forecast/alternative_distributional/runs/stable_features/paired_intervals.csv), and the [Plotly frontier](../data/forecast/alternative_distributional/runs/stable_features/pareto_frontier.html). Open the [notebook source](../alternative_distributional_forecasting.ipynb) or the [executed notebook](../data/forecast/alternative_distributional/runs/stable_features/alternative_distributional_forecasting.executed.ipynb). The build script also supports `--execute <output-notebook>` to execute cells in process.
