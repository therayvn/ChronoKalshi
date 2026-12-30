# Crazy 8 probability research

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

The experiment compares integer temperature forecasting with listed settlement forecasting for Central Park. [The Plotly evaluation notebook](../archive/notebooks/16_crazy8_probability_evaluation.ipynb) reads the trained run from the local data lake.

## Reproduce the run

```powershell
.venv/Scripts/python.exe -m chronokalshi.forecast.crazy8_pmf_run
.venv/Scripts/python.exe archive/notebooks/build_crazy8_pmf_notebook.py
.venv/Scripts/python.exe -m unittest discover -s tests -p test_crazy8_pmf.py -v
```

The command uses the existing observation cache, normalized NWS CLI and IFS HRES data, frozen forecasts from `ifs_hres_single_run_max`, and the audited contract and hourly price tables from `kalshi_market_evaluation`. Run notebook 15 to create the latter if they are absent from the lake. [Weather baseline guide](ifs_forecast.md) · [Kalshi evaluation notebook](../archive/notebooks/15_kalshi_daily_high_evaluation.ipynb)

Each weather fold saves its XGBoost weights and feature order, its static GNN weights and feature transforms, and its frozen issue predictions. The last fold's weights are under `data/forecast/crazy8_pmf/models/2026-09-01/`. Each settlement fold adds a differentiable calibration checkpoint. The model directory also contains the residual and completion checkpoints. The run saves selected hyperparameters, forecasts, fold timing checks, market coverage, and comparison tables as JSON or Parquet. `--phase prepare` caches weather inputs. `--phase weather` fits the categorical weather components. The default runs the full comparison and reuses completed weather folds. Use a new `--output` with a changed `--config`.

## Models and sample

- **PMF.** XGBoost uses the supported multiclass `multi:softprob` objective with the weather network, eligible IFS summaries, observed residuals and trajectories as predictors. The static GNN reuses the temporal encoder, station graph and static geography with a categorical decoder. It learns from station histories and the eligible node-level IFS predictors. The components share the integer support and the original eight-hour smoothstep blending schedule. [XGBoost parameter documentation](https://xgboost.readthedocs.io/en/latest/parameter.html)
- **Settlement.** A differentiable layer adjusts the blended integer logits. It combines integer cross-entropy, integer RPS, listed-bucket Brier and listed-bucket cross-entropy. Each fold chooses weights on a separate earlier period using a fixed validation criterion. The layer uses the archived bounds during fitting. It can return an integer PMF before the next day's market opens.
- **Market.** A shared bucket scorer adds a centered residual to the logarithm of the floored Kalshi probability. It uses the two weather PMFs, probability and shape differences, 1-hour and 3-hour price moves, station embeddings, observed weather, contemporaneous NWP errors and trajectories. A validation-selected penalty shrinks the correction toward zero. Market probabilities come from timestamped pre-close quotes or trades for the complete listed partition.
- **Market+.** The completion head estimates the probability that the rounded observed high equals the official value. It puts that mass on the observed high and distributes the remainder strictly above it using the corrected distribution. The weather-only ablation learns the same event with a weather-based prior and no market inputs. The base weather and Market distributions preserve the benchmark's 2°F measurement slack before integer rounding. This allowance covers differences between sampled ASOS temperature and the official settlement measurement. A rounded observed high can still exceed the official target. Those issues remain in the test scores.

The configured full-network weather history begins March 23, 2021, at the start of the existing hourly feature cache. Earlier CLI and station observations extend to January 2002. Their full-network features were not used in this run. An earlier `calendar.start` in a separate configuration will build those features through the same causal observation pipeline. The market stack begins when previous weather folds have produced out-of-fold forecasts and a settlement layer can be fit on earlier listed dates. All upper-layer inputs from the weather models use walk-forward forecasts.

Weather labels come from NWS CLINYC. The listed settlement layers and the paired evaluation use Kalshi's official underlying value or the contract-listed NWS report available at settlement when the exchange does not provide an exact temperature. The archived exchange winner is checked against that value and the listed bounds. Issuances use Eastern civil time and the weather date uses local standard time. Both occurrences of the fall-back hour retain their own UTC keys. [Kalshi weather settlement rules overview](https://help.kalshi.com/en/articles/13823837-weather-markets)

The new models exclude retrospective NWP runs. Before the operational era, the NWP variables are missing and the weather models train with station observations. Operational IFS availability comes from the archived receipt timestamp or the benchmark's 8-hour publication lag. A forecast uses a single released initialization and leaves missing leads unfilled. Weather station states use the existing 60-minute delay. Market validation is in September 2026 and the shared operational test begins October 1, 2026. Weather predictions extend to target-date midnight, including the winter endpoint. A market comparison requires prices while each contract is open. [IFS single-run benchmark guide](ifs_forecast.md)

## Scoring

Brier and RPS compare the probability distributions on the actual listed buckets. Log loss is settlement cross-entropy. The report weights target dates equally and pairs issues across models before drawing date-level bootstrap samples. Hour-by-hour and weather-regime intervals are exploratory and pointwise. Market integer CRPS depends on the within-bucket allocation. The notebook compares midpoint, uniform and wider-tail allocations using the same posted probabilities.

The direct PMF comparison against the frozen original changes the model objective, training calendar, and retrospective NWP eligibility together. A matched quantile-head control uses the final weather fold's calendar, sampled rows, inputs, graph and clock blend to isolate the forecasting objective and the conversion from quantiles to integer probabilities. The attribution and ablation tables also compare a price-only correction and isolate settlement calibration, market probabilities, price history, GNN embeddings, explicit NWP errors, completion, regularization, and blending. Grouped permutation attribution measures sensitivity on held-out forecasts. The price-quality tables record missing prices, stale quotes, incomplete market coverage and missing station observations. [XGBoost quantile regression example](https://xgboost.readthedocs.io/en/release_2.1.0/python/examples/quantile_regression.html)

## Held-out results

The common sample contains **2,003 hourly forecasts across 77 dates** from October 1 through December 16, 2026. Common coverage extends from 3 p.m. on the prior day through target-date midnight. Of 2,252 complete operational market snapshots, 249 lacked at least one frozen weather component. At least one underlying contract price was older than 60 minutes in 1,449 of the common snapshots. The final weather fold used 1,983 labeled training dates and 5,563 training issues with eligible IFS inputs. The market stack used 579 training dates and 29 validation dates. The issuance checks and training label cutoffs had zero violations in the saved audit.

| Model | Brier | Settlement RPS | Log loss | Integer CRPS (°F) | ECE |
|---|---:|---:|---:|---:|---:|
| Kalshi | 0.3550 | 0.2065 | 0.6398 | 0.5722 | 0.0178 |
| Market-only correction | 0.3521 | 0.2051 | 0.6341 | 0.5696 | 0.0137 |
| Kalshi + PMF blend | 0.3550 | 0.2065 | 0.6398 | 0.5722 | 0.0178 |
| Crazy 8 Market | 0.3610 | 0.2115 | 0.8751 | 0.6373 | 0.0084 |
| Crazy 8 Market+ | 0.4706 | 0.3631 | 2.2655 | 0.8695 | 0.0250 |
| Original Crazy 8 | 0.7125 | 0.5122 | 1.5724 | 1.2694 | 0.0298 |
| Original calibrated XGBoost residual | 0.7949 | 0.5976 | 2.0190 | 1.4474 | 0.0618 |
| Original static GNN | 0.7750 | 0.5810 | 2.0609 | 1.6378 | 0.0623 |
| Matched quantile heads | 0.7936 | 0.6429 | 1.8292 | 1.8147 | 0.0633 |
| XGBoost PMF | 0.9102 | 0.7938 | 2.1736 | 2.3064 | 0.1019 |
| Static GNN PMF | 0.8643 | 0.6941 | 1.9634 | 1.9452 | 0.0763 |
| Crazy 8 PMF | 0.8725 | 0.7011 | 2.0160 | 2.0262 | 0.0810 |
| Crazy 8 Settlement | 0.8405 | 0.6654 | 1.8703 | 1.9543 | 0.0745 |
| Weather-only completion | 0.8246 | 0.6961 | 3.0301 | 1.9378 | 0.0806 |

Kalshi's temperature scores in the main table use the midpoint allocation. Score columns weight dates equally. ECE pools the contract-level forecast bins across issuances.

## Research questions

1. **Does direct PMF prediction close the CRPS–Brier gap?** No. Crazy 8 PMF increased Brier by 0.1600 and CRPS by 0.7567°F relative to the original. Compared with the matched quantile heads, it increased Brier by 0.0788 (95% CI 0.0396 to 0.1174) and CRPS by 0.2115°F (0.1008 to 0.3226). Both standalone PMF components also trailed their frozen controls.
2. **Does settlement-aware training improve calibration and preserve temperature skill?** The settlement layer improved Brier by 0.0320 (95% CI for the reduction 0.0131 to 0.0517) and RPS by 0.0357. ECE fell from 0.0810 to 0.0745. Integer CRPS improved from 2.0262°F to 1.9543°F and MAE from 2.8101°F to 2.7504°F. RMSE rose from 3.7299°F to 3.7659°F, so the temperature error measures were mixed.
3. **Does the afternoon CRPS result depend on Kalshi's midpoint representation?** At 1–4 p.m., original Crazy 8 averaged 0.6060°F CRPS versus 0.4281°F for both midpoint and uniform market allocations and 0.5122°F for wider tails. The original trailed under all three assumptions on this sample. Wider tails narrowed the difference from 0.1779°F to 0.0937°F. The paired interval for the wider-tail difference was 0.0009 to 0.1935°F.
4. **Does weather add statistically significant information beyond market prices?** The price-only correction had the lowest observed Brier. Crazy 8 Market was 0.0089 higher (95% CI −0.0185 to 0.0373). Removing price history from the full model increased Brier by 0.0748 (0.0197 to 0.1266). The separate GNN-embedding, explicit NWP error, and residual-penalty ablation intervals crossed zero. Weather features affected the learned corrections, but the comparisons did not establish incremental held-out skill from those features.
5. **Does Market consistently beat raw Kalshi?** Market's overall Brier difference was +0.0060 (95% CI −0.0203 to 0.0338) and its RPS difference was +0.0051 (−0.0083 to 0.0192). The seven-date block intervals also included zero. Market had lower Brier ECE than raw Kalshi and higher log loss. Across 34 supported hours, Market's point estimate beat raw Kalshi in eight hours. Every hourly Brier interval included zero or favored Kalshi.
6. **Does the completion head resolve the late-day plateau?** No. From 5 p.m. through midnight, Market+ raised completion accuracy from 55.0% to 63.0% relative to Market and increased settlement Brier from 0.0765 to 0.3789. The rounded station high exceeded the official high in 182 of 2,003 forecasts, including 100 of 450 late forecasts. Those 100 issues showed the largest deterioration. Even on the 350 compatible late issues, Market+ increased Brier by 0.1301 (95% CI 0.0633 to 0.1886). Weather-only completion improved late completion Brier from 0.4202 to 0.2806 relative to Settlement. Its late settlement Brier was effectively flat at 0.5322 versus 0.5302.
7. **When did the models add the most skill?** Market's best hourly point estimate was the prior day's 3 p.m. issuance (Brier difference −0.0641, 95% CI −0.1318 to 0.0022 across 45 dates). Its strongest weather-regime point estimates were for cloudy issues (−0.0241 across 46 dates) and cold-front proxies (−0.0214 across 10 dates). Both regime intervals included zero. Before a running high is available, Market+ matches Market. Among supported hours, the original came closest to Kalshi at 10 a.m., and PMF and Settlement at 3 p.m. All three still trailed there. Rapid temperature changes produced the smallest gap for the original, and clear conditions produced the smallest gaps for PMF and Settlement.
8. **Does the learned residual beat the simple blend?** September validation selected a zero weather weight for the simple blend. On this test the blend therefore matched raw Kalshi. Market's Brier and RPS differences against the blend were the same as those against Kalshi, with both intervals spanning zero.

## Architecture recommendation

**Use normalized Kalshi probabilities for settlement forecasting on the available evidence.** The small gain from the price-only correction was uncertain (Brier difference −0.0029, 95% CI −0.0095 to 0.0035). Keep the weather PMFs as parallel research forecasts. Among the new weather-only variants, Settlement improved the plain PMF's calibration and proper scores, while the original Crazy 8 remained the stronger weather-only benchmark. The constant-weight PMF also reduced Brier by 0.0234 versus the eight-hour PMF blend.

For further completion research, model the sampled running maximum as an imperfect measurement of the official maximum and validate the resulting settlement distribution jointly with the completion probability. The inferred completion event was more predictable than the full settlement distribution delivered by the hard completion head. A later, untouched test period would be needed to establish whether a revised head or a weather-informed correction improves on raw Kalshi.
