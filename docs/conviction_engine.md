# Kalshi Conviction Engine

The Conviction Engine researches New York City daily-high temperature markets using the normalized Kalshi, weather-station, and NWP lake. The repository's existing forecasting models and notebooks remain available independently. The engine uses the underlying archives directly and runs entirely in historical replay.

## Run the research

Install the `conviction` optional dependencies if your environment lacks XGBoost, PyTorch or scikit-learn. Run the commands from the repository root with the project's Python environment active.

```powershell
python -m pip install -e ".[conviction]"
python -m chronokalshi.conviction.run build
python -m chronokalshi.conviction.run run
python scripts/build_conviction_notebook.py --execute
python -m unittest discover -s tests -p test_conviction.py
```

Open [Kalshi Conviction Engine: Baselines and Architecture Evaluation](../17_kalshi_conviction_engine.ipynb). The executed notebook is written under `data/conviction/holdout`, next to the models, feature lists, parameters, package versions, source fingerprints, seeds, and Parquet results. A fresh checkout can execute the report after building and running against a local lake. Use `--config`, `--data`, `--dataset`, and `--out` for alternative experiments.

The holdout trains on dates before April 15, 2026, calibrates the joint residual bank over the subsequent validation dates, and evaluates August 1 through December 17, 2026. The split manifest gives the actual dates. Settlement timestamps that cross into the next split cause a purge. The optional expanding-window command refits both forecasting models and the scenario bank for each chronological fold.

```powershell
python -m chronokalshi.conviction.run walk-forward --fold-days 30 --out data/conviction/walk-forward
```

## Data inventory and acquisition

The engine reads contract terms, archived quotes, and trades from the existing lake. The market audit checks strike continuity, mutually exclusive integer Fahrenheit buckets, official YES and NO results, official cash value, and the rule-source high. The relevant source varies by contract between NWS CLINYC and The Weather Company. Voided, inconsistent, unresolved and historically incomplete bucket sets are excluded. The cash ledger settles against each event's verified winning ticker and releases cash on its historical settlement timestamp. Scheduled expiry is an input when present. Realized resolution times and payouts are labels or execution events. [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data), [archived candlesticks](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks), [KXHIGHNY example rules](https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-26dec25).

| Source | Available input | Execution or research limitation |
| --- | --- | --- |
| Kalshi market metadata | Tickers, event IDs, window timestamps, strikes, terms, official outcomes | Availability varies by contract date. Final bid, ask and last price fields do not enter the historical feature set |
| Kalshi one-minute candles | YES bid/ask closes and OHLC, trade-price OHLC, volume and open interest | NO quotes are complements of the opposite YES quote. Candle endpoints contain no depth or queue information |
| Kalshi timestamped trades | YES and NO prices, size, taker side where recorded | Signed executed flow is a proxy. It cannot establish standing order imbalance |
| IEM native ASOS and METAR/SPECI | Central Park and eight nearby station feeds, temperatures, winds, pressure, humidity, precipitation, METAR cloud layers | Sparse station-months and missing publication receipts. NOAA native minute recovery supplements selected stations |
| NOAA GHCN-Daily and NWS CLI | Historical Central Park highs, climatology, and rule-source verification | Climatology uses previous years. CLI revisions after resolution never become features or replace official payouts |
| ECMWF IFS HRES single runs | KNYC archive starts March 14, 2024. The primary replay admits runs initialized from April 2, 2026 | Earlier initialized runs are cataloged as retrospective. The primary replay uses estimated release times and excludes stitched products |
| ECMWF AIFS, HRRR, GFS and RRFS single runs | Central Park point forecasts, archived initialization and native leads, surface variables where present | Acquisition is sampled by cycle. RRFS begins in late 2026. Missing cycles remain missing |
| NOAA native HRRR and GEFS | Independent historical initialized runs, including sparse pre-2026 coverage | Leads and variables are limited to acquired products. GEFS weather features summarize the acquired members |

The market loader aligns completed candles with a 15-second delay and trades with a five-second delay. For station observations it uses the later of the recorded receipt and the configured publication delay. Single runs are selected after their archived availability or a model-specific release lag. The primary replay uses April 2, 2026 as the start of estimated IFS availability. The local archive includes initialized IFS hindcasts from March 14, 2024, with no historical release timestamp. See the coverage report for the archive counts and the narrower replay coverage. [Conviction Engine data coverage](conviction_data_coverage.md) · [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)

The existing downloader supports AIFS and HRRR as optional single-run sources. In the workspace we acquired Central Park AIFS at 00 UTC daily, GFS and HRRR at 00 UTC every second day from April 2, 2026, and RRFS at 00 UTC daily from September 29, 2026. An alternate AIFS cycle recovered an unavailable June 11 run. Provider errors for individual HRRR and RRFS runs are recorded in the existing ingestion journal. Supply the same weather fields to reproduce the scope of these requests.

```powershell
$convictionFields = "temperature_2m", "dew_point_2m", "relative_humidity_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m", "wind_direction_10m", "surface_pressure", "precipitation"
python -m chronokalshi nwp single --models aifs --stations KNYC --start 2026-04-02 --end 2026-12-18 --cycles 0 --fields $convictionFields
python -m chronokalshi nwp single --models aifs --stations KNYC --start 2026-06-11 --end 2026-06-12 --cycles 12 --fields $convictionFields
python -m chronokalshi nwp single --models gfs hrrr --stations KNYC --start 2026-04-02 --end 2026-12-18 --cycles 0 --stride 2 --fields $convictionFields
python -m chronokalshi nwp single --models rrfs --stations KNYC --start 2026-09-29 --end 2026-12-18 --cycles 0 --fields $convictionFields
python -m chronokalshi.conviction.run refresh-weather --weather-after 2026-04-02
```

[The historical lake audit](data_availability.md) covers sources beyond this study. [Conviction Engine data coverage](conviction_data_coverage.md) records the measured sample and missingness. The new dataset writes `settlement_audit.parquet`, `settlement_anomalies.parquet`, `events.parquet`, and `coverage.parquet`. The latter tracks measured coverage by date, source, and variable. Daily files keep market features, weather features, delayed execution and targets on separate clocks and keys. Native rows remain in their existing partitions. Missing numerical data is stored as nulls. The neural loader supplies explicit observed-value masks, and the dataset exposes source coverage and quote confirmation.

## Models, allocation, and evaluation

| Component | Implementation |
| --- | --- |
| Market models | Consensus, persistence, logistic calibration, settlement XGBoost with Kalshi log-odds as the base margin, and market-only and weather-assisted XGBoost markout heads |
| GRU | Shared across buckets, with pooled market state and masked history, conditional settlement probabilities, price changes, quantiles, realized-volatility and volume heads |
| Station graph interface | Optional masked adjacency aggregation and recurrent station encoder, reusable with the GRU heads |
| Conditional scenario generator | Joint residual resampling from nearby validation timestamps using hour and market uncertainty. Each draw carries the same residual block across weather, prices, liquidity, volatility, and horizons. Terminal scenarios pick exactly one valid bucket |
| Allocator | Bounded integer search over signed YES/NO positions and paired moves. Supports per-ticker limits, portfolio-level gross and maximum-loss limits, cash, transaction costs, and no-trade |
| Historical replay | Settlement, fixed-horizon commitments, and stochastic MPC. The latter compares a small policy set over 256 scenarios by default and submits only the first simulated action |
| Evaluation | Paired comparisons, calibration, interval coverage, joint energy score, intraday modeled NAV, cash and PnL attribution, execution sensitivity, and settlement-date bootstrap intervals |

The optimizer carries one signed inventory per ticker. Negative inventory represents paid-up NO contracts. A direction reversal closes inventory before opening the other side. Worst-case loss uses the joint payoff over mutually exclusive outcomes. The exchange fee formula uses a configurable rate and cent rounding per leg. The bid/ask profile uses minute-end quote proxies, explicit latency and adverse slippage. The liquidity and stress profiles also limit fills by a configured fraction of preceding printed volume. The fallback profile applies a conservative spread when only a recent mark is available. Frictionless fills are a theoretical benchmark. [Kalshi fee schedule](https://kalshi.com/fee-schedule).

The MPC uses observed checkpoint prices to decide whether a simulated policy would reduce positions. Terminal outcomes affect the value of those choices after the decision. Positions remaining after the evaluation window receive a discounted terminal continuation value. The optimizer recalculates the immediate action when the next historical observation becomes available. It evaluates a shortlist comprising the settlement allocation, reductions, and promising single-bucket and paired markout moves. The current implementation uses event-level allocations with shared account cash and aggregates risk conservatively across unresolved events.

## Initial holdout results

The completed replay evaluated 139 settlement dates. Settlement forecast comparisons used 9,117 complete price vectors from 135 of those dates. The central-weather residual model scored 0.4346 CRPS against 0.4387 for market consensus. Its paired log-loss difference was −0.0217 with a 95% day-bootstrap interval of [−0.0291, −0.0131]. Its paired Brier interval included zero. The GRU scored 0.5685 CRPS, and no learned markout model beat persistence on MAE at any of the six horizons.

| Strategy | Filled orders | Trading days | Contracts traded | Bid/ask net PnL | 95% interval for mean net PnL per date |
| --- | ---: | ---: | ---: | ---: | ---: |
| No trade | 0 | 0 | 0 | $0.00 | [$0.00, $0.00] |
| Static market consensus | 126 | 47 | 328 | $2.91 | [−$0.10, $0.22] |
| Static fundamental residual | 7 | 2 | 27 | $2.91 | [−$0.01, $0.07] |
| Static GRU | 573 | 120 | 3,000 | −$105.89 | [−$1.90, $0.52] |
| Fixed-horizon GRU | 131 | 127 | 823 | −$7.87 | [−$0.45, $0.35] |
| Stochastic MPC GRU | 2,196 | 119 | 10,011 | −$411.21 | [−$4.11, −$1.87] |

One portfolio order can fill several contract legs. Trading days count settlement dates with at least one filled order. Contract counts include buys and sells and exclude settlement.

The fundamental residual strategy traded on two dates. With GRU inputs held fixed, MPC returned $2.90 less per date than fixed horizons, with a paired interval of [−$4.02, −$1.75]. MPC incurred $384.95 in modeled costs in the bid/ask replay. The 80% joint price intervals covered 73.1% of observed components across 760 held-out scenario checks. The executed notebook contains the full strategy, execution, conviction, and calibration tables.

## Limitations and next experiments

### Run the follow-up research

The follow-up uses the saved dataset and the same portfolio configuration. It
trains and tunes on earlier settlement dates for each expanding fold. The study
fits temperature scaling and weather shrinkage, compares Central Park and
available rule-matched weather, labels delayed one-contract opportunities,
matches event timestamps to quiet controls, and compares fixed, selective,
bounded-rebalance, and scenario policies. Every policy records dates with zero
trading. The saved initial holdout notebook and tables remain the historical
baseline for these diagnostics.

```powershell
python -m chronokalshi.conviction.run research --out data/conviction/research --fold-days 46
```

The main outputs are `forecast_summary.parquet`, `forecast_intervals.parquet`,
`financial_summary.parquet`, `trade_intervals.parquet`, `executable_intervals.parquet`,
`event_intervals.parquet`, `scenario_intervals.parquet`, `audit.parquet`, and
`equity.html`. Per-date scores, all evaluated opportunities, submitted actions,
fills, and positions support independent checks. The intervals use settlement
dates, with a circular contiguous-date block sensitivity and a leave-best-date-out
estimate. Marked drawdown and a quote-based liquidation proxy are both reported.
The liquidation proxy values quantity beyond modeled quote capacity at zero.

Each simple policy uses the same decision dates, shares the base signal when
comparing holding and exit policies, and checks pre-close exit eligibility
using the slower execution clock. In the default configuration the base
decision cadence is ten minutes, and the delayed fill proxy adds five minutes
with the same decision timestamps. A failed one-attempt fixed exit carries to
official settlement. The asset-price persistence benchmark assumes the current
price and spread persist, and quote eligibility is estimated separately from
returns. Bid/ask, volume-limited, stress, and delayed profiles are simulated.
Printed volume and quote age are execution proxies. They cannot validate order
fill probabilities, depth, or queue position. The scenario comparison uses the
archive’s five-minute grid with hourly entry checks and holds the execution mode
constant while comparing donor construction, calibration, and commitment.

Optional `--settlement-observations` accepts a Parquet file with string
`day`, `provider`, and `source` fields, timestamp-with-timezone `observed_at` and
`available_at` fields, and numeric `temp_f`. Supply records keyed to the
settlement day defined by the source rules and include revisions in availability
order. The default uses a separately labeled Central Park proxy. Provider-aligned
models fall back to calibrated consensus when that provider lacks a rule-matched
feed or sufficient training dates. IFS and AIFS comparisons also report common
coverage separately. Forecast delay sensitivity uses the same decisions and
labels with lagged weather inputs. Source-specific common coverage uses the
intersection of the recorded and delayed weather views. The archived contract
rules identify the provider, and the timestamped source file supplies the
availability history for its observations.

To freeze a fit, pass `--final-start YYYY-MM-DD --final-end YYYY-MM-DD` to
`research`, with both dates later than the configured development end and
December 17, 2026. Once resolved dates are available in a dataset built with
the same alignment settings, score them with the frozen fit and the original
code:

```powershell
python -m chronokalshi.conviction.run research-final --frozen data/conviction/research --out data/conviction/research_final
```

Both commands require new output directories. The final command checks the code
and bundle fingerprints, loads only the reserved date window, and records a
single evaluation against that bundle. A run that fails after claiming the
holdout should be investigated using its recorded status and output; preserve
the original artifact and keep dates exposed during a failed run out of
subsequent model selection.

- Compare station and NWP publication-delay assumptions against an independently timestamped operational feed. The primary test uses estimated delays where receipts are missing and selects against a complete bucket price vector for forecast scoring and strategy entries.
- Test the rule-source change, local calendar versus climate-day cutoff, NWP coverage transitions, and liquidity strata separately. The replay starts on the local settlement-date midnight and retains earlier market records for as-of prices. The current climatology and temperature trajectories use a local calendar day. Tail temperatures in the CRPS use finite representatives.
- Validate quote persistence and accessible liquidity against an authorized historical order-book data source. Exact fills, queue position, official historical fee overrides, and market impact cannot be recovered from candles and trades alone.
- A station-graph comparison would require repeatable incremental skill from a simpler nearby-station ablation on matched dates first. The lake retains native forecast trajectories for the station network.
- Measure the sensitivity of scenarios to missing donors and sparse long horizons. The generator imputes missing price residual components to zero and can produce independent YES price marks whose sum differs from one. Its categorical terminal scenarios remain mutually exclusive.
- Compare the forecast probability of a positive one-contract YES markout under estimated round-trip costs against fill-aware realized outcomes. The forecast quantity is derived from the quantile CDF and has separate calibration from strategy PnL.
- Isolate dynamic exits from rebalancing with additional policy controls before considering scenario trees or learned stopping. The fixed-horizon and MPC comparison changes both. The conviction report groups first filled orders by event and attributes the full event portfolio outcome to that group.
