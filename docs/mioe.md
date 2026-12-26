# Market-Implied Opportunity Engine

MIOE researches trade selection, execution, allocation, and exit timing for NYC daily-high temperature contracts. The default settlement distribution comes from archived market prices. The package shares the conviction project's audited market data, station and NWP adapters, fee primitive, and portfolio accounting functions. Its models, strategies, and replay run independently.

## Reproduce the study

Run from the repository root with the project Python environment active.

```powershell
python -m pip install -e ".[mioe]"
python -m chronokalshi.mioe.run build
python -m chronokalshi.mioe.run audit
python -m chronokalshi.mioe.run run
python -m chronokalshi.mioe.report
python scripts/build_mioe_notebooks.py --execute
python -m unittest discover -s tests -p test_mioe.py -v
```

The build reads the existing `data/conviction/dataset` partitions. If that shared dataset is absent, run `python -m chronokalshi.conviction.run build` after preparing the local lake. Use `--data`, `--shared-dataset`, `--dataset`, or `--out` to point at a different lake or research directory. `--smoke-days 2` runs a short validation and test replay in a separate output directory. The smoke artifacts are suitable for software checks. [Shared data preparation](conviction_engine.md)

The source notebooks use Plotly. Set `MIOE_STUDY` and `MIOE_DATASET` to load alternate local artifacts.

- [Market Efficiency and Opportunity Analysis](../18_mioe_market_efficiency.ipynb)
- [MIOE Model Comparison](../19_mioe_model_comparison.ipynb)
- [Expected Value Surface and Trade Analysis](../20_mioe_expected_value_surface.ipynb)
- [Sources of Alpha](../21_mioe_sources_of_alpha.ipynb)

## Data and execution evidence

The settlement audit validates a complete integer partition with open tails and one official winning ticker. The daily panel records the raw quote sides, trade prices, quote age, price coverage, inferred probability evidence, coherent probabilities, and fresh quote sides. The projection uses bid/ask intervals when they are jointly feasible and weights trade marks and missing buckets more weakly. Cross-contract screens use the raw sides and matching quote timestamps before the projection.

The modeling panel follows the existing five-minute grid. The initial study samples hourly decisions with exact-clock order arrivals and fixed exits between decisions. Timestamped trades and one-minute quote candles supply the execution tape and forward labels. The raw-update timeline can also project each audited partition at every candle or trade update on selected dates.

The local audit accepted 894 dates and 257,341 five-minute distributions, based on 4,263,132 archived candle rows and 4,119,621 trade rows before per-ticker replay filtering. The accepted calendar contains 768 NWS CLINYC dates and 126 Weather Company dates. In the final-period panel, 81,595 of 240,264 bucket rows had a fresh two-sided quote, and 82,151 had a comparable one-minute forward mark. The frozen original Crazy 8 supplied 238,536 rows. The direct-PMF artifact supplied 133,128 rows.

```powershell
python -m chronokalshi.mioe.run timeline --day 2026-10-20
```

The optional `--official-floor` Parquet supplies verified temperature lower bounds from the contract's own settlement provider. Its fields are `day`, `provider`, `observed_at`, `available_at`, and `lower_bound_f`. Each bound enters only after publication. Routine Central Park and surrounding station readings enter as contextual features. The local archive has no verified intraday official lower-bound feed for both settlement providers. `inventory.parquet` and `source_coverage.parquet` describe the observed fields and upstream coverage.

The saved standalone XGBoost and GNN PMFs are gated on their original operational test schedule and archived IFS release clock. The frozen Crazy 8 blend pairs the same issuance and preserves its original Eastern-time weights. The direct Crazy 8 artifact supplies additional out-of-sample context from October 2026. The model forecast targets the Central Park climate-day high. Weather Company settlement dates therefore have a distinct rule-source relationship. The archived forecasts remain frozen. [Crazy 8 forecast provenance](crazy8_probability.md) [Station and NWP replay timing](conviction_data_coverage.md)

| Execution evidence | Interpretation |
| --- | --- |
| One-lot quote replay | Aggressive orders use recorded minute endpoints after latency, with at most one modeled contract per leg. Top-of-book size is unknown. |
| Base, conservative, optimistic | Quote, volume-capacity, latency, spread, slippage, price impact, and queue assumptions. Printed transaction volume is a proxy for accessible liquidity. |
| Passive | Post-only limits require a correctly sided trade strictly beyond the limit. Queue participation and hit chance determine fills and partial quantities. |
| Atomic basket | Equal quantities on all legs, requiring the same archived candle clock and a positive all-outcomes floor after modeled costs. Simultaneity and available size are assumptions. |
| Theoretical mark | Aggressive entry and exit at the archived mark, with zero trading costs. |

Fee rates and cent rounding are explicit in the replay. The default applies the published general taker rate and zero maker fees. Series-specific historical overrides, fill rounding rebates, and account tier benefits are unavailable in the local archive. Configurable maker rates, higher taker rates, capacity, queue participation, latency, and impact cover the sensitivity analysis. [Kalshi published fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf#page=2) [Kalshi historical candlesticks](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)

## Research design

| Model | Implementation |
| --- | --- |
| MIOE-0 | Coherent market fair value, synchronized YES and NO basket screens, paid-up YES and NO positions, passive liquidity, and independent versus joint portfolio comparisons. |
| MIOE-1 | XGBoost predicts market marks, quote availability, spread, and printed volume at 1, 5, 15, 30, 60, 120, and 240 minutes. A chronological residual bank supplies quantiles and joint bucket draws. Settlement valuation remains market-implied. |
| MIOE-2 | A shared-bucket regularized conditional logit adds residuals to the log market prior, with a spline GAM, LightGBM grouped residual loss, and sample-gated neural variant. The fundamentals-only control starts from a uniform partition. |
| MIOE-3 | Scenario net PnL over entry, reduction, exit, joint positions, and no action. It supports fixed horizons, dynamic reviews, and an optional receding-horizon checkpoint policy that tests simulated liquidation against continuation. |

Orders are checked against available portfolio cash at execution. The allocator enforces gross and per-contract position limits, worst-case loss, fees, and the account's live inventory. Joint search considers paired moves and structural baskets. The complete settlement payoff determines portfolio risk, including the correlation of mutually exclusive buckets. The allocator can keep an existing position or choose zero new exposure. A failed fixed exit can carry the position to the official payout.

Prior dates must finish settlement before the next fold's first decision. Complete settlement dates are embargoed at boundaries. The validation folds expand chronologically, and the final period uses frozen component selection. The resolver gives settlement-date circular block intervals and Holm-adjusted p-values. Forecast scores are diagnostics. The bucket-center CRPS assumes point masses at bucket representatives, including the open tails.

MIOE-1 forecasts quote availability and conditions needed for a target-price exit. The passive fill probability and price impact are scenario estimates because the archive contains no order outcomes for counterfactual trades. MIOE-3 searches a finite portfolio-action grid. The optional MPC compares continuation and liquidation at a modeled pre-close checkpoint and reoptimizes when observed information advances. A chosen horizon shorter than the review cadence books a fixed exit attempt. The implementation draws official settlement outcomes from the current distribution independently of the transition residual blocks. Each block preserves cross-contract residuals for its horizon.

Baseline selection includes no trade, standalone market fair value, Crazy 8 minus Kalshi, a fixed edge threshold, static liquidity, momentum, mean reversion, fixed horizons, and settlement holds. The randomized control matches MIOE-1's submitted side, size, price neighborhood, and holding horizon where eligible. Identical dates, cash and limits apply within the common replay. Later fills and available cash can make realized randomized turnover differ. The saved legacy conviction engine and stochastic MPC results retain their original policies and execution assumptions, with overlap restricted to the evaluated dates.

## Outputs

The default study directory is `data/mioe/study`. `folds.parquet` and `selection.json` record the sample and selected components. The `validation` and `test` directories contain the daily PnL, orders, fills, intraday equity, position payoff diagrams, forecast scores, economic comparisons, and EV calibration tables. `test/surfaces` records size, price, horizon, fill, risk, and net EV for the full dynamic candidate at sampled times. Executed notebook copies go to `data/mioe/study/notebooks`. [Final research report](mioe_research_report.md)
