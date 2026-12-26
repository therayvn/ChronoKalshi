# MIOE final research report

The final chronological period covers **139 settlement dates** from **2026-08-01** through **2026-12-17**. The replay did not establish a statistically defensible positive net edge that also survived the conservative and one-lot quote checks. A small edge remains possible within the intervals.

Validation selected **market** for settlement valuation and **no learned transition component** for the frozen MIOE-3 policy. The candidate dynamic policy was evaluated separately. The block bootstrap uses complete settlement dates and includes days with zero trades.
The neural residual model remained below its training-date threshold.

| Strategy | Gross PnL | Net PnL | Active dates | 95% interval per date |
| --- | ---: | ---: | ---: | ---: |
| No trade | $0.00 | $0.00 | 0 | [$0.00, $0.00] |
| MIOE-0 | −$6.79 | −$4.03 | 27 | [−$0.05, −$0.01] |
| MIOE-0 independent | $0.00 | $0.00 | 0 | [$0.00, $0.00] |
| MIOE-0 joint | $0.00 | $0.00 | 0 | [$0.00, $0.00] |
| MIOE-1 | −$12.57 | −$58.80 | 129 | [−$0.60, −$0.26] |
| MIOE-2 | $22.27 | $5.53 | 75 | [−$0.26, $0.31] |
| MIOE-3 | −$6.81 | −$5.64 | 20 | [−$0.07, −$0.02] |
| MIOE-3 candidate | $20.72 | −$7.31 | 125 | [−$0.35, $0.24] |
| Crazy 8 minus Kalshi | −$3.57 | −$17.21 | 131 | [−$0.21, −$0.04] |
| Static liquidity provision | −$0.29 | −$0.30 | 1 | [−$0.01, $0.00] |
| Matched random | $22.25 | −$34.62 | 129 | [−$0.42, −$0.08] |

## Research questions

1. **Can positive EV be extracted with market settlement probabilities?** MIOE-0 returned −$4.03 across 27 active dates with a 95% interval of [−$0.05, −$0.01] per test date. The raw pre-normalization screen found 0 positive synchronized basket observations across the quote tape at the replay cadence. Hypothetical atomic fills produced $0.00. Historical simultaneous depth was unavailable.
2. **Do market dynamics add economic value?** MIOE-1 returned −$58.80 across 129 active dates with a 95% interval of [−$0.60, −$0.26] per test date. The paired comparison with MIOE-0 independent was −$58.80 total, with a paired 95% interval of [−$0.60, −$0.26] per date. The comparison with its matched random control was −$24.18 total, with a paired 95% interval of [−$0.40, $0.06] per date. The all-feature mark model beat persistence on date-averaged MAE at zero evaluated horizons.
3. **Does Crazy 8 add information beyond market prices?** Adding Crazy 8 to market transition features changed simulated net PnL by $11.74 total, with a paired 95% interval of [−$0.16, $0.36] per date. The settlement calibration feature comparison returned $5.46 total, with a paired 95% interval of [−$0.15, $0.25] per date. Forecast coverage varies by date and issue time. The direct Crazy 8 benchmark also carries a settlement-provider mismatch on Weather Company contracts.
4. **Is market miscalibration systematic?** MIOE-2 returned $5.53 across 75 active dates with a 95% interval of [−$0.26, $0.31] per test date. The market and regularized logit recorded mean date-weighted Brier scores of 0.3188 and 0.3139. The conservative replay returned −$0.67. These results leave economically useful conditional miscalibration unresolved.
5. **Which holding periods had the strongest risk-adjusted returns?** The fixed-horizon market fair-value controls stayed in cash. Among MIOE-1's selected orders, the 15-minute group had the highest date-level Sharpe (-1.62). The horizons were selected by the strategy, so this comparison is descriptive.
6. **How much gross alpha survives costs?** The frozen MIOE-3 policy earned −$6.81 gross with −$1.16 in net modeled trading costs. Gross PnL uses the replay reference mark before spread, slippage, impact and fees. The quote one-lot and conservative profiles returned $0.00 and $0.00. MIOE-2 retained 24.8% of its positive gross PnL under the base execution profile.
7. **Does joint construction outperform independent selection?** The paired result was $0.00 total, with a paired 95% interval of [$0.00, $0.00] per date. Both controls stayed in cash, so the comparison cannot estimate a trading advantage.
8. **When does the model exit early?** The candidate compares liquidation proceeds with the current continuation distribution and aggregate portfolio risk. It recorded 44 modeled reduction fills. Compared with fixed exit commitments, the dynamic version returned $29.56 total, with a paired 95% interval of [−$0.05, $0.50] per date.
9. **When is no trade optimal?** A new order needs enough expected net value to clear the risk and minimum-edge threshold and comply with cash, position, and quote constraints. The frozen MIOE-3 policy deployed zero capital on 119 test dates.
10. **Which sources of alpha are robust?** No source established robust economically executable net alpha in this replay. The full candidate's passive fill rate in the scenario replay was 3.8%. The ablation intervals preserve interaction effects and use the same test dates.

## Evidence limits

Aggressive fills replay archived minute quote endpoints with modeled capacity, fees, latency and slippage. The passive profiles require correctly sided prints past the limit and apply queue and participation scenarios. Actual queue position, displayed depth, and counterfactual fill or impact observations are absent. Intraday weather observations retain source receipt times or modeled release delays. The retrospective test period was held out for MIOE fitting and selection. Some dates also appeared in earlier repository studies.

The saved conviction-engine and stochastic MPC comparisons use their original execution settings on overlapping dates.

| Legacy strategy | Dates | Net PnL |
| --- | ---: | ---: |
| Existing conviction engine | 139 | −$105.89 |
| Existing stochastic MPC | 139 | −$411.20 |

[Reproduction and methods](mioe.md)
