# KNYC ordinal bucket valuation

**Retain the fundamental models.** The validation-selected threshold head worsened held-out CRPS and bucket Brier for both weather backbones. The clock-dependent residual blend reduced bucket Brier by about 1% on each backbone with similar or slightly better CRPS. Validation did not select that blend. A new chronological window would be needed to confirm the result before shadow deployment.

## Test results

The independent comparison used 8,744 matched issues across 379 climate dates from December 1, 2025 through December 16, 2026. Scores average issues within each date and then average dates. Bucket Brier is the sum of squared errors across the listed contracts. Lower scores are better.

| Configuration | CRPS (°F) | Bucket Brier | Bucket Brier change and 95% paired interval |
| --- | ---: | ---: | ---: |
| LightGBM HRRR High Hurdle | 0.8455 | 0.5352 | |
| LightGBM with validation-selected V2 head and isotonic projection | 0.9063 | 0.5502 | +0.0150 [−0.0110, +0.0449] |
| LightGBM with exploratory V4 residual and V5 clock blend | 0.8417 | 0.5299 | −0.0054 [−0.0097, −0.0015] |
| XGBoost HRRR High Hurdle | 0.8514 | 0.5334 | |
| XGBoost with validation-selected V2 head and isotonic projection | 0.8784 | 0.5372 | +0.0038 [−0.0210, +0.0306] |
| XGBoost with exploratory V4 residual and V5 clock blend | 0.8455 | 0.5284 | −0.0050 [−0.0080, −0.0022] |

The 0%, 0.5%, 1% and 2% CRPS limits all selected the same unconstrained LightGBM threshold classifier followed by isotonic projection for both backbones. It improved validation Brier by 0.0438 and 0.0586, respectively. The test results reversed both gains. Bootstrap intervals use 800 resamples of contiguous seven-date blocks.

For the constrained LightGBM head, projection and refinement improved Brier by 0.0033 with a 0.0397°F CRPS increase. Applying the soft settlement operator changed both scores by less than 0.001. Subsequent global temperature scaling brought the net bucket Brier gain to 0.0121 with a 0.0220°F CRPS increase, outside the 2% tolerance. The clock-dependent residual blend was the smaller correction and produced the more favorable exploratory trade-off.

The fitted clock blends gave the residual curve 27% and 16% weight in the evening for LightGBM and XGBoost, respectively, versus 2% and 1% in the afternoon. On the market-matched test cohort, evening bucket Brier fell by 0.0160 and 0.0110. The afternoon changes were each under 0.001. These are retrospective slice estimates.

## Market comparison

On the 7,593 common issues with complete market prices, Kalshi's bucket Brier was 0.3304. The market-conditioned threshold heads scored 0.3701 on LightGBM and 0.3660 on XGBoost. Direct fundamental–market blends scored 0.3368 and 0.3372. Market CRPS was 0.6748°F with uniform interior buckets and geometric tails. A smoothed historical climate allocation within the same buckets produced 2.1074°F with identical bucket Brier. The market comparison supports the bucket-score conclusion more directly than a comparison of reconstructed temperature distributions.

The archived candles supplied 38,694 indicative quote sides for the selected LightGBM configuration. Under the modeled fees and slippage, 14,785 had positive net edge and 2,194 remained positive after calibration and boundary uncertainty. Historical standing depth and confirmed fills are unavailable, so realized PnL, return on capital and drawdown are unestimated.

The threshold-relative features produced the largest LightGBM ablation effect, increasing held-out bucket Brier by 0.0268 when removed. Removing running-high features or the HRRR–NBM group increased Brier by 0.0043 and 0.0036. Removing the explicit rounding features changed overall Brier by less than 0.0001. In the December 4, 2025 ambiguity case, the soft settlement step moved one V1 bucket probability by 10.4 percentage points. The remaining gap to Kalshi is consistent with missing inputs or differences in how market participants use them. Which additional observations or forecasts explain the gap remains unresolved.

## Reproduce the study

From the repository root, run with the project's forecast dependencies plus PyTorch and a Jupyter kernel.

```powershell
python -m chronokalshi.ordinal_valuation.experiment
```

Open [the Plotly notebook](../ordinal_bucket_valuation_engine.ipynb). The completed run is recorded in [the local pointer](../data/forecast/ordinal_bucket_valuation/latest.json). The run directory holds fitted heads, calibrators and blend weights, issue-level PMFs and raw survival curves, matched score tables, ablations, attribution, and sensitivity results. The backbone cache stores the expanding-window forecasts separately so the ordinal experiments can reuse them. Both sets of artifacts are local to the ignored `data` tree.

The five expanding folds start after 180 eligible climate dates. Each uses separate prior dates for the backbone's PIT calibration. The ordinal head trains on September 10, 2024 through May 8, 2025. Calibration uses May 10 through August 17, 2025, and configuration selection uses August 19 through November 29, 2025. Forecasts for a climate date stay together, and labels must have arrived before each fit cutoff. The final test uses the existing HRRR holdout predictions.

The archived HRRR publication estimate and provider observation latency policy define the replay information set. The ordinal head also uses archived NBM modification timestamps. Historical Trio Static GNN, Crazy 8 and Crazy 8 High depend on simulated IFS availability, so they appear only in the matched retrospective comparison. The primary run uses CLINYC values and the fixed standard-time observation window. The intraday peak-timing slices use the recorded station maximum as a retrospective proxy for the official peak time.
