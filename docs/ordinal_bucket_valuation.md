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

## Direct training with a joint objective

The follow-up fits a new weather-to-temperature backbone from scratch. The output mixes three continuous temperature components and an optional point-mass component on the inferred ASOS cells. The model produces a single integer settlement PMF that can be aggregated over any exhaustive ladder. The listed contract boundaries determine how bucket Brier is calculated during training. The input pipeline reads weather features and listing metadata without reading market prices.

The CRPS-only, bucket-Brier-only and four joint objectives use the same architecture, training issues, and three random seeds. Each loss is normalized by the corresponding score of a deterministic weather anchor on its training fold. Validation selects a joint weight that improves Brier with at most a 1% CRPS increase against the direct CRPS-only control. Every configuration is then refit using labels available before the same test period used in the ordinal study.

```powershell
python -m chronokalshi.ordinal_valuation.joint_study
```

The [local run pointer](../data/forecast/ordinal_joint_backbone/latest.json) locates fitted ensembles, saved validation and test PMFs, the validation decision, and the Plotly objective frontier. The test comparison includes the incumbent HRRR LightGBM and XGBoost models on the exact same issues and reports paired seven-date-block confidence intervals.

### Joint-backbone results

The 20% bucket-Brier weight and 80% CRPS weight minimized validation Brier while satisfying all four CRPS tolerances. On validation, its bucket Brier was 0.5489 versus 0.5589 for the direct CRPS-only control. Its CRPS was 0.6423°F versus 0.6674°F. Both weights refer to loss terms after training-fold normalization.

| Model | Test CRPS (°F) | Test bucket Brier |
| --- | ---: | ---: |
| Direct CRPS-only control | 1.0710 | 0.5953 |
| Direct bucket-Brier-only control | 1.0443 | 0.6017 |
| Validation-selected joint backbone | 1.0673 | 0.6007 |
| Incumbent HRRR LightGBM | 0.8455 | 0.5352 |
| Incumbent HRRR XGBoost | 0.8514 | 0.5334 |

The paired test Brier change for the selected joint backbone versus the direct CRPS-only control was +0.0054, with a 95% interval from −0.0028 to +0.0129. Its CRPS change was −0.0037°F, with an interval from −0.0228 to +0.0140°F. This experiment found no reliable improvement from adding the bucket objective. Both incumbent models also outscored the new architecture on the 8,744 matched issues across 379 climate dates. Retain the incumbents. The comparison within the direct architecture isolates the training objective. Performance differences against the incumbent trees also reflect architecture and training-pipeline differences.

### Joint training inside the incumbent hurdle

This follow-up trains the occurrence stage of the existing HRRR LightGBM and XGBoost hurdle models. The native conditional quantile forecasts, integer settlement mapping, and weather columns are shared with the incumbent. The experiment tests additional trees on the incumbent occurrence score and a separately fitted occurrence booster. Both use the original model's weather features. Historical contract boundaries enter the Brier loss.

A hurdle forecast is a mixture of two conditional distributions. Its CRPS and bucket Brier are quadratic in the mixing probability, so the trees receive the exact gradient of each score with respect to the occurrence logit. A positive Gauss–Newton approximation supplies curvature. Expanding folds provide the conditional distributions and margins for the fit. PIT calibration and configuration selection use separate, later periods. The test retains the production quantile checkpoint and its calibration window. The unchanged test control is verified against the original saved probabilities.

```powershell
python -m chronokalshi.ordinal_valuation.hurdle_joint_study
```

The [local run pointer](../data/forecast/ordinal_hurdle_joint/latest.json) locates the scored objective frontier, paired confidence intervals, model checkpoints, and held-out issue forecasts. The separate component cache records the fit cutoff for each out-of-fold prediction.

The occurrence fit used 6,731 listed issues before validation and 7,721 before the final PIT window. The test reused the prior 8,744 matched issues on 379 climate dates. Both engines selected a replacement occurrence booster with 20% bucket Brier and 80% CRPS among joint configurations meeting the 1% validation CRPS tolerance.

| Model | Occurrence objective | Test CRPS (°F) | Test bucket Brier |
| --- | --- | ---: | ---: |
| LightGBM | Incumbent | 0.8455 | 0.5352 |
| LightGBM | Replacement, CRPS only | 0.8585 | 0.5261 |
| LightGBM | Replacement, selected joint | 0.8562 | 0.5245 |
| LightGBM | Replacement, binary cross-entropy | 0.8382 | 0.5215 |
| XGBoost | Incumbent | 0.8514 | 0.5334 |
| XGBoost | Replacement, CRPS only | 0.8696 | 0.5335 |
| XGBoost | Replacement, selected joint | 0.8674 | 0.5325 |
| XGBoost | Replacement, binary cross-entropy | 0.8417 | 0.5217 |

The joint term reduced Brier by 0.0016 relative to the identical LightGBM CRPS-only replacement, with a 95% paired interval of −0.0031 to −0.0003. Its Brier gain against the incumbent was 0.0107, but that interval included zero and CRPS increased by 1.26%. The XGBoost joint replacement increased CRPS by 1.87% against its incumbent. Neither joint variant passed the held-out 1% CRPS screen.

The binary cross-entropy replacements improved Brier relative to both incumbents on validation and test. Held-out Brier declined by 2.6% for LightGBM and 2.2% for XGBoost, with paired differences of −0.0138 [−0.0242, −0.0038] and −0.0117 [−0.0234, −0.0013]. CRPS point estimates improved for both, with intervals spanning zero. These models were comparison controls and were outside the joint selection rule. They are the most promising candidates from this run for a fresh shadow evaluation. Their differences from the incumbents include the expanding-fold training cohort and the more regularized occurrence trees, so the experiment cannot attribute the gain to either change individually.
