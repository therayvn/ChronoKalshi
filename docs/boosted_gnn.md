# Boosted GNN

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

Boosted GNN forecasts the official Central Park settlement-day maximum on the IFS Single Runs benchmark calendar. Crazy 8 pools the archived calibrated XGBoost residual and standalone Static GNN PMFs using the fixed eight-hour smoothstep. The hybrid uses the Static GNN architecture and provides a frozen-encoder control with the same early fit period as the connected variants.

```mermaid
flowchart LR
    A[Delayed KNYC and nearby station observations] --> B[Frozen Static GNN encoder]
    N[Publication-gated IFS single run] --> B
    A --> X
    N --> X
    B --> Q[Baseline temperature quantiles]
    B --> H[KNYC and pooled embeddings, decoder activations and attention]
    Q --> D[Predictive spread, skew and other PMF statistics]
    Q --> E[Published errors from earlier dates]
    Q --> X[Quantile-specific XGBoost residual trees]
    H --> X
    D --> X
    E --> X
    X --> R[Quantile corrections]
    C[Issue time, horizon, weather and uncertainty] --> W[Correction weight]
    R --> S[Apply weighted correction to GNN quantiles]
    W --> S
    Q --> S
    S --> P[Monotone quantiles, observed-high floor and integer settlement PMF]
```

## Train and replay

Run these commands from the repository root with the forecast dependencies installed.

```powershell
python -m chronokalshi.forecast.boosted_gnn_run
python -m chronokalshi.forecast.boosted_gnn_inference --day 2026-10-18 --issue 2026-10-18T12:00:00-04:00
python -m chronokalshi.forecast.boosted_gnn_inference --day 2026-10-18 --issue 2026-10-18T12:00:00-04:00 --model "Crazy 8"
```

The training command writes a separate bundle under `data/forecast/boosted_gnn_max`. Use `--lake`, `--benchmark`, `--output` and `--config` to select alternate local paths. The completed bundle includes encoder weights and normalization, native XGBoost tree files, feature order, fitted weight parameters, and copies of the two benchmark checkpoints for unified replay. The source benchmark forecasts supply the historical comparison. Replay applies the benchmark timing rules, excludes retrospective IFS issues by default, and accepts `--hindcast` for research replay. It returns PMFs on the ordered integer support with tail categories. An unavailable standalone forecast returns `null`.

[Evaluation notebook](../archive/notebooks/boosted_gnn_evaluation.ipynb) reads the report tables and defaults to the operational-era comparison with both original constituent forecasts. `BOOSTED_GNN_RUN` selects another bundle. The report also includes the full replay and a fallback comparison. Benchmark PMFs and configuration stay in their original directories.

## Training chronology

- The encoder fits on an early portion of the benchmark training partition and selects its epoch using the following disjoint dates. Its input scaling is fitted on the encoder fit dates. The selected encoder and scaling are fixed for all subsequent dates. The correction layer uses rolling-origin issues after the freeze in this single coordinate system.
- The correction models fit on the remainder of the benchmark training partition. Each quantile tree learns the official maximum minus the corresponding frozen GNN quantile using pinball loss. The direct-target ablation uses the official maximum as its label.
- The benchmark early-stopping segment fits the constant, time-dependent and regime-dependent gates. The later blend-validation segment selects one of V1–V4. Dates whose official labels arrive after the next partition's first issuance are excluded from fitting. The original test calendar stays held out.
- Historical errors compare the frozen GNN's noon forecast with the official maximum. The feature window includes only earlier target dates with a published label at issuance, over the preceding 14 dates.
- V1 takes the original XGBoost schema, GNN quantiles and distribution summaries, and the causal NWP, station, time and error features. V2 adds center and spatial embeddings, decoder activations and station attention. V3 uses the XGBoost share of the exact original smoothstep as the correction multiplier. V4 uses a bounded sigmoid gate, regularized toward the validation-fit constant. The independent benchmark applies that smoothstep to PMFs.
- Output quantiles are rearranged monotonically and share the benchmark's observed-high constraint with 2°F measurement slack. They are interpolated to the benchmark's 101 predictive samples before integer settlement binning.

The benchmark's initialized IFS archive includes retrospective hindcast periods and timing estimates. Variable coverage and short available runs can leave isolated leads missing. The report shows operational-era skill separately. The NWP uncertainty regime uses revisions across available runs as a proxy for uncertainty in the deterministic IFS forecasts.

## Initial result

Keep Crazy 8 for production in this comparison. Across 8,794 matched operational-era issues on 259 target dates, Crazy 8 scored 1.453°F CRPS. Validation selected V4, which scored 1.804°F on those issues. Its CRPS was 0.351°F higher, with a paired seven-day block 95% interval of 0.222–0.434°F higher. V4 trailed Crazy 8 in all nine evaluated months.

| Model | Operational CRPS (°F) |
| --- | ---: |
| Crazy 8 | 1.453 |
| Standalone XGBoost | 1.685 |
| Static GNN | 1.707 |
| Frozen Hybrid GNN | 1.895 |
| Boosted GNN V1 | 1.803 |
| Boosted GNN V2 | 1.799 |
| Boosted GNN V3 | 1.838 |
| Boosted GNN V4 | 1.804 |

The blend beat both constituents in every broad issuance window. Its biggest advantage over the stronger constituent was 0.157°F from 08:00 through 13:59 ET, when XGBoost ran warm on average and Static GNN ran cool. After 14:00 ET, the blend gained just 0.004°F over Static GNN.

The V4 residual improved its own frozen encoder by 0.092°F. The early frozen encoder used 231 fit dates, so the comparison with the archived benchmark also reflects the change in encoder training history. V2 gained 0.001°F over the otherwise comparable tree without embeddings, with a paired interval of −0.008 to +0.006°F. TreeSHAP showed that the trees used the embeddings, while the matched ablation left their incremental skill unresolved. Conditional weighting improved validation CRPS over unweighted V2, and its operational effect was uncertain. The alternate seed and half-size fit both raised held-out CRPS.

## Verification artifacts

`model_comparison.csv` contains the matched leaderboard. `paired.parquet` reports paired seven-day block confidence intervals. `decision.json` records the validation-selected candidate, paired operational gain, and production recommendation. The rest of the report tables support the notebook's intraday, calibration, regime, SHAP, ablation, robustness and forecast-case analyses. The warm latency comparison includes model execution and distribution construction from assembled inputs.
