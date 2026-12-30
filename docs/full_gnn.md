# Full GNN

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

Full GNN forecasts the Central Park daily maximum as 11 quantiles and an integer-degree probability mass function. It extends the archived `stgnn_stitched` GNN while using the same nine stations, observation features, issuance schedule, target definition and test calendar. The experiment reuses the other forecasts and the original ensemble in the extended benchmark archive.

## Historical NWP limitation

The Open-Meteo Historical Forecast API combines the first hours of successive NWP runs. At any given issuance, the following 24 valid hours can include runs initialized after issuance. Those initialization timestamps are unknown and remain missing. Full GNN and updated ensembles using forward stitched NWP can therefore show optimistic historical skill. The comparison with the summary controls estimates the value of the temporal representation within this shared information source. A forecast assembled from publication-gated Single Runs is needed to measure operational skill. [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)

## Architecture

| Component | Implementation |
| --- | --- |
| Observation inputs | Existing 24-hour causal station context, eleven normalized variables and their availability flags |
| Observation TCN | Shared original two-layer causal encoder, kernel 3, dilations 1 and 2, 70% final and 30% mean pooling, 24 outputs |
| Forward NWP | Raw tensor with axes issue, station, forecast hour, model and variable, plus parallel missingness and time metadata |
| Forward NWP TCN | Shared projection and 24 channels, four symmetric kernel-3 convolutions with dilations 1, 2, 4 and 8, residual connections, layer normalization and learned temporal pooling |
| Station fusion | 24 observation channels, 24 NWP channels and six geographic features, projected from 54 to 24 |
| Graph pooling | Central Park query, learned station relevance and a geographic edge-feature bias |
| Decoder | Central Park 24, spatial pool 24 and five forecast features, projected from 53 to 24 to 11 quantiles |
| Settlement probabilities | Sorted quantiles, interpolation to 101 draws, as-of observed maximum with 2 °F measurement slack, and the benchmark's integer support with tail bins |

The NWP receptive field is 31 hours. The trajectory begins at the first whole UTC hour after issuance and includes 24 consecutive hourly values, even beyond the settlement boundary. The time channels encode hours from issuance, the local hour on a circular scale, and membership in the fixed standard-time settlement window. An initialization-age channel and its availability flag are supplied for each provider model when supported by training data.

The provider retains all configured model and variable axes and exposes the availability mask. Open-Meteo's hourly fields are consumed at their delivered resolution, including interpolated validity hours for coarse models. The preprocessing fits each model–variable channel on training trajectories and removes channels with zero training coverage from the fitted input projection. A newly available channel needs retraining. The local archive has shortwave and terrestrial radiation. The schema also supports direct radiation where it has been acquired. The coverage table identifies fields such as direct radiation and model/date gaps in the local lake.

The summary encoder uses per-model means, temperature maxima, data coverage, temperature and wind tendencies, changes in surface pressure, cumulative solar energy and precipitation. It computes summaries both across the whole rollout and for valid hours in the settlement day. The parameter-matched summary adjusts its projection width to approximate the forward TCN's parameter count. The NWP-only model excludes observed weather, including the observed maximum feature and constraint. Variants with station history retain the as-of running maximum treatment.

## Initial research results

The test period contained 365 settlement dates and 14,473 issuances. All scores below are exploratory because the historical NWP trajectories may include future-initialized runs.

| Model or ensemble | Test CRPS (°F) |
| --- | ---: |
| Archived original GNN | 2.409 |
| Full GNN | 1.802 |
| Full GNN 12h | 1.687 |
| Full GNN 6h | 1.903 |
| Full GNN NWP Only | 1.571 |
| Full GNN Aggregated | 4.229 |
| Full GNN Aggregated, capacity matched | 2.114 |
| Full GNN Observation Only | 2.653 |
| Archived original ensemble | 2.045 |
| Same-cohort original ensemble refit | 2.043 |
| Updated ensemble with Full GNN added | 1.497 |
| Updated ensemble with Full GNN replacing the original GNN | 1.497 |

Full GNN improved on the archived original by 0.607 °F CRPS (25.2%, paired 95% CI 0.451–0.796 °F). The gain over the capacity-matched summary control was 0.311 °F (0.094–0.599 °F). The NWP-only model scored best among individual GNN variants. The paired interval for Full GNN versus the 12-hour model crossed zero. The 24-hour forecast gained most in the preceding afternoon and evening and underperformed the original by 0.242 °F more than two hours after the observed peak. Its nominal 90% interval contained the settlement outcome 74.5% of the time.

The validation-fitted pool with Full GNN gained 0.547 °F over the same-cohort original refit (paired 95% CI 0.425–0.690 °F). The original GNN received essentially zero weight when Full GNN was eligible alongside it. Full GNN had 19,021 parameters, the capacity-matched summary had 19,442, and the archived GNN had 9,312. The archived original used a different training calendar and sampled all available training issuances. The matched control shared Full GNN's calendar and training schedule.

On the 60-date interpretability sample, masking surface air temperature produced the largest variable-level CRPS increase. Dew point, relative humidity and shortwave radiation also increased loss when masked. Grouped wind permutation increased CRPS by 0.260 °F. The last forward hour produced the largest single-hour occlusion effect. Because that hour can extend beyond the settlement window and come from a later stitched run, this result describes historical model sensitivity. The station removals with the largest average loss were KEWR and KSMQ.

## Reproduce the experiment

Install the repository's forecast extras and run these commands from its root.

```powershell
python -m chronokalshi.forecast.full_gnn_run --resume
python archive/notebooks/build_full_gnn_notebook.py
python archive/notebooks/build_full_gnn_notebook.py --execute data/forecast/full_gnn_max/09_full_gnn_research_executed.ipynb
```

The runner uses `config/full_gnn.toml` and the preexisting `data/forecast/extended_probabilistic_max` archive. It starts training on March 23, 2021, the earliest local Historical Forecast date with GFS coverage. The training window ends at the original benchmark's January 2025 validation boundary, with the existing label-availability embargo. The test interval is December 1, 2025 through November 30, 2026. Every archived validation and test row is checked against the original calendar by settlement date, issue time, split and official outcome.

For a compact CPU experiment, the default fit uses every fourth issuance, rotating the hour selection by settlement date. It uses every validation and test issuance, the original pinball quantile objective, training-only normalization, AdamW, early stopping on calibration CRPS, and shared seeds. Use `training_stride = 1` for all training issuances. Change the output directory for a different input or experiment configuration. Processed Historical Forecast values are memory-mapped and cached by the partition fingerprint, feature schema and UTC clock. Checkpoints record normalization, ordering, input shapes, and source bias for replay. The `--train-only` and `--report-only` options run individual stages.

The output directory contains the trained checkpoints, issuance-level PMFs, scores, timing, confidence intervals, calibration, station and temporal diagnostic tables, and interactive HTML figures. The original timing is read from its archived benchmark. Full GNN timing includes feature batching, quantile conversion and, for its batch run, trace collection. The original benchmark used a different thread count and collected timing at a different boundary, so the timings describe their respective pipelines.

## Replay

Pass a settlement date and a scheduled issue time with an explicit time zone. Replay rebuilds only observation features through that cutoff, applies the checkpoint's fitted preprocessing, and returns quantiles and settlement probabilities as JSON.

```powershell
python -m chronokalshi.forecast.full_gnn_run --checkpoint data/forecast/full_gnn_max/models/full_gnn.pt --day 2026-07-15 --issue 2026-07-15T11:00:00-04:00
```

## Compare and blend

The report pairs forecasts by settlement date and exact issuance. Paired intervals use contiguous seven-day settlement-date blocks. The all-model CRPS figure retains forecasts with partial coverage and shows the sample count. The regime and ablation comparisons use paired coverage. The station and feature experiments mask or permute inputs at inference and report degradation against the corresponding unperturbed prediction.

The ensemble analysis preserves the archived original as a reference. Its three controlled refits hold the other constituents fixed and use the same common validation rows. The Original GNN and Full GNN can enter together, or Full GNN can replace the Original GNN. Weights minimize discrete CRPS on the chronological blend-fit segment. Low-count issuance slots back off to the static validation weights. The remainder of validation is available for comparison before evaluating the frozen weights on test.

## Single Runs migration

Use `chronokalshi ifs-single-runs --apply` for the prioritized IFS HRES archive or `chronokalshi nwp single` for selected cycles of other configured models. Both providers implement the same station, variable, unit, lead and mask contract. To train with initialized data, set `provider = "single_runs"` in a separate experiment configuration and select a benchmark calendar with initialized-run coverage for training, validation and testing. The IFS archive records estimated release times and defaults to excluding retrospective runs. [IFS HRES ingestion guide](ifs_single_runs.md)

Single Runs selects the newest available cycle per model. The full path uses that cycle, retaining gaps in its leads. Supply trustworthy run availability timestamps as `available_at`, or set model-specific conservative publication delays in `publication_lags` when those delays are supported by evidence. The provider excludes any cycle without a usable release time and any cycle older than the configured maximum age. It never derives publication time from an archive download timestamp. No operational validation or stitching-bias estimate was performed with the local Single Runs sample. [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)

