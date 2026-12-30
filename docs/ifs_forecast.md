# Central Park IFS HRES forecast benchmark

> Historical experiment. See the [active running-high workflow](running_high.md) for current training and evaluation. The commands below refer to the archived source revision.

The experiment configuration is in [config/ifs_forecast.toml](../config/ifs_forecast.toml). The forecast CLI runs the archive audit first, then the Full GNN controls, the original and multi-hop GNNs, older NWP-conditioned models, and the evaluation. Chronos 3 Tiny supplies all foundation-model forecasts with frozen pretrained weights. Forecast calibration and ensemble weights are fitted separately. A repeat invocation can reuse checkpoints, predictions, and processed issue features in the selected output directory.

```powershell
python -m chronokalshi.forecast.ifs_run --phase audit
python -m chronokalshi.forecast.ifs_run
python -m chronokalshi.forecast.ifs_inference --model full_gnn --day 2026-10-18 --issue 2026-10-18T12:00:00-04:00
```

The report reads artifacts from `data/forecast/ifs_hres_single_run_max`. Each model's parquet file under `predictions` has one row per settlement date and UTC issuance, with PMF entries in the integer support order. The support includes one tail bin at each end. `schedule.parquet` records run initialization and availability, first and last forward leads, station observation cutoff, and realized coverage. `point_in_time_audit.parquet` checks the information cutoffs and chronological split integrity. The [evaluation notebook](../archive/notebooks/11_ifs_single_run_evaluation.ipynb) reads these artifacts without fitting models.

## Availability

The source is the normalized native-grid IFS HRES Single Runs archive. A run becomes eligible at its recorded release time when available. Otherwise the experiment assumes an eight-hour release lag. The selected initialization supplies all NWP fields and leads for that issuance. Missing station and variable values are masked and an older run can be used when a newer run is still unpublished. The replay command excludes retrospective hindcasts by default. Use `--hindcast` for the research simulation before the operational archive period. [Open-Meteo Single Runs documentation](https://open-meteo.com/en/docs/single-runs-api)

Historical station rows frequently lack receipt timestamps. The experiment reuses the station state from the prior hourly cutoff and applies the same delay to the running observed maximum. Source receipt times are still respected where present. The delay is a conservative proxy for unknown receipts. NWS settlement boundaries are fixed at 05 UTC and issuance hours use Eastern Time, including both instances of a repeated fall-back hour. Labels must have been published before the next split's first issuance to enter a fitted partition.

The current archive spans March 14, 2024 through December 21, 2026. Most runs contain leads 0–23, which leaves gaps in the forward window once publication is delayed. The complete-day raw IFS reference therefore has no test support in the local archive. The calibrated archived-hours reference is explicitly scored as a different forecast, using the daily maximum of the available single-run fields and training-only residuals. A longer acquisition can be planned against the existing quota ledger with the following command.

```powershell
python -m chronokalshi ifs-single-runs --horizon-hours 48 --max-phase 4
```

An acquisition uses `--apply` and proceeds within the configured rolling quotas. The 48-hour horizon adds leads without replacing the existing archive. Use a separate benchmark output directory after acquiring additional forecasts.

## Evaluation periods

The held-out period covers December 1, 2025 through December 16, 2026. Operational-era scores are available from April 2026. The remainder uses hindcasts with simulated release times. Training and early stopping also use hindcasts where the archive labels them retrospective. Use the operational common period to compare models on identical forecast keys. The longer available period shows how each model performs over its own forecast coverage.

The historical notebooks, configs, and data remain available for research comparisons. Comparisons between their stitched forecasts and IFS single-run forecasts combine changes in model inputs, publication timing, the training calendar, and observation delay.
