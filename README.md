# ChronoKalshi

ChronoKalshi builds a historical weather and prediction-market data lake for Central Park (KNYC) and eight surrounding ASOS stations. It preserves native observations, archived forecast initializations where supplied, contract terms and settlement values, and the timestamps needed to prepare empirical temperature trajectories.

Open [01_weather_data_exploration.ipynb](01_weather_data_exploration.ipynb) for the interactive analysis. The [availability report](docs/data_availability.md) records what was acquired, including gaps and failed downloads. Data files are local under `data/`.

## KNYC daily temperature forecasting

The weather-only forecasting pipeline predicts the official Central Park daily maximum or minimum on a configurable issue schedule. The [forecast research report](docs/forecast_research.md) describes the benchmark, evaluation limits, archive layout, and deployment commands.

The [full-year probabilistic evaluation](07_extended_probabilistic_model_evaluation.ipynb) covers December 2025 through November 2026. Run it from the local weather lake with the commands in the [extended forecast guide](docs/extended_forecast.md).

The [Full GNN experiment](09_full_gnn_research.ipynb) extends the archived Central Park GNN with a 24-hour station-level NWP trajectory. The [architecture and replay guide](docs/full_gnn.md) covers training, the ensemble comparison, and potential look-ahead bias from stitched historical NWP.

The [Crazy 8 NWP benchmark](14_crazy_8_nwp_benchmark.ipynb) evaluates the frozen eight-hour blend against the Historical Forecast API for ECMWF AIFS Single, ECMWF IFS HRES, NOAA HRRR, and NOAA GFS. It reads the settled IFS benchmark schedule and component PMFs from the local lake and caches missing KNYC trajectories. Set `CRAZY8_DOWNLOAD=0` to reproduce the notebook using local data only. `CRAZY8_ARCHIVE_THROUGH` overrides the acquisition cutoff without changing the held-out calendar.

The [Boosted GNN evaluation](boosted_gnn_evaluation.ipynb) compares quantile-specific XGBoost corrections to Crazy 8. The [Boosted GNN guide](docs/boosted_gnn.md) documents its frozen encoder, training calendar, and replay interface.

The [Crazy 8 probability evaluation](16_crazy8_probability_evaluation.ipynb) compares direct integer PMFs, settlement calibration, and market residuals against the frozen Crazy 8 and Kalshi baselines. The [research report](docs/crazy8_probability.md) documents the training command and common operational test sample.

The [IFS HRES single-run evaluation](11_ifs_single_run_evaluation.ipynb) is the active Central Park daily maximum benchmark. It uses 00Z and 12Z runs from the normalized IFS archive and keeps the historical experiments reproducible. See the [benchmark guide](docs/ifs_forecast.md) for training, replay, and the archive coverage limits.

The [NBM data guide](docs/nbm.md) covers historical and operational NOAA National Blend of Models ingestion and point-in-time training inputs. The [historical coverage notebook](25_nbm_historical_coverage.ipynb) tracks archive coverage, storage, and transfer costs.

The [deterministic NWP comparison](26_deterministic_nwp_model_comparison.ipynb) compares XGBoost Residual, Full GNN, and Crazy 8 using IFS HRES, HRRR, NBM NBH, or all three. All scores use the same forecast issues shared with frozen Crazy 8 during the IFS benchmark test period of December 1, 2025 through December 16, 2026. Run `python -m chronokalshi.forecast.deterministic_run --phase inventory` to inspect the local archive. Use `--phase all` to fit and evaluate the models or `--phase report` to rescore saved matched predictions.

Run `python -m chronokalshi ifs-single-runs` to estimate quota for the 00 and 12 UTC IFS HRES temperature runs. Add `--apply --max-phase 2` to backfill the first 24 forecast hours for KNYC, then use remaining quota for the other stations. [Ingestion guide](docs/ifs_single_runs.md) · [Monitoring notebook](10_ifs_single_run_ingestion.ipynb)

1. [Model training](03_model_training.ipynb)
2. [Cross-model evaluation](04_cross_model_evaluation.ipynb)
3. [Distribution evolution](05_distribution_evolution.ipynb)
4. [Weather regimes and explainability](06_weather_regime_and_explainability.ipynb)

## Run the pipeline

The executed [final readiness audit](02_final_data_readiness_audit.ipynb) covers KNYC across the six planned architectures. The [coverage and quality report](docs/readiness/data_quality_coverage.md), [feature registry](docs/readiness/feature_registry.csv), [model requirements](docs/readiness/model_requirements.csv), [historical-to-live matrix](docs/readiness/historical_live_compatibility.csv), and [usable periods](docs/readiness/usable_periods.csv) use the same audit snapshot. The monthly Parquet tables sit under `data/readiness/`. `data/readiness/examples/manifest.json` describes the actual-data fixtures and identifies their forecast runs. Fixture labels are stored separately from predictors.

```powershell
python -m pip install -e .
python -m chronokalshi geography --environmental
python -m chronokalshi geography --impervious
python -m chronokalshi observations minute
python -m chronokalshi observations metar
python -m chronokalshi observations ghcnh
python -m chronokalshi observations cli
python -m chronokalshi observations ghcn
python -m chronokalshi nwp stitched
python -m chronokalshi nwp single
python -m chronokalshi kalshi inventory
python -m chronokalshi kalshi details --series KXHIGHNY --start 2024-06-01 --end 2024-09-01
python -m chronokalshi features --start 2024-06-01 --end 2024-09-01 --minutes 15 --edges --trajectories
python -m chronokalshi features --index-only --start 2026-09-10 --end 2026-12-17
python -m chronokalshi residuals --start 2024-06-01 --end 2024-09-01
python -m chronokalshi report
python -m chronokalshi notebook
python -m chronokalshi readiness
python -m chronokalshi verification --start 2024-01-01 --end 2026-12-18
python -m chronokalshi notebook --path 02_final_data_readiness_audit.ipynb
python -m unittest discover -s tests -v
```

Historical defaults, providers, variables, station-specific options, and feature horizons are in [config/history.toml](config/history.toml). Date ranges use inclusive starts and exclusive ends. Run source backfills independently and split large backfills by calendar period. For IEM observations, pass `--stations KNYC KLGA` or add `[observations.minute.stations.KNYC]` with a `start` and `end` in TOML. For provider forecast products, see the per-model settings under `nwp.models`. The CLI accepts `--lake` and `--config` before the subcommand.

Use `hrrr-native` to populate the nine-station lake for Crazy 8. The default window starts March 22, 2021 and ends before December 17, 2026. The collector checks all 24 UTC cycles. It covers F00–F48 for 00, 06, 12 and 18 UTC, and F00–F18 for the other cycles. Existing station values count toward coverage. The collector reads only the University of Utah Zarr chunks intersecting the station network and fills missing fields or leads from NOAA GRIB2 byte ranges. NOAA supplies F00. An incomplete cycle can be retried by running the same command. [University of Utah HRRR Zarr archive](https://mesowest.utah.edu/html/hrrr/zarr_documentation/) · [NOAA HRRR archive](https://registry.opendata.aws/noaa-hrrr-pds/)

```powershell
python -m chronokalshi nwp hrrr-native --cycles 0 6 12 18 --fields temperature_2m
python -m chronokalshi nwp hrrr-native
python -m chronokalshi nwp hrrr-native --coverage --fields temperature_2m
```

The normalized rows live under `data/normalized/nwp/source=noaa_hrrr_zarr/model=hrrr/` and `data/normalized/nwp/source=noaa_hrrr_grib/model=hrrr/`, partitioned by UTC initialization month. The combined coverage counts distinct station, initialization, lead, and field combinations. It also reports complete, partial, and missing temperature runs. The combined collector stores point Parquet data and reads the source chunks and GRIB messages in memory. Precipitation uses the native hourly increment, snowfall records the accumulation in meters since initialization, and surface temperature and soil moisture availability retain their distinct native field names. [NOAA GRIB2 moisture parameters](https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-1.shtml)

The individual archive commands allow smaller, source-specific requests and GRIB retrieval from before HRRR v4.

```powershell
python -m chronokalshi nwp hrrr-zarr --start 2024-07-01 --end 2024-07-03 --cycles 0
python -m chronokalshi nwp hrrr-grib --start 2014-10-01 --end 2014-10-03 --cycles 0 --leads 1 6 12 --fields temperature_2m
python -m chronokalshi nwp gefs --start 2024-07-01 --end 2024-07-02 --cycles 0 --leads 6 12 24 --fields temperature_2m
python -m chronokalshi nwp single --models ifs --start 2024-07-03 --end 2024-08-01 --cycles 0 12 --fields temperature_2m dew_point_2m
python -m chronokalshi observations minute --missing-months --start 2022-08-01 --end 2026-12-17
python -m chronokalshi observations noaa-minute --missing-months --start 2022-08-01 --end 2026-12-17
python -m chronokalshi kalshi details --series KXTEMPNYCHS --events KXTEMPNYCHS-26SEP1911 --start 2026-09-18 --end 2026-09-21
```

On Windows, install ecCodes with a working native library for the GRIB commands. Set `ECCODES_DIR` to the ecCodes `Library` directory, and set `ECCODES_DEFINITION_PATH` if its definitions live outside the installation. The Zarr collector uses Numcodecs and reads only the chunks intersecting the requested point locations. The GRIB collector downloads selected indexed messages and extracts the nearest native cells.

## Storage and schemas

| Layer | Contents |
| --- | --- |
| `data/raw` | Exact source responses, rules PDFs, indexed GRIB messages, local HRRR Zarr chunks, and request manifests with URLs, byte sizes and ingestion time |
| `data/raw/muse/<delivery>` | Extracted Muse NWP exports. Keep the delivery's monthly CSVs, `README.txt`, `manifest.csv`, and `missing.csv` together. |
| `data/normalized/observations` | Source, station and UTC-month partitions. Primary key is station, observation time and report identity within the source. |
| `data/normalized/nwp` | Source, model and month partitions. Primary key is station, valid time, run identity and member within the product. |
| `data/normalized/daily` | Official NWS CLI product records and NOAA GHCN-Daily records for KNYC. CLI rows preserve issue time and product identifier. |
| `data/normalized/kalshi` | Series, events, market terms, trades, candles and expiration values. Event and ticker IDs are retained. |
| `data/derived` | Causal station histories, regional and directed-edge features, forecast residuals, ensemble summaries, sampled daily targets, exact-horizon labels, and the reconstructed NYC index |
| `data/metadata` | Verified IEM station inventory, directed edges, coverage, missingness, and failed-download records |
| Future model-ready layer | A downstream consumer can join timestamped histories, labels, and optional covariates from Parquet through a selected time window. |

The raw cache and normalized outputs are independent of Kalshi coverage. The writer validates required keys, deduplicates within a partition, takes an interprocess lock and atomically replaces the Parquet file. Request manifests and partition checkpoints support restart. Run again to retry failed partitions and use `--refresh` when revising a recent window or replacing a cached source response. The event journal in `data/ingest.jsonl` records individual requests, normalization success, and exceptions.

Run `python scripts/build_nwp_availability.py` to compare staged Muse coverage with normalized forecasts. Use `--muse` to point to another extracted delivery or its parent directory. [Local storage audit](docs/local_data_storage_audit.md)

### Observations and settlement targets

The direct NCEI adapter reads station files 6405 and 6406 into `source=noaa_asos_minute`. It checks the embedded UTC clock against local standard time, retains WBAN and page availability, and keeps the NOAA precipitation report in its own field. `--missing-months` targets months without an IEM partition. The readiness audit retains first and latest CLINYC versions and the version visible at market settlement when issue and settlement times are present. [NCEI native ASOS access](https://www.ncei.noaa.gov/products/land-based-station/automated-surface-weather-observing-systems)

- IEM’s minute endpoint exposes native NCEI ASOS archive measurements. IEM’s separate hourly/special endpoint supplies genuine routine and special reports, including cloud layers, visibility, and reported weather where available. Local QC sets the bit corresponding to the order of `BOUNDS` in `observations.py` and nulls out-of-range values. Raw values and NOAA source and quality flags remain available. Report receipt timestamps are null when the archive omits them. [IEM minute ASOS](https://mesonet.agron.iastate.edu/request/asos/1min.phtml) · [IEM METAR](https://mesonet.agron.iastate.edu/request/download.phtml)
- NOAA GHCN-hourly supplies additional harmonized hourly or synoptic measurements. The normalization preserves historical coordinates, measurement and source flags, and each upstream field. NOAA’s GHCN-Daily maximum is a separate climatological series. The Central Park site moved from the Arsenal Building to the Belvedere Castle location in 1920. NWS commissioned ASOS in 1995 and locates the wind equipment separately. [NOAA GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) · [NWS Central Park station history](https://www.weather.gov/okx/CentralParkHistorical?os=vb_) · [NWS instrumentation history](https://www.weather.gov/media/coop/newsletter/19coop-spring.pdf#page=4)
- Native observation columns preserve temperature and dew point in °F, wind in knots, wind-from direction in degrees, visibility in miles, precipitation in inches, sea-level pressure in hPa, and station and altimeter pressure in inches of mercury. Estimated minute RH is the Magnus-formula value from temperature and dew point. Visibility coefficients from the native format retain their source field names. Minute cloud coverage comes from other reports when available.
- The sampled KNYC maximum uses local standard time with an explicit sample count. The CLI maximum preserves the NWS climate date and product ID. Kalshi’s reported expiration value carries each contract’s terms and settlement source, which can vary over time. Join daily records on the applicable climate or contract date and review the contract rule before using a record as a settlement label. [Archived CLINYC example](https://mesonet.agron.iastate.edu/wx/afos/p.php?e=202212192136&pil=CLINYC)

### Archived weather forecasts

Products are tagged as stitched forecasts, archived single runs, or native NOAA run outputs. Stitched forecasts leave initialization and lead null. Open-Meteo requests nearest grid cells with elevation adjustment disabled and supplies endpoint units. Native point extraction preserves the source units, valid time, model initialization, lead, member and cell coordinates. Wind components are in m/s and meter heights, isobaric levels, and accumulation steps follow the source variable. GEFS summaries record the count of acquired members alongside empirical quantiles. The pipeline uses archived HRRR runs as point-in-time eligible under the requested research assumption. Verification residuals use an observed value within the configured tolerance of the forecast valid time and retain the signed offset. [Open-Meteo forecast archive](https://open-meteo.com/en/docs/historical-forecast-api) · [Open-Meteo single runs](https://open-meteo.com/en/docs/single-runs-api) · [NOAA HRRR GRIB](https://registry.opendata.aws/noaa-hrrr-pds/) · [HRRR Zarr](https://mesowest.utah.edu/html/hrrr/zarr_documentation/) · [NOAA GEFS](https://registry.opendata.aws/noaa-gefs/)

### Kalshi and the NYC Weather Index

The collector pages both market and trade tiers and retains the market rule text, strikes, expiration, settlement result, and current series PDF. The candle API provides period trade prices, top bid and ask, volume, and open interest where retained. Raw market records preserve the timestamps supplied by Kalshi. Full historical order-book snapshots were unavailable through the public historical API. [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Archived candle fields](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)

`series_ticker` identifies the API collection and `listed_series_ticker` preserves the prefix of the listed event. This matters for the legacy `HIGHNY` events returned under `KXHIGHNY` in the historical API. The stored rule PDF follows the listed series where the API publishes it. Hourly market tickers with an explicit EST or EDT suffix retain the corresponding UTC reference time.

`KXTEMPNYCHS` settlement values are sampled from contract metadata. The recorded hour is the contract’s target time. The selected canonical minute can be earlier under the contract’s lookback rule. The continuous canonical index, provider receipt times, and historical offset versions were unavailable through the public API routes used. The reconstruction calculates an equal-weight mean when all eight exact-minute IEM samples are present. With full membership the static offsets cancel algebraically. The research series still differs from the canonical index when live upstream samples or quality-control outcomes differ. The older `KXTEMPNYCH` series retains its own source and rules. [Kalshi NYC Weather Index methodology](https://assets.kalshi.com/contract_terms/NYCWINDEX.pdf)

### Features and geography

Station features are computed from eligible observations at or before each grid time. Temperature state carries a source tag and sample age. Native temperature state expires after five minutes and METAR state after 75 minutes by default. When sources report the same observation time, source priority applies as each report becomes eligible. Rolling statistics count actual arrivals on the available minute, with trailing windows up to 72 hours. Other columns identify missing data and exact samples. Supervised labels use exact observed endpoints at 5 minutes through 24 hours and preserve a common base timestamp for future trajectory work.

### KNYC forecast verification schedule

The forecast target is the KNYC daily high for a named settlement date. Use 9 p.m. Eastern on the prior calendar day, then 8 a.m. Eastern and every hour through the last checkpoint before the climate day ends. The same checkpoint ledger carries every five-minute issue from 8 a.m. onward. `score_hourly` selects the initial evaluation subset. `issue_at` is stored in UTC, and the `day` and `issue_at` pair identifies a forecast. During daylight saving time, the fixed UTC−05 climate day closes at 1 a.m. Eastern on the following calendar date.

Keep input generation at five-minute cadence (`features --minutes 5`) for both evaluation schedules. The verification ledger records station freshness using archived native temperatures observed within five minutes and eligible by the cutoff. Receipt timing uses event time where the archive omits receipt. The daily label table contains CLI, Kalshi settlement, and the first native KNYC report that matched the final CLI high when observed in the archive. That match is a retrospective diagnostic. Keep the scheduled checkpoints before and after it so a known future maximum cannot select which forecasts get scored.

Evaluate on whole target days in chronological order and use training labels published before the first held-out issuance. Report probability scores separately for the prior evening, 8 a.m., and each hourly cutoff. Future Kalshi comparisons can use the same five-minute keys and a price observed at or before each cutoff while the relevant contract is open. The `verification` command checks historical coverage and saves the checkpoint ledger, separate daily labels, and hourly counts beneath `data/readiness/verification/`.

The directed station graph uses east and north displacements, WGS84 distance and bearing, and elevation differences. Dynamic edges project wind flowing **toward** the destination, with advection time available for projected speeds of at least 0.5 m/s. Regional temperature gradients are descriptive spatial slopes across station locations. WorldCover built-up fraction is a proxy for impervious area. Water fractions in 2 km sectors and a broad coastline bearing characterize exposure. Natural Earth coastline resolution limits the interpretation of local estuary distances. Terrain features sample neighborhood elevations on a 3×3 grid. [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) · [Natural Earth coastline](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-coastline/) · [Open-Meteo elevation](https://open-meteo.com/en/docs/elevation-api)

The station table carries both IEM and GHCN-Daily inventory coordinates and elevations where available. The point queries and station graph use IEM coordinates and elevations. [NOAA GHCN-Daily station inventory](https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt)

The audit adds a 2021 annual NLCD impervious estimate from up to 12 public USGS point samples within 2 km of each station. The `impervious_fraction_valid_points` field records support. WorldCover built-up fraction is separately available as a land-cover proxy. [USGS Annual NLCD access](https://www.usgs.gov/centers/eros/science/annual-nlcd-data-access)

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.

## Kalshi Conviction Engine

The offline research framework compares Kalshi weather forecasts, execution assumptions, and portfolio strategies on chronological settlement-date splits. See the [research guide](docs/conviction_engine.md) and the [baseline and architecture notebook](17_kalshi_conviction_engine.ipynb).

## Market-Implied Opportunity Engine

MIOE evaluates execution, market transitions, conditional calibration, and portfolio decisions on archived daily-high markets. The framework compares quote-backed and scenario results with complete settlement-date validation. [Reproduction and research notebooks](docs/mioe.md) [Final research report](docs/mioe_research_report.md)

## Dynamic event volatility and correlation

The [research notebook](22_dynamic_event_volatility.ipynb) compares walk-forward covariance forecasts, distribution factors, adjacent-bucket hedges, and quote-replay returns for NYC daily-high contracts. Run `python -m chronokalshi.event_surface.run` against the local Conviction dataset and Kalshi archive. The study saves minute panels, horizon labels, and result tables in `data/event_surface`. To rebuild the notebook with fresh outputs, run `python scripts/build_event_surface_notebook.py --execute`.
