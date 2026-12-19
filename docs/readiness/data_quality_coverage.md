# Final KNYC data readiness audit

The audit found **121,701,550 normalized rows** in **22,894 partitions**. It recorded **0 unreadable partitions** and **0 observation/forecast timestamp or key errors** on readable partitions. The executed notebook presents the figures. Monthly breakdowns and input fixtures are under `data/readiness/`.

## Archive remediation

The direct NOAA ASOS retrieval retained **899,315** source rows across **22** station-month partitions. Of **742,265** coincident temperatures, **742,265** agreed within 0.01°F. Direct NOAA added **13,416** temperature minutes beyond the IEM archive. The audit also recovered initialized IFS/GFS/RRFS and HRRR runs, additional member-level GEFS temperatures, nine USGS impervious station estimates, and two unreadable Kalshi partitions. The NYC research index was recalculated through the downloaded local weather period.

## Model decisions

| architecture | status | stage_a_longest_start | stage_a_longest_end | stage_a_samples | stage_c_reference_days | limitation |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | READY WITH LIMITATIONS | 1999-07 | 2026-12 | 233619 | 80 | Baseline uses hourly weather, CLI labels and optional market data. |
| LightGBM | READY WITH LIMITATIONS | 1999-07 | 2026-12 | 233619 | 80 | Baseline uses hourly weather, CLI labels and optional market data. |
| Chronos | READY WITH LIMITATIONS | 1999-07 | 2026-12 | 233619 | 80 | A covariate-capable Chronos release and separated hourly future NWP inputs are required. |
| TCN | READY WITH LIMITATIONS | 2006-01 | 2008-11 | 254372 | 80 | Native multistation context has gaps. Hourly history and explicit masks support a baseline. |
| STGNN | READY WITH LIMITATIONS | 2006-01 | 2008-11 | 254372 | 80 | Nine nodes and directed edges exist. Native gaps and modern GIS vintage limit the full historical graph. |
| Hybrid MOS + residual | NOT READY | 1999-07 | 2026-12 | 233619 | 80 | Stage B prototypes can use initialized runs. The full hybrid needs a larger dense seasonal panel and time-ordered out-of-fold forecasts. |

The Stage A window requires an observed KNYC issue and +60-minute right-closed bin, and 80% of bins per selected station over six hours. A usable calendar month has at least one qualifying sample. The CSV includes the envelope, contiguous month run and count for each combination. Stage C counts individual dates with an initialized run containing all 16 future hourly values after 12 UTC through 04 UTC across the required stations, plus the daily label and at least five of six hourly observations per required station at issue. Market overlap uses synchronized qualifying quote sets at or before issue. A feature join must also check quote age.

## Native ASOS coverage

| station | months_with_temp | months_at_90pct | native_temp_minutes | minutes_in_downloaded_months | first | last | pct_downloaded_months |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KCDW | 254 | 196 | 10200277 | 11134080 | 2005-03-03 10:36:00+00:00 | 2026-12-14 04:35:00+00:00 | 91.61 |
| KEWR | 312 | 158 | 11784837 | 13674240 | 2000-01-01 05:00:00+00:00 | 2026-12-14 01:11:00+00:00 | 86.18 |
| KFRG | 258 | 198 | 10387155 | 11311200 | 2005-03-03 11:28:00+00:00 | 2026-12-14 03:01:00+00:00 | 91.83 |
| KHPN | 251 | 150 | 9411325 | 11004480 | 2005-03-10 04:52:00+00:00 | 2026-12-14 03:31:00+00:00 | 85.52 |
| KISP | 310 | 216 | 12379965 | 13582080 | 2000-01-01 05:00:00+00:00 | 2026-12-14 03:03:00+00:00 | 91.15 |
| KLGA | 313 | 187 | 11619469 | 13713120 | 2000-01-01 05:00:00+00:00 | 2026-12-14 01:19:00+00:00 | 84.73 |
| KNYC | 308 | 162 | 11571749 | 13502880 | 2000-01-01 07:58:00+00:00 | 2026-12-14 01:23:00+00:00 | 85.7 |
| KSMQ | 252 | 178 | 10037399 | 11050560 | 2005-03-03 10:47:00+00:00 | 2026-12-14 03:18:00+00:00 | 90.83 |
| KTEB | 251 | 146 | 9502286 | 11003040 | 2005-03-03 12:30:00+00:00 | 2026-12-14 01:33:00+00:00 | 86.36 |

ASOS month completeness uses full UTC calendar minutes in acquired partitions. The notebook heatmap includes entire missing months. Routine METAR and GHCNh extend the hourly baseline independently. UTC input grids avoid duplicated fall-back bins. Climate dates use fixed UTC−05. Native observations preserve minute values, temperature availability, source identity, raw provider fields and QC flags.

## Forecast coverage

| product | temperature_rows | stations | point_cells | initialization_count | members | verified_run_rows |
| --- | --- | --- | --- | --- | --- | --- |
| noaa_gefs_grib/gefs | 2286 | 9 | 7 | 6 | 31 | 2286 |
| noaa_hrrr_grib/hrrr | 621 | 9 | 18 | 29 | 1 | 621 |
| noaa_hrrr_zarr/hrrr | 40392 | 9 | 9 | 97 | 1 | 40360 |
| open_meteo_history/gefs_mean | 0 | 9 | 7 | 0 | 1 | 0 |
| open_meteo_history/gfs | 452520 | 9 | 9 | 0 | 1 | 0 |
| open_meteo_history/hrrr | 391176 | 9 | 9 | 0 | 1 | 0 |
| open_meteo_history/ifs | 391176 | 9 | 9 | 0 | 1 | 0 |
| open_meteo_history/rrfs | 16533 | 9 | 9 | 0 | 1 | 0 |
| open_meteo_single/gfs | 36288 | 9 | 9 | 25 | 1 | 35500 |
| open_meteo_single/ifs | 93744 | 9 | 9 | 62 | 1 | 93744 |
| open_meteo_single/rrfs | 18360 | 9 | 9 | 24 | 1 | 18360 |

Open-Meteo stitched history is a diagnostic product with unknown initialization. Only initialized runs enter future covariates and run-resolved overlap. Archived HRRR initialization is eligible at its timestamp under the project assumption. Other initialized products use initialization as the research cutoff and require live receipt validation. Stage B pairs forecasts to observations within ±10 minutes for retrospective verification. Because the nearest observation can occur after forecast valid time, a residual is eligible only after both the forecast valid time and verification observation availability. GEFS member counts are specific to station, run and valid time. Shared GFS, IFS or GEFS cells reduce independent spatial information.

## Settlement and markets

| series | reference | scope | paired_days | exact | within_one_f | max_abs_f |
| --- | --- | --- | --- | --- | --- | --- |
| settlement_f | cli_final_f | all pairwise days | 1885 | 1884 | 1885 | 1.0 |
| settlement_f | cli_final_f | ≥90% KNYC native minutes | 884 | 884 | 884 | 0.0 |
| settlement_f | cli_at_settlement_f | all pairwise days | 1879 | 1878 | 1879 | 1.0 |
| settlement_f | cli_at_settlement_f | ≥90% KNYC native minutes | 881 | 881 | 881 | 0.0 |
| native_max_f | cli_final_f | all pairwise days | 8238 | 3976 | 6977 | 56.0 |
| native_max_f | cli_final_f | ≥90% KNYC native minutes | 6033 | 3069 | 5412 | 56.0 |
| ghcn_max_f | cli_final_f | all pairwise days | 9081 | 1006 | 9057 | 24.939999999999998 |
| ghcn_max_f | cli_final_f | ≥90% KNYC native minutes | 6033 | 653 | 6029 | 4.079999999999998 |
| sampled_max_f | cli_final_f | all pairwise days | 7991 | 3331 | 7107 | 28.0 |
| sampled_max_f | cli_final_f | ≥90% KNYC native minutes | 5460 | 2207 | 4828 | 19.0 |

| series | product | rows | events |
| --- | --- | --- | --- |
| KXHIGHNY | contracts | 10138.0 | 1958 |
| KXHIGHNY | candles | 4708020.0 | 1630 |
| KXHIGHNY | trades | 3228163.0 | 1394 |
| KXTEMPNYCH | contracts | 63328.0 | 3807 |
| KXTEMPNYCH | candles | nan | 0 |
| KXTEMPNYCH | trades | nan | 0 |
| KXTEMPNYCH | contract-hour reference | 3802.0 | 3802 |
| KXTEMPNYCHS | contracts | 23394.0 | 2325 |
| KXTEMPNYCHS | candles | 753611.0 | 1973 |
| KXTEMPNYCHS | trades | 992808.0 | 1966 |
| KXTEMPNYCHS | contract-hour reference | 2324.0 | 2324 |

The strike audit found **1,687** events with mutually exclusive and exhaustive integer-Fahrenheit brackets. **242,601** same-candle complete quote sets satisfy sum of bids ≤ 1 ≤ sum of asks. Quote feasibility gives probability bounds. Open-ended tail bins require distributional assumptions for a mean or variance. Trades are individually observed. Candle quotes are aggregates, and candle prior price fields are historical references. Filter by availability, period end and age when using them at a cutoff.

The KNYC sensor tracks temperature internally at different reporting precision and cadence than public METAR. The NWS climate date, archived CLI issue sequence, and contract settlement are kept independently. Sampling gaps, unit/rounding conventions, later CLI revisions and historical contract wording can each affect differences. Exact minute index observations are available only through the archived contract values at the contract's selected reference times; the underlying selected minute can be absent even when the event hour is given. The eight-station research reconstruction uses exact minute full membership and keeps an explicit noncanonical flag.

## Outstanding work in priority order

1. Extend continuous initialized HRRR and IFS/GFS backfills across seasons and lead hours, then extend real-member GEFS/REFS overlap. Use indexed NOAA GRIB for absent Zarr fields or chunks. Keep Open-Meteo stitched, fixed-offset, hindcast/version and initialized operational provenance distinct. This gap limits all NWP-conditioned variants, with the largest effect on the full hybrid.

2. Recover remaining native station-month gaps from NCEI ASOS where present. The station files sampled do not provide minute cloud/ceiling; METAR/SPECI and GHCNh supply historical cloud and ceiling. Verify coverage for each station and capture receipt times on the experimental Synoptic HF-ASOS feed. Synoptic reports a provider-side latency of two to five minutes and a feed outage from October 2023 to January 2026. Use an hourly METAR/SPECI baseline until subhourly live coverage is demonstrated. This chiefly limits native-rate TCN/STGNN and intraday-maximum parity across architectures.

3. Preserve the source and as-settlement CLI issue for each disagreeing contract date. Resolve rule changes and strike ambiguities before using exact legacy labels. Keep the meteorological archive independent of shorter contract and market histories.

4. Build chronological, out-of-fold station predictions during the modeling phase before using any Stage B predictions in Stage C. The provided initialized forecast adapter supports the raw-NWP baseline and never fills known-future covariates with realized station observations.

5. Resolve instrument/site epochs beyond available metadata and retain land cover vintage. The USGS point-sampled impervious estimate uses the reported support count, and WorldCover built-up fraction remains a distinct proxy. Prospective receipt and market book snapshots would improve historical-to-live verification.

## Public source references

[NCEI ASOS and native products](https://www.ncei.noaa.gov/products/land-based-station/automated-surface-weather-observing-systems) · [Synoptic HF-ASOS availability](https://docs.synopticdata.com/services/high-frequency-asos) · [NWS measurement and CLI conventions](https://www.weather.gov/lot/weather_observations_faq) · [Open-Meteo initialized-run provenance](https://open-meteo.com/en/docs/single-runs-api) · [Open-Meteo stitched history](https://open-meteo.com/en/docs/historical-forecast-api) · [NOAA operational RRFS/REFS](https://registry.opendata.aws/noaa-rrfs-ops/) · [Kalshi public historical API](https://docs.kalshi.com/getting_started/historical_data) · [Kalshi NYC index rules](https://assets.kalshi.com/contract_terms/NYCWINDEX.pdf) · [Kalshi daily temperature rules](https://assets.kalshi.com/contract_terms/GLOBALTEMPERATURE.pdf)
