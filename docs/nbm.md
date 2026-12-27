# National Blend of Models data

The NBM lake preserves initialized NOAA forecasts for Central Park and the eight stations listed in `config/history.toml`. Ingestion and dataset preparation run independently of the existing Crazy 8, XGBoost, and GNN jobs. The commands below acquire and verify data without fitting models.

## Source inventory

| Source | History and cadence | Content, availability, and acquisition |
| --- | --- | --- |
| NOAA Open Data GRIB2 | The first CONUS day prefix and sampled station forecasts are dated May 18, 2020. The inventory found 2,410 of 2,413 daily prefixes through December 25, 2026. October 23–25, 2020 are missing at the day-prefix level. Within-day coverage varies. | CONUS Lambert conformal grid, approximately 2.5 km. Core runs are normally hourly. Many variables have hourly projections through F36, three-hourly through F192, and six-hourly projections through F264. QMD availability depends on version, field, cycle and projection. Indexed temperature extremes can include P01–P99, mean, standard deviation, and temperature threshold probabilities. Use the object and index inventory for each run. [AWS registry](https://registry.opendata.aws/noaa-nbm/) · [NOAA product inventory](https://www.nco.ncep.noaa.gov/pmb/products/blend/) · [v4.2 elements](https://vlab.noaa.gov/documents/6609493/7858320/2024-05-09_NBMv4.2.pdf/) |
| NOAA Open Data station text | May 18, 2020 verified. NBH and NBS are normally hourly. NBE, NBX and NBP fields and station coverage vary by cycle. | Station cards include NOAA's closest usable grid point. They preserve the expected native bulletin horizons and their sparse cells. Large national ASCII files include thousands of stations and normally have no station index. The reader streams cards and can stop once the requested stations are found. [Station products and schedules](https://vlab.noaa.gov/web/mdl/nbm-text-products) |
| NOAA Open Data COG | CONUS COG listings begin May 7, 2020 with precipitation. May 8, 2020 is the first sampled date with usable temperature COGs. Version and cycle directories are explicit. Some nominal runs have no matching COG objects. | COGs retain separate initialization and valid time. Temperature COGs sampled here encode whole °F. The v4.2 and v5.1 max/min archives expose 15 selected percentile levels spanning P01–P99, mean, standard deviation, and threshold fields in qualifying cycles. HTTP ranges retrieve the TIFF metadata and blocks intersecting the stations. Use native GRIB2 for additional levels or original precision. [AWS COG registry](https://registry.opendata.aws/noaa-nbm/) |
| NOAA NCEP NOMADS | The public listing showed a rolling one- to two-day archive. | Operational core/QMD GRIB2, indices and station text. The ingestion command can use this endpoint when the AWS archive is delayed. The NOMADS GRIB subset service can perform regional filtering, but indices and COG ranges work with the long-term AWS archive. [MDL download guide](https://vlab.noaa.gov/web/mdl/nbm-download) |
| NOAA MDL monthly station archive and historical viewer | MDL reports archives from at least May 2020 and has withdrawn the public monthly station archive. The listed daily URLs point to AWS. | MDL's station bulletin pages and viewer document products and offer current per-station viewing. No separate publicly verified multi-year point-by-initialization archive was identified there. Developmental runs are excluded from training inputs. [MDL station archives](https://vlab.noaa.gov/web/mdl/nbm-text-archives) · [MDL version documentation](https://vlab.noaa.gov/web/mdl/nbm-documentation) |
| NOAA NCEI, Iowa Environmental Mesonet, and public mirrors | No independent deeper KNYC NBM temperature archive was verified. | The NCEI weather and climate model catalog and IEM archival directory were checked. NCEP operational NOMADS is the verified NOAA distribution endpoint. Stitched historical forecast APIs do not qualify for this pipeline. [NCEI weather and climate models](https://www.ncei.noaa.gov/products/weather-climate-models) · [IEM archive directory](https://mesonet.agron.iastate.edu/archive/) |

| Card | Native trajectory | Main fields |
| --- | --- | --- |
| NBH | Hourly, nominal F01–F25 | Temperature, dew point, cloud, wind, gust, precipitation, and available spread or solar fields |
| NBS | Three-hourly, nominal F06–F72 | Temperature and dew point trajectories, native maxima/minima and their spread, sky, wind, precipitation, and other available surface fields |
| NBP | Nominal 12-hourly slots extending as far as F264, depending on cycle/version | Five station quantiles (P10/P25/P50/P75/P90), and mean/standard deviation where published. Older KNYC cards may contain wind and pressure quantiles while omitting temperature quantiles. |
| NBE / NBX | 12-hourly, nominal F24–F192 and F204–F264 | Extended deterministic and selected uncertainty fields |

The version calendar covers v3.2, v4.0, v4.1, v4.2, v4.3, v5.0, its July 2026 temperature/dew point correction and August 2026 Hawaii update, and v5.1. v4.0 added CONUS probabilistic extrema. v4.3 went operational on May 27, 2025 at 12 UTC after a postponement. v5.0 changed the CONUS native daily extrema output from every percentile to every fifth percentile plus the distribution endpoints. v5.1 changes the regional input blend to RRFS/REFS. Preserve the version in comparisons and use version-stratified checks when modeling revisions across operational upgrades. [NOAA version history](https://vlab.noaa.gov/web/mdl/nbm-versions) · [Updated v4.3 implementation notice](https://www.weather.gov/media/notification/pdf_2025/nbm_v4.3_scn_aaa.pdf) · [v5.0 percentile specification](https://vlab.noaa.gov/documents/6609493/49238069/NBM_v5.0_Percentiles_and_Exceedances.pdf) · [August 2026 service change](https://forecast.weather.gov/product.php?format=CI&glossary=0&issuedby=WSH&product=PNS&site=PUB&version=13)

## Inventory and collection

All ranges are half-open UTC dates. Use only the products, cycles and leads needed for the planned phase. Omitting `--apply` writes a plan and downloads no forecast payloads. A GRIB plan with `--exact` reads the indices and reports the actual size of the selected messages. A COG plan reports full-object bytes as an upper bound.

```powershell
python -m chronokalshi.nbm inventory --end 2026-12-27
python -m chronokalshi.nbm backfill --start 2024-12-14 --end 2024-12-15 --products qmd --stations KNYC --cycles 0 --leads 30 --exact
python -m chronokalshi.nbm backfill --start 2024-12-14 --end 2024-12-15 --products qmd --stations KNYC --cycles 0 --leads 30 --apply --max-bytes 200000000
python -m chronokalshi.nbm backfill --source cog --start 2024-12-15 --end 2024-12-16 --products cog_qmd --stations KNYC --cycles 0 12 --leads 18 30 --apply --max-bytes 10000000
python -m chronokalshi.nbm backfill --start 2026-10-15 --end 2026-10-16 --products NBP NBH NBS --cycles 0 1 12 --apply --max-bytes 300000000
python -m chronokalshi.nbm update --products NBP NBH NBS --apply --max-bytes 250000000
python -m chronokalshi.nbm update --source nomads --products NBP NBH NBS --stations KNYC --apply
python -m chronokalshi.nbm coverage
```

Order products by acquisition priority. Start with KNYC QMD maxima and KNYC NBH/NBS, expand to the existing station network and higher-resolution core leads, then add NBE and NBX. `--scope temperature` adds instantaneous temperatures to a GRIB or COG retrieval. `--scope surface` selects the broader supported surface field set. `--all-leads` allows core forecasts past F36 at native intervals. Files with no selected messages are recorded separately from failed or absent files.

Native GRIB requires ecCodes. On Windows use the same DLL and definitions configuration as the repository's HRRR collector. Each GRIB range must return HTTP 206, the exact content range and complete message boundaries. Adjacent relevant messages share a range request. COG reads use a bounded, cached 16 KiB page reader. The point decoder records station and grid coordinates, known elevations, geodesic distance and extraction method. A supplied exact-grid land mask takes priority. Starting with October 29, 2022 initializations, the existing local ESA WorldCover tile can distinguish land candidates within the nearest four cells. An unverified coastal cell is flagged in its extraction method. Use `--neighbors` to retain other candidate cells and `--elevation` for compatible orography. Static GRIB inputs use matching GRIB grid identifiers and COG inputs require a matching raster grid. [ESA WorldCover release history](https://esa-worldcover.org/en/about/about)

### Costs and retry

- The December 15, 2024 five-cycle NBH/NBS/NBP plan totaled 359 MB at the source. Extrapolating those file sizes to all 24 cycles gives approximately 1.7 GB/day or about 4.1 TB for the 2,410-day inventory before early stream termination. At 10 MB/s that is roughly 114 transfer hours before request and decode time. Actual totals vary by cycle and version.
- One December 2024 native max-temperature window took 163.8 MB of selected GRIB message bytes. The data yielded 99 quantiles, eight exceedance or below-threshold probabilities, a mean, and a standard deviation. Extending full-density GRIB extraction to multiple windows and cycles per day requires a separate bandwidth and runtime estimate.
- A 100-object COG sample on December 15, 2024 used 4.7 MB of range payloads against 67.2 MB of full object sizes. The December 2026 sample used 15.5 MB for 306 objects. At four cycles a day and similar selection and block layout, COG bandwidth would be roughly 25 GB over the inventoried period. COG processing is also constrained by the number of object requests and by sparse archive periods.
- The byte cap applies per invocation. It counts reserved content lengths for text and selected ranges or pages for gridded data. Listing/index metadata is additional. Use bounded dates for repeated runs. Payload grids stay in memory and the normalized point Parquet compresses with Zstandard.
- Rerun the same dates and selections to resume. Per-cycle and per-object manifests record successes, absent listings, partial station coverage, retrieval errors and deferrals. Successful objects are skipped for the same selection. `--refresh` checks the upstream data again. Per-cycle Parquet writes and manifest updates are serialized and atomic individually. A restart after an interrupted write can re-read the unfinished cycle safely. `data/nbm/acquisition_*.parquet` records request results including work deferred by the invocation cap.

## Point-in-time contract

`data/normalized/nbm/product=<product>/month=<UTC-init-month>/*.parquet` contains native long rows. The columns retain source URL, source object modification time and ETag, run initialization, enforced availability, nominal valid time, lead minutes, and native window start and end. GRIB rows retain message offsets and probability threshold units and comparators. Text fields with unresolved units retain the native numeric value and card identifier.

The historical availability clock is the source object's `Last-Modified` stamp when later than initialization. It is a conservative timestamp from the archived distribution path. An earlier NOAA dissemination or overwritten object may have been available previously. The rewritten May 18, 2020 sample has about a 39-hour delay; it cannot be used before its recorded availability. Without reliable object metadata, floors are +2 hours for text, +3 hours for core, and +12 hours for QMD. If NOMADS lacks a usable timestamp for a live observation, time of retrieval also bounds eligibility. The source and basis remain visible on each row.

The feature layer selects the latest usable initialization by station, product and issuance, after applying availability to individual objects and a configurable age limit. It compares a previous eligible run on identical forecast valid timestamps or extrema windows. A nominal valid time can be ahead of the issuance even though the forecast record was available then. Authoritative CLI labels, retrospective observed maxima, and later Kalshi settlements are kept outside the experiment predictor tables. Actual observations used for features must have both event and availability timestamps on or before issuance. Missing receipt stamps use an explicit 15-minute delay. Audit checks reject forecast, comparison, observation or price provenance later than issuance.

IFS HRES comparisons use the initialized operational archive beginning April 2, 2026, with its established eight-hour floor for estimated releases. Native HRRR and initialized RRFS/GFS comparisons use reported availability where present, otherwise +3, +6 and +6 hours respectively. The cross-model trajectory files carry that basis and use exact common valid times. Model spread differences require comparable published spread fields, which are sparse in the existing deterministic model lake.

## Daily maximum and settlement

The KNYC CLI day begins at 05:00 UTC and ends at 05:00 UTC the next day throughout the year. It appears as midnight-to-midnight in EST and 01:00-to-01:00 in EDT. NBM station cards assign a nominal 00 UTC slot to maximum temperature covering 12 UTC through 06 UTC the next day. The minimum slot is nominally 12 UTC and covers 00–18 UTC. Native GRIB supplies the window through the message step. COG QMD extremes carry the native 06/18 UTC window end in the object name. The sampled legacy deterministic COG extrema use the nominal 00/12 UTC slots. The 18-hour daytime maximum omits the early CLI hours and includes one hour after the end of the settlement day. Overnight maxima can move the targets apart. [NWS CLI observation period](https://www.weather.gov/lot/weather_observations_faq) · [NOAA station cards v4.0](https://vlab.noaa.gov/web/mdl/nbm-textcard-v4.0) · [NOAA station cards v5.0](https://vlab.noaa.gov/web/mdl/nbm-textcard-v5.0) · [Kalshi Central Park contract terms](https://kalshi-public-docs.s3.amazonaws.com/contract_terms/NHIGH.pdf)

The native distribution retains its quantiles, moments, thresholds, source windows and release time. The integer distribution interpolates between native quantiles and puts unquoted tail mass at the outer published values. Mass is integrated at half-degree boundaries using `floor(temperature + 0.5)`, then summed into the actual listed inclusive integer buckets. The optional running-high floor transfers mass below the floor to the floored outcome using `max(forecast, observed floor)`. The floor is derived only from available contiguous five-minute windows of minute observations, with a one-degree safety margin for reporting precision. The unadjusted raw observed high is a separate feature. Realized native-window verification requires observations in at least 90% of its hourly bins and uses a sampled maximum. CLI measures a different, officially reported daily high.

The exported probability scores identify the raw native-window score and a window-matched or proxy settlement score. A proxy retains the differing source window and its relationship to the settlement day. Its CRPS and listed-bucket Brier score measure the proxy against settlement and do not establish equivalence. Prices are limited to available pre-close quotes or trades from the audited local event histories. Only complete listed partitions and confirmed outcomes contribute to price comparisons.

## Preparing architecture inputs

```powershell
python -m chronokalshi.nbm prepare --start 2026-10-15 --end 2026-10-17
python -m chronokalshi.nbm prepare --start 2024-12-14 --end 2024-12-18
python -m chronokalshi.nbm prepare --start 2026-12-10 --end 2026-12-15
```

The default label-safe split follows the existing September 1, 2026 validation boundary and October 1, 2026 test boundary. Earlier available dates can contribute to independent NBM training. Pass explicit chronological boundaries for a longer standalone holdout after filling coverage. At a split boundary, include only earlier training or validation examples whose window end and label release precede the next partition's first issue.

The tables under `data/nbm/prepared` contain issue metadata, station features, long native trajectories, raw selected probability rows, per-window probability summaries, spatial joins, cross-model matches, independent targets and score diagnostics. The sample table records both the maximum usable cohort by configuration and intersections for common weather samples and common weather-plus-market samples. Boolean availability features preserve partial observations and partially populated model fields. Model comparisons should use a fixed common sample across models being compared and count both independent climate days and issuance rows.

`chronokalshi.nbm.datasets.experiment(root, start, end, name, cohort="maximum")` returns predictors and labels separately. An experiment can join named causal Crazy 8 weather columns using `crazy8_columns`. Use the archived baseline feature pipeline and identical issue keys for incremental Crazy 8 comparisons. Static and multi-hop GNNs can consume the station and spatial tables with their existing `station` ordering and directed edge metadata. `chronokalshi.nbm.features.graph_tensor` returns a native issue × station × lead × variable tensor and a matching missingness mask. The XGBoost and standalone benchmarks can use feature-table joins on `day, issue_at`, selecting KNYC and the intended product and lead or window. Preserve the same issue schedule in training and operational inference.

Start future evaluation with standalone NBH and raw native QMD benchmarks on paired issue times. Evaluate the settlement proxy separately against the correctly listed Kalshi buckets. Once the common sample spans more seasons and the intended holdout, test Crazy 8 + NBH and Crazy 8 + NBP individually before combining the feature sets or training a residual or graph model.

Open [24_nbm_data_audit.ipynb](../24_nbm_data_audit.ipynb) to review availability, point-in-time coverage, forecast windows and trajectories, probabilistic diagnostics, and sample counts. `NBM_LAKE`, `NBM_AUDIT_START`, `NBM_AUDIT_END` and `NBM_EXAMPLE_DAY` select the local audit scope.

## Verified pilot as of December 26, 2026

The dates below are the first and last acquired initializations for each product. They span discontinuous pilot samples. The daily-prefix inventory is broader than the acquired point data.

| Product | First acquired UTC day | Last acquired UTC day | Runs | Stations | Variables | Rows |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NBH | 2020-05-18 | 2026-12-26 | 17 | 9 | 31 | 115,010 |
| NBS | 2020-05-18 | 2026-12-26 | 17 | 9 | 29 | 94,238 |
| NBP | 2020-05-18 | 2026-12-26 | 11 | 9 | 9 | 31,498 |
| NBE | 2024-12-15 | 2024-12-15 | 3 | 9 | 19 | 10,386 |
| NBX | 2024-12-15 | 2024-12-15 | 3 | 9 | 19 | 4,050 |
| Native QMD GRIB2 | 2024-12-14 | 2026-12-12 | 2 | 1 | 2 | 172 |
| COG QMD | 2024-12-15 | 2026-12-12 | 8 | 1 | 2 | 406 |
| COG core | 2020-05-08 | 2026-12-12 | 12 | 9 | 3 | 828 |

The normalized sample has 256,588 rows in about 2.4 MB of Parquet. This includes v4.2's full 99-level native maximum-temperature panel and v5.1's 21 native levels for both extrema. The F26–F36 COG pilot includes the selected cells and three neighboring cells per station. The previously identified gaps, uneven product coverage, occasional archive republishing, and mismatch between NBM and the climate day constrain the pilot. Coverage remains well short of a continuous multi-year training sample or a full-year test sample.

| Chronological partition | Usable CLI dates with at least one NBM predictor | Distinct climate dates |
| --- | --- | ---: |
| Training | May 8–19, 2020 and December 14–17, 2024 | 16 |
| Validation | September 16–18, 2026 | 3 |
| Test | October 15–16 and December 10–14, 2026 | 7 |

The prepared data occupies about 7.1 MB of Parquet and overlaps the Crazy 8 weather inputs, audited Kalshi prices, and initialized IFS HRES, HRRR, RRFS and GFS temperatures. The common weather test cohort contains 126 issue times across five climate dates. Requiring complete eligible market prices reduces it to 25 issue times across the same five dates. The executed notebook and `data/nbm/prepared/pilot_sample_counts.parquet` report both common and maximum sample counts. They support integration and leakage checks. A native benchmark or incremental-skill conclusion requires a larger chronological sample.
