# ChronoKalshi

ChronoKalshi builds a historical weather and prediction-market data lake for Central Park (KNYC) and eight surrounding ASOS stations. It preserves native observations, archived forecast initializations where supplied, contract terms and settlement values, and the timestamps needed to prepare empirical temperature trajectories.

Open [01_weather_data_exploration.ipynb](01_weather_data_exploration.ipynb) for the interactive analysis. The [availability report](docs/data_availability.md) records what was acquired, including gaps and failed downloads. Data files are local under `data/`.

## Run the pipeline

```powershell
python -m pip install -e .
python -m chronokalshi geography --environmental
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
python -m chronokalshi residuals --start 2024-06-01 --end 2024-09-01
python -m chronokalshi report
python -m chronokalshi notebook
python -m unittest discover -s tests -v
```

Historical defaults, providers, variables, station-specific options, and feature horizons are in [config/history.toml](config/history.toml). Date ranges use inclusive starts and exclusive ends. Run source backfills independently and split large backfills by calendar period. For IEM observations, pass `--stations KNYC KLGA` or add `[observations.minute.stations.KNYC]` with a `start` and `end` in TOML. For provider forecast products, see the per-model settings under `nwp.models`. The CLI accepts `--lake` and `--config` before the subcommand.

Use the native HRRR Zarr archive for complete leads in each selected initialization and indexed GRIB for earlier runs or fields absent from Zarr. These examples make the download size predictable.

```powershell
python -m chronokalshi nwp hrrr-zarr --start 2024-07-01 --end 2024-07-03 --cycles 0
python -m chronokalshi nwp hrrr-grib --start 2014-10-01 --end 2014-10-03 --cycles 0 --leads 1 6 12 --fields temperature_2m
python -m chronokalshi nwp gefs --start 2024-07-01 --end 2024-07-02 --cycles 0 --leads 6 12 24 --fields temperature_2m
```

On Windows, install ecCodes with a working native library for the GRIB commands. Set `ECCODES_DIR` to the ecCodes `Library` directory, and set `ECCODES_DEFINITION_PATH` if its definitions live outside the installation. The Zarr collector uses Numcodecs and reads only the chunks intersecting the requested point locations. The GRIB collector downloads selected indexed messages and extracts the nearest native cells.

## Storage and schemas

| Layer | Contents |
| --- | --- |
| `data/raw` | Exact source responses, rules PDFs, indexed GRIB messages, local HRRR Zarr chunks, and request manifests with URLs, byte sizes and ingestion time |
| `data/normalized/observations` | Source, station and UTC-month partitions. Primary key is station, observation time and report identity within the source. |
| `data/normalized/nwp` | Source, model and month partitions. Primary key is station, valid time, run identity and member within the product. |
| `data/normalized/daily` | Official NWS CLI product records and NOAA GHCN-Daily records for KNYC. CLI rows preserve issue time and product identifier. |
| `data/normalized/kalshi` | Series, events, market terms, trades, candles and expiration values. Event and ticker IDs are retained. |
| `data/derived` | Causal station histories, regional and directed-edge features, forecast residuals, ensemble summaries, sampled daily targets, exact-horizon labels, and the reconstructed NYC index |
| `data/metadata` | Verified IEM station inventory, directed edges, coverage, missingness, and failed-download records |
| Future model-ready layer | A downstream consumer can join timestamped histories, labels, and optional covariates from Parquet through a selected time window. |

The raw cache and normalized outputs are independent of Kalshi coverage. The writer validates required keys, deduplicates within a partition, takes an interprocess lock and atomically replaces the Parquet file. Request manifests and partition checkpoints support restart. Run again to retry failed partitions and use `--refresh` when revising a recent window or replacing a cached source response. The event journal in `data/ingest.jsonl` records individual requests, normalization success, and exceptions.

### Observations and settlement targets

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

Station features are computed from eligible observations at or before each grid time. Temperature state carries a source tag and sample age. Native temperature state expires after five minutes and METAR state after 75 minutes by default. Rolling statistics count imported observations on their available minute, with trailing windows up to 48 hours. Other columns identify missing data and exact samples. Supervised labels use exact observed endpoints at 5 minutes through 24 hours and preserve a common base timestamp for future trajectory work.

The directed station graph uses east and north displacements, WGS84 distance and bearing, and elevation differences. Dynamic edges project wind flowing **toward** the destination, with advection time available for projected speeds of at least 0.5 m/s. Regional temperature gradients are descriptive spatial slopes across station locations. WorldCover built-up fraction is a proxy for impervious area. Water fractions in 2 km sectors and a broad coastline bearing characterize exposure. Natural Earth coastline resolution limits the interpretation of local estuary distances. Terrain features sample neighborhood elevations on a 3×3 grid. [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) · [Natural Earth coastline](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-coastline/) · [Open-Meteo elevation](https://open-meteo.com/en/docs/elevation-api)

The station table carries both IEM and GHCN-Daily inventory coordinates and elevations where available. The point queries and station graph use IEM coordinates and elevations. [NOAA GHCN-Daily station inventory](https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt)

The fractional-impervious tile download requires a requester-pays AWS account. The public MRLC coverage service failed during its TLS handshake in this session. The environmental table uses the measured WorldCover built-up land fraction as the impervious-surface proxy. [USGS Annual NLCD access](https://www.usgs.gov/centers/eros/science/annual-nlcd-data-access)

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
