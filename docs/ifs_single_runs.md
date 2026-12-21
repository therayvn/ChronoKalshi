# IFS HRES historical single runs

Run the commands from the repository root. They use the station registry and coordinates in the configured lake. For a new lake, populate the registry with `python -m chronokalshi geography` first.

```powershell
python -m chronokalshi ifs-single-runs
python -m chronokalshi ifs-single-runs --apply --max-phase 2
```

The first command estimates coverage and quota without contacting Open-Meteo. The second backfills hourly 2-meter temperature at leads 0–23 from the 00 and 12 UTC runs in `config/history.toml`. Phase 1 prioritizes KNYC across the archive. Phase 2 uses remaining quota for other registered stations. Those requests group stations by initialization and favor stations with more local observation coverage. `--apply` alone runs Phase 1. Phases 3 and 4 explicitly enable additional variables at KNYC and then at the other stations. `--max-requests` caps HTTP attempts for an invocation, including retries.

## Archive coverage and quota

Open-Meteo documents the native 9 km ECMWF IFS HRES archive from March 14, 2024 with 00, 06, 12, and 18 UTC cycles. This pipeline uses `models=ecmwf_ifs` and checks the cycles selected by `cycle_hours`. Live probes confirmed 00 and 12 UTC on the first day. The preceding 18 UTC cycle and the first day's intermediate cycles returned explicit unavailability. [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)

One 24-hour KNYC temperature run costs an estimated one call. The API accepts one initialization per request. Multiple coordinates share an HTTP request and each location contributes its own weight. The pricing calculator uses a per-location minimum of one call and fractional weights for larger variable counts or date ranges. Grouping additional variables can save quota because separate calls would each incur the minimum. The estimate counts all HTTP attempts locally and reports an upper bound on usable runs because archive gaps and retries consume attempts. [Open-Meteo pricing and call calculator](https://open-meteo.com/en/pricing)

The `[ifs_single_runs]` settings in `config/history.toml` set rolling minute, hour, and 24-hour budgets and a UTC calendar-month budget. Defaults leave headroom below the published free limits. Keep deployments that share an API allowance on the same ledger or set their budgets to account for calls from other applications. For a paid subscription that includes Single Runs, set `customer_api = true`, supply `OPEN_METEO_API_KEY`, and set budgets that fit the subscription. The database under `data/checkpoints/ifs_single_runs/` records the initialization, phase, station and variable lists, estimated call weight, and result of each attempt. An interrupted reservation remains charged. Repeating the command skips complete cached data, checks deferred gaps when due, and resumes at the highest incomplete phase. Explicit historical gaps are rechecked every 30 days by default. Recent incomplete temperature runs can hold back later phases until the archive has had time to publish them. HTTP 429 pauses requests across invocations until the provider's `Retry-After` expires, with a one-hour fallback when the header is missing. [Open-Meteo pricing](https://open-meteo.com/en/pricing)

## Parquet and point-in-time replay

`data/normalized/nwp_single_runs/model=ifs/month=YYYY-MM/rows.parquet` is partitioned by UTC **initialization** month. The unique key is initialization, station, variable, and lead hour. Each row preserves its valid UTC time, native unit, and requested coordinates. The `availability_basis` field records whether operational availability was reported, estimated, or treated as retrospective. Missing values remain gaps in the trajectory. Matching initialized rows from the previous local Single Runs ingestion are imported within the configured horizon. Stitched rows are used only for the notebook's coverage comparison.

The API response gives an initialization and hourly valid times. For the general Single Runs archive period starting April 2, 2026, ingestion estimates availability at initialization plus eight hours by default. The estimate uses a buffer above Open-Meteo's typical four-to-six-hour range for global runs. Older IFS rows are treated as retrospective unless the local source has a recorded release timestamp. Open-Meteo identifies the early archive as including Cycle 49R1 hindcasts. A null `available_time_utc` preserves that distinction. An eight-hour lag is a replay assumption and cannot verify what an operational consumer actually received. Changing the lag applies to newly written rows. [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)

For Full GNN, use an experiment config with `provider = "single_runs"`, `models = ["ifs"]`, and `fields = ["temperature_2m"]`. The provider uses the latest eligible initialization as of each issuance and draws the next 24 hours from that cycle. The 24-hour backfill covers the first day after initialization. Later valid hours without stored leads are masked. A `horizon_hours` of 48 covers the 12-hour cycle cadence, the eight-hour publication assumption, and the 24-hour replay window. The provider excludes retrospective IFS archive rows by default. Set `ifs_retrospective_lag_hours = 8` only for an explicitly retrospective experiment with simulated releases. [Full GNN guide](full_gnn.md)

The [monitoring notebook](../10_ifs_single_run_ingestion.ipynb) compares completeness for the 00 and 12 UTC cycles. A run is complete when all 24 hourly temperatures are present. The notebook shows station totals, monthly completeness by cycle, KNYC gaps and lead coverage, and the remaining quota.

Weather data is provided by Open-Meteo and ECMWF under CC BY 4.0. ChronoKalshi reshapes the hourly forecasts and adds inferred availability and lead times. [Open-Meteo data attribution](https://open-meteo.com/en/pricing)
