"""Versioned feature requirements and intended live data contracts."""

import pandas as pd

A = "available"
P = "partially available"
D = "derivable"
M = "missing"
U = "unavailable from public sources"
ARCHITECTURES = ["XGBoost", "LightGBM", "Chronos", "TCN", "STGNN", "Hybrid MOS + residual"]

# Each feature carries its raw input contract and its live fallback. Update and
# latency are planning assumptions where the archive does not supply receipts.
FEATURES = [
    ("native_temperature", P, "observed", "IEM ASOS / NOAA 6406 temperature", "Synoptic HF-ASOS/MADIS where station coverage is verified", "1 min", "1 min, experimental", "1 min", "Synoptic reports 2–5 min at provider; measure local receipt", "up to 72 h", "public METAR grid at coarser cadence", "yes"),
    ("routine_temperature", A, "observed", "IEM METAR/SPECI, GHCNh", "Aviation Weather METAR/SPECI or IEM", "irregular hourly + specials", "irregular hourly + specials", "arrival", "measure on receipt", "up to 72 h", "expire last value, expose mask", "yes"),
    ("temperature_tendency_acceleration", D, "derived", "temperature, timestamps", "same live temperature reports", "1–60 min grid", "5–60 min if feed supports", "on grid", "upstream", "up to 72 h; acceleration needs two lags", "mask missing lag endpoints", "yes"),
    ("rolling_and_ewm_temperature", D, "derived", "temperature, timestamps", "same live temperature reports", "1–60 min grid", "5–60 min if feed supports", "on grid", "upstream", "5 min–72 h", "count real samples; mask and keep age", "yes"),
    ("diurnal_seasonal_anomalies", D, "derived", "past station temps, UTC/local calendar", "versioned statistics fitted on past training dates", "hour × season", "hour × season", "periodic baseline refresh", "precomputed", "multiple historical seasons", "use station/group fallback", "yes"),
    ("humidity_and_dewpoint", P, "observed/derived", "temp_f, dewpoint_f, rh_pct", "METAR and candidate native feed", "1 min / hourly", "hourly + specials", "arrival", "measure on receipt", "5 min–72 h", "derive RH from same report dew point and temperature", "yes"),
    ("wind_vectors_and_turning", P, "observed/derived", "wind_kt, wind_from_deg, gust_kt", "METAR and candidate native feed", "1 min / hourly", "hourly + specials", "arrival", "measure on receipt", "5 min–72 h", "keep calm, mask direction or gust when absent", "yes"),
    ("pressure_and_tendency", P, "observed/derived", "station_pressure_inhg, slp_hpa, altimeter_inhg", "METAR altimeter/SLP; native feed for station pressure", "1 min / hourly", "hourly + specials", "arrival", "measure on receipt", "5 min–72 h", "use same-product tendency; distinguish pressure datums", "yes"),
    ("cloud_cover_and_ceiling", P, "observed", "METAR skyc1–4/skyl1–4; GHCNh sky/ceiling", "METAR/SPECI sky layers", "hourly + specials", "hourly + specials", "arrival", "measure on receipt", "5 min–72 h", "distinguish clear from missing ceiling", "yes"),
    ("native_cloud_layers", M, "observed", "sampled NCEI 6405/6406 files do not supply cloud layers", "candidate native feed", "native 1 min if acquired", "unverified", "unverified", "unverified", "up to 72 h", "use METAR and GHCNh cloud reports with age", "conditional"),
    ("precipitation_and_visibility", P, "observed", "precip_1min_in, precip_1h_in, visibility_mi, visibility coefficients", "METAR/SPECI; native where verified", "1 min / hourly", "hourly + specials", "arrival", "measure on receipt", "5 min–72 h", "keep trace flag and accumulation period; mask missing", "yes"),
    ("observation_freshness_and_masks", D, "derived", "observed_at, received_at, source, report identity", "live observations plus local receipt log", "event timestamp; historical receipts sparse", "receipt/event", "arrival", "known on ingest", "5 min–72 h", "audit event-time proxy when historical receipt is missing", "yes"),
    ("historical_provider_receipts", U, "observed", "archive lacks operational station arrival/correction ledger", "prospective local receipt log", "unavailable", "per arrival", "arrival", "known on ingest", "as needed", "event-time sensitivity or cohort exclusion", "conditional"),
    ("station_spreads_and_gradients", D, "derived", "eligible station temps, pressure, dew point; station geometry", "same eligible observations and static graph", "1–60 min grid", "5–60 min if feed supports", "on grid", "upstream", "instant to 72 h", "mask unavailable edges; use rank-checked spatial fits", "yes"),
    ("lead_lag_and_regime", D, "derived", "station temperature, wind, RH, pressure/cloud, past timestamps", "same observations and initialized NWP", "1–60 min grid", "15–60 min", "on grid", "upstream", "1 h–72 h and past baseline", "past-only rolling estimator with support counts", "yes"),
    ("solar_daylight_climate_clock", D, "derived", "latitude, longitude, UTC climate date at UTC−05", "astronomical calculation and contract rules", "1–60 min grid", "1–60 min", "on grid", "known in advance", "none", "retain exchange deadline as a separate field", "yes"),
    ("running_intraday_maximum", D, "derived", "eligible KNYC temperature reports, climate-day boundary", "same live KNYC reports", "event / 1 min", "arrival / configured grid", "arrival", "measure on receipt", "current climate day", "report observed max, sample count, age and source", "yes"),
    ("station_geometry_and_type", A, "static", "IEM and NOAA inventories", "versioned station metadata", "site epoch", "site epoch", "metadata change", "precomputed", "none", "preserve coordinate disagreements and epoch tags", "yes"),
    ("land_cover_and_urbanization", A, "static", "ESA WorldCover 2021, built-up, vegetation, water and setting", "versioned GIS layers", "10 m raster / 2 km buffer", "static", "layer release", "precomputed", "none", "mask missing fractions; preserve vintage", "yes"),
    ("fractional_impervious", P, "static/estimated", "USGS NLCD point-sampled fraction where available; WorldCover built-up proxy", "NLCD or versioned proxy", "2 km buffer", "static", "layer release", "precomputed", "none", "retain point support, vintage and proxy indicator", "yes"),
    ("coastal_terrain_marine_exposure", A, "static", "Natural Earth coastline, DEM, directional water fractions", "versioned local GIS extract", "station buffer/sector", "static", "layer release", "precomputed", "none", "retain coastline and terrain resolution labels", "yes"),
    ("station_epoch_history", P, "static", "GHCNh station coordinates per report, NWS site history", "station metadata plus relocation log", "report/epoch", "on site change", "metadata release", "provider dependent", "multi-year", "retain era and exclude ambiguous joins", "conditional"),
    ("directed_graph_geometry", D, "static/derived", "station coordinates, elevation, buffer fractions", "same static GIS and directed edge table", "72 directed links", "static", "metadata change", "precomputed", "none", "select nearest neighbors plus KNYC incoming edges", "yes"),
    ("dynamic_graph_advection", D, "derived", "causal node states and bearings", "same causal node states", "1–60 min grid", "15–60 min", "on grid", "upstream", "instant to 72 h", "mask calm/headwind travel time and missing endpoints", "yes"),
    ("initialized_nwp_surface_temperature", P, "forecast", "HRRR Zarr/GRIB, IFS/GFS/RRFS Single Runs, GEFS", "same named operational run feeds", "hourly; sparse native leads by archive", "provider-specific lead grid", "model cycle", "HRRR init eligible in this audit; measure live arrival", "future to day end; cache prior runs", "use previous eligible run with age and mask", "yes"),
    ("nwp_moisture", P, "forecast", "2 m dew point, RH and temperature", "initialized model points", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "derive RH only from unit-normalized matching run/lead", "yes"),
    ("nwp_solar_cloud_and_energy", P, "forecast", "shortwave, longwave, clouds, skin temp; terrestrial radiation is astronomical", "initialized model points", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "mask missing fluxes and interval semantics", "yes"),
    ("nwp_wind_advection", P, "forecast", "10 m and 850 hPa wind, pressure", "initialized model points", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "use available wind level with a provenance flag", "yes"),
    ("nwp_mixing_stability_inversions", P, "forecast/derived", "PBL height, 2 m and 850 hPa temps; vertical inversion profile sparse", "initialized surface and pressure levels", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "mask inversion depth; use documented stability proxies", "yes"),
    ("nwp_marine_influence", P, "forecast/derived", "onshore wind, water fractions, land–water contrast; SST missing locally", "initialized model points and optional marine grids", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "use onshore/upwind water proxies with masks", "yes"),
    ("nwp_soil_snow_precip", P, "forecast", "soil T/moisture, snow depth/cover, precip; depth and window metadata", "initialized model points", "hourly / by lead", "by lead", "model cycle", "provider dependent", "to day end", "mask missing; preserve accumulation intervals and soil depth", "yes"),
    ("ensemble_dispersion", P, "forecast/derived", "GEFS member IDs and matched lead; ensemble mean insufficient", "GEFS/REFS member forecasts", "sparse cycles/leads", "by lead and member", "ensemble cycle", "measure member arrival", "same valid time/lead", "record member count; omit under-supported dispersion", "yes"),
    ("nwp_revisions_and_disagreement", D, "derived", "same-valid successive init, matched eligible models", "versioned NWP run cache", "hourly when both runs overlap", "by lead", "new eligible run", "last required run arrival", "previous two or more cycles", "mask missing comparison and record grid provenance", "yes"),
    ("nwp_observation_residuals", D, "verification/derived", "initialized station forecasts, valid/receipt times, ASOS verification", "prior forecasts plus verified observations", "by model/station/lead", "by lead", "verifying report arrival", "verification and availability lag", "prior days/cycles", "mask until verification is available; partition by model and lead", "yes"),
    ("residual_tendency_spread_covariance", D, "derived", "lagged verified residuals, stations, lead and weather regime", "causal residual buffer", "by model/lead; sparse combinations", "hourly or cycle", "verification arrival", "upstream", "hours–seasons", "report pair support; use rolling causal estimates", "yes"),
    ("out_of_fold_station_forecasts", M, "forecast", "requires future Stage B time-ordered model output", "future fitted Stage B station models", "absent", "by lead", "model cycle", "unverified", "archived runs and split metadata", "use raw initialized NWP for Stage C baseline", "conditional"),
    ("market_trades_quotes_liquidity", P, "market observation", "trade timestamps, candle bid/ask/volume/open interest", "Kalshi trades, candles and prospective quote snapshots", "tick / 1–60 min aggregates", "tick / requested cadence", "event / candle close", "measure live receipt; historical aggregation", "1 min–24 h", "mask stale quotes; retain observed zero volume and source", "yes"),
    ("market_orderbook_depth_history", U, "market observation", "public historical API lacks full depth snapshots", "prospective authorized order book feed", "unavailable", "snapshot/event", "arrival", "unverified", "as needed", "use public historical top bid/ask fields", "conditional"),
    ("contract_terms_calendar_strikes", P, "market metadata", "Kalshi market rules, strike fields, open/close/settlement", "Kalshi market metadata as published", "per contract", "per contract", "metadata change", "measure on receipt", "active event", "validate missing strikes against disclosed subtitle and archive rule", "yes"),
    ("market_implied_distribution_moments", P, "derived", "simultaneous observed quotes, exhaustive strikes and tail conventions", "synchronized exchange quotes", "candle close or trade time", "quote snapshot", "quote arrival", "upstream", "current event + quote age", "use interval probabilities with feasible book; moments need explicit tails", "yes"),
    ("market_weather_reaction", D, "derived", "market timestamps, weather receipt, eligible NWP revisions", "market plus weather and NWP receipt logs", "minute / tick", "arrival", "new event", "historical receipt often unknown", "1 min–24 h", "qualify as event-time study when receipt is missing", "yes"),
    ("official_sampled_hourly_index", P, "label/observation", "KXTEMPNYCHS expiration values with target hour", "published canonical index or contract settlement", "contract hours", "provider dependent", "publication/settlement", "underlying minute unavailable in archive", "active index hour", "retain event, selected minute if supplied, and availability separately", "conditional"),
    ("continuous_canonical_index_history", U, "market observation", "continuous provider minutes, receipts, offsets absent from public routes checked", "canonical provider archive if obtained", "unavailable", "minute if verified", "publication", "provider dependent", "as needed", "keep reconstructed index as its own series", "conditional"),
    ("reconstructed_hourly_index_input", P, "derived", "eight concurrent native IEM station temperatures", "candidate native station feed", "1 min on full membership", "unverified", "arrival", "weak live parity", "exact event minute", "mask missing membership", "conditional"),
    ("knyc_future_trajectory", P, "label", "native KNYC temp observations with exact timestamp masks", "subsequent archived observations for verification", "1 min native and binned hourly", "verification only", "after observation", "historical receipt mostly absent", "5 min–24 h", "mask missing endpoints; preserve full trajectory", "no"),
    ("official_knyc_daily_max", A, "label", "NWS CLINYC issue sequence; NOAA GHCN-Daily TMAX", "NWS CLINYC and its corrections", "daily climate date", "daily", "as issued", "after relevant measurement period; corrections possible", "daily", "preserve first, as-settlement and latest revision separately", "no"),
    ("official_kalshi_daily_max", P, "label", "Kalshi contract expiration values plus terms", "Kalshi settlement and contract rules", "daily contract date", "daily", "at settlement", "agreement-dependent", "daily", "fall back to separately labeled CLI for meteorological models", "no"),
    ("remaining_intraday_max_increase", D, "label", "official maximum minus issue-time observed maximum; trajectory labels", "verification only", "issue grid + daily", "verification only", "after settlement or CLI", "label lag", "daily", "retain sampling discrepancy flag and label provenance", "no"),
]


def registry():
    return pd.DataFrame(FEATURES, columns=["feature", "availability", "kind", "historical_source", "intended_live_source",
        "historical_resolution", "expected_live_resolution", "expected_update_frequency", "availability_delay",
        "lookback", "missing_data_fallback", "incremental"])


def requirements(features, model_readiness):
    general = {"routine_temperature", "observation_freshness_and_masks", "solar_daylight_climate_clock",
               "running_intraday_maximum", "knyc_future_trajectory", "official_knyc_daily_max",
               "remaining_intraday_max_increase", "initialized_nwp_surface_temperature"}
    essential = {
        "XGBoost": {"temperature_tendency_acceleration", "rolling_and_ewm_temperature", "station_spreads_and_gradients"},
        "LightGBM": {"temperature_tendency_acceleration", "rolling_and_ewm_temperature", "station_spreads_and_gradients"},
        "Chronos": {"native_temperature"},
        "TCN": {"native_temperature", "temperature_tendency_acceleration"},
        "STGNN": {"native_temperature", "station_geometry_and_type", "directed_graph_geometry", "dynamic_graph_advection",
                  "humidity_and_dewpoint", "wind_vectors_and_turning", "pressure_and_tendency"},
        "Hybrid MOS + residual": {"nwp_moisture", "nwp_observation_residuals", "residual_tendency_spread_covariance",
                                  "out_of_fold_station_forecasts"},
    }
    resolutions = dict(zip(ARCHITECTURES, ["15–60 min", "15–60 min", "60 min reference; optional 15 min",
        "5–60 min; 15 min example", "5–60 min; 15 min example", "hourly or native model leads"]))
    rows = []
    for architecture in ARCHITECTURES:
        for feature in features.itertuples(index=False):
            name = feature.feature
            rows.append(dict(architecture=architecture, feature=name,
                priority="essential" if name in general | essential[architecture] else "optional",
                stage="B/C" if name.startswith(("nwp_", "ensemble_", "initialized_", "residual_", "out_of_fold_")) else "A/C",
                availability=feature.availability, raw_variables=feature.historical_source, model_resolution=resolutions[architecture],
                raw_resolution=feature.historical_resolution, historical_context=feature.lookback, role=feature.kind,
                station_coverage="KNYC target" if feature.kind == "label" or name == "running_intraday_maximum" else "KNYC and up to 8 surrounding stations",
                geography="versioned station nodes / directed edges" if name in {"station_geometry_and_type", "land_cover_and_urbanization",
                    "directed_graph_geometry", "dynamic_graph_advection", "coastal_terrain_marine_exposure", "fractional_impervious"} else "station identity",
                missing_data=feature.missing_data_fallback))
    return pd.DataFrame(rows).merge(model_readiness[["architecture", "stage_a_first", "stage_a_last", "stage_c_first", "stage_c_last"]], on="architecture")
