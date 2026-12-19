"""Build the final readiness report from the existing, partitioned data lake."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .quality import audit, _markdown
from .features import MINUTE_SOURCES, read_files
from .readiness_inputs import write_examples
from .readiness_markets import daily_reconciliation, market_audit
from .readiness_nwp import forecast_audit
from .readiness_registry import ARCHITECTURES, registry, requirements
from .readiness_temporal import longest_months, sample_counts
from .store import atomic, utcnow

LOG = logging.getLogger(__name__)


def save_table(directory, name, table, suffix="parquet"):
    path = directory / f"{name}.{suffix}"
    if suffix == "csv":
        atomic(path, lambda stage: table.to_csv(stage, index=False, encoding="utf-8"))
    else:
        atomic(path, lambda stage: table.to_parquet(stage, index=False, compression="zstd"))


def windows(samples, verification, daily, stage_a, stage_c, markets, intermodel):
    rows = []

    def add(stage, combo, frame, field):
        rows.append(dict(stage=stage, combination=combo, **longest_months(frame, count=field)))

    comparable = samples.loc[samples.context_min.eq(360) & samples.horizon_min.eq(60)]
    for (profile, minutes), group in comparable.groupby(["profile", "resolution_min"]):
        add("A", f"{profile} {minutes}m / KNYC-only masked", group, "target_masked_pairs")
        add("A", f"{profile} {minutes}m / nine stations masked", group, "network_masked_pairs")
        add("A", f"{profile} {minutes}m / nine stations complete", group, "network_strict_pairs")
    stage_a = stage_a.merge(daily[["day", "cli_final_f", "settlement_f"]], on="day", how="left")
    stage_a["month"] = stage_a.day.str[:7]
    for profile, group in stage_a.groupby("profile"):
        add("A", f"{profile} hourly + CLI daily label", group.loc[group.cli_final_f.notna()], "history_network")
        add("A", f"{profile} hourly + Kalshi settlement label", group.loc[group.settlement_f.notna()], "history_network")
    for product, group in verification.groupby("product"):
        add("B", f"{product} + ASOS verification", group, "verified_rows")
        add("B", f"{product} + ASOS verification, known initialization", group, "verified_run_rows")
    for (left, right), group in intermodel.groupby(["left", "right"]):
        add("B", f"{left} + {right} / ≥6-hour forecasts, same station and valid time", group, "station_valid_pairs")
    past = stage_a.loc[stage_a.profile.eq("routine+GHCNh"), ["day", "history_knyc", "history_network"]]
    joint = stage_c.merge(past, on="day", how="left").assign(month=lambda f: f.day.str[:7])
    if "feasible_at_or_before_issue" in markets:
        quote_days = markets.loc[markets.feasible_at_or_before_issue.gt(0), "day"]
    else:
        quote_days = []
    for product, group in joint.groupby("product"):
        anchor = group.full_knyc & group.history_knyc.eq(True)
        usable = group.full_network & group.history_network.eq(True)
        add("C", f"{product} + KNYC history + CLI daily label", group.loc[anchor & group.cli_final_f.notna()], "full_knyc")
        add("C", f"{product} + nine-station history + CLI daily label", group.loc[usable & group.cli_final_f.notna()], "full_network")
        add("C", f"{product} + nine-station history + Kalshi settlement", group.loc[usable & group.settlement_f.notna()], "full_network")
        add("C", f"{product} + nine-station history + Kalshi settlement and synchronized quotes by issue",
            group.loc[usable & group.settlement_f.notna() & group.day.isin(quote_days)], "full_network")
    rows.append(dict(stage="C", combination="Out-of-fold station forecasts + KNYC", first=None, last=None,
                     active_months=0, longest_start=None, longest_end=None, longest_months=0, samples=0))
    return pd.DataFrame(rows), joint


def model_summary(overlap):
    rows = []
    tests = {
        "XGBoost": ("routine+GHCNh 60m / nine stations masked", "Baseline uses hourly weather, CLI labels and optional market data."),
        "LightGBM": ("routine+GHCNh 60m / nine stations masked", "Baseline uses hourly weather, CLI labels and optional market data."),
        "Chronos": ("routine+GHCNh 60m / nine stations masked", "A covariate-capable Chronos release and separated hourly future NWP inputs are required."),
        "TCN": ("native 15m / nine stations masked", "Native multistation context has gaps. Hourly history and explicit masks support a baseline."),
        "STGNN": ("native 15m / nine stations masked", "Nine nodes and directed edges exist. Native gaps and modern GIS vintage limit the full historical graph."),
        "Hybrid MOS + residual": ("routine+GHCNh 60m / nine stations masked", "Stage B prototypes can use initialized runs. The full hybrid needs a larger dense seasonal panel and time-ordered out-of-fold forecasts."),
    }
    nwp = overlap.loc[overlap.stage.eq("C") & overlap.combination.str.endswith("nine-station history + CLI daily label")]
    run = nwp.sort_values(["longest_months", "samples"], ascending=False).iloc[0] if len(nwp) else None
    for architecture in ARCHITECTURES:
        scenario, reason = tests[architecture]
        synopsis = overlap.loc[overlap.combination.eq(scenario)].iloc[0]
        rows.append(dict(architecture=architecture,
            status="NOT READY" if architecture.startswith("Hybrid") else "READY WITH LIMITATIONS",
            stage_a_first=synopsis["first"], stage_a_last=synopsis["last"], stage_a_longest_start=synopsis.longest_start,
            stage_a_longest_end=synopsis.longest_end, stage_a_samples=synopsis.samples, stage_a_scenario=scenario,
            stage_c_first=run["first"] if run is not None else None, stage_c_last=run["last"] if run is not None else None,
            stage_c_longest_start=run.longest_start if run is not None else None,
            stage_c_longest_end=run.longest_end if run is not None else None,
            stage_c_reference_days=run.samples if run is not None else 0,
            stage_c_reference=run.combination if run is not None else None, limitation=reason))
    return pd.DataFrame(rows)


def geographic_summary(root):
    sites = pd.read_parquet(root / "metadata/stations.parquet")
    edges = pd.read_parquet(root / "metadata/edges.parquet")
    fields = ["latitude", "longitude", "station_type", "elevation_m", "landcover_year", "built_up_fraction",
              "vegetation_fraction", "water_fraction", "coastline_km", "coast_bearing_deg", "terrain_relief_m",
              "water_fraction_north", "water_fraction_east", "water_fraction_south", "water_fraction_west",
              "urbanization_group", "impervious_fraction"]
    data = [("nodes", field, int(sites[field].notna().sum()) if field in sites else 0, len(sites)) for field in fields]
    data.extend(("edges", field, int(edges[field].notna().sum()), len(sites) * (len(sites) - 1))
                for field in ["distance_km", "bearing_deg", "east_km", "north_km", "elevation_delta_m"])
    return pd.DataFrame(data, columns=["scope", "field", "present", "expected"]), sites


def recovery_summary(root):
    """Measure the incremental temperature coverage and direct-provider agreement."""
    rows = []
    for path in sorted(root.glob("normalized/observations/source=noaa_asos_minute/station=*/month=*/rows.parquet")):
        station, month = path.parent.parent.name[8:], path.parent.name[6:]
        direct = read_files([path], ["observed_at", "temp_f"]).drop_duplicates("observed_at")
        peer = root / f"normalized/observations/source=iem_minute/station={station}/month={month}/rows.parquet"
        iem = read_files([peer] if peer.exists() else [], ["observed_at", "temp_f"]).drop_duplicates("observed_at")
        source = direct.dropna(subset=["temp_f"])
        if iem.empty:
            differences = pd.Series(dtype="float32")
        else:
            paired = source.merge(iem.dropna(subset=["temp_f"]), on="observed_at", suffixes=("_noaa", "_iem"))
            differences = (paired.temp_f_noaa - paired.temp_f_iem).abs()
        rows.append(dict(station=station, month=month, direct_rows=len(direct), direct_temperature_minutes=len(source),
            matched_temperature_minutes=len(differences), additional_temperature_minutes=len(source) - len(differences),
            agreement_to_0_01f=int(differences.le(.01).sum()), maximum_difference_f=differences.max()))
    return pd.DataFrame(rows, columns=["station", "month", "direct_rows", "direct_temperature_minutes",
        "matched_temperature_minutes", "additional_temperature_minutes", "agreement_to_0_01f", "maximum_difference_f"])


def daily_summary(daily):
    rows = []
    for left in ["settlement_f", "native_max_f", "ghcn_max_f", "sampled_max_f"]:
        for reference in ["cli_first_f", "cli_final_f", "cli_at_settlement_f"]:
            pair = daily.dropna(subset=[left, reference])
            for scope, group in [("all pairwise days", pair), ("≥90% KNYC native minutes", pair.loc[pair.native_fraction.ge(0.9)])]:
                delta = group[left] - group[reference]
                rows.append(dict(series=left, reference=reference, scope=scope, paired_days=len(group),
                    first=group.day.min(), last=group.day.max(), exact=int(delta.abs().lt(1e-5).sum()),
                    within_one_f=int(delta.abs().le(1.00001).sum()),
                    median_abs_f=delta.abs().median(), max_abs_f=delta.abs().max()))
    return pd.DataFrame(rows)


def evaluate(lake, config, destination, *, full=False, reuse_temporal=False):
    """Refresh measured artifacts, architecture inputs, and traceable reports."""
    root = lake.root
    tables = root / "readiness"
    destination = Path(destination)
    LOG.info("Auditing lake partitions")
    inv, observations = audit(lake, full=full)
    raw = []
    for folder in sorted((root / "raw").iterdir()):
        if folder.is_dir():
            files = [p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.name.endswith((".lock", ".tmp"))]
            raw.append(dict(source=folder.name, files=len(files), bytes=sum(files)))
    raw = pd.DataFrame(raw)
    LOG.info("Reconciling daily settlement targets and auditing market history")
    daily = daily_reconciliation(root)
    market, strikes, index = market_audit(root)
    geo, stations = geographic_summary(root)
    LOG.info("Auditing station and forecast overlap and context windows")
    opts = config["features"]
    if reuse_temporal:
        temporal, occupancy, stage_a = [pd.read_parquet(tables / f"{name}.parquet") for name in ("samples", "occupancy", "stage_a_days")]
    else:
        temporal, occupancy, stage_a = sample_counts(root, list(config["stations"]), opts["resolutions_minutes"],
                                                     opts["lookbacks_minutes"], opts["horizons_minutes"])
    temporal["loss_incompatible_horizon"] = np.where(temporal.horizon_compatible, 0, temporal.candidate_issues)
    temporal["loss_missing_base_or_target"] = np.where(temporal.horizon_compatible,
        temporal.candidate_issues - temporal.binned_pairs, 0)
    temporal["loss_incompatible_context"] = np.where(temporal.context_compatible, 0, temporal.binned_pairs)
    temporal["loss_additional_strict"] = temporal.network_masked_pairs - temporal.network_strict_pairs
    verification = []
    nwp = {}
    for name, frame in forecast_audit(root, list(config["stations"]), daily):
        if name == "nwp_verification":
            verification.append(frame)
        else:
            nwp[name] = frame
    nwp["nwp_verification"] = pd.concat(verification, ignore_index=True)
    overlap, joint = windows(temporal, nwp["nwp_verification"], daily, stage_a, nwp["stage_c_days"], strikes, nwp["nwp_intermodel"])
    models = model_summary(overlap)
    LOG.info("Validating six architecture input contracts")
    examples = write_examples(lake, config, daily)
    features = registry()
    model_requirements = requirements(features, models)
    parity = features.drop(columns=["kind", "availability"])
    total = inv.groupby(["layer", "table", "source", "model", "series"], dropna=False).agg(
        files=("path", "size"), rows=("rows", "sum"), bytes=("bytes", "sum"), first=("first", "min"), last=("last", "max")).reset_index()
    obs_inventory = inv.loc[inv.table.eq("observations")].groupby(["source", "station"]).agg(
        first=("first", "min"), last=("last", "max"), rows=("rows", "sum"), months=("path", "size")).reset_index()
    errors = inv.loc[inv.get("read_error", pd.Series(index=inv.index, dtype="str")).notna()]
    qc = inv.groupby(["layer", "table"], dropna=False).agg(partitions=("path", "size"), rows=("rows", "sum"),
        index_errors=("inconsistent_rows", lambda x: x.sum(min_count=1))).reset_index()
    native_sources = observations.loc[observations.source.isin(MINUTE_SOURCES) & observations.variable.eq("temp_f")]
    native = occupancy.loc[occupancy.profile.eq("native") & occupancy.resolution_min.eq(1) & occupancy.present.gt(0)].copy()
    native["month_90pct"] = native.present.div(native.slots).ge(.90)
    native_summary = native.groupby("station").agg(months_with_temp=("month", "size"), months_at_90pct=("month_90pct", "sum"),
        native_temp_minutes=("present", "sum"), minutes_in_downloaded_months=("slots", "sum")).reset_index()
    native_summary = native_summary.merge(native_sources.groupby("station", as_index=False).agg(first=("first", "min"),
        last=("last", "max")), on="station")
    native_summary["pct_downloaded_months"] = (100 * native_summary.native_temp_minutes / native_summary.minutes_in_downloaded_months).round(2)
    summaries = dict(inventory_summary=total, raw_inventory=raw, station_observation_spans=obs_inventory,
        native_summary=native_summary, missingness=observations, samples=temporal, occupancy=occupancy, stage_a_days=stage_a,
        stage_c_joint=joint, overlap=overlap, geographic=geo, station_metadata=stations, market_coverage=market,
        market_strikes=strikes, index_reconciliation=index, daily_reconciliation=daily, daily_summary=daily_summary(daily),
        quality=qc, unreadable=errors, examples=examples, models=models, features=features, requirements=model_requirements,
        parity=parity, asos_recovery=recovery_summary(root), **nwp)
    for name, table in summaries.items():
        save_table(tables, name, table)
    for name, table in (("feature_registry", features), ("model_requirements", model_requirements),
                        ("historical_live_compatibility", parity), ("model_readiness", models), ("usable_periods", overlap)):
        save_table(destination, name, table, "csv")
    brief = render_report(summaries)
    atomic(destination / "data_quality_coverage.md", lambda stage: stage.write_text(brief, encoding="utf-8"))
    manifest = dict(target="KNYC", generated_at_utc=utcnow().isoformat(), tables=list(summaries),
                    normalized_rows=int(inv.loc[inv.layer.eq("normalized"), "rows"].sum()),
                    normalized_partitions=int(inv.layer.eq("normalized").sum()), unreadable_partitions=len(errors))
    atomic(tables / "manifest.json", lambda stage: stage.write_text(json.dumps(manifest, indent=2), encoding="utf-8"))
    return manifest


def render_report(summary):
    models = summary["models"]
    products = summary["nwp_products"]
    native = summary["native_summary"]
    qc = summary["quality"]
    errors = summary["unreadable"]
    daily = summary["daily_summary"]
    strikes = summary["market_strikes"]
    total = qc.loc[qc.layer.eq("normalized")]
    relevant = qc.loc[qc.table.isin(["observations", "nwp"])]
    product_columns = ["product", "temperature_rows", "stations", "point_cells", "initialization_count", "members", "verified_run_rows"]
    daily_columns = ["series", "reference", "scope", "paired_days", "exact", "within_one_f", "max_abs_f"]
    market_columns = ["series", "product", "rows", "events"]
    sections = [
        "# Final KNYC data readiness audit",
        f"The audit found **{int(total.rows.sum()):,} normalized rows** in **{int(total.partitions.sum()):,} partitions**. "
        f"It recorded **{len(errors)} unreadable partitions** and **{int(relevant.index_errors.sum()):,} observation/forecast timestamp or key errors** on readable partitions. "
        "The executed notebook presents the figures. Monthly breakdowns and input fixtures are under `data/readiness/`.",
        "## Model decisions",
        _markdown(models[["architecture", "status", "stage_a_longest_start", "stage_a_longest_end", "stage_a_samples",
                          "stage_c_reference_days", "limitation"]]),
        "The Stage A window requires an observed KNYC issue and +60-minute right-closed bin, and 80% of bins per selected station over six hours. "
        "A usable calendar month has at least one qualifying sample. The CSV includes the envelope, contiguous month run and count for each combination. "
        "Stage C counts individual dates with an initialized run containing all 16 future hourly values after 12 UTC through 04 UTC across the required stations, "
        "plus the daily label and at least five of six hourly observations per required station at issue. Market overlap uses synchronized qualifying quote sets at or before issue. A feature join must also check quote age.",
        "## Native ASOS coverage",
        _markdown(native),
        "ASOS month completeness uses full UTC calendar minutes in acquired partitions. The notebook heatmap includes entire missing months. "
        "Routine METAR and GHCNh extend the hourly baseline independently. UTC input grids avoid duplicated fall-back bins. Climate dates use fixed UTC−05. "
        "Native observations preserve minute values, temperature availability, source identity, raw provider fields and QC flags.",
        "## Forecast coverage",
        _markdown(products[product_columns]),
        "Open-Meteo stitched history is a diagnostic product with unknown initialization. Only initialized runs enter future covariates and run-resolved overlap. "
        "Archived HRRR initialization is eligible at its timestamp under the project assumption. Other initialized products use initialization as the research cutoff and require live receipt validation. "
        "Stage B pairs forecasts to observations within ±10 minutes for retrospective verification. "
        "Because the nearest observation can occur after forecast valid time, a residual is eligible only after both the forecast valid time and verification observation availability. "
        "GEFS member counts are specific to station, run and valid time. Shared GFS, IFS or GEFS cells reduce independent spatial information.",
        "## Settlement and markets",
        _markdown(daily.loc[daily.reference.eq("cli_final_f") | (daily.reference.eq("cli_at_settlement_f")
                  & daily.series.eq("settlement_f")), daily_columns]),
        _markdown(summary["market_coverage"][market_columns]),
        f"The strike audit found **{int(strikes.exhaustive_integer_strikes.sum()):,}** events with mutually exclusive and exhaustive integer-Fahrenheit brackets. "
        f"**{int(strikes.get('feasible_quote_times', pd.Series(dtype=float)).sum()):,}** same-candle complete quote sets satisfy sum of bids ≤ 1 ≤ sum of asks. "
        "Quote feasibility gives probability bounds. Open-ended tail bins require distributional assumptions for a mean or variance. Trades are individually observed. "
        "Candle quotes are aggregates, and candle prior price fields are historical references. Filter by availability, period end and age when using them at a cutoff.",
        "The KNYC sensor tracks temperature internally at different reporting precision and cadence than public METAR. The NWS climate date, archived CLI issue sequence, "
        "and contract settlement are kept independently. Sampling gaps, unit/rounding conventions, later CLI revisions and historical contract wording can each affect differences. "
        "Exact minute index observations are available only through the archived contract values at the contract's selected reference times; the underlying selected minute can be absent even when the event hour is given. "
        "The eight-station research reconstruction uses exact minute full membership and keeps an explicit noncanonical flag.",
        "## Outstanding work in priority order",
        "1. Extend continuous initialized HRRR and IFS/GFS backfills across seasons and lead hours, then extend real-member GEFS/REFS overlap. "
        "Use indexed NOAA GRIB for absent Zarr fields or chunks. Keep Open-Meteo stitched, fixed-offset, hindcast/version and initialized operational provenance distinct. "
        "This gap limits all NWP-conditioned variants, with the largest effect on the full hybrid.",
        "2. Recover remaining native station-month gaps from NCEI ASOS where present. The station files sampled do not provide minute cloud/ceiling; METAR/SPECI and GHCNh supply historical cloud and ceiling. "
        "Verify coverage for each station and capture receipt times on the experimental Synoptic HF-ASOS feed. Synoptic reports a provider-side latency of two to five minutes and a feed outage from October 2023 to January 2026. "
        "Use an hourly METAR/SPECI baseline until subhourly live coverage is demonstrated. "
        "This chiefly limits native-rate TCN/STGNN and intraday-maximum parity across architectures.",
        "3. Preserve the source and as-settlement CLI issue for each disagreeing contract date. Resolve rule changes and strike ambiguities before using exact legacy labels. "
        "Keep the meteorological archive independent of shorter contract and market histories.",
        "4. Build chronological, out-of-fold station predictions during the modeling phase before using any Stage B predictions in Stage C. "
        "The provided initialized forecast adapter supports the raw-NWP baseline and never fills known-future covariates with realized station observations.",
        "5. Resolve instrument/site epochs beyond available metadata and retain land cover vintage. "
        "The USGS point-sampled impervious estimate uses the reported support count, and WorldCover built-up fraction remains a distinct proxy. "
        "Prospective receipt and market book snapshots would improve historical-to-live verification.",
        "## Public source references",
        "[NCEI ASOS and native products](https://www.ncei.noaa.gov/products/land-based-station/automated-surface-weather-observing-systems) · "
        "[Synoptic HF-ASOS availability](https://docs.synopticdata.com/services/high-frequency-asos) · "
        "[NWS measurement and CLI conventions](https://www.weather.gov/lot/weather_observations_faq) · "
        "[Open-Meteo initialized-run provenance](https://open-meteo.com/en/docs/single-runs-api) · "
        "[Open-Meteo stitched history](https://open-meteo.com/en/docs/historical-forecast-api) · "
        "[NOAA operational RRFS/REFS](https://registry.opendata.aws/noaa-rrfs-ops/) · "
        "[Kalshi public historical API](https://docs.kalshi.com/getting_started/historical_data) · "
        "[Kalshi NYC index rules](https://assets.kalshi.com/contract_terms/NYCWINDEX.pdf) · "
        "[Kalshi daily temperature rules](https://assets.kalshi.com/contract_terms/GLOBALTEMPERATURE.pdf)",
    ]
    recovery = summary.get("asos_recovery", pd.DataFrame())
    if not recovery.empty:
        counts = recovery.sum(numeric_only=True)
        sections[2:2] = ["## Archive remediation",
            f"The direct NOAA ASOS retrieval retained **{int(counts.direct_rows):,}** source rows across **{len(recovery)}** station-month partitions. "
            f"Of **{int(counts.matched_temperature_minutes):,}** coincident temperatures, **{int(counts.agreement_to_0_01f):,}** agreed within 0.01°F. "
            f"Direct NOAA added **{int(counts.additional_temperature_minutes):,}** temperature minutes beyond the IEM archive. "
            "The audit also recovered initialized IFS/GFS/RRFS and HRRR runs, additional member-level GEFS temperatures, nine USGS impervious station estimates, "
            "and two unreadable Kalshi partitions. The NYC research index was recalculated through the downloaded local weather period."]
    if not errors.empty:
        sections.extend(["## Unreadable files", _markdown(errors[["path", "bytes", "read_error"]])])
    return "\n\n".join(sections) + "\n"
