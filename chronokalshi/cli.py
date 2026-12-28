"""Batch entry points for acquisition, feature generation, and validation."""

import argparse
import logging
import tomllib
from pathlib import Path

from .features import build_daily_targets, build_features, build_index_reconstruction, match_residuals
from .geography import build_geography, ingest_impervious
from .hrrr_zarr import ingest_zarr
from .markets import ingest_market_details, inventory, reindex_contracts, settlement_values
from .nwp import ingest_grib, ingest_open_meteo
from .observations import ingest_asos, ingest_daily, ingest_ghcnh
from .quality import report
from .store import Lake


def parser():
    root = argparse.ArgumentParser(prog="chronokalshi")
    root.add_argument("--config", type=Path, default=Path("config/history.toml"))
    root.add_argument("--lake", type=Path)
    commands = root.add_subparsers(dest="command", required=True)
    geo = commands.add_parser("geography", help="Verify station metadata and compute directed edges")
    geo.add_argument("--environmental", action="store_true")
    geo.add_argument("--impervious", action="store_true", help="Sample 2021 USGS fractional imperviousness at existing station sites")
    geo.add_argument("--refresh", action="store_true")

    def add_dates(command, *, required=False):
        command.add_argument("--start", required=required)
        command.add_argument("--end", required=required)

    def archive(name, help_text):
        command = commands.add_parser(name, help=help_text)
        add_dates(command)
        command.add_argument("--stations", nargs="+")
        command.add_argument("--refresh", action="store_true")
        return command

    obs = archive("observations", "Download minute ASOS, METAR/SPECI, or official daily reports")
    obs.add_argument("source", choices=["minute", "noaa-minute", "metar", "cli", "ghcn", "ghcnh"])
    obs.add_argument("--missing-months", action="store_true", help="Request only months without a normalized ASOS partition")
    nwp = archive("nwp", "Download archived weather forecasts at station locations")
    nwp.add_argument("source", choices=["stitched", "single", "hrrr-native", "hrrr-zarr", "hrrr-grib", "gefs", "nbh"])
    nwp.add_argument("--models", nargs="+")
    nwp.add_argument("--stride", type=int)
    nwp.add_argument("--fields", nargs="+")
    nwp.add_argument("--cycles", nargs="+", type=int)
    nwp.add_argument("--leads", nargs="+", type=int)
    nwp.add_argument("--members", nargs="+")
    nwp.add_argument("--workers", type=int, help="Concurrent native archive runs")
    nwp.add_argument("--max-bytes", type=int, help="Maximum NBH payload bytes reserved in this invocation")
    nwp.add_argument("--coverage", action="store_true", help="Count native HRRR or NBH coverage without downloading")

    ifs = commands.add_parser("ifs-single-runs", help="Plan or ingest prioritized IFS HRES single runs")
    ifs.add_argument("--apply", action="store_true", help="Send requests after displaying the quota estimate")
    ifs.add_argument("--max-phase", type=int, choices=range(1, 5), default=1)
    ifs.add_argument("--max-requests", type=int, help="Additional HTTP attempt cap for this invocation")
    ifs.add_argument("--horizon-hours", type=int, help="Override the configured number of hourly leads per run")

    kalshi = commands.add_parser("kalshi", help="Download public contract metadata and market history")
    add_dates(kalshi)
    kalshi.add_argument("mode", choices=["inventory", "details", "settlement", "reindex"])
    kalshi.add_argument("--series", nargs="+")
    kalshi.add_argument("--events", nargs="+", help="Limit detail recovery to these event tickers")
    kalshi.add_argument("--period", type=int, default=1, choices=[1, 60, 1440])
    kalshi.add_argument("--only", choices=["trades", "candles"])
    kalshi.add_argument("--refresh", action="store_true")

    features = commands.add_parser("features", help="Generate features, labels, and sampled daily maxima")
    add_dates(features, required=True)
    features.add_argument("--minutes", type=int, nargs="+")
    features.add_argument("--edges", action="store_true")
    features.add_argument("--trajectories", action="store_true")
    subset = features.add_mutually_exclusive_group()
    subset.add_argument("--daily-only", action="store_true")
    subset.add_argument("--index-only", action="store_true")
    residuals = commands.add_parser("residuals", help="Match archived forecasts to verifying observations")
    add_dates(residuals, required=True)
    residuals.add_argument("--tolerance-minutes", type=int, default=10)
    audit = commands.add_parser("report", help="Measure dataset coverage and generate the quality report")
    audit.add_argument("--output", type=Path, default=Path("docs/data_availability.md"))
    audit.add_argument("--full", action="store_true", help="Recheck all partitions instead of using unchanged audit entries")
    readiness = commands.add_parser("readiness", help="Audit the KNYC lake and generate model input fixtures and reports")
    readiness.add_argument("--output", type=Path, default=Path("docs/readiness"))
    readiness.add_argument("--full", action="store_true", help="Recheck all partition-level quality metrics")
    verification = commands.add_parser("verification", help="Audit KNYC evening and intraday forecast checkpoints")
    add_dates(verification, required=True)
    notebook = commands.add_parser("notebook", help="Execute the exploration notebook against the local lake")
    notebook.add_argument("--path", type=Path, default=Path("01_weather_data_exploration.ipynb"))
    notebook.add_argument("--output", type=Path)
    notebook.add_argument("--timeout", type=int, default=300)
    notebook.add_argument("--kernel", default="python3")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with args.config.open("rb") as input_file:
        config = tomllib.load(input_file)
    lake = Lake(args.lake or config["lake"]["root"])
    command = args.command
    failures = 0
    if command == "ifs-single-runs":
        from .ifs_ingest import run

        if args.horizon_hours is not None:
            config.setdefault("ifs_single_runs", {})["horizon_hours"] = args.horizon_hours
        return run(lake, config, apply=args.apply, max_phase=args.max_phase, max_requests=args.max_requests)
    if command == "geography":
        if args.environmental or not args.impervious or not (lake.root / "metadata/stations.parquet").exists():
            build_geography(lake, config, refresh=args.refresh, environmental=args.environmental)
        if args.impervious:
            failures = ingest_impervious(lake, refresh=args.refresh)
    elif command in ("observations", "nwp"):
        stations = getattr(args, "stations", None) or list(config["stations"])
        if set(stations) - set(config["stations"]):
            raise ValueError("Unknown station identifier in --stations")
        period = dict(start=args.start, end=args.end, refresh=args.refresh)
        if command == "observations":
            if args.missing_months and args.source not in {"minute", "noaa-minute", "metar"}:
                raise ValueError("--missing-months applies to minute ASOS and METAR")
            if args.source in {"cli", "ghcn"}:
                failures = ingest_daily(lake, config, args.source, **period)
            elif args.source == "ghcnh":
                failures = ingest_ghcnh(lake, config, stations, **period)
            elif args.source == "noaa-minute":
                from .asos_native import ingest_native_noaa

                failures = ingest_native_noaa(lake, config, stations, **period, missing_months=args.missing_months)
            else:
                failures = ingest_asos(lake, config, stations, args.source, **period, missing_months=args.missing_months)
        elif args.source in {"stitched", "single"}:
            failures = ingest_open_meteo(lake, config, stations, **period, only=args.models,
                                         single=args.source == "single", cycles=args.cycles,
                                         stride=args.stride, fields=args.fields)
        elif args.source == "nbh":
            from .nbm.__main__ import main as collect_nbh
            from .nbm.archive import coverage

            if args.coverage:
                print(coverage(lake.root, products=("NBH",)).to_string(index=False))
                return 0
            if args.models or args.fields or args.leads or args.members or args.stride:
                raise ValueError("NBH keeps all native hourly projections and station card fields")
            options = ["--lake", str(lake.root), "--config", str(args.config), "backfill",
                       "--products", "NBH", "--apply", "--workers", str(args.workers or 12),
                       "--max-bytes", str(2_000_000_000_000 if args.max_bytes is None else args.max_bytes)]
            for flag in ("start", "end"):
                if value := getattr(args, flag):
                    options.extend([f"--{flag}", value])
            if args.stations:
                options.extend(["--stations", *stations])
            if args.cycles:
                options.extend(["--cycles", *map(str, args.cycles)])
            if args.refresh:
                options.append("--refresh")
            return collect_nbh(options)
        elif args.source == "hrrr-native":
            from .hrrr_native import backfill

            defaults = config["nwp"]["hrrr"]
            failures = backfill(
                lake, stations, start=args.start or defaults["native_start"], end=args.end or defaults["end"],
                cycles=args.cycles, leads=args.leads, field_names=args.fields, stride=args.stride or 1,
                workers=args.workers or 12, refresh=args.refresh, coverage=args.coverage,
            )
        elif args.source == "hrrr-zarr":
            failures = ingest_zarr(
                lake, config, stations, start=args.start or "2018-07-12", end=args.end or config["nwp"]["hrrr"]["end"],
                stride=args.stride or config["nwp"]["hrrr"]["stride_days"], refresh=args.refresh,
                field_names=args.fields, cycles=args.cycles,
            )
        else:
            failures = ingest_grib(
                lake, config, stations, "hrrr" if args.source == "hrrr-grib" else "gefs",
                **period, stride=args.stride, field_names=args.fields, cycle_hours=args.cycles,
                forecast_hours=args.leads, member_ids=args.members,
            )
    elif command == "kalshi":
        if args.mode == "inventory":
            failures = inventory(lake, config, args.series, refresh=args.refresh)
        elif args.mode == "details":
            failures = ingest_market_details(
                lake, config, args.series, start=args.start, end=args.end, refresh=args.refresh,
                trades=args.only != "candles", candles=args.only != "trades", interval=args.period,
                event_tickers=args.events,
            )
        if args.mode == "reindex":
            reindex_contracts(lake)
        elif args.mode != "details":
            settlement_values(lake)
    elif command == "features":
        if args.daily_only:
            build_daily_targets(lake, args.start, args.end)
        elif args.index_only:
            build_index_reconstruction(lake, config, args.start, args.end)
        else:
            build_features(lake, config, args.start, args.end, resolutions=args.minutes,
                           materialize_edges=args.edges, materialize_targets=args.trajectories)
    elif command == "residuals":
        match_residuals(lake, args.start, args.end, tolerance_minutes=args.tolerance_minutes)
    elif command == "report":
        report(lake, args.output, config, full=args.full)
    elif command == "readiness":
        from .readiness import evaluate

        result = evaluate(lake, config, args.output, full=args.full)
        logging.info("Audited %s normalized rows across %s partitions", result["normalized_rows"], result["normalized_partitions"])
    elif command == "verification":
        from .verification import build_verification

        directory, summary = build_verification(lake, config, args.start, args.end)
        logging.info("Saved checkpoints, daily labels and %s hourly coverage rows to %s", len(summary), directory)
    elif command == "notebook":
        import os
        import nbformat
        from nbclient import NotebookClient

        os.environ["CHRONOKALSHI_LAKE"] = str(lake.root.resolve())
        notebook = nbformat.read(args.path, as_version=4)
        def cell_started(cell, cell_index, **_):
            if cell.cell_type == "code":
                logging.info("Executing notebook cell %s", cell_index)

        NotebookClient(notebook, timeout=args.timeout, kernel_name=args.kernel,
                       on_cell_start=cell_started).execute()
        nbformat.write(notebook, args.output or args.path)
    if failures:
        logging.warning("%s partitions or jobs failed. See %s", failures, lake.journal)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
