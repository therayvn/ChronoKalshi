"""Command line for NBM inventory, historical backfill, and operational updates."""

import argparse
import tomllib
from pathlib import Path

import pandas as pd

from ..store import Lake
from . import archive
from .schema import COG_FIRST_DAY, COG_PRODUCTS, FIRST_DAY, PRODUCTS, as_utc
from .storage import Storage, StorageFull, compact_month


def acquisition_parser(parser):
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--source", choices=["aws", "nomads", "cog"], default="aws")
    parser.add_argument("--products", nargs="+", choices=PRODUCTS)
    parser.add_argument("--profile", help="Feature and product profile from the NBM registry")
    parser.add_argument("--stations", nargs="+")
    parser.add_argument("--cycles", nargs="+", type=int, choices=range(24), metavar="HOUR")
    leads = parser.add_mutually_exclusive_group()
    leads.add_argument("--leads", type=int, nargs="+")
    leads.add_argument("--max-lead", type=int, help="Keep published projections through this forecast hour")
    parser.add_argument("--all-leads", action="store_true", help="Include native core files beyond hour 36")
    parser.add_argument("--scope", choices=["extremes", "temperature", "surface"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--checkpoint-objects", type=int, default=12)
    parser.add_argument("--exact", action="store_true", help="Read GRIB indexes for a selected-range estimate")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--max-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--neighbors", action="store_true")
    parser.add_argument("--interpolation", choices=["nearest", "bilinear"], default="nearest")
    parser.add_argument("--land-mask", type=Path, help="Static GRIB land mask on the exact NBM grid")
    parser.add_argument("--elevation", type=Path, help="Static GRIB orography on the exact NBM grid")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/history.toml"))
    parser.add_argument("--registry", type=Path, default=Path("config/nbm.toml"))
    commands = parser.add_subparsers(dest="mode", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--start", default=FIRST_DAY)
    inventory.add_argument("--end")
    acquisition_parser(commands.add_parser("backfill"))
    acquisition_parser(commands.add_parser("update"))
    acquisition_parser(commands.add_parser("pilot"))
    commands.add_parser("coverage")
    publish = commands.add_parser("publish-nbh", help="Build initialized NWP partitions from downloaded NBH")
    publish.add_argument("--start", default=FIRST_DAY)
    publish.add_argument("--end")
    compact = commands.add_parser("compact")
    compact.add_argument("--products", nargs="+", choices=PRODUCTS, default=PRODUCTS)
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--start")
    monitor.add_argument("--end")
    monitor.add_argument("--products", nargs="+", choices=PRODUCTS, default=PRODUCTS)
    monitor.add_argument("--min-hourly-completeness", type=float, default=0.0)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--start", required=True)
    prepare.add_argument("--end", required=True)
    prepare.add_argument("--training-start", default="2020-05-08")
    prepare.add_argument("--validation-start", default="2026-09-01")
    prepare.add_argument("--test-start", default="2026-10-01")
    prepare.add_argument("--minutes", type=int, choices=[1, 5, 15, 60], default=60)
    prepare.add_argument("--max-age-hours", type=int, default=48)
    args = parser.parse_args(argv)
    lake = Lake(args.lake)
    with args.registry.open("rb") as stream:
        registry = tomllib.load(stream)
    storage = Storage(lake.root, limit=registry["storage"]["limit_bytes"], reserve=registry["storage"]["reserve_bytes"])
    if args.mode not in {"coverage", "monitor"}:
        storage.recover_staging()
    if args.mode == "coverage":
        coverage = archive.coverage(lake.root)
        print(coverage.to_string(index=False) if not coverage.empty else "No normalized NBM forecasts.")
        return 0
    if args.mode == "compact":
        for product in args.products:
            months = set(archive.partition_months(lake.root, product)) | set(
                archive.partition_months(lake.root, product, manifest=True))
            for month in sorted(months):
                compact_month(storage, product, month, minimum=1)
        print(f"Persistent NBM storage: {storage.usage():,} bytes")
        return 0
    now = pd.Timestamp.now(tz="UTC").normalize()
    start = as_utc(args.start) if args.start else now - pd.Timedelta(days=2)
    if args.mode in {"backfill", "pilot"} and args.start is None:
        start = as_utc(COG_FIRST_DAY if args.source == "cog" else FIRST_DAY)
    end = as_utc(args.end) if args.end else now + pd.Timedelta(days=1)
    if start >= end or start != start.normalize() or end != end.normalize():
        parser.error("Use a nonempty half-open UTC date range")
    if args.mode == "inventory":
        dates, path = archive.day_inventory(lake, start, end, storage)
        print(f"{dates.prefix_available.sum():,}/{len(dates):,} AWS daily prefixes. {path}")
        return 0
    if args.mode == "publish-nbh":
        from .nwp import publish

        print(f"Published {publish(lake.root, start, end, storage=storage):,} NBH runs in initialized NWP")
        return 0
    if args.mode == "prepare":
        from .datasets import prepare as build

        dates = {name: getattr(args, name) for name in ("training_start", "validation_start", "test_start")}
        counts = build(lake.root, start, end, dates, minutes=args.minutes, max_age_hours=args.max_age_hours, storage=storage)
        print(counts.to_string(index=False))
        return 0
    if args.mode == "monitor":
        from .report import monitor as check

        if not 0 <= args.min_hourly_completeness <= 1:
            parser.error("Hourly completeness must be between zero and one")
        return check(storage, start, end, args.products, min_hourly_completeness=args.min_hourly_completeness)
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    if set(args.stations or []) - set(config["stations"]):
        parser.error("Unknown station in --stations")
    if (min(args.workers, args.checkpoint_objects) < 1 or args.max_bytes < 0
            or any(lead < 0 for lead in args.leads or []) or args.max_lead is not None and args.max_lead < 0):
        parser.error("Use positive worker count and nonnegative bandwidth and forecast leads")
    if args.mode == "pilot" and args.profile is None and args.products is None and args.source != "cog" and args.scope is None:
        args.profile = "essential"
    if args.profile is not None and args.profile not in registry["profiles"]:
        parser.error(f"Unknown profile {args.profile!r}")
    args.selection = registry["profiles"].get(args.profile)
    if args.selection and args.products and set(args.products) - set(args.selection["products"]):
        parser.error("Selected products must belong to the specified profile")
    args.products = args.products or (args.selection["products"] if args.selection else
                                      ["cog_core"] if args.source == "cog" else ["NBH"])
    args.scope = args.scope or ("surface" if args.selection else "extremes")
    if args.interpolation == "bilinear" and (args.source == "cog" or set(args.products).intersection(archive.TEXT)):
        parser.error("Bilinear extraction is available for native GRIB products")
    if any((product in COG_PRODUCTS) != (args.source == "cog") for product in args.products):
        parser.error("Select cog_qmd or cog_core with --source cog, or a native text or GRIB product with aws or nomads")
    try:
        if args.mode == "pilot":
            args.cycles = args.cycles or registry["pilot"]["cycles"]
            if args.max_lead is None:
                args.leads = args.leads or registry["pilot"]["leads"]
            budget = archive.Budget(args.max_bytes)
            status = 0
            for day in registry["pilot"]["days"]:
                stamp = as_utc(day)
                if start <= stamp < end:
                    status |= archive.run(lake, config, args, stamp, stamp + pd.Timedelta(days=1),
                                          budget=budget, storage=storage)
            return status
        args.cycles = args.cycles or list(range(24))
        return archive.run(lake, config, args, start, end, storage=storage)
    except StorageFull as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
