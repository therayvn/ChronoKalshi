"""Command line for NBM inventory, historical backfill, and operational updates."""

import argparse
import tomllib
from pathlib import Path

import pandas as pd

from ..store import Lake
from . import archive
from .schema import COG_PRODUCTS, FIRST_DAY, PRODUCTS, as_utc


def acquisition_parser(parser, live=False):
    parser.add_argument("--start", default=None if live else FIRST_DAY)
    parser.add_argument("--end")
    parser.add_argument("--source", choices=["aws", "nomads", "cog"], default="aws")
    parser.add_argument("--products", nargs="+", choices=PRODUCTS, default=["NBP", "NBH", "NBS"])
    parser.add_argument("--stations", nargs="+")
    parser.add_argument("--cycles", nargs="+", type=int, choices=range(24), default=list(range(24)))
    parser.add_argument("--leads", type=int, nargs="+")
    parser.add_argument("--all-leads", action="store_true", help="Include native core files beyond hour 36")
    parser.add_argument("--scope", choices=["extremes", "temperature", "surface"], default="extremes")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--exact", action="store_true", help="Read GRIB indexes for a selected-range estimate")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--max-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--neighbors", action="store_true")
    parser.add_argument("--land-mask", type=Path, help="Static GRIB land mask on the exact NBM grid")
    parser.add_argument("--elevation", type=Path, help="Static GRIB orography on the exact NBM grid")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/history.toml"))
    commands = parser.add_subparsers(dest="mode", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--start", default=FIRST_DAY)
    inventory.add_argument("--end")
    acquisition_parser(commands.add_parser("backfill"))
    acquisition_parser(commands.add_parser("update"), live=True)
    commands.add_parser("coverage")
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
    if args.mode == "coverage":
        coverage = archive.coverage(lake.root)
        print(coverage.to_string(index=False) if not coverage.empty else "No normalized NBM forecasts.")
        return 0
    now = pd.Timestamp.now(tz="UTC").normalize()
    start = as_utc(args.start) if args.start else now - pd.Timedelta(days=2)
    end = as_utc(args.end) if args.end else now + pd.Timedelta(days=1)
    if start >= end or start != start.normalize() or end != end.normalize():
        parser.error("Use a nonempty half-open UTC date range")
    if args.mode == "inventory":
        dates, path = archive.day_inventory(lake, start, end)
        print(f"{dates.prefix_available.sum():,}/{len(dates):,} AWS daily prefixes. {path}")
        return 0
    if args.mode == "prepare":
        from .datasets import prepare as build

        dates = {name: getattr(args, name) for name in ("training_start", "validation_start", "test_start")}
        counts = build(lake.root, start, end, dates, minutes=args.minutes, max_age_hours=args.max_age_hours)
        print(counts.to_string(index=False))
        return 0
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    if set(args.stations or []) - set(config["stations"]):
        parser.error("Unknown station in --stations")
    if args.workers < 1 or args.max_bytes < 0 or any(lead < 0 for lead in args.leads or []):
        parser.error("Use positive worker count and nonnegative bandwidth and forecast leads")
    if any((product in COG_PRODUCTS) != (args.source == "cog") for product in args.products):
        parser.error("Select cog_qmd or cog_core with --source cog, or a native text or GRIB product with aws or nomads")
    return archive.run(lake, config, args, start, end)


if __name__ == "__main__":
    raise SystemExit(main())
