"""Inventory IFS HRES, HRRR and NBM and prepare their point-in-time features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import tomllib

from filelock import FileLock
import pandas as pd
import pyarrow.parquet as pq

from ..store import months
from . import data
from .deterministic_features import prepare_features, weather_regime
from .deterministic_nwp import SOURCES, archives, prepare_runs
from .extended_metrics import KEY, clock_slot
from .artifacts import json_write, signature, station_registry, write
from .model_registry import PRIMARY

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)
DEFAULT_CONFIG = ROOT / "config/running_high.toml"
DEFAULT_OUTPUT = "forecast/deterministic_nwp"
STATION_FEED_POINTER = "station_feed_latest.json"


def configuration(path):
    definitions = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    defaults = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))["experiment"]
    settings = defaults | definitions["experiment"]
    if settings["observation_delay_minutes"] > 0 and "station_feed_delay_minutes" not in definitions["experiment"]:
        settings.pop("station_feed_delay_minutes", None)
    if not settings["start"] < settings["validation_start"] < settings["test_start"] < settings["end"]:
        raise ValueError("Expected start < validation_start < test_start < end")
    if settings["issue_minutes"] != 60 or settings["target"] != "max":
        raise ValueError("This experiment requires hourly Central Park daily-high forecasts")
    if not 0 <= settings["attribution_issues"] <= 504:
        raise ValueError("attribution_issues must be between 0 and 504")
    for source in SOURCES:
        options = definitions[source]
        if not 0 <= options.get("lag_hours", 0) < options["max_age_hours"]:
            raise ValueError(f"Invalid release lag or maximum age for {source}")
    if not all(settings["outcome_min"] <= value <= settings["outcome_max"]
               for value in settings["brier_thresholds_f"]):
        raise ValueError("Brier thresholds must be within the settlement grid")
    return definitions, settings


def time_range(settings):
    start = pd.Timestamp(settings["start"], tz="UTC") - pd.Timedelta(days=1)
    stop = pd.Timestamp(settings["end"], tz="UTC") + pd.Timedelta(hours=6)
    return start, stop


def inventory(lake, definitions, settings):
    first, stop = time_range(settings)
    manifests = []
    for source in SOURCES:
        oldest = first - pd.Timedelta(hours=definitions[source]["max_age_hours"])
        for path, archive in archives(lake, source, oldest, stop):
            metadata = pq.read_metadata(path)
            manifests.append(dict(source=source, archive=archive, month=path.parent.name.split("=")[-1],
                                  rows=metadata.num_rows, file=str(path)))
    return pd.DataFrame(manifests, columns=["source", "archive", "month", "rows", "file"])


def observation_files(lake, settings):
    first = (pd.Timestamp(settings["start"]) - pd.Timedelta(days=4)).strftime("%Y-%m")
    last = settings["end"][:7]
    return [path for path in lake.glob("normalized/observations/source=*/station=*/month=*/rows.parquet")
            if first <= path.parent.name.split("=")[-1] <= last]


def file_snapshot(lake, table, settings):
    paths = [Path(path) for path in table.file]
    paths.extend(lake.glob("normalized/daily/source=nws_cli/year=*/rows.parquet"))
    paths.extend(lake.glob("metadata/*.parquet"))
    forecast = Path(__file__).parent
    code = [*forecast.glob("deterministic_*.py"),
            *(forecast / f"{name}.py" for name in ("data", "full_gnn_nwp", "model_registry")),
            ROOT / "chronokalshi/features.py", ROOT / "chronokalshi/temperature.py"]
    return signature([*paths, *code, *observation_files(lake, settings)])


def observation_frame(lake, cache, settings):
    geography = station_registry(lake).reset_index(drop=True)
    by_month = {}
    for path in observation_files(lake, settings):
        by_month.setdefault(path.parent.name, []).append(path)
    versions = (data.observation_cache_version(settings),)

    def load(interval):
        first, stop = interval
        prior = first - pd.Timedelta(days=3)
        sources = [lake / "metadata/stations.parquet"]
        for month in (prior, first, stop):
            sources.extend(by_month.get(f"month={month:%Y-%m}", []))
        latest_source = max(path.stat().st_mtime_ns for path in sources)
        name = f"{first:%Y-%m-%d}_{stop:%Y-%m-%d}.parquet"
        candidates = [lake / "forecast/cache" / version / name for version in versions]
        for version in versions:
            candidates.extend(cache.glob(f"*/{version}/{name}"))
        fresh = [(path.stat().st_mtime_ns, path) for path in candidates if path.is_file()]
        stamp, candidate = max(fresh, default=(0, None), key=lambda item: item[0])
        if candidate is not None and stamp >= latest_source:
            columns = [key for key in pq.read_schema(candidate).names
                       if not key.startswith("retro_") and key != "verification"]
            return pd.read_parquet(candidate, columns=columns)
        frame = data._observation_month(lake, cache / signature([Path(data.__file__), *sources]),
                                        geography, settings, interval)
        return frame.drop(columns=[key for key in frame if key.startswith("retro_") or key == "verification"])

    with ThreadPoolExecutor(max_workers=min(3, settings["threads"])) as pool:
        raw = pd.concat(pool.map(load, months(settings["start"], settings["end"])), ignore_index=True)
    raw["observed_extreme"] = raw["observed_max"]
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = (raw.assign(observation_cutoff_utc=raw.issue_at) if "station_feed_delay_minutes" in settings
             else data.observation_delay(raw, tuple(geography.station), settings))
    frame = data.add_labels(data.shared_features(frame, geography, edges), data.cli_labels(lake, "max"))
    frame["split"] = data.split_days(frame, settings, settings["start"])
    frame.loc[frame.actual.isna() | frame.label_at.le(frame.issue_at), "split"] = "excluded"
    frame["regime"] = weather_regime(frame)
    season = pd.to_datetime(frame.day).dt.month.mod(12).floordiv(3)
    frame["season"] = season.map(dict(enumerate(("DJF", "MAM", "JJA", "SON"))))
    frame["hour"] = clock_slot(frame)
    frame["horizon"] = pd.cut(frame.minutes_left / 60, [-1, 0, 3, 6, 12, 24, 48],
                              labels=["Endpoint", "0–3 h", "3–6 h", "6–12 h", "12–24 h", "24–48 h"])
    return frame, geography, edges


def audit_schedule(frame, runs):
    checks = data.cli_calendar_checks(frame)
    checks.update(future_observation=frame.observation_cutoff_utc.gt(frame.issue_at),
                  duplicate_issue_key=frame.duplicated(KEY))
    inventory_rows = []
    for source, run in runs.items():
        init, release = frame[f"{source}_init"], frame[f"{source}_release"]
        checks.update({
            f"{source}_future_initialization": init.gt(frame.issue_at),
            f"{source}_future_publication": release.gt(frame.issue_at),
            f"{source}_publication_precedes_init": release.lt(init),
            f"{source}_missing_publication": init.notna() & release.isna(),
        })
        old_init, old_release = frame[f"{source}_previous_init"], frame[f"{source}_previous_release"]
        checks[f"{source}_invalid_previous_run"] = old_init.notna() & (
            old_init.ge(init) | old_release.gt(frame.issue_at) | old_release.lt(old_init))
        for row in run.index.groupby("basis", sort=True).agg(
                runs=("init_at", "size"), first_init=("init_at", "min"), last_init=("init_at", "max"),
                max_native_lead=("length", "max")).reset_index().itertuples(index=False):
            inventory_rows.append(dict(source=source, basis=row.basis, runs=row.runs, first_init=row.first_init,
                                       last_init=row.last_init, max_native_lead=row.max_native_lead - 1))
    audit = pd.DataFrame({"check": list(checks), "violations": [int(mask.sum()) for mask in checks.values()]})
    if audit.violations.any():
        raise ValueError(f"Point-in-time audit failed: {audit.loc[audit.violations.ne(0)].to_dict('records')}")
    return audit, pd.DataFrame(inventory_rows, columns=[
        "source", "basis", "runs", "first_init", "last_init", "max_native_lead",
    ])


def matched_coverage(frame, settings, test):
    available = frame[[f"{source}_available" for source in SOURCES]].all(axis=1).to_numpy()
    splits = ("train", "validation", "test")
    masks = (available & frame.split.eq("train").to_numpy(),
             available & frame.split.eq("validation").to_numpy(), test)
    dates = [frame.loc[mask, "day"] for mask in masks]
    days = [split_dates.nunique() for split_dates in dates]
    minimums = [settings[f"minimum_{split}_days"] for split in ("training", "validation", "test")]
    ready = all(count >= required for count, required in zip(days, minimums, strict=True))
    rows = [{"cohort": "matched", "configuration": label, "split": split, "days": count,
             "issues": len(split_dates), "minimum_days": minimum, "ready": ready,
             "first_day": split_dates.min(), "last_day": split_dates.max()}
            for label in PRIMARY
            for split, count, minimum, split_dates in zip(splits, days, minimums, dates, strict=True)]
    return masks, ready, pd.DataFrame(rows)


def schedule_only(frame):
    drop = [name for name in frame if name == "history" or name.startswith(("nwp__", "spatial__"))
            or (name.startswith("K") and "__" in name)]
    return frame.drop(columns=drop)


def run(lake, output, path, phase, *, station_feed_delay_minutes=None):
    definitions, settings = configuration(path)
    settings.pop("legacy_running_high", None)
    pointer_name = "latest.json"
    if station_feed_delay_minutes is None:
        station_feed_delay_minutes = settings.get("station_feed_delay_minutes")
    if station_feed_delay_minutes is not None:
        if station_feed_delay_minutes < 0:
            raise ValueError("Station feed delay must be nonnegative")
        settings.update(station_feed_delay_minutes=station_feed_delay_minutes, observation_delay_minutes=0)
        pointer_name = STATION_FEED_POINTER
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "workflow.lock"):
        table = inventory(lake, definitions, settings)
        write(output, "archive_inventory", table)
        if phase == "inventory":
            return output
        fingerprint = file_snapshot(lake, table, settings)
        run_id = hashlib.sha256(repr((fingerprint, definitions, settings)).encode()).hexdigest()[:16]
        target = output / "runs" / run_id
        stations = tuple(station_registry(lake).station)
        settings["station_ids"] = list(stations)
        first, stop = time_range(settings)
        runs = {source: prepare_runs(lake, output / "run_cache", source, first, stop, stations, definitions[source])
                for source in SOURCES}
        prepared = target / "prepared.parquet"
        if prepared.exists():
            frame = pd.read_parquet(prepared)
            geography = station_registry(lake).reset_index(drop=True)
            edges = pd.read_parquet(lake / "metadata/edges.parquet")
        else:
            LOG.info("Preparing causal station observations and aligned NWP features")
            frame, geography, edges = observation_frame(lake, output / "observation_cache", settings)
            frame = prepare_features(frame, runs, settings["feature_batch_size"])
        if file_snapshot(lake, inventory(lake, definitions, settings), settings) != fingerprint:
            raise RuntimeError("Archive inputs changed during preparation. Rerun to use a consistent snapshot.")
        audit, provenance = audit_schedule(frame, runs)
        test = (frame.split.eq("test") & frame.actual.notna()
                & frame[[f"{source}_available" for source in SOURCES]].all(axis=1)).to_numpy()
        _, _, coverage = matched_coverage(frame, settings, test)
        json_write(target / "configuration.json", {"settings": settings, "definitions": definitions,
                                                   "input_signature": fingerprint})
        write(target, "point_in_time_audit", audit)
        write(target, "run_provenance", provenance)
        write(target, "coverage", coverage)
        schedule = schedule_only(frame)
        write(target, "schedule", schedule)
        if not prepared.exists():
            write(target, "prepared", frame)
        json_write(output / pointer_name, {"run": target.relative_to(output).as_posix()})
        LOG.info("Prepared %d issuances. Inspect coverage.parquet for cohort readiness.", len(frame))
        return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--station-feed-delay-minutes", type=int,
                        help="Use KNYC METAR and nearby ASOS/METAR with a per-report delay, in a separate snapshot")
    parser.add_argument("--phase", choices=("inventory", "prepare"), default="prepare")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = run(args.lake, args.output or args.lake / DEFAULT_OUTPUT, args.config, args.phase,
               station_feed_delay_minutes=args.station_feed_delay_minutes)
    print(path.resolve())


if __name__ == "__main__":
    main()
