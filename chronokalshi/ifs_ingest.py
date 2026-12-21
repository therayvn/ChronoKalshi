"""Quota-aware IFS HRES Single Runs acquisition."""

import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, fields, replace
from email.utils import parsedate_to_datetime
from itertools import islice

from filelock import FileLock, Timeout
import pandas as pd
import requests

from .ifs_archive import (
    API_MODEL, ARCHIVED_OPERATIONAL_START, ARCHIVE_START, CYCLE_HOURS, EXTRA, HOUR, KEY, TARGET, TEMP,
    archive_paths, legacy_rows, response_rows, save_rows,
)
from .nwp import SINGLE_RUN, station_points

LOG = logging.getLogger(__name__)
DAY = pd.Timedelta(days=1)
OBS_SOURCES = ("noaa_asos_minute", "iem_minute", "iem_metar", "noaa_ghcnh")
FREE_LIMITS = {"minute": 600, "hour": 5000, "day": 10000, "month": 300000}


def now():
    return pd.Timestamp.now(tz="UTC")


@dataclass(frozen=True)
class Settings:
    horizon_hours: int = 48
    cycle_hours: tuple[int, ...] = CYCLE_HOURS
    publication_lag_hours: int = 8
    workers: int = 8
    batch_locations: int = 8
    minute_budget: int = 550
    hour_budget: int = 4500
    daily_budget: int = 9500
    monthly_budget: int = 290000
    archive_recheck_days: int = 30
    customer_api: bool = False

    @classmethod
    def from_config(cls, config):
        settings = cls(**config.get("ifs_single_runs", {}))
        for entry in fields(cls):
            value = getattr(settings, entry.name)
            if entry.name not in {"customer_api", "cycle_hours"} and (type(value) is not int or value < 1):
                raise ValueError(f"Expected a positive integer for {entry.name}")
        hours = settings.cycle_hours
        if not isinstance(hours, (tuple, list)) or not hours or any(
            type(hour) is not int or hour not in CYCLE_HOURS for hour in hours
        ) or len(set(hours)) != len(hours):
            raise ValueError("cycle_hours must contain distinct UTC hours from 0, 6, 12, and 18")
        if not 24 <= settings.horizon_hours <= 90 or not 6 <= settings.publication_lag_hours <= 24:
            raise ValueError("Use 24–90 forecast hours and a 6–24 hour publication lag")
        if not isinstance(settings.customer_api, bool):
            raise ValueError("customer_api must be true or false")
        if not settings.customer_api and any(settings.budgets[key] > cap for key, cap in FREE_LIMITS.items()):
            raise ValueError("Configured budgets exceed the published free-tier limits")
        return replace(settings, cycle_hours=tuple(hours))

    @property
    def budgets(self):
        return dict(minute=self.minute_budget, hour=self.hour_budget,
                    day=self.daily_budget, month=self.monthly_budget)


def expected_cycles(settings, at):
    cycles = pd.date_range(ARCHIVE_START, at - settings.publication_lag_hours * HOUR, freq="6h")
    return cycles[cycles.hour.isin(settings.cycle_hours)]


def weight(locations, variables, hours):
    # Use integer milliquota units and round up if the duration adds a fractional cost.
    return locations * max(1000, math.ceil(100 * variables * max(hours, 336) / 336))


def budget_windows(at):
    return dict(minute=at - pd.Timedelta(minutes=1), hour=at - HOUR,
                day=at - DAY, month=at.normalize().replace(day=1))


def ledger_path(root):
    return root / "checkpoints/ifs_single_runs/quota.sqlite3"


def open_ledger(root, *, write=False):
    path = ledger_path(root)
    if not write and path.exists():
        return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path if write else ":memory:", timeout=30)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, at INTEGER NOT NULL, phase INTEGER NOT NULL,
            init TEXT NOT NULL, stations TEXT NOT NULL, fields TEXT NOT NULL, hours INTEGER NOT NULL,
            cost INTEGER NOT NULL, status TEXT NOT NULL, detail TEXT
        );
        CREATE INDEX IF NOT EXISTS attempts_at ON attempts(at);
        CREATE TABLE IF NOT EXISTS deferred (
            init TEXT NOT NULL, station TEXT NOT NULL, variable TEXT NOT NULL, hours INTEGER NOT NULL,
            until INTEGER NOT NULL, status TEXT NOT NULL,
            PRIMARY KEY (init, station, variable, hours)
        );
        CREATE TABLE IF NOT EXISTS state (name TEXT PRIMARY KEY, until INTEGER NOT NULL);
    """)
    return db


def quota(db, settings, at):
    result = {}
    for name, since in budget_windows(at).items():
        used = db.execute("SELECT COALESCE(SUM(cost), 0) FROM attempts WHERE at >= ?",
                          (since.timestamp(),)).fetchone()[0]
        result[name] = dict(limit=settings.budgets[name], used=used / 1000,
                            remaining=max(0, settings.budgets[name] - used / 1000))
    return result


def observation_rank(root, stations, first, last):
    def coverage(station):
        months = {p.parent.name for source in OBS_SOURCES for p in
                  (root / f"normalized/observations/source={source}/station={station}").glob("month=*/rows.parquet")
                  if f"month={first:%Y-%m}" <= p.parent.name <= f"month={last:%Y-%m}"}
        return len(months)

    return tuple(sorted(stations, key=lambda s: (-coverage(s), s)))


class Coverage:
    def __init__(self, hours):
        self.hours = hours
        self.first_day = defaultdict(int)
        self.horizon = defaultdict(int)

    def add(self, rows):
        cols = ["initialization_time_utc", "station_id", "variable"]
        for counts, hours in ((self.first_day, 24), (self.horizon, self.hours)):
            subset = rows.loc[rows.forecast_lead_hours.between(0, hours - 1)]
            counts.update(subset.groupby(cols, sort=False).size().to_dict())


@dataclass(frozen=True)
class Job:
    phase: int
    init: pd.Timestamp
    stations: tuple
    fields: tuple
    hours: int

    @property
    def cost(self):
        return weight(len(self.stations), len(self.fields), self.hours)


def plan(phase, cycles, stations, coverage, deferred, settings, at):
    """Plan one phase from the current state. Return work and the count of pending recent gaps."""
    hours = settings.horizon_hours
    present = {init for init in cycles if coverage.first_day.get((init, TARGET, TEMP), 0)}
    usable = {init for init in present if coverage.first_day[init, TARGET, TEMP] == 24}
    first, last = min(present, default=cycles[0]), max(present, default=cycles[0])
    if phase == 1:
        # Try the historically reliable 00/12 UTC slots and the newer four-cycle
        # archive first when intermediate cycles are enabled.
        cycle_order = sorted(cycles, key=lambda t: (
            t in usable, t < ARCHIVED_OPERATIONAL_START and t.hour in (6, 18),
            not first <= t <= last, t,
        ))
    else:
        # Spatial and feature coverage add value on the same initialized trajectories.
        cycle_order = sorted(present, key=lambda t: (
            t not in usable,
            -sum(coverage.first_day.get((t, station, TEMP), 0) == 24 for station in stations), t,
        ))
    fields = (TEMP,) if phase <= 2 else EXTRA
    sites = (TARGET,) if phase in (1, 3) else stations
    jobs, pending = [], 0
    for init in cycle_order:
        missing_cycle = deferred.get((init, "*", "*", 0))
        if missing_cycle is not None:
            pending += phase == 1 and init > at - 2 * DAY and init not in usable
            continue
        groups = {}
        for site in sites:
            if phase == 4 and not coverage.first_day.get((init, site, TEMP), 0):
                continue
            missing = []
            for field in fields:
                key = init, site, field
                if coverage.horizon.get(key, 0) >= hours:
                    continue
                if (*key, hours) in deferred:
                    leads = coverage.first_day.get(key, 0)
                    minimum = 24 if phase <= 2 else 1
                    pending += init > at - 2 * DAY and leads < minimum
                    continue
                missing.append(field)
            if missing:
                groups.setdefault(tuple(missing), []).append(site)
        for variables, members in groups.items():
            one = weight(1, len(variables), hours)
            max_locations = min(settings.batch_locations, 1 + len(stations),
                                min(settings.budgets.values()) * 1000 // one)
            if max_locations < 1:
                # The smallest location request can always be split into 1-call feature groups.
                for station in members:
                    for i in range(0, len(variables), 10):
                        jobs.append(Job(phase, init, (station,), variables[i:i + 10], hours))
                continue
            for i in range(0, len(members), max_locations):
                jobs.append(Job(phase, init, tuple(members[i:i + max_locations]), variables, hours))
    return jobs, pending


def deferred_cycles(db, at):
    return {(pd.Timestamp(init), station, field, hours): status for init, station, field, hours, status in
            db.execute("SELECT init, station, variable, hours, status FROM deferred WHERE until > ?", (at.timestamp(),))}


class Client:
    def __init__(self, settings):
        self.settings = settings
        self.local = threading.local()
        self.url = SINGLE_RUN
        self.key = None
        if settings.customer_api:
            self.url = SINGLE_RUN.replace("://single-", "://customer-single-", 1)
            self.key = os.environ.get("OPEN_METEO_API_KEY")
            if not self.key:
                raise ValueError("Set OPEN_METEO_API_KEY for the customer Single Runs endpoint")

    def fetch(self, job, points):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        sites = points.loc[list(job.stations)]
        params = dict(
            latitude=",".join(sites.latitude.map(str)), longitude=",".join(sites.longitude.map(str)),
            elevation=",".join(["nan"] * len(sites)), cell_selection="nearest", models=API_MODEL,
            hourly=",".join(job.fields), run=job.init.strftime("%Y-%m-%dT%H:%M"),
            forecast_hours=job.hours, timezone="GMT", wind_speed_unit="kmh",
        )
        if self.key:
            params["apikey"] = self.key
        try:
            response = self.local.session.get(self.url, params=params, timeout=(10, 45), allow_redirects=False)
        except requests.RequestException as exc:
            return "retry", type(exc).__name__, None
        code = response.status_code
        if code == 429:
            try:
                reason = response.json().get("reason", "")
            except (ValueError, AttributeError):
                reason = ""
            return "rate_limited", (response.headers.get("Retry-After", ""), str(reason)[:200]), None
        if code in (408, 425) or code >= 500:
            return "retry", f"HTTP {code}", None
        try:
            payload = response.json()
        except ValueError:
            return ("retry" if code == 200 else "error"), f"HTTP {code}, invalid JSON", None
        reason = str(payload.get("reason", "")) if isinstance(payload, dict) else ""
        if reason.startswith("The requested model run is not available.") and code in (200, 400, 404):
            return "unavailable", reason, None
        if code != 200 or (isinstance(payload, dict) and payload.get("error")):
            return "error", f"HTTP {code}: {reason[:200]}", None
        try:
            return "received", "", response_rows(payload, job, points, self.settings.publication_lag_hours)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
            return "retry", f"Invalid single-run response: {exc}", None


def rate_limit_end(header, at):
    if header.isdecimal():
        return at + pd.Timedelta(seconds=max(60, int(header)))
    if header:
        try:
            return max(at + pd.Timedelta(minutes=1), pd.Timestamp(parsedate_to_datetime(header)))
        except (TypeError, ValueError):
            pass
    return at + HOUR


def reserve(db, job, at):
    result = db.execute(
        "INSERT INTO attempts(at, phase, init, stations, fields, hours, cost, status) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
        (math.ceil(at.timestamp()), job.phase, job.init.isoformat(), json.dumps(job.stations),
         json.dumps(job.fields), job.hours, job.cost, "reserved"),
    )
    return result.lastrowid


def record(db, job, attempt, status, detail, coverage, settings, at):
    again = at + (6 * HOUR if job.init > at - 2 * DAY else settings.archive_recheck_days * DAY)
    if status == "unavailable":
        misses = [("*", "*", 0)]
    elif status == "received":
        misses = [(station, field, job.hours) for station in job.stations for field in job.fields
                  if coverage.horizon.get((job.init, station, field), 0) < job.hours]
        status = "partial" if misses else "complete"
    else:
        misses = []
    db.executemany("INSERT OR REPLACE INTO deferred VALUES(?, ?, ?, ?, ?, ?)",
                   [(job.init.isoformat(), station, field, hours, math.ceil(again.timestamp()), status)
                    for station, field, hours in misses])
    if status == "rate_limited":
        header, detail = detail
        until = rate_limit_end(header, at)
        db.execute("INSERT INTO state VALUES('rate_limit', ?) ON CONFLICT(name) DO UPDATE SET "
                   "until = max(until, excluded.until)", (math.ceil(until.timestamp()),))
        detail = f"{detail or 'HTTP 429'} (cooldown until {until.isoformat()})"
    db.execute("UPDATE attempts SET status = ?, detail = ? WHERE id = ?", (status, detail, attempt))


def load_coverage(root, points, cycles, settings, *, apply, variables=(TEMP, *EXTRA)):
    coverage = Coverage(settings.horizon_hours)
    paths = archive_paths(root, cycles[0], cycles[-1])
    for path in paths:
        coverage.add(pd.read_parquet(path, columns=KEY))
    for rows in legacy_rows(root, points, cycles[0], cycles[-1], settings.horizon_hours,
                            settings.publication_lag_hours, variables=variables):
        rows = rows.loc[rows.initialization_time_utc.isin(cycles)]
        month = rows.initialization_time_utc.iat[0].strftime("%Y-%m")
        previous = next((p for p in paths if p.parent.name == f"month={month}"), None)
        if previous is not None:
            existing = pd.MultiIndex.from_frame(pd.read_parquet(previous, columns=KEY))
            rows = rows.loc[~pd.MultiIndex.from_frame(rows[KEY]).isin(existing)]
        if not rows.empty:
            if apply:
                for merged in save_rows(root, rows):
                    coverage.add(merged)
                continue
            # A run with disjoint cached and downloaded leads needs summed coverage.
            cached = Coverage(settings.horizon_hours)
            cached.add(rows)
            for dest, new in ((coverage.first_day, cached.first_day), (coverage.horizon, cached.horizon)):
                for cell, count in new.items():
                    dest[cell] += count
    return coverage


def estimate(cycles, jobs, deferred, coverage, limits, max_requests=None):
    usable = sum(coverage.first_day.get((init, TARGET, TEMP), 0) == 24 for init in cycles)
    missing = sum(coverage.first_day.get((job.init, TARGET, TEMP), 0) < 24 for job in jobs)
    pending = len({init for init, station, field, hours in deferred
                   if init in cycles and (station, field) in {("*", "*"), (TARGET, TEMP)}
                   and hours in (0, coverage.hours)})
    budget = math.floor(min(limits[name]["remaining"] for name in ("hour", "day", "month")))
    if max_requests is not None:
        budget = min(budget, max_requests)
    return dict(
        first_cycle=cycles[0].isoformat(), last_cycle=cycles[-1].isoformat(),
        scheduled_cycles=len(cycles), usable_knyc_temperature_runs=usable,
        knyc_temperature_requests=len(jobs), knyc_cycles_deferred_or_unavailable=pending,
        max_additional_usable_knyc_runs_within_budget=min(missing, budget), quota=limits,
    )


def download_phase(db, root, jobs, points, coverage, settings, allowance, client):
    """Persist quota reservations before sending and persist data before marking outcomes."""
    work = iter(jobs)
    used = 0
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        for batch in iter(lambda: list(islice(work, settings.workers)), []):
            queue = batch
            retries = defaultdict(int)
            while queue:
                at = now()
                limits = quota(db, settings, at)
                dispatch, stop = [], None
                for i, job in enumerate(queue):
                    calls = job.cost / 1000
                    if allowance is not None and used >= allowance:
                        stop = "request cap"
                        break
                    blockers = [name for name, window in limits.items() if window["remaining"] < calls]
                    # A temperature batch can use the last few available station calls.
                    if job.phase == 2 and blockers:
                        locations = math.floor(min(window["remaining"] for window in limits.values()))
                        if locations:
                            queue[i:i + 1] = [replace(job, stations=job.stations[:locations]),
                                              replace(job, stations=job.stations[locations:])]
                            job = queue[i]
                            calls = job.cost / 1000
                            blockers = []
                    if blockers:
                        stop = ", ".join(blockers) + " quota"
                        break
                    dispatch.append(job)
                    for window in limits.values():
                        window["remaining"] = round(window["remaining"] - calls, 3)
                    used += 1
                with db:
                    ids = [reserve(db, job, at) for job in dispatch]
                futures = [pool.submit(client.fetch, job, points) for job in dispatch]
                results = [future.result() for future in futures]
                frames = [frame for _, _, frame in results if frame is not None and not frame.empty]
                if frames:
                    rows = pd.concat(frames, ignore_index=True)
                    for merged in save_rows(root, rows):
                        coverage.add(merged)
                with db:
                    for job, req, (status, detail, _) in zip(dispatch, ids, results, strict=True):
                        record(db, job, req, status, detail, coverage, settings, now())
                if dispatch and used and used % (25 * settings.workers) == 0:
                    LOG.info("Phase %s: %s requests attempted in this invocation", batch[0].phase, used)
                for status, detail, _ in results:
                    if status in {"rate_limited", "error"}:
                        reason = (detail[1] or "HTTP 429") if status == "rate_limited" else detail
                        return used, f"{status}: {reason}", status == "error"
                if stop and stop != "minute quota":
                    return used, stop, False
                retry = [job for job, (status, _, _) in zip(dispatch, results, strict=True) if status == "retry"]
                queue = retry + queue[len(dispatch):]
                if retry:
                    for job in retry:
                        retries[job] += 1
                    count = max(retries[job] for job in retry)
                    LOG.warning("Phase %s: %s temporary failures, %s", batch[0].phase, len(retry),
                                next(detail for status, detail, _ in results if status == "retry"))
                    if count == 3:
                        return used, "temporary failures persisted after three attempts", True
                    time.sleep(2 ** (count - 1))
                elif stop == "minute quota":
                    time.sleep(1)
    return used, None, False


def run(lake, config, *, apply=False, max_phase=1, max_requests=None):
    settings = Settings.from_config(config)
    if max_phase not in (1, 2, 3, 4) or (max_requests is not None and max_requests < 1):
        raise ValueError("Expected 1–4 phases and a positive request cap")
    root = lake.root
    lock = FileLock(str(ledger_path(root)) + ".lock", timeout=0)
    if apply:
        ledger_path(root).parent.mkdir(parents=True, exist_ok=True)
        try:
            with lock, closing(open_ledger(root, write=True)) as db:
                return _run(lake, config, settings, db, apply, max_phase, max_requests)
        except Timeout:
            LOG.error("Another IFS single-run ingestion holds the lake lock")
            return 1
    with closing(open_ledger(root)) as db:
        return _run(lake, config, settings, db, apply, max_phase, max_requests)


def _run(lake, config, settings, db, apply, max_phase, max_requests):
    root = lake.root
    at = now()
    cycles = expected_cycles(settings, at)
    points = station_points(lake, config["stations"]).set_index("station")
    if TARGET not in points.index or not (points.latitude.between(-90, 90) &
                                          points.longitude.between(-180, 180)).all():
        raise ValueError("A valid station registry including KNYC is required")
    station_ids = observation_rank(root, points.index.drop(TARGET), cycles[0], cycles[-1])
    coverage = load_coverage(root, points, cycles, settings, apply=apply,
                             variables=(TEMP,) if max_phase <= 2 else (TEMP, *EXTRA))
    deferred = deferred_cycles(db, at)
    jobs, _ = plan(1, cycles, station_ids, coverage, deferred, settings, at)
    forecast = estimate(cycles, jobs, deferred, coverage, quota(db, settings, at), max_requests)
    print(json.dumps(forecast, indent=2), flush=True)
    if not apply:
        return 0
    cooldown = db.execute("SELECT until FROM state WHERE name = 'rate_limit'").fetchone()
    if cooldown and cooldown[0] > at.timestamp():
        LOG.info("Rate-limit cooldown until %s", pd.Timestamp(cooldown[0], unit="s", tz="UTC"))
        return 0
    client = Client(settings)
    for phase in range(1, max_phase + 1):
        if phase != 1:
            jobs, pending = plan(phase, cycles, station_ids, coverage, deferred_cycles(db, now()), settings, now())
        LOG.info("Phase %s: %s planned HTTP requests, %.1f estimated calls", phase, len(jobs),
                 sum(job.cost for job in jobs) / 1000)
        attempted, stop, failed = download_phase(db, root, jobs, points, coverage, settings, max_requests, client)
        if max_requests is not None:
            max_requests -= attempted
        if stop:
            LOG.info("Stopped in phase %s after %s attempts: %s", phase, attempted, stop)
            return int(failed)
        # Give recent data time to arrive before starting a lower priority phase.
        _, pending = plan(phase, cycles, station_ids, coverage, deferred_cycles(db, now()), settings, now())
        if pending:
            LOG.info("Phase %s has %s recent data gaps awaiting archive publication", phase, pending)
            break
    return 0
