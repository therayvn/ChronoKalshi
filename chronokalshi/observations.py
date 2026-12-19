"""Historical observation and official climate products."""

import calendar
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import pandas as pd

from .store import months, read_json, set_range, utc

IEM = "https://mesonet.agron.iastate.edu"
NCEI = "https://www.ncei.noaa.gov"
METAR_NAMES = {
    "tmpf": "temp_f", "dwpf": "dewpoint_f", "relh": "rh_pct",
    "drct": "wind_from_deg", "sknt": "wind_kt", "gust": "gust_kt",
    "alti": "altimeter_inhg", "mslp": "slp_hpa", "vsby": "visibility_mi",
    "p01i": "precip_1h_in",
}
MINUTE_NAMES = {
    "tmpf": "temp_f", "dwpf": "dewpoint_f", "sknt": "wind_kt",
    "drct": "wind_from_deg", "gust_sknt": "gust_kt", "gust_drct": "gust_from_deg",
    "precip": "precip_1min_in", "pres1": "station_pressure_inhg",
    "pres2": "station_pressure_2_inhg", "pres3": "station_pressure_3_inhg",
}
BOUNDS = {
    "temp_f": (-100, 145), "dewpoint_f": (-130, 110), "rh_pct": (0, 100),
    "wind_from_deg": (0, 360), "gust_from_deg": (0, 360),
    "wind_kt": (0, 210), "gust_kt": (0, 245), "station_pressure_inhg": (20, 33),
    "slp_hpa": (850, 1100), "altimeter_inhg": (24, 33), "visibility_mi": (0, 100),
}


def run_jobs(lake, source, jobs, operation, workers):
    """Isolate failed partitions so interruptions and retries preserve progress."""
    def run(job):
        try:
            operation(*job)
        except Exception as error:
            details = [f"{len(part)} records" if isinstance(part, pd.DataFrame) else part for part in job]
            lake.log("failed", source=source, job=details, error=repr(error))
            return 1
        return 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = iter(jobs)
        failures = 0
        while batch := list(islice(pending, workers * 4)):
            failures += sum(pool.map(run, batch))
        return failures


def csv_guard(columns):
    def validate(path):
        with path.open(encoding="utf-8-sig") as body:
            for line in body:
                if not line.startswith("#"):
                    fields = set(line.strip().split(","))
                    if not columns <= fields:
                        raise ValueError(f"Expected source CSV columns {columns}, got {line[:150]!r}")
                    return
        raise ValueError("Missing CSV header")
    return validate


def normalize_iem(csv, station, source, ingested_at, start, stop):
    minute = source == "iem_minute"
    timestamp = "valid(UTC)" if minute else "valid"
    names = MINUTE_NAMES if minute else METAR_NAMES
    frame = csv.rename(columns={**names, "station": "source_station", timestamp: "observed_at"})
    frame["observed_at"] = utc(frame["observed_at"])
    frame = frame.loc[
        frame["observed_at"].between(start, stop, inclusive="left")
        & frame["source_station"].eq(station[1:])
    ].copy()
    frame["station"] = station
    frame["source"] = source
    frame["ingested_at"] = utc(ingested_at)
    frame["received_at"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    frame["native_interval_minutes"] = pd.array([1 if minute else None] * len(frame), dtype="Int16")
    frame["qc_flags"] = np.zeros(len(frame), dtype="uint16")
    for bit, (column, (lo, hi)) in enumerate(BOUNDS.items()):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            invalid = values.notna() & ~values.between(lo, hi)
            frame["qc_flags"] |= invalid.astype("uint16") * (1 << bit)
            frame[column] = values.mask(invalid).astype("float32")
    for column in (set(names.values()) - set(BOUNDS)) & set(frame):
        if column.startswith("precip"):
            frame[column + "_trace"] = frame[column].eq("T").fillna(False)
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float32")
    if minute:
        if {"temp_f", "dewpoint_f"} <= set(frame):
            t = (frame["temp_f"] - 32) / 1.8
            td = (frame["dewpoint_f"] - 32) / 1.8
            frame["rh_pct"] = (100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t))).clip(0, 100)
        frame["report_type"] = "native_one_minute"
        frame["record_id"] = "native"
        frame = frame.assign(present_fields=frame.notna().sum(axis=1)).sort_values(
            "present_fields", kind="stable").drop(columns="present_fields")
    else:
        report = frame["metar"].fillna("")
        frame["report_type"] = np.select(
            [report.str.contains(r"^SPECI\b", regex=True), report.str.contains(r"^METAR\b", regex=True)],
            ["SPECI", "METAR"], default="routine_or_special")
        frame["record_id"] = report.map(lambda value: hashlib.sha256(value.encode()).hexdigest()[:20])
    return frame


def partitions(lake, frame, source):
    if frame.empty:
        return
    for (station, month), group in frame.groupby(["station", frame["observed_at"].dt.strftime("%Y-%m")]):
        lake.write(
            f"normalized/observations/source={source}/station={station}/month={month}/rows.parquet",
            group, ["station", "observed_at", "record_id"],
        )


def ingest_asos(lake, config, stations, kind, *, start=None, end=None, refresh=False, missing_months=False):
    spec = config["observations"][kind]
    source = f"iem_{kind}"
    metadata = pd.read_parquet(lake.root / "metadata/stations.parquet").set_index("station")
    jobs = []
    for station in stations:
        first, last = set_range(spec, station)
        if kind == "metar":
            first = max(first, str(metadata.loc[station, "archive_begin"]))
        intervals = list(months(start or first, end or last))
        if missing_months:
            intervals = [(a, b) for a, b in intervals if not (
                lake.root / f"normalized/observations/source={source}/station={station}/month={a:%Y-%m}/rows.parquet"
            ).exists()]
        elif kind == "metar":
            years = {}
            for a, b in intervals:
                years.setdefault(a.year, []).append((a, b))
            intervals = [(periods[0][0], periods[-1][1]) for periods in years.values()]
        elif spec.get("request_months", 1) > 1:
            width = spec["request_months"]
            intervals = [(intervals[i][0], intervals[min(i + width, len(intervals)) - 1][1])
                         for i in range(0, len(intervals), width)]
        jobs.extend((station, a, b) for a, b in intervals)
    jobs.sort(key=lambda job: (-job[1].value, job[0]))

    def download(station, a, b):
        variables = spec.get("variables", "")
        key = f"{station}_{a:%Y%m%d}_{b:%Y%m%d}_{hashlib.sha256(variables.encode()).hexdigest()[:8]}"
        if not refresh and lake.done(source, key):
            return
        params = {"station": station[1:]}
        if kind == "minute":
            params.update(vars=variables, sts=a.isoformat(), ets=b.isoformat(), tz="UTC", sample="1min",
                          what="view", delim="comma")
            expected = {"station", "valid(UTC)", *variables.split(",")}
            path = "asos1min"
        else:
            params.update(data="all", tz="Etc/UTC", format="onlycomma", missing="M", trace="T",
                          report_type=[3, 4], year1=a.year, month1=a.month, day1=a.day,
                          year2=b.year, month2=b.month, day2=b.day)
            expected = {"station", "valid", "tmpf", "metar"}
            path = "asos"
        raw, fetched = lake.fetch(source, f"{IEM}/cgi-bin/request/{path}.py", params, ext="csv",
                                  refresh=refresh, validate=csv_guard(expected))
        csv = pd.read_csv(raw, comment="#", na_values=["M", "None", "null"], low_memory=False)
        frame = normalize_iem(csv, station, source, fetched, a, b)
        partitions(lake, frame, source)
        lake.checkpoint(source, key, rows=len(frame), station=station, start=a, end=b)

    workers = spec.get("workers", config["lake"]["workers"])
    if missing_months:
        workers = min(workers, 3)
    return run_jobs(lake, source, jobs, download, workers)


def ingest_daily(lake, config, kind, *, start=None, end=None, refresh=False):
    spec = config["observations"][kind]
    first, last = start or spec["start"], end or spec["end"]
    source = "nws_cli" if kind == "cli" else "noaa_ghcn_daily"
    intervals = range(int(first[:4]), int(last[:4])+1) if kind == "cli" else [None]

    def download(year):
        key = f"{year}_{first}_{last}"
        if not refresh and lake.done(source, key):
            return
        if kind == "cli":
            raw, fetched = lake.fetch(source, f"{IEM}/json/cli.py", {"station": "KNYC", "year": year},
                                      ext="json", refresh=refresh, validate=read_json)
            rows = read_json(raw)["results"]
            frame = pd.DataFrame(rows)
            if not frame.empty:
                frame = frame.rename(columns={"valid": "day", "high": "max_f", "product": "product_id"})
                frame["issued_at"] = pd.to_datetime(frame["product_id"].str[:12], format="%Y%m%d%H%M",
                                                     utc=True, errors="coerce")
                frame["max_f"] = pd.to_numeric(frame["max_f"], errors="coerce").replace([-9999, -99], np.nan)
                frame["product_fields_json"] = [json.dumps(row) for row in rows]
                frame = frame[["station", "day", "max_f", "product_id", "issued_at", "link", "product_fields_json"]]
            keys = ["station", "day", "product_id"]
        else:
            raw, fetched = lake.fetch(source, f"{NCEI}/pub/data/ghcn/daily/all/USW00094728.dly",
                                      ext="dly", refresh=refresh)
            records = []
            with raw.open(encoding="ascii") as lines:
                for line in lines:
                    if line[17:21] != "TMAX":
                        continue
                    y, m = int(line[11:15]), int(line[15:17])
                    for day in range(1, calendar.monthrange(y, m)[1] + 1):
                        offset = 21 + (day - 1) * 8
                        value = int(line[offset:offset+5])
                        measurement, quality, origin = (line[offset+5:offset+8])
                        records.append((f"{y:04d}-{m:02d}-{day:02d}",
                                        value / 10 if value != -9999 else None, measurement, quality, origin))
            frame = pd.DataFrame(records, columns=["day", "max_c", "measurement_flag", "quality_flag", "source_flag"])
            frame["max_f"] = (frame["max_c"] * 1.8 + 32).where(frame["quality_flag"].eq(" "))
            frame["station"] = "KNYC"
            keys = ["station", "day"]
        if not frame.empty:
            frame = frame.loc[frame["day"].ge(first) & frame["day"].lt(last)].copy()
            frame["ingested_at"] = utc(fetched)
            frame["source"] = source
            for year_key, group in frame.groupby(frame["day"].str[:4]):
                lake.write(f"normalized/daily/source={source}/year={year_key}/rows.parquet", group, keys)
        lake.checkpoint(source, key, rows=len(frame), year=year)

    return run_jobs(lake, source, ((year,) for year in intervals), download, min(config["lake"]["workers"], 4))


def ingest_ghcnh(lake, config, stations, *, start=None, end=None, refresh=False):
    source = "noaa_ghcnh"
    metadata = pd.read_parquet(lake.root / "metadata/stations.parquet").set_index("station")
    settings = config["observations"]["ghcnh"]
    mapping = {
        "temperature": ("temp_f", 1.8, 32),
        "dew_point_temperature": ("dewpoint_f", 1.8, 32),
        "station_level_pressure": ("station_pressure_inhg", 1 / 33.8638867, 0),
        "sea_level_pressure": ("slp_hpa", 1, 0),
        "wind_direction": ("wind_from_deg", 1, 0),
        "wind_speed": ("wind_kt", 1 / 0.514444, 0),
        "wind_gust": ("gust_kt", 1 / 0.514444, 0),
        "relative_humidity": ("rh_pct", 1, 0),
        "visibility": ("visibility_mi", 1 / 1609.344, 0),
        "altimeter": ("altimeter_inhg", 1 / 33.8638867, 0),
    }

    def guard(file):
        with file.open("rb") as stream:
            if not stream.readline().startswith(b"STATION|"):
                raise ValueError("Unexpected NOAA GHCNh header")

    def download(station):
        default_start, default_end = set_range(settings, station)
        first, last = utc(start or default_start), utc(end or default_end)
        key = f"{station}_{first:%Y%m%d}_{last:%Y%m%d}"
        if not refresh and lake.done(source, key):
            return
        sid = metadata.loc[station, "ghcn_id"]
        url = (f"{NCEI}/oa/global-historical-climatology-network/hourly/access/by-station/"
               f"GHCNh_{sid}_por.psv")
        raw, fetched = lake.fetch_resumable(source, url, ext="psv", refresh=refresh, validate=guard)
        count = 0
        for chunk in pd.read_csv(raw, sep="|", dtype="string", chunksize=25000):
            times = utc(chunk["DATE"])
            select = times.between(first, last, inclusive="left") & chunk["STATION"].eq(sid)
            frame = chunk.loc[select].copy()
            if frame.empty:
                continue
            frame["observed_at"] = times[select]
            frame["station"] = station
            frame["source"] = source
            frame["ingested_at"] = utc(fetched)
            frame["received_at"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
            frame["native_interval_minutes"] = pd.array([None] * len(frame), dtype="Int16")
            frame["report_type"] = frame["temperature_Report_Type"]
            frame["record_id"] = "harmonized"
            frame["qc_flags"] = np.zeros(len(frame), dtype="uint16")
            for original, (target, factor, shift) in mapping.items():
                frame[target] = (pd.to_numeric(frame[original], errors="coerce") * factor + shift).astype("float32")
            for bit, (column, (lo, hi)) in enumerate(BOUNDS.items()):
                if column in frame:
                    values = frame[column]
                    invalid = values.notna() & ~values.between(lo, hi)
                    frame["qc_flags"] |= invalid.astype("uint16") * (1 << bit)
                    frame[column] = values.mask(invalid)
            frame = frame.drop(columns=["DATE", "Year", "Month", "Day", "Hour", "Minute"])
            partitions(lake, frame, source)
            count += len(frame)
        lake.checkpoint(source, key, rows=count, station=station, start=first, end=last)

    return run_jobs(lake, source, ((station,) for station in stations), download, 2)
