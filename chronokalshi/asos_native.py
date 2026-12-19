"""Recover station-months from the NCEI native ASOS pages 6405 and 6406."""

import pandas as pd

from .observations import NCEI, normalize_iem, partitions, run_jobs
from .store import months, utcnow

SOURCE = "noaa_asos_minute"
PAGE_FIELDS = {
    1: {"vis1_coeff": (31, 39), "vis1_nd": (39, 42), "drct": (70, 74), "sknt": (75, 79),
        "gust_drct": (80, 84), "gust_sknt": (85, 89)},
    2: {"ptype": (31, 36), "noaa_precip_report_in": (40, 48), "pres1": (69, 76), "pres2": (77, 84),
        "pres3": (85, 92), "tmpf": (93, 97), "dwpf": (98, 102)},
}


def native_page(path, station, page):
    names = PAGE_FIELDS[page]
    records = []
    with path.open(encoding="ascii", errors="replace") as lines:
        for line in lines:
            if line[5:9] != station or not line[13:29].isdigit():
                continue
            records.append(tuple([line[13:25], line[25:29], line[:5], *[line[a:b].strip() for a, b in names.values()]]))
    frame = pd.DataFrame.from_records(records, columns=["local_standard_time_raw", "utc_clock_raw", "source_wban", *names])
    local = pd.to_datetime(frame.local_standard_time_raw, format="%Y%m%d%H%M", utc=True, errors="coerce")
    frame["valid(UTC)"] = local + pd.Timedelta(hours=5)
    keep = frame["valid(UTC)"].dt.strftime("%H%M").eq(frame.utc_clock_raw)
    frame = frame.loc[keep].copy()
    frame["station"] = station[1:]
    frame["source_page"] = page
    return frame.drop_duplicates("valid(UTC)", keep="last")


def ingest_native_noaa(lake, config, stations, *, start, end, refresh=False, missing_months=False):
    spec = config["observations"]["minute"]
    jobs = []
    for station in stations:
        for a, b in months(start or spec["start"], end or spec["end"]):
            if missing_months and (lake.root / f"normalized/observations/source=iem_minute/station={station}/month={a:%Y-%m}/rows.parquet").exists():
                continue
            jobs.append((station, a, b))
    jobs.sort(key=lambda j: (-j[1].value, j[0]))

    def download(station, a, b):
        key = f"{station}_{a:%Y%m%d}_{b:%Y%m%d}"
        if not refresh and lake.done(SOURCE, key):
            return
        results = []
        fetched = []
        first_period = (a - pd.Timedelta(hours=5)).tz_localize(None).to_period("M")
        last_period = (b - pd.Timedelta(hours=5, seconds=1)).tz_localize(None).to_period("M")
        for period in pd.period_range(first_period, last_period, freq="M"):
            for page in (1, 2):
                base = f"{NCEI}/data/automated-surface-observing-system-one-minute-pg{page}/access"
                path, at = lake.fetch(SOURCE, f"{base}/{period:%Y}/{period:%m}/asos-1min-pg{page}-{station}-{period:%Y%m}.dat",
                                      ext="dat", optional=(404,), refresh=refresh)
                if path is None and period.year <= 2022:
                    code = 6404 + page
                    path, at = lake.fetch(SOURCE,
                        f"{NCEI}/pub/data/asos-onemin/{code}-{period:%Y}/{code}0{station}{period:%Y%m}.dat",
                        ext="dat", optional=(404,), refresh=refresh)
                if path is not None:
                    results.append(native_page(path, station, page))
                    fetched.append(at)
        if not results:
            lake.log("empty", source=SOURCE, station=station, start=a, end=b)
            return
        raw = pd.concat(results, ignore_index=True)
        page = raw.pivot_table(index="valid(UTC)", columns="source_page", values="station", aggfunc="size", fill_value=0)
        joined = raw.sort_values("source_page").groupby("valid(UTC)", as_index=False).first()
        joined["noaa_page1_present"] = joined["valid(UTC)"].map(page[1] if 1 in page else {}).fillna(0).gt(0)
        joined["noaa_page2_present"] = joined["valid(UTC)"].map(page[2] if 2 in page else {}).fillna(0).gt(0)
        if "noaa_precip_report_in" in joined:
            joined["noaa_precip_report_in"] = pd.to_numeric(joined["noaa_precip_report_in"], errors="coerce")
        normalized = normalize_iem(joined.drop(columns="source_page"), station, "iem_minute", max(fetched, default=utcnow()), a, b)
        normalized["source"] = SOURCE
        partitions(lake, normalized, SOURCE)
        lake.checkpoint(SOURCE, key, rows=len(normalized), station=station, start=a, end=b)

    return run_jobs(lake, SOURCE, jobs, download, 4)
