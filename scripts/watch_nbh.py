"""Watch an existing NBH backfill without starting another download."""

import argparse
from pathlib import Path
import re
from time import sleep

import pandas as pd
import pyarrow.parquet as pq


ARCHIVE_START = pd.Timestamp("2020-05-18", tz="UTC")
PHASE = re.compile(r"^(\S+) (.+) (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2}) UTC$")
GOOD = {"downloaded", "partial_stations"}
FINISHED = GOOD | {"not_listed", "day_not_listed", "stations_not_in_card", "no_selected_messages", "no_point_values"}
FAILURES = {"inventory_failed", "download_failed", "budget_deferred", "storage_deferred"}
COLUMNS = ["init_at", "checked_at", "status", "payload_bytes"]
HOUR = pd.Timedelta(hours=1)


def read_log(path):
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    return []


class Manifests:
    def __init__(self, lake):
        self.directory = lake / "nbm/manifest/product=NBH"
        self.cache = {}

    def read(self):
        # Compaction can replace or delete a shard while the monitor is reading.
        # Refresh only changed files and retry a disappearing shard on the next poll.
        current = {}
        for path in self.directory.rglob("*.parquet"):
            try:
                stamp = path.stat().st_mtime_ns
                cached = self.cache.get(path)
                if cached is None or cached[0] != stamp:
                    parquet = pq.ParquetFile(path)
                    try:
                        rows = parquet.read(columns=[c for c in COLUMNS if c in parquet.schema_arrow.names]).to_pandas()
                    finally:
                        parquet.close()
                    cached = (stamp, rows.reindex(columns=COLUMNS))
                current[path] = cached
            except OSError:
                continue
        self.cache = current
        if not current:
            return pd.DataFrame({"init_at": pd.DatetimeIndex([], tz="UTC"),
                                 "checked_at": pd.DatetimeIndex([], tz="UTC"),
                                 "status": [], "payload_bytes": []})
        rows = pd.concat([item[1] for item in current.values()], ignore_index=True)
        # A shard and its compacted replacement may briefly coexist.
        return rows.drop_duplicates()


def eta(now, remaining, rate, timezone):
    if remaining == 0:
        return "processing complete"
    if rate <= 0:
        return "waiting for a throughput sample"
    hours = remaining / rate
    finish = now + pd.Timedelta(hours=hours)
    return f"{finish.tz_convert(timezone):%b %d %H:%M %Z} (~{hours:.1f} h)"


def snapshot(rows, phases, window, *, include_months=False):
    now = pd.Timestamp.now(tz="UTC")
    stamp, label, first, last = phases[-1].groups()
    job_start = pd.Timestamp(phases[0][1])
    start, stop = (pd.Timestamp(value, tz="UTC") for value in (first, last))
    archive_end = pd.Timestamp(max(phase[4] for phase in phases), tz="UTC")
    rows = rows.loc[rows.init_at.ge(ARCHIVE_START) & rows.init_at.lt(archive_end)]
    finished = rows.loc[rows.status.isin(FINISHED)].groupby("init_at").checked_at.min()
    downloaded = rows.loc[rows.status.isin(GOOD)].groupby("init_at").checked_at.min()
    pending = rows.loc[rows.status.isin(FAILURES) & ~rows.init_at.isin(finished.index)].init_at.nunique()
    window_start = max(job_start, now - pd.Timedelta(minutes=window))
    hours_observed = (now - window_start) / HOUR
    recent = finished.ge(window_start).sum()
    rate = recent / hours_observed if recent and hours_observed >= 1 / 60 else 0.0
    phase_expected = int((stop - start) / HOUR)
    phase_count = int(((finished.index >= start) & (finished.index < stop)).sum())
    expected = int((archive_end - ARCHIVE_START) / HOUR)
    recent_gb = rows.loc[rows.checked_at.ge(window_start), "payload_bytes"].sum() / 1e9
    active = rows.loc[rows.status.isin(GOOD) & rows.checked_at.ge(pd.Timestamp(stamp))
                      & rows.init_at.ge(start) & rows.init_at.lt(stop)]
    newest = None if active.empty else active.loc[active.checked_at.idxmax()]
    status = {
        "timestamp": now.isoformat(),
        "archive_start": ARCHIVE_START.date().isoformat(),
        "archive_end": archive_end.date().isoformat(),
        "phase": label, "phase_start": first, "phase_end": last,
        "phase_checked": phase_count, "phase_expected": phase_expected,
        "checked": len(finished), "expected": expected, "saved": len(downloaded), "pending": int(pending),
        "rate": float(rate), "window_minutes": float(hours_observed * 60), "recent_gb": float(recent_gb),
        "recorded_bytes": int(rows.payload_bytes.sum()),
        "last_saved_init": None if newest is None else newest.init_at.isoformat(),
        "last_saved_at": None if newest is None else newest.checked_at.isoformat(),
    }
    for key, remaining in (("phase_eta", phase_expected - phase_count), ("archive_eta", expected - len(finished))):
        status[key] = ((now + pd.Timedelta(hours=remaining / rate)).isoformat()
                       if remaining > 0 and rate > 0 else None)
    if include_months:
        saved_by_month = downloaded.groupby(downloaded.index.strftime("%Y-%m")).size()
        checked_by_month = finished.groupby(finished.index.strftime("%Y-%m")).size()
        status["months"] = [
            {"month": stamp.strftime("%Y-%m"),
             "saved": int(saved_by_month.get(stamp.strftime("%Y-%m"), 0)),
             "checked": int(checked_by_month.get(stamp.strftime("%Y-%m"), 0)),
             "expected": int((min(stamp + pd.offsets.MonthBegin(), archive_end)
                              - max(stamp, ARCHIVE_START)) / HOUR)}
            for stamp in pd.date_range(ARCHIVE_START.replace(day=1), archive_end, freq="MS", inclusive="left")
        ]
    return status


def progress(rows, phases, window, timezone):
    data = snapshot(rows, phases, window)
    now = pd.Timestamp(data["timestamp"])
    print(f"{now.tz_convert(timezone):%b %d %H:%M:%S %Z}  |  {data['phase']}"
          f"  |  {data['phase_start']} to {data['phase_end']} UTC")
    print(f"  Archive  {data['checked']:,}/{data['expected']:,} hourly slots checked  |  {data['saved']:,} runs saved"
          f"  |  {data['pending']:,} unresolved failures or deferrals")
    print(f"  Phase    {data['phase_checked']:,}/{data['phase_expected']:,} slots checked"
          f"  |  {data['rate']:,.0f} slots/h and {data['recent_gb']:,.2f} GB recorded"
          f" over the latest {data['window_minutes']:.0f} min")
    if data["last_saved_init"]:
        print(f"  Last saved archive initialization in this phase  {pd.Timestamp(data['last_saved_init']):%Y-%m-%d %H:%M UTC}")
    rate = data["rate"]
    phase_count, phase_expected = data["phase_checked"], data["phase_expected"]
    expected, finished = data["expected"], data["checked"]
    print(f"  ETA      phase {eta(now, phase_expected - phase_count, rate, timezone)}"
          f"  |  full archive {eta(now, expected - finished, rate, timezone)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--log", type=Path, help="Backfill .out.log to watch. Defaults to the latest launch.")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between progress reports.")
    parser.add_argument("--window", type=int, default=30, help="Minutes of recent progress for the ETA.")
    parser.add_argument("--timezone", default="America/New_York")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if min(args.interval, args.window) <= 0:
        parser.error("the interval and window must be positive")
    log = args.log or max((args.lake / "nbm").glob("nbh_backfill_*.out.log"),
                          key=lambda path: path.name, default=None)
    if log is None or not log.is_file():
        parser.error("no NBH backfill output log found")
    err = log.with_name(log.name.removesuffix(".out.log") + ".err.log")
    print(f"Watching {log}")
    print("ETAs use the recent slot rate. Network speed, archive gaps, compaction and publication can change them.")
    manifests = Manifests(args.lake)
    warning_count = None
    publication = None
    while True:
        lines = read_log(log)
        phases = [match for line in lines if (match := PHASE.fullmatch(line))]
        if phases:
            progress(manifests.read(), phases, args.window, args.timezone)
        else:
            print("Waiting for the backfill to announce its first phase.")
        published = next((line for line in reversed(lines) if line.startswith("Published ")), None)
        if published and published != publication:
            print(f"  NWP      {published}")
            publication = published
        warnings = read_log(err)
        fresh = warnings[-2:] if warning_count is None else warnings[warning_count:]
        for warning in fresh:
            print(f"  Log      {warning}")
        warning_count = len(warnings)
        if lines and "NBH backfill finished with exit code" in lines[-1]:
            print(lines[-1])
            break
        if args.once:
            break
        sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped watching. The NBH backfill runs independently.")
