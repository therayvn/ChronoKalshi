"""Inventory and restartable ingestion of NOAA's initialized NBM objects."""

import json
import re
import threading
import xml.etree.ElementTree as ET
from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd
from filelock import FileLock
from requests import RequestException
from urllib3.exceptions import HTTPError as StreamError

from ..nwp import station_points
from ..store import utcnow
from . import bulletins, cog, grib
from .nbh_ranges import CardSearch
from .schema import AWS, COG, COG_PRODUCTS, KEY, NOMADS, PRODUCTS, TEXT, as_utc, field_selected, provenance, validate
from .spatial import WorldCover
from .storage import Storage, StorageFull, compact_month, directory, read_month, write_frame, write_points

CORE_HOURLY = 36
NS = "{*}"


@dataclass(frozen=True)
class Object:
    init: pd.Timestamp
    product: str
    url: str
    size: int
    modified: str | None
    etag: str | None
    lead: int | None = None
    unindexed: bool = False


class Budget:
    def __init__(self, limit):
        self.limit, self.used = limit, 0
        self.lock = threading.Lock()
        self.deferred = 0

    def reserve(self, amount):
        with self.lock:
            if self.used + amount > self.limit:
                self.deferred += 1
                return False
            self.used += amount
            self.deferred = 0
            return True

    def exhausted(self):
        with self.lock:
            # A final remainder smaller than consecutive available objects must
            # not trigger index requests for the rest of a multi-year archive.
            return self.used >= self.limit or self.deferred >= 48


class NOAA:
    def __init__(self, lake, source, scope="extremes", selection=None):
        self.lake = lake
        self.source = source
        self.base = {"aws": AWS, "nomads": NOMADS, "cog": COG}[source]
        self.scope = scope
        self.selection = selection
        self.nbh_search = CardSearch()

    def listing(self, prefix="", *, delimiter=None, start_after=None):
        params = {"list-type": "2", "prefix": prefix}
        if delimiter is not None:
            params["delimiter"] = delimiter
        if start_after is not None:
            params["start-after"] = start_after
        while True:
            with self.lake.session.get(self.base + "/", params=params, timeout=(10, 40)) as reply:
                reply.raise_for_status()
                tree = ET.fromstring(reply.content)
            yield tree
            token = tree.findtext(NS + "NextContinuationToken")
            if not token:
                break
            params.pop("start-after", None)
            params["continuation-token"] = token

    def days(self, start, end):
        dates = []
        for tree in self.listing("blend.", delimiter="/", start_after=f"blend.{start:%Y%m%d}"):
            stop = False
            for node in tree.findall(NS + "CommonPrefixes/" + NS + "Prefix"):
                day = pd.to_datetime(node.text.removeprefix("blend.").rstrip("/"), format="%Y%m%d", utc=True)
                if day >= end:
                    stop = True
                    break
                dates.append(day)
            if stop:
                break
        return dates

    def objects(self, init, product):
        if product in COG_PRODUCTS:
            for prefix in cog.search_prefixes(init, product, self.scope):
                for tree in self.listing(prefix):
                    for item in tree.findall(NS + "Contents"):
                        key = item.findtext(NS + "Key")
                        name = key.split("/")[-2]
                        field = cog.fields(name, product, self.scope)
                        if not key.endswith(".tif") or field is None:
                            continue
                        meta, _ = field
                        if not field_selected(self.selection, meta["variable"], meta["statistic"], meta["quantile"]):
                            continue
                        origin, valid = key.rsplit("_", 2)[-2:]
                        if as_utc(origin) != init:
                            raise ValueError(f"Unexpected COG cycle in {key}")
                        lead = int((as_utc(valid.removesuffix(".tif")) - init) / pd.Timedelta(hours=1))
                        yield Object(init, product, f"{self.base}/{key}", int(item.findtext(NS + "Size")),
                                     item.findtext(NS + "LastModified"), item.findtext(NS + "ETag"), lead)
            return
        folder = f"blend.{init:%Y%m%d}/{init:%H}/" + ("text" if product in TEXT else product) + "/"
        if product in TEXT:
            regex = re.compile(rf"blend_{product.lower()}tx\.t{init:%H}z")
            prefix = folder + f"blend_{product.lower()}tx.t{init:%H}z"
        else:
            legacy = product == "core" and init < as_utc("2020-09-29T12:00Z")
            family = "master" if legacy else product
            if legacy:
                folder = f"blend.{init:%Y%m%d}/{init:%H}/grib2/"
            regex = re.compile(rf"blend\.t{init:%H}z\.{family}\.f(\d+)\.co\.grib2")
            prefix = folder + f"blend.t{init:%H}z.{family}."
        if self.source == "aws":
            for tree in self.listing(prefix):
                for item in tree.findall(NS + "Contents"):
                    key = item.findtext(NS + "Key")
                    if match := regex.fullmatch(key.rsplit("/", 1)[-1]):
                        lead = int(match[1]) if match.lastindex else None
                        yield Object(init, product, f"{self.base}/{key}", int(item.findtext(NS + "Size")),
                                     item.findtext(NS + "LastModified"), item.findtext(NS + "ETag"), lead,
                                     unindexed=product == "core" and legacy)
        else:
            with self.lake.session.get(f"{self.base}/{folder}", timeout=(10, 40)) as reply:
                if reply.status_code == 404:
                    return
                reply.raise_for_status()
                names = sorted(set(re.findall(r'href="([^"/?]+)"', reply.text)))
            for name in names:
                if match := regex.fullmatch(name):
                    lead = int(match[1]) if match.lastindex else None
                    yield self.head(init, product, f"{self.base}/{folder}{name}", lead)

    def head(self, init, product, url, lead):
        with self.lake.session.head(url, timeout=(10, 40)) as response:
            response.raise_for_status()
            return Object(init, product, url, int(response.headers["Content-Length"]),
                          response.headers.get("Last-Modified"), response.headers.get("ETag"), lead)

    def index(self, obj):
        with self.lake.session.get(obj.url + ".idx", timeout=(10, 45)) as response:
            response.raise_for_status()
            return response.text

    def range(self, obj, first, last):
        headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
        if obj.etag:
            headers["If-Match"] = obj.etag
        with self.lake.session.get(obj.url, headers=headers, timeout=(10, 80), stream=True) as response:
            if response.status_code in (200, 405, 501):
                raise grib.RangeUnavailable(f"Server declined a range at {obj.url}")
            response.raise_for_status()
            expected = f"bytes {first}-{last}/{obj.size}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"Server did not honor {expected} at {obj.url}")
            try:
                payload = response.raw.read(last - first + 2)
            except StreamError as exc:
                raise OSError(f"Interrupted byte range at {obj.url}: {exc}") from exc
            if len(payload) != last - first + 1:
                raise ValueError(f"Truncated byte range at {obj.url}")
            return payload

    @contextmanager
    def stream(self, obj):
        headers = {"If-Match": obj.etag} if obj.etag else {}
        with self.lake.session.get(obj.url, headers=headers, timeout=(10, 80), stream=True) as response:
            response.raise_for_status()
            if response.status_code != 200 or int(response.headers.get("Content-Length", obj.size)) != obj.size:
                raise ValueError(f"Unexpected full object response at {obj.url}")
            try:
                yield response.raw
            except StreamError as exc:
                raise OSError(f"Interrupted GRIB download at {obj.url}: {exc}") from exc

    def text(self, obj, points, telemetry):
        headers = {"If-Match": obj.etag} if obj.etag else {}
        with self.lake.session.get(obj.url, headers=headers, timeout=(10, 80), stream=True) as response:
            response.raise_for_status()
            fetched = utcnow() if self.source == "nomads" else None
            lines = (self.nbh_search.track(response.iter_content(64 * 1024), obj, set(points.station))
                     if obj.product == "NBH" else response.iter_lines(chunk_size=64 * 1024))
            with closing(lines):
                frame = bulletins.parse(lines, points, obj.init, obj.product,
                                        obj.url, obj.modified, obj.etag, fetched_at=fetched)
            telemetry["payload_bytes"] += response.raw.tell()
            return frame

    def nbh(self, obj, points, budget, telemetry):
        telemetry.update(transfer="nbh_ranges", payload_bytes=0)
        if self.source == "aws":
            try:
                cards = self.nbh_search.read(self, obj, set(points.station), budget, telemetry)
            except grib.RangeUnavailable:
                cards = None
            if cards is not None:
                frame = bulletins.parse(cards, points, obj.init, obj.product, obj.url, obj.modified, obj.etag)
                if set(points.station) <= set(frame.station):
                    return frame, telemetry["payload_bytes"]
        telemetry["transfer"] = "text_stream"
        if telemetry.get("range_budget_deferred") or not budget.reserve(obj.size):
            return None, obj.size + telemetry["payload_bytes"]
        frame = self.text(obj, points, telemetry)
        return frame, telemetry["payload_bytes"]


def day_inventory(lake, start, end, storage=None):
    client = NOAA(lake, "aws")
    days = pd.date_range(start, end, freq="D", inclusive="left")
    report = pd.DataFrame({"day": days, "prefix_available": days.isin(client.days(start, end))})
    path = lake.root / f"nbm/inventory/aws_days_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    (storage or Storage(lake.root)).parquet(path, report)
    return report, path


def paths(root, init, product, source):
    name = f"{init:%Y%m%dT%H}_{source}.parquet"
    return directory(root, product, init) / name, directory(root, product, init, manifest=True) / name


def load(root, start, end, *, products=PRODUCTS, stations=None):
    root = Path(root)
    start, end = as_utc(start), as_utc(end)
    periods = pd.period_range(start.tz_localize(None), end.tz_localize(None), freq="M").to_timestamp()
    from .schema import records

    if start >= end or not root.exists():
        return records([])
    with Storage(root).lock:
        frames = [frame for product in products for month in periods
                  if not (frame := read_month(root, product, month, start=start, end=end, stations=stations)).empty]
    return pd.concat(frames, ignore_index=True) if frames else records([])


def as_of(root, issue, *, products=PRODUCTS, stations=None, max_age_hours=48, init=None):
    """Return each station/product's latest eligible native trajectory, or a specified run."""
    from .features import eligible_runs

    issue = as_utc(issue)
    if max_age_hours < 0:
        raise ValueError("max_age_hours must be nonnegative")
    start = as_utc(init) if init is not None else issue - pd.Timedelta(hours=max_age_hours)
    end = start + pd.Timedelta(nanoseconds=1) if init is not None else issue + pd.Timedelta(nanoseconds=1)
    rows = load(root, start, end, products=products, stations=stations)
    rows = rows.loc[rows.available_at.le(issue) & rows.init_at.le(issue) & rows.grid_rank.eq(0)]
    selected = [runs[0] for _, group in rows.groupby(["station", "product"], sort=False)
                if (runs := eligible_runs(group, issue, max_age_hours if init is None else (issue - start).total_seconds() / 3600))]
    return pd.concat(selected, ignore_index=True) if selected else rows.iloc[:0]


def manifest_row(init, product, source, status, *, obj=None, selected=0, detail="", rows=0, signature="",
                 telemetry=None):
    metrics = telemetry or {}
    return dict(init_at=init, product=product, source=source, status=status,
                source_object=obj.url if obj else "", source_etag=obj.etag if obj else None,
                source_modified_at=obj.modified if obj else None, lead_hours=obj.lead if obj else None,
                object_bytes=obj.size if obj else 0, selected_bytes=selected, rows=rows, detail=detail,
                signature=signature, checked_at=utcnow(), fields=metrics.get("fields", ""),
                transfer=metrics.get("transfer", ""), payload_bytes=metrics.get("payload_bytes", 0),
                seconds=metrics.get("seconds", 0.0))


def acquire(lake, client, init, product, points, args, budget, get_decoder, geography, storage, *, day_missing=False):
    points_file, manifest_file = paths(lake.root, init, product, client.source)
    names = points.sort_values("station")
    station_key = names[[c for c in ("station", "latitude", "longitude", "elevation_m") if c in names]]
    signature = json.dumps(dict(format=2, stations=station_key.to_json(orient="records"),
                                scope=args.scope if product not in TEXT else None, selection=args.selection,
                                interpolation=args.interpolation,
                                neighbors=args.neighbors, mask=str(args.land_mask), elevation=str(args.elevation),
                                worldcover=geography is not None if product not in TEXT else False), sort_keys=True)
    if args.apply:
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(manifest_file) + ".lock"):
            return process(client, init, product, points, args, budget, get_decoder, geography,
                           points_file, manifest_file, signature, storage, day_missing)
    return process(client, init, product, points, args, budget, get_decoder, geography,
                   points_file, manifest_file, signature, storage, day_missing)


def checkpoint(storage, points_file, manifest_file, existing, requests, frames, signature, listed):
    with storage.lock:
        old_manifest = existing(True)
        if listed and not old_manifest.empty:
            old_manifest = old_manifest.loc[~(old_manifest.signature.eq(signature) & old_manifest.source_object.eq(""))]

        def manifest():
            rows = pd.DataFrame(requests)
            return pd.concat([old_manifest, rows], ignore_index=True).drop_duplicates(
                ["source_object", "signature"], keep="last") if not old_manifest.empty else rows

        writers = {}
        if frames:
            updated = pd.concat(frames, ignore_index=True)
            previous = existing(False)
            if not previous.empty:
                changed = dict(updated.groupby("source_object").source_etag.first())
                object_changed = previous.source_object.isin(changed) & previous.source_etag.fillna("").ne(
                    previous.source_object.map(changed).fillna(""))
                previous = previous.loc[~object_changed]
                updated = pd.concat([previous, updated], ignore_index=True).drop_duplicates(KEY, keep="last")
            validate(updated)
            writers[points_file] = lambda stage: write_points(stage, updated)
        latest = manifest()
        writers[manifest_file] = lambda stage: write_frame(stage, latest)
        try:
            storage.commit(writers, forecast=bool(frames))
        except StorageFull as exc:
            if not frames:
                raise
            for row in requests:
                if row["rows"]:
                    row.update(status="storage_deferred", detail=str(exc), rows=0)
            storage.parquet(manifest_file, manifest())
            return False
        return True


def process(client, init, product, points, args, budget, get_decoder, geography, points_file, manifest_file, signature,
            storage, day_missing):
    def existing(manifest):
        filename = manifest_file if manifest else points_file
        return read_month(storage.root, product, init, manifest=manifest, start=init,
                          end=init + pd.Timedelta(hours=1), run_file=filename.name)

    native_leads = 0

    def result(status, **values):
        return dict(manifest_row(init, product, client.source, status, signature=signature, **values),
                    native_leads=native_leads)

    with storage.lock:
        old_manifest = existing(True) if args.apply else pd.DataFrame()
    reusable = {}
    scan_key = f"scan:{args.leads}:{args.all_leads}:{args.max_lead}"
    if not args.refresh and not old_manifest.empty:
        for record in old_manifest.to_dict("records"):
            if (record["signature"] == signature and record["source_object"] == scan_key and record["status"] == "scanned"
                    and init < as_utc(utcnow()) - pd.Timedelta(days=2)):
                return []
            if record["signature"] == signature and (
                    record["status"] in {"no_selected_messages", "downloaded", "partial_stations", "no_point_values",
                                         "stations_not_in_card"}):
                reusable[record["source_object"]] = record
        # A completely acquired text object need not be rechecked on every rolling run.
        if product in TEXT and reusable:
            return []
    requests, frames = [], []
    try:
        objects = [] if day_missing else list(client.objects(init, product))
    except (RequestException, ET.ParseError, ValueError, KeyError) as exc:
        objects = []
        requests.append(result("inventory_failed", detail=str(exc)))
    native_leads = len({obj.lead for obj in objects if obj.lead is not None})
    selected_leads = args.leads
    if selected_leads is None and args.selection and "max_lead_hours" in args.selection:
        selected_leads = range(args.selection["max_lead_hours"] + 1)
    if (product in {"core", "cog_core"} and selected_leads is None
            and not args.all_leads and not args.selection and args.max_lead is None):
        selected_leads = range(CORE_HOURLY + 1)
    if product == "qmd" and args.scope == "extremes" and selected_leads is None:
        # CONUS 18-hour maximum and minimum windows end at 06Z and 18Z respectively.
        selected_leads = {obj.lead for obj in objects
                          if (init.hour + obj.lead) % 24 in (6, 18)}
    if selected_leads is not None and product not in TEXT:
        objects = [obj for obj in objects if obj.lead in selected_leads]
        if args.leads is not None and not requests:
            available = {obj.lead for obj in objects}
            for lead in sorted(set(args.leads) - available):
                url = (f"{client.base}/{cog.prefix(init)}#lead={lead}" if product in COG_PRODUCTS else
                       f"{client.base}/blend.{init:%Y%m%d}/{init:%H}/{product}/blend.t{init:%H}z.{product}.f{lead:03}.co.grib2")
                requests.append(result("not_listed", obj=Object(init, product, url, 0, None, None, lead)))
    if args.max_lead is not None and product not in TEXT:
        objects = [obj for obj in objects if obj.lead <= args.max_lead]
    if not objects and not requests:
        requests.append(result("day_not_listed" if day_missing else "not_listed",
                               detail="Provider listed no objects for the selected product and leads"))
    completed = []
    for obj in objects:
        if obj.url in reusable and reusable[obj.url]["source_etag"] == obj.etag:
            continue
        if args.apply and budget.exhausted():
            requests.append(result("budget_deferred", obj=obj, detail="Invocation byte limit reached"))
            break
        size = 0
        telemetry = {}
        started = perf_counter()
        try:
            filtered_out = False
            if product in TEXT:
                size = obj.size
                telemetry.update(transfer="text_stream", payload_bytes=0)
                if args.apply and product == "NBH":
                    frame, size = client.nbh(obj, points, budget, telemetry)
                else:
                    frame = client.text(obj, points, telemetry) if args.apply and budget.reserve(size) else None
                if frame is not None and not frame.empty and args.selection:
                    selected = pd.Series([field_selected(args.selection, variable, statistic, quantile)
                                          for variable, statistic, quantile in zip(frame.variable, frame.statistic, frame["quantile"])],
                                         index=frame.index)
                    frame = frame.loc[selected]
                    filtered_out = frame.empty
            elif product in COG_PRODUCTS:
                if not args.apply:
                    requests.append(result("listed_upper_bound", obj=obj, selected=obj.size))
                    continue
                frame, size = cog.extract(client, obj, points, args.scope, budget, neighbors=args.neighbors,
                                          land_mask=args.land_mask, elevation=args.elevation, geography=geography)
                telemetry.update(transfer="cog_ranges", payload_bytes=size if frame is not None else 0)
            elif args.apply or args.exact:
                info = provenance(init, product, obj.url, obj.modified, obj.etag,
                                  fetched_at=as_utc(utcnow()) if client.source == "nomads" else None)
                frame, size = grib.extract(client, obj, info, get_decoder(geography) if args.apply else None,
                                           args.scope, download=args.apply, budget=budget, selection=args.selection,
                                           telemetry=telemetry)
            else:
                requests.append(result("listed_upper_bound", obj=obj, selected=obj.size))
                continue
            if frame is None:
                status = ("budget_deferred" if args.apply else
                          "no_selected_messages" if telemetry.get("transfer") == "ranges" and size == 0 else "planned")
            elif frame.empty:
                status = ("no_selected_messages" if filtered_out else "stations_not_in_card"
                          if product in TEXT else "no_point_values"
                          if telemetry.get("fields") or product in COG_PRODUCTS and size else "no_selected_messages")
            else:
                missing = set(points.station) - set(frame.station)
                status = "partial_stations" if missing else "downloaded"
                frames.append(frame)
                if not telemetry.get("fields"):
                    telemetry["fields"] = ",".join(sorted(set(frame.variable + "/" + frame.statistic)))
            detail = ",".join(sorted(set(points.station) - set(frame.station))) if frame is not None else ""
            telemetry["seconds"] = perf_counter() - started
            requests.append(result(status, obj=obj, selected=size, rows=0 if frame is None else len(frame), detail=detail,
                                   telemetry=telemetry))
        except (RequestException, ValueError, RuntimeError, OSError) as exc:
            telemetry["seconds"] = perf_counter() - started
            requests.append(result("download_failed", obj=obj, selected=telemetry.get("selected_bytes", size),
                                   detail=str(exc), telemetry=telemetry))
        if args.apply and len(frames) >= args.checkpoint_objects:
            saved = checkpoint(storage, points_file, manifest_file, existing, requests, frames, signature, bool(objects))
            completed.extend(requests)
            frames, requests = [], []
            if not saved:
                break
    if args.apply and objects and not any(row["status"] in {
            "budget_deferred", "storage_deferred", "download_failed", "inventory_failed"} for row in completed + requests):
        requests.append(dict(result("scanned"), source_object=scan_key))
    if args.apply and requests:
        checkpoint(storage, points_file, manifest_file, existing, requests, frames, signature, bool(objects))
    return completed + requests


def run(lake, config, args, start, end, *, budget=None, storage=None):
    client = NOAA(lake, args.source, args.scope, args.selection)
    storage = storage or Storage(lake.root)
    station_names = args.stations or list(config["stations"])
    points = station_points(lake, station_names) if args.apply else pd.DataFrame({"station": station_names})
    missing_days = set()
    if args.source == "aws":
        inventory, _ = day_inventory(lake, start, end, storage)
        missing_days = set(inventory.loc[~inventory.prefix_available, "day"])
    days = pd.date_range(start, end, freq="D", inclusive="left")
    budget = budget or Budget(args.max_bytes)
    geography = WorldCover(lake.root)
    decoders = {}
    if args.apply and any(product not in (*TEXT, *COG_PRODUCTS) for product in args.products):
        grib.initialize_eccodes()
        for use_geography in {geography if geography.available(day) else None for day in days}:
            decoders[use_geography] = grib.Decoder(
                points, neighbors=args.neighbors, land_mask=args.land_mask, elevation=args.elevation,
                geography=use_geography, interpolation=args.interpolation)

    def decoder(grid_geography):
        return decoders[grid_geography]

    def acquire_job(job):
        if args.apply and (budget.exhausted() or stopped.is_set()):
            return []
        result = acquire(lake, client, *job, points, args, budget, decoder,
                         geography if geography.available(job[0]) else None, storage,
                         day_missing=job[0].normalize() in missing_days)
        if any(row["status"] == "storage_deferred" for row in result):
            stopped.set()
        return result

    # Complete each priority product before spending the shared byte allowance on the next one.
    failures = False
    stopped = threading.Event()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for product in args.products:
            for _, block in pd.Series(days).groupby(days.strftime("%Y-%m")):
                if args.apply and (budget.exhausted() or stopped.is_set()):
                    break
                jobs = ((day + pd.Timedelta(hours=cycle), product) for day in block for cycle in sorted(set(args.cycles)))
                audit = [row for batch in pool.map(acquire_job, jobs) for row in batch]
                result = pd.DataFrame(audit)
                if not result.empty:
                    first, last = block.iloc[0], block.iloc[-1] + pd.Timedelta(days=1)
                    if not args.apply:
                        selection = re.sub(r"[^a-zA-Z0-9_-]", "_", args.profile or args.scope)
                        path = (lake.root / "nbm/plans"
                                / f"{args.source}_{product}_{first:%Y%m%d}_{last:%Y%m%d}_{selection}.parquet")
                        storage.parquet(path, result)
                    summary = result.groupby("status").agg(
                        objects=("status", "size"), runs=("init_at", "nunique"),
                        selected_bytes=("selected_bytes", "sum"), rows=("rows", "sum"))
                    print(f"{product} {first:%Y-%m-%d} to {last:%Y-%m-%d}\n{summary.to_string()}", flush=True)
                    failures |= stopped.is_set() or result.status.isin(["inventory_failed", "download_failed"]).any()
                if args.apply:
                    try:
                        compact_month(storage, product, block.iloc[0], minimum=12)
                    except StorageFull as exc:
                        print(f"Compaction deferred for {product} {block.iloc[0]:%Y-%m}: {exc}", flush=True)
                    if product == "NBH":
                        from .nwp import publish_month

                        count = publish_month(storage, block.iloc[0])
                        print(f"Published {count:,} NBH runs in initialized NWP for {block.iloc[0]:%Y-%m}", flush=True)
    print(f"Payload bytes reserved: {budget.used:,}. Persistent NBM storage: {storage.usage():,} bytes.", flush=True)
    return int(failures)


def coverage(root, products=PRODUCTS):
    root = Path(root)
    if not root.exists():
        return pd.DataFrame()
    reports = []
    columns = ["init_at", "station", "variable", "model_version", "available_at"]
    with Storage(root).lock:
        for product in products:
            for month in partition_months(root, product):
                rows = read_month(root, product, month, columns=columns)
                for version, group in rows.groupby("model_version"):
                    reports.append(dict(product=product, month=month.date(), version=version, first_init=group.init_at.min(),
                                        last_init=group.init_at.max(), runs=group.init_at.nunique(),
                                        stations=group.station.nunique(), variables=group.variable.nunique(), rows=len(group),
                                        median_latency_hours=(group.available_at - group.init_at).dt.total_seconds().median() / 3600))
    return pd.DataFrame(reports)


def partition_months(root, product, *, manifest=False):
    base = root / ("nbm/manifest" if manifest else "normalized/nbm") / f"product={product}"
    stamps = {pd.Timestamp(p.name.split("=")[1] + "-01") for p in base.glob("month=*")}
    stamps.update(pd.Timestamp(f"{p.parent.name.split('=')[1]}-{p.name.split('=')[1]}-01")
                  for p in base.glob("year=*/month=*"))
    return sorted(stamps)
