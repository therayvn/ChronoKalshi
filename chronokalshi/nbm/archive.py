"""Inventory and restartable ingestion of NOAA's initialized NBM objects."""

import json
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from filelock import FileLock
from requests import RequestException

from ..features import read_files
from ..nwp import station_points
from ..store import atomic, utcnow
from . import bulletins, cog, grib
from .schema import AWS, COG, COG_PRODUCTS, KEY, NOMADS, PRODUCTS, TEXT, as_utc, provenance, validate
from .spatial import WorldCover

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


class Budget:
    def __init__(self, limit):
        self.limit, self.used = limit, 0
        self.lock = threading.Lock()

    def reserve(self, amount):
        with self.lock:
            if self.used + amount > self.limit:
                return False
            self.used += amount
            return True

    def exhausted(self):
        with self.lock:
            return self.used >= self.limit


class NOAA:
    def __init__(self, lake, source, scope="extremes"):
        self.lake = lake
        self.source = source
        self.base = {"aws": AWS, "nomads": NOMADS, "cog": COG}[source]
        self.scope = scope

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
                        if not key.endswith(".tif") or not cog.fields(name, product, self.scope):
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
            regex = re.compile(rf"blend\.t{init:%H}z\.{product}\.f(\d+)\.co\.grib2")
            prefix = folder + f"blend.t{init:%H}z.{product}."
        if self.source == "aws":
            for tree in self.listing(prefix):
                for item in tree.findall(NS + "Contents"):
                    key = item.findtext(NS + "Key")
                    if match := regex.fullmatch(key.rsplit("/", 1)[-1]):
                        lead = int(match[1]) if match.lastindex else None
                        yield Object(init, product, f"{self.base}/{key}", int(item.findtext(NS + "Size")),
                                     item.findtext(NS + "LastModified"), item.findtext(NS + "ETag"), lead)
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
        headers = {"Range": f"bytes={first}-{last}"}
        if obj.etag:
            headers["If-Match"] = obj.etag
        with self.lake.session.get(obj.url, headers=headers, timeout=(10, 80), stream=True) as response:
            response.raise_for_status()
            expected = f"bytes {first}-{last}/{obj.size}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"Server did not honor {expected} at {obj.url}")
            payload = response.content
            if len(payload) != last - first + 1:
                raise ValueError(f"Truncated byte range at {obj.url}")
            return payload

    def text(self, obj, points):
        headers = {"If-Match": obj.etag} if obj.etag else {}
        with self.lake.session.get(obj.url, headers=headers, timeout=(10, 80), stream=True) as response:
            response.raise_for_status()
            fetched = utcnow() if self.source == "nomads" else None
            return bulletins.parse(response.iter_lines(chunk_size=64 * 1024), points, obj.init, obj.product,
                                   obj.url, obj.modified, obj.etag, fetched_at=fetched)


def day_inventory(lake, start, end):
    client = NOAA(lake, "aws")
    days = pd.date_range(start, end, freq="D", inclusive="left")
    report = pd.DataFrame({"day": days, "prefix_available": days.isin(client.days(start, end))})
    path = lake.root / f"nbm/inventory/aws_days_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    atomic(path, lambda temporary: report.to_parquet(temporary, index=False))
    return report, path


def paths(root, init, product, source):
    partition = f"product={product}/month={init:%Y-%m}"
    name = f"{init:%Y%m%dT%H}_{source}.parquet"
    return (root / "normalized/nbm" / partition / name, root / "nbm/manifest" / partition / name)


def load(root, start, end, *, products=PRODUCTS, stations=None):
    root = Path(root)
    periods = pd.period_range(start.tz_localize(None), end.tz_localize(None), freq="M")
    files = [p for product in products for month in periods
             for p in (root / f"normalized/nbm/product={product}/month={month}").glob("*.parquet")
             if start.strftime("%Y%m%dT%H") <= p.name[:11] < end.strftime("%Y%m%dT%H")]
    filters = [("station", "in", list(stations))] if stations else None
    frames = [pq.read_table(path, filters=filters, partitioning=None).to_pandas() for path in sorted(files)]
    from .schema import records

    return pd.concat(frames, ignore_index=True) if frames else records([])


def manifest_row(init, product, source, status, *, obj=None, selected=0, detail="", rows=0, signature=""):
    return dict(init_at=init, product=product, source=source, status=status,
                source_object=obj.url if obj else "", source_etag=obj.etag if obj else None,
                source_modified_at=obj.modified if obj else None, lead_hours=obj.lead if obj else None,
                object_bytes=obj.size if obj else 0, selected_bytes=selected, rows=rows, detail=detail,
                signature=signature, checked_at=utcnow())


def acquire(lake, client, init, product, points, args, budget, get_decoder, geography):
    points_file, manifest_file = paths(lake.root, init, product, client.source)
    signature = json.dumps(dict(stations=sorted(points.station), scope=args.scope if product not in TEXT else None,
                                neighbors=args.neighbors, mask=str(args.land_mask), elevation=str(args.elevation),
                                worldcover=geography is not None if product not in TEXT else False))
    if args.apply:
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(manifest_file) + ".lock"):
            return process(client, init, product, points, args, budget, get_decoder, geography,
                           points_file, manifest_file, signature)
    return process(client, init, product, points, args, budget, get_decoder, geography,
                   points_file, manifest_file, signature)


def process(client, init, product, points, args, budget, get_decoder, geography, points_file, manifest_file, signature):
    def result(status, **values):
        return manifest_row(init, product, client.source, status, signature=signature, **values)

    old_manifest = read_files([manifest_file]) if args.apply and manifest_file.exists() else pd.DataFrame()
    reusable = {}
    if not args.refresh and not old_manifest.empty:
        for record in old_manifest.to_dict("records"):
            if record["signature"] == signature and (
                    record["status"] == "no_selected_messages" or record["status"] == "downloaded" and points_file.exists()):
                reusable[record["source_object"]] = record
        # A completely acquired text object need not be rechecked on every rolling run.
        if product in TEXT and reusable:
            return list(reusable.values())
    requests, frames = [], []
    try:
        objects = list(client.objects(init, product))
    except (RequestException, ET.ParseError, ValueError, KeyError) as exc:
        objects = []
        requests.append(result("inventory_failed", detail=str(exc)))
    selected_leads = args.leads
    if product in {"core", "cog_core"} and selected_leads is None and not args.all_leads:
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
    if not objects and not requests:
        requests.append(result("not_listed", detail="Provider listed no objects for the selected product and leads"))
    for obj in objects:
        if obj.url in reusable and reusable[obj.url]["source_etag"] == obj.etag:
            requests.append(reusable[obj.url])
            continue
        size = 0
        try:
            if product in TEXT:
                size = obj.size
                frame = client.text(obj, points) if args.apply and budget.reserve(size) else None
            elif product in COG_PRODUCTS:
                if not args.apply:
                    requests.append(result("listed_upper_bound", obj=obj, selected=obj.size))
                    continue
                frame, size = cog.extract(client, obj, points, args.scope, budget, neighbors=args.neighbors,
                                          land_mask=args.land_mask, elevation=args.elevation, geography=geography)
            elif args.apply or args.exact:
                info = provenance(init, product, obj.url, obj.modified, obj.etag,
                                  fetched_at=as_utc(utcnow()) if client.source == "nomads" else None)
                frame, size = grib.extract(client, obj, info, get_decoder(geography) if args.apply else None,
                                           args.scope, download=args.apply, budget=budget)
            else:
                requests.append(result("listed_upper_bound", obj=obj, selected=obj.size))
                continue
            if frame is None:
                status = "budget_deferred" if args.apply else "planned"
            elif frame.empty:
                status = ("stations_not_in_card" if product in TEXT else
                          "no_point_values" if size else "no_selected_messages")
            else:
                missing = set(points.station) - set(frame.station)
                status = "partial_stations" if missing else "downloaded"
                frames.append(frame)
            detail = ",".join(sorted(set(points.station) - set(frame.station))) if frame is not None else ""
            requests.append(result(status, obj=obj, selected=size, rows=0 if frame is None else len(frame), detail=detail))
        except (RequestException, ValueError, RuntimeError, OSError) as exc:
            requests.append(result("download_failed", obj=obj, selected=size, detail=str(exc)))
    if args.apply:
        if frames:
            updated = pd.concat(frames, ignore_index=True)
            if points_file.exists():
                previous = pd.read_parquet(points_file)
                changed = dict(updated.groupby("source_object").source_etag.first())
                replaced = previous.source_object.map(changed)
                previous = previous.loc[replaced.isna() | replaced.eq(previous.source_etag).fillna(False)]
                updated = pd.concat([previous, updated], ignore_index=True).drop_duplicates(KEY, keep="last")
            validate(updated)
            atomic(points_file, lambda temporary: updated.to_parquet(temporary, compression="zstd", index=False))
        latest = pd.DataFrame(requests)
        if not old_manifest.empty:
            latest = (pd.concat([old_manifest, latest], ignore_index=True)
                      .drop_duplicates(["source_object", "signature"], keep="last"))
        atomic(manifest_file, lambda temporary: latest.to_parquet(temporary, compression="zstd", index=False))
    return requests


def run(lake, config, args, start, end):
    client = NOAA(lake, args.source, args.scope)
    station_names = args.stations or list(config["stations"])
    points = station_points(lake, station_names) if args.apply else pd.DataFrame({"station": station_names})
    if args.source == "aws":
        inventory, _ = day_inventory(lake, start, end)
        days = inventory.loc[inventory.prefix_available, "day"]
    else:
        days = pd.date_range(start, end, freq="D", inclusive="left")
    jobs = [(day + pd.Timedelta(hours=cycle), product) for product in args.products for day in days for cycle in args.cycles]
    budget = Budget(args.max_bytes)
    geography = WorldCover(lake.root)
    local = threading.local()
    if args.apply and any(product not in (*TEXT, *COG_PRODUCTS) for product in args.products):
        grib.initialize_eccodes()

    def decoder(grid_geography):
        if not hasattr(local, "decoders"):
            local.decoders = {}
        if grid_geography not in local.decoders:
            local.decoders[grid_geography] = grib.Decoder(
                points, neighbors=args.neighbors, land_mask=args.land_mask, elevation=args.elevation, geography=grid_geography)
        return local.decoders[grid_geography]

    def acquire_job(job):
        if args.apply and budget.exhausted():
            return [manifest_row(*job, args.source, "budget_deferred", detail="Invocation byte limit reached")]
        return acquire(lake, client, *job, points, args, budget, decoder, geography if geography.available(job[0]) else None)

    # Complete each priority product before spending the shared byte allowance on the next one.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audit = [row for product in args.products
                 for batch in pool.map(acquire_job, (job for job in jobs if job[1] == product))
                 for row in batch]
    result = pd.DataFrame(audit, columns=list(manifest_row(start, "", "", "")))
    path = lake.root / f"nbm/{'acquisition' if args.apply else 'plan'}_{args.source}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    atomic(path, lambda temporary: result.to_parquet(temporary, compression="zstd", index=False))
    if not result.empty:
        summary = result.groupby(["product", "status"]).agg(
            objects=("status", "size"), runs=("init_at", "nunique"), bytes=("selected_bytes", "sum"), rows=("rows", "sum"))
        print(summary.to_string())
        print(f"Selected or listed bytes: {result.selected_bytes.sum():,}. At 10 MB/s: "
              f"{result.selected_bytes.sum() / 36e9:.2f} transfer hours before request and decode overhead.")
    print(f"Payload bytes reserved in this invocation: {budget.used:,}. Manifest: {path}")
    return int(result.status.isin(["inventory_failed", "download_failed"]).any())


def coverage(root):
    root = Path(root)
    reports = []
    for product in PRODUCTS:
        files = list((root / f"normalized/nbm/product={product}").glob("month=*/*.parquet"))
        if not files:
            continue
        rows = read_files(files, ["init_at", "station", "variable", "statistic", "model_version", "available_at"])
        for version, group in rows.groupby("model_version"):
            reports.append(dict(product=product, version=version, first_init=group.init_at.min(),
                                last_init=group.init_at.max(), runs=group.init_at.nunique(),
                                stations=group.station.nunique(), variables=group.variable.nunique(), rows=len(group),
                                median_latency_hours=(group.available_at - group.init_at).dt.total_seconds().median() / 3600))
    return pd.DataFrame(reports)
