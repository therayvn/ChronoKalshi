"""HTTP response cache, ingestion journal, and atomic Parquet upserts."""

import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOG = logging.getLogger(__name__)


def utcnow():
    return datetime.now(timezone.utc)


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        writer(staging)
        for attempt in range(5):
            try:
                staging.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        staging.unlink(missing_ok=True)


def months(start, end):
    """Yield bounded half-open UTC intervals, cutting at month boundaries."""
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    while start < end:
        stop = min(end, start.normalize() + pd.offsets.MonthBegin())
        yield start, stop
        start = stop


def set_range(spec, station):
    override = spec.get("stations", {}).get(station, {})
    start = override.get("start", spec["start"])
    end = override.get("end", spec["end"])
    if start >= end:
        raise ValueError(f"Invalid interval for {station}: {start} to {end}")
    return start, end


class Lake:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.local = threading.local()
        self.journal = self.root / "ingest.jsonl"

    def log(self, status, **fields):
        record = {"at": utcnow().isoformat(), "status": status, **fields}
        with FileLock(str(self.journal) + ".lock", timeout=30):
            with self.journal.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, default=str) + "\n")
        if status in {"failed", "missing"}:
            LOG.warning("%s %s", status, fields)

    @property
    def session(self):
        if not hasattr(self.local, "session"):
            session = requests.Session()
            retry = Retry(
                total=3, backoff_factor=0.75, backoff_max=20,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods={"GET"}, raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retry)
            session.mount("https://", adapter)
            session.headers["User-Agent"] = "ChronoKalshi historical research/0.1"
            self.local.session = session
        return self.local.session

    def fetch(self, source, url, params=None, *, ext="bin", headers=None, refresh=False,
              validate=None, optional=()):
        for attempt in range(3):
            try:
                return self._fetch_once(source, url, params, ext=ext, headers=headers, refresh=refresh,
                                        validate=validate, optional=optional)
            except (requests.exceptions.ChunkedEncodingError, requests.ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    def _fetch_once(self, source, url, params, *, ext, headers, refresh, validate, optional):
        request = requests.Request("GET", url, params=params).prepare()
        key = hashlib.sha256(json.dumps([request.url, headers], sort_keys=True).encode()).hexdigest()
        path = self.root / "raw" / source / key[:2] / f"{key}.{ext}"
        meta = path.with_suffix(path.suffix + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=900):
            if not refresh and path.exists() and meta.exists():
                return path, json.loads(meta.read_text(encoding="utf-8"))["ingested_at"]
            try:
                with self.session.get(request.url, headers=headers, timeout=(12, 150), stream=True) as response:
                    if response.status_code in optional:
                        self.log("missing", source=source, url=request.url, code=response.status_code)
                        return None, None
                    response.raise_for_status()
                    if headers and "Range" in headers:
                        first, last = headers["Range"].removeprefix("bytes=").split("-", 1)
                        received = response.headers.get("Content-Range", "")
                        expected = f"bytes {first}-{last}" + ("/" if last else "")
                        valid = received.startswith(expected)
                        if valid and not last:
                            actual, _, size = received[len(expected):].partition("/")
                            valid = actual.isdigit() and size.isdigit() and int(actual) + 1 == int(size)
                        if response.status_code != 206 or not valid:
                            raise ValueError(f"Unexpected byte range {received!r} for {request.url}")
                    def save(staging):
                        with staging.open("wb") as output:
                            for block in response.iter_content(256 * 1024):
                                output.write(block)
                        if validate:
                            validate(staging)

                    atomic(path, save)
                    info = {
                        "source": source, "url": request.url, "request_headers": headers,
                        "ingested_at": utcnow().isoformat(), "bytes": path.stat().st_size,
                        "content_type": response.headers.get("Content-Type"),
                    }
                    atomic(meta, lambda p: p.write_text(json.dumps(info), encoding="utf-8"))
                    self.log("downloaded", **info)
                    return path, info["ingested_at"]
            except (requests.RequestException, OSError, ValueError) as error:
                self.log("failed", source=source, url=request.url, error=str(error))
                raise

    def fetch_resumable(self, source, url, *, ext, validate, refresh=False, piece_bytes=16 * 2**20):
        """Resume stable, large archive objects from the last committed byte."""
        key = hashlib.sha256(json.dumps([url, None], sort_keys=True).encode()).hexdigest()
        path = self.root / "raw" / source / key[:2] / f"{key}.{ext}"
        meta = path.with_suffix(path.suffix + ".json")
        partial = path.with_suffix(path.suffix + ".part")
        partial_meta = path.with_suffix(path.suffix + ".part.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=900):
            if not refresh and path.exists() and meta.exists():
                return path, read_json(meta)["ingested_at"]
            try:
                with self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=(12, 60)) as probe:
                    probe.raise_for_status()
                    content_range = probe.headers.get("Content-Range", "")
                    if probe.status_code != 206 or not content_range.startswith("bytes 0-0/"):
                        raise ValueError("Archive did not return object size for a one-byte range")
                    identity = {
                        "size": int(content_range.split("/")[-1]),
                        "etag": probe.headers.get("ETag"), "last_modified": probe.headers.get("Last-Modified"),
                    }
                if not (partial.exists() and partial_meta.exists() and read_json(partial_meta) == identity):
                    partial.write_bytes(b"")
                    atomic(partial_meta, lambda p: p.write_text(json.dumps(identity), encoding="utf-8"))
                offset = partial.stat().st_size
                if offset > identity["size"]:
                    raise ValueError("Partial file exceeds the source object size")
                while offset < identity["size"]:
                    last = min(offset + piece_bytes, identity["size"]) - 1
                    expected = f"bytes {offset}-{last}/{identity['size']}"
                    for attempt in range(3):
                        try:
                            with self.session.get(url, headers={"Range": f"bytes={offset}-{last}"},
                                                  timeout=(12, 90), stream=True) as response:
                                response.raise_for_status()
                                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                                    raise ValueError(f"Expected {expected}; got {response.headers.get('Content-Range')}")
                                if identity["etag"] and response.headers.get("ETag") != identity["etag"]:
                                    raise ValueError("The archive changed while it was being retrieved")
                                block = response.content
                            if len(block) != last - offset + 1:
                                raise ValueError("Byte range was truncated")
                            with partial.open("ab") as output:
                                output.write(block)
                            break
                        except requests.RequestException:
                            if attempt == 2:
                                raise
                            time.sleep(attempt + 1)
                    offset = last + 1
                validate(partial)
                partial.replace(path)
                partial_meta.unlink(missing_ok=True)
                info = {"source": source, "url": url, "ingested_at": utcnow().isoformat(),
                        "bytes": offset, **identity}
                atomic(meta, lambda p: p.write_text(json.dumps(info), encoding="utf-8"))
                self.log("downloaded", **info)
                return path, info["ingested_at"]
            except (ValueError, OSError, requests.RequestException) as error:
                self.log("failed", source=source, url=url, error=str(error))
                raise

    def write(self, relative, frame, keys, *, replace=False, coalesce=False, merge_json=()):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if any(name not in frame or frame[name].isna().any() for name in keys):
            raise ValueError(f"Invalid primary key {keys} in {relative}")
        with FileLock(str(path) + ".lock", timeout=120):
            if path.exists() and not replace:
                frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
            if coalesce:
                grouped = frame.groupby(keys, sort=False, as_index=False)
                result = grouped.last()
                duplicates = frame.loc[frame.duplicated(keys, keep=False)]
                for column in merge_json:
                    if column not in duplicates or duplicates.empty:
                        continue
                    def merge(values):
                        fields = {}
                        for value in values.dropna().unique():
                            fields.update({key: val for key, val in json.loads(value).items() if val is not None})
                        return json.dumps(fields, sort_keys=True) if fields else None
                    merged = duplicates.groupby(keys, sort=False)[column].agg(merge).dropna()
                    indexed = result.set_index(keys)
                    indexed.loc[merged.index, column] = merged
                    result = indexed.reset_index()
                frame = result
            else:
                frame = frame.drop_duplicates(keys, keep="last")
            frame = frame.sort_values(keys, kind="stable")
            atomic(path, lambda p: frame.to_parquet(p, index=False, compression="zstd"))
        return len(frame)

    def done(self, source, key):
        return (self.root / "checkpoints" / source / f"{key}.json").exists()

    def checkpoint(self, source, key, **details):
        path = self.root / "checkpoints" / source / f"{key}.json"
        atomic(path, lambda p: p.write_text(json.dumps(details, default=str), encoding="utf-8"))
        self.log("normalized", source=source, key=key, **details)


def read_json(path):
    return json.loads(path.read_bytes())


def utc(values):
    return pd.to_datetime(values, format="mixed", utc=True, errors="coerce")


