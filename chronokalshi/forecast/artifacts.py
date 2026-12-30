"""Shared forecast lake paths and artifact helpers."""

import json

import pandas as pd

from ..store import atomic

IFS_BENCHMARK = "forecast/ifs_hres_single_run_max"


def signature(paths):
    """Fingerprint local inputs and source revisions without rehashing the data lake."""
    from hashlib import sha256

    digest = sha256()
    for path in sorted(set(paths)):
        stat = path.stat()
        digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()[:16]


def write(directory, name, frame):
    atomic(directory / f"{name}.parquet", lambda path: frame.to_parquet(path, index=False, compression="zstd"))


def json_write(path, obj):
    atomic(path, lambda stage: stage.write_text(json.dumps(obj, indent=2), encoding="utf-8"))


def station_registry(lake):
    return pd.read_parquet(lake / "metadata/stations.parquet").sort_values(
        "station", key=lambda values: values.where(values.ne("KNYC"), ""))


