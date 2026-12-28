"""Bounded station Parquet storage shared by all NBM products."""

from collections.abc import Mapping
from datetime import datetime
import os
from pathlib import Path
from time import sleep
from uuid import uuid4
import zlib

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from .schema import COLUMNS

HARD_LIMIT = 50_000_000_000
DEFAULT_RESERVE = 5_000_000_000
AREAS = ("nbm", "normalized/nbm", "normalized/nwp/source=noaa_nbm_nbh")
SPATIAL = COLUMNS[COLUMNS.index("station_latitude"):COLUMNS.index("message_offset")]
DIMENSION = b"nbm.station_grid_zlib"
LEGACY_DIMENSION = b"nbm.station_grid"


class StorageFull(RuntimeError):
    pass


def write_frame(path, frame, *, points=False):
    if not points:
        frame.to_parquet(path, index=False, compression="zstd")
        return
    # Store the static grid/station combinations once per file. Keep the existing
    # long forecast key, including the window and probability threshold.
    cells = frame[SPATIAL].drop_duplicates().reset_index(drop=True)
    encoded = frame.merge(cells.assign(spatial_id=cells.index.astype("int32")),
                          on=SPATIAL, how="left", sort=False, validate="many_to_one")
    encoded = encoded.drop(columns=SPATIAL)
    for column in ("value", "native_value"):
        encoded[column] = encoded[column].astype("float32")
    if encoded.lead_minutes.between(0, 32767).all():
        encoded["lead_minutes"] = encoded.lead_minutes.astype("int16")
    # Quantile levels and physical thresholds participate in keys; preserve their precision.
    table = pa.Table.from_pandas(encoded, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    cell_table = pa.Table.from_pandas(cells, preserve_index=False)
    cell_sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(cell_sink, cell_table.schema) as stream:
        stream.write_table(cell_table)
    metadata[DIMENSION] = zlib.compress(cell_sink.getvalue().to_pybytes()).hex().encode("ascii")
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd",
                   row_group_size=128_000, write_statistics=True)


def read_frame(path, *, filters=None, columns=None):
    schema = pq.read_schema(path)
    metadata = schema.metadata or {}
    dimension = metadata.get(DIMENSION) or metadata.get(LEGACY_DIMENSION)
    requested = columns
    if dimension and columns and set(columns).intersection(SPATIAL):
        requested = [c for c in columns if c not in SPATIAL] + ["spatial_id"]
    if requested is not None:
        requested = [name for name in requested if name in schema.names]
    frame = pq.read_table(path, columns=requested, filters=filters, partitioning=None).to_pandas()
    if "unit" in frame:
        frame["unit"] = frame.unit.replace({"Degree true": "°", "degree": "°", "W m**-2": "W/m²", "W m-2": "W/m²"})
    if dimension and "spatial_id" in frame:
        payload = bytes.fromhex(dimension.decode("ascii"))
        cells = pa.ipc.open_stream(zlib.decompress(payload) if DIMENSION in metadata else payload).read_all().to_pandas()
        cells = cells.iloc[frame.pop("spatial_id").to_numpy()].set_axis(frame.index)
        frame = pd.concat([frame, cells], axis=1)
    if columns is not None:
        return frame.reindex(columns=columns)
    return frame.reindex(columns=[*COLUMNS, *[c for c in frame if c not in COLUMNS]]) if dimension else frame


def write_points(path, frame):
    frame = frame.sort_values(["init_at", "source", "lead_minutes", "variable", "station"], kind="stable")
    write_frame(path, frame, points=True)


def directory(root, product, stamp, *, manifest=False, legacy=False):
    base = Path(root) / ("nbm/manifest" if manifest else "normalized/nbm") / f"product={product}"
    return (base / f"month={stamp:%Y-%m}" if legacy else
            base / f"year={stamp:%Y}" / f"month={stamp:%m}")


class Storage:
    def __init__(self, root, *, limit=HARD_LIMIT, reserve=DEFAULT_RESERVE):
        if not 0 < limit <= HARD_LIMIT or not 0 <= reserve < limit:
            raise ValueError("Storage limit must be at most 50 GB and exceed the reserve")
        self.root = Path(root)
        self.limit, self.reserve = limit, reserve
        self.lock = FileLock(str(self.root / ".nbm-storage.lock"), timeout=900)

    def usage(self, *, ignore=()):
        def size(folder):
            with os.scandir(folder) as entries:
                return sum(size(entry.path) if entry.is_dir(follow_symlinks=False) else entry.stat().st_size
                           for entry in entries if not entry.name.endswith(".lock") and entry.name not in ignore)
        return sum(size(path) for area in AREAS if (path := self.root / area).is_dir())

    def recover_staging(self):
        with self.lock:
            for area in AREAS:
                for path in (self.root / area).rglob(".*.nbm-stage"):
                    token = path.name[1:].removesuffix(".nbm-stage")
                    if len(token) == 32 and all(char in "0123456789abcdef" for char in token):
                        path.unlink(missing_ok=True)

    def commit(self, writers: Mapping, *, forecast=False, remove=()):
        """Stage and size all files, then publish data before its checkpoint."""
        with self.lock:
            staging = {}
            try:
                for path, writer in writers.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    stage = path.with_name(f".{uuid4().hex}.nbm-stage")
                    staging[path] = stage
                    writer(stage)
                before = self.usage(ignore={path.name for path in staging.values()})
                replaced = sum(path.stat().st_size for path in writers if path.exists())
                after = before - replaced + sum(path.stat().st_size for path in staging.values())
                ceiling = self.limit - self.reserve if forecast else self.limit
                # Compaction output is published before its input shards are deleted.
                # Leave room for both sets if the collector is interrupted here.
                if after >= ceiling and after > before:
                    raise StorageFull(f"Persistent NBM storage would reach {after:,} bytes (ceiling {ceiling:,})")
                for path, stage in staging.items():
                    for attempt in range(5):
                        try:
                            stage.replace(path)
                            break
                        except PermissionError:
                            if attempt == 4:
                                raise
                            sleep(0.05 * (attempt + 1))
                for path in remove:
                    path.unlink()
            finally:
                for stage in staging.values():
                    stage.unlink(missing_ok=True)

    def parquet(self, path, frame):
        self.commit({path: lambda stage: write_frame(stage, frame)})


def shards(root, product, month, *, manifest=False):
    target = directory(root, product, month, manifest=manifest)
    legacy = directory(root, product, month, manifest=manifest, legacy=True)
    compact = sorted(target.glob("compact-*.parquet"))
    small = {p.name: p for p in sorted(legacy.glob("*.parquet"))}
    small.update((p.name, p) for p in sorted(target.glob("*.parquet")) if not p.name.startswith("compact-"))
    return compact, list(small.values())


def read_month(root, product, month, *, manifest=False, start=None, end=None, stations=None, columns=None,
               run_file=None):
    compact, small = shards(root, product, month, manifest=manifest)
    if run_file is not None:
        small = [p for p in small if p.name == run_file]
    elif start is not None and end is not None:
        small = [p for p in small if f"{start.floor('h'):%Y%m%dT%H}" <= p.name[:11] < f"{end.ceil('h'):%Y%m%dT%H}"]
    filters = []
    if start is not None:
        filters.append(("init_at", ">=", start))
    if end is not None:
        filters.append(("init_at", "<", end))
    if stations is not None:
        filters.append(("station", "in", list(stations)))
    cols = list(dict.fromkeys([*columns, "init_at", "source"])) if columns is not None else None
    if run_file:
        provider = Path(run_file).stem.split("_")[-1]
        source = provider if manifest else {"aws": "noaa_nbm_aws", "cog": "noaa_nbm_cog",
                                            "nomads": "noaa_nbm_nomads"}[provider]
        filters.append(("source", "=", source))
    blocks = [read_frame(p, filters=filters or None, columns=cols) for p in small]
    for path in compact:
        day = path.stem.removeprefix("compact-")
        if start is not None and day < start.strftime("%Y%m%d") or end is not None and day >= end.ceil("D").strftime("%Y%m%d"):
            continue
        # Even when none of a requested station's rows survive filtering, an
        # overlay still supersedes its entire provider/run snapshot.
        def run_key(path):
            stamp, provider = path.stem.split("_")
            source = provider if manifest else {"aws": "noaa_nbm_aws", "cog": "noaa_nbm_cog",
                                                 "nomads": "noaa_nbm_nomads"}[provider]
            return pd.Timestamp(datetime.strptime(stamp, "%Y%m%dT%H"), tz="UTC"), source

        base = read_frame(path, filters=filters or None, columns=cols)
        replaced = [run_key(p) for p in small if p.name.startswith(day)]
        if replaced and not base.empty:
            base = base.loc[~pd.MultiIndex.from_frame(base[["init_at", "source"]]).isin(replaced)]
        blocks.insert(0, base)
    if not blocks:
        return pd.DataFrame(columns=columns)
    rows = pd.concat(blocks, ignore_index=True)
    return rows.reindex(columns=columns) if columns is not None else rows


def compact_month(storage, product, month, *, minimum=2):
    with storage.lock:
        for manifest in (False, True):
            _, small = shards(storage.root, product, month, manifest=manifest)
            partition = directory(storage.root, product, month, manifest=manifest)
            legacy = directory(storage.root, product, month, manifest=manifest, legacy=True)
            writer = write_frame if manifest else write_points
            for day in sorted({p.name[:8] for p in small}):
                day_shards = [p for p in small if p.name.startswith(day)]
                if len(day_shards) < minimum:
                    continue
                start = pd.Timestamp(datetime.strptime(day, "%Y%m%d"), tz="UTC")
                stop = start + pd.Timedelta(days=1)
                rows = read_month(storage.root, product, month, manifest=manifest, start=start, end=stop)
                target = partition / f"compact-{day}.parquet"
                discard = set(day_shards) | set(legacy.glob(f"{day}T*.parquet"))
                storage.commit({target: lambda stage: writer(stage, rows)}, remove=sorted(discard))
