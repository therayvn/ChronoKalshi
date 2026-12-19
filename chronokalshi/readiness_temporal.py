"""Measure feature and label availability without materializing training tables."""

from functools import lru_cache
import logging

import numpy as np
import pandas as pd

from .features import MINUTE_SOURCES, read_files

MINUTE = pd.Timedelta(minutes=1)
LOG = logging.getLogger(__name__)


def sample_counts(root, stations, resolutions, lookbacks, horizons, *, native_months=None):
    """Count candidate issues and losses by UTC month on right-closed observation grids.

    The hourly profile uses routine observations as its common denominator. The
    native profile uses one-minute observations only. A binned label uses the
    last observed value in its endpoint bin. An exact label requires a report
    precisely at the endpoint. No interpolation or carry-forward enters counts.
    """
    paths = {}
    spans = {}
    for source in (*MINUTE_SOURCES, "iem_metar", "noaa_ghcnh"):
        for station in stations:
            files = sorted(root.glob(f"normalized/observations/source={source}/station={station}/month=*/rows.parquet"))
            month_paths = {path.parent.name[6:]: path for path in files}
            paths[source, station] = month_paths
            if month_paths:
                spans[source, station] = min(month_paths), max(month_paths)

    @lru_cache(maxsize=128)
    def points(source, station, month):
        path = paths[source, station].get(month)
        rows = read_files([path] if path else [], ["observed_at", "temp_f"])
        return pd.DatetimeIndex(rows.loc[rows.temp_f.notna(), "observed_at"]).as_unit("ns").unique().sort_values()

    @lru_cache(maxsize=None)
    def start_of_source(source, station):
        for month in paths[source, station]:
            found = points(source, station, month)
            if len(found):
                return found[0].value
        return np.iinfo(np.int64).max

    records = []
    occupancy = []
    midday_rows = []
    target = stations.index("KNYC")
    for profile, sources, cadences in (
        ("routine", ("iem_metar",), [60]),
        ("routine+GHCNh", ("iem_metar", "noaa_ghcnh"), [60]),
        ("native", MINUTE_SOURCES, resolutions),
    ):
        if native_months is not None and profile != "native":
            continue
        tracked = [span for (source, _), span in spans.items() if source in sources]
        if not tracked:
            continue
        initial = np.array([min(start_of_source(s, station) for s in sources) for station in stations])
        LOG.info("Counting %s observations across %s-minute bins", profile, cadences)
        for month in pd.period_range(min(x[0] for x in tracked), max(x[1] for x in tracked), freq="M"):
            if native_months is not None and str(month) not in native_months:
                continue
            start = month.start_time.tz_localize("UTC")
            stop = (month + 1).start_time.tz_localize("UTC")
            timestamps = [np.unique(np.concatenate([
                points(source, station, str(adjacent)).asi8
                for source in sources for adjacent in (month - 1, month, month + 1)
            ])) for station in stations]
            for resolution in cadences:
                step = resolution * MINUTE.value
                core = int((stop - start) // (resolution * MINUTE))
                back = (max(lookbacks) + resolution - 1) // resolution
                ahead = (max(horizons) + resolution - 1) // resolution
                origin = start.value - back * step
                have = np.zeros((back + core + ahead, len(stations)), dtype=bool)
                for index, observed in enumerate(timestamps):
                    slots = (observed - origin + step - 1) // step
                    have[slots[(slots >= 0) & (slots < len(have))], index] = True
                issues = np.arange(back, back + core)
                issue_times = origin + issues * step
                present = have[issues]
                occupancy.extend((str(month), profile, resolution, station, int(present[:, i].sum()), core)
                                 for i, station in enumerate(stations))
                cumulative = np.vstack([np.zeros((1, len(stations)), dtype=np.int32),
                                        np.cumsum(have, dtype=np.int32, axis=0)])
                if resolution == 60:
                    midday = issues[12::24]
                    six_hours = cumulative[midday + 1] - cumulative[midday - 5]
                    days = pd.date_range(start, stop, freq="D", inclusive="left").strftime("%Y-%m-%d")
                    midday_rows.extend(zip(days, [profile] * len(days), six_hours[:, target] >= 5,
                                           (six_hours >= 5).all(axis=1)))
                labels = {}
                for horizon in horizons:
                    compatible = horizon % resolution == 0
                    future = have[issues + horizon // resolution, target] & compatible
                    valid = present[:, target] & future
                    endpoints = issue_times + horizon * MINUTE.value
                    knyc = timestamps[target]
                    exact = (knyc[np.minimum(np.searchsorted(knyc, endpoints), len(knyc) - 1)] == endpoints
                             if len(knyc) else np.zeros(core, dtype=bool))
                    labels[horizon] = compatible, valid, int(valid.sum()), int((exact & present[:, target]).sum())
                for width in lookbacks:
                    slots = width // resolution
                    context_compatible = slots > 0 and width % resolution == 0
                    full_history = (issue_times - (slots - 1) * step)[:, None] >= initial
                    count = cumulative[issues + 1] - cumulative[issues + 1 - slots]
                    historical = full_history.all(axis=1) & context_compatible
                    strict = (count == slots).all(axis=1) & historical
                    masked = (count >= (slots * 4 + 4) // 5).all(axis=1) & historical
                    target_context = (count[:, target] >= (slots * 4 + 4) // 5) & full_history[:, target] & context_compatible
                    for horizon, (horizon_compatible, valid, binned_pairs, exact_target) in labels.items():
                        eligible = valid & context_compatible
                        records.append((str(month), profile, resolution, width, horizon, core,
                                        context_compatible, horizon_compatible, binned_pairs,
                                        exact_target if width == lookbacks[0] else np.nan,
                                        int((eligible & ~historical).sum()), int((eligible & historical & ~masked).sum()),
                                        int((valid & target_context).sum()), int((valid & masked).sum()),
                                        int((valid & strict).sum())))
    return (
        pd.DataFrame.from_records(records, columns=["month", "profile", "resolution_min", "context_min", "horizon_min",
            "candidate_issues", "context_compatible", "horizon_compatible", "binned_pairs", "exact_endpoint_pairs",
            "loss_insufficient_history", "loss_sparse_context", "target_masked_pairs", "network_masked_pairs", "network_strict_pairs"]),
        pd.DataFrame.from_records(occupancy, columns=["month", "profile", "resolution_min", "station", "present", "slots"]),
        pd.DataFrame.from_records(midday_rows, columns=["day", "profile", "history_knyc", "history_network"]),
    )


def longest_months(counts, month="month", count="samples"):
    """Expose true contiguous usable months and the envelope with any matches."""
    monthly = counts.groupby(month)[count].sum()
    present = monthly.loc[monthly.gt(0)]
    if present.empty:
        return dict(first=None, last=None, active_months=0, longest_start=None, longest_end=None, longest_months=0, samples=0)
    ordinals = pd.PeriodIndex(present.index.astype(str), freq="M").asi8
    runs = np.split(np.arange(len(ordinals)), np.flatnonzero(np.diff(ordinals) != 1) + 1)
    longest = max(runs, key=lambda run: (len(run), present.iloc[run].sum()))
    return dict(first=str(present.index[0]), last=str(present.index[-1]), active_months=len(ordinals),
                longest_start=str(present.index[longest[0]]), longest_end=str(present.index[longest[-1]]),
                longest_months=len(longest), samples=int(present.sum()))
