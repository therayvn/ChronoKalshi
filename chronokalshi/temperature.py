"""Point-in-time KNYC highs on the NWS ASOS Fahrenheit lattice."""

import numpy as np
import pandas as pd

HIGH_COLUMNS = (
    "running_high_nominal_f", "running_high_lower_bound_f", "running_high_upper_bound_f",
    "running_high_observation_precision", "running_high_uncertainty_f",
    "running_high_observation_source", "running_high_observed_at",
)
TEMPERATURE_COLUMNS = ("metar", "temperature", "temperature_Report_Type", "temperature_Source_Code")
RAW_MINUTE = ("noaa_asos_minute", "iem_minute")
MINUTE_NS = pd.Timedelta(minutes=1).value
# NOAA LCD station history lists November 1995 as the start of the ASOS platform.
KNYC_ASOS_START = pd.Timestamp("1995-11-01 05:00", tz="UTC")


def celsius_interval(values, step, *, negative_zero=False):
    """Unrounded Fahrenheit equivalents of the half-open Celsius reporting cell."""
    values = np.asarray(values, dtype=float)
    half = step / 2
    lower = np.where(values == 0, np.where(negative_zero, -half, 0), values - half)
    upper = np.where(values == 0, np.where(negative_zero, 0, half), values + half)
    return lower * 1.8 + 32, values * 1.8 + 32, upper * 1.8 + 32


def asos_fahrenheit(values, step, *, negative_zero=False):
    """Invert Celsius quantization over the whole-Fahrenheit ASOS storage grid."""
    lower, nominal, upper = celsius_interval(values, step, negative_zero=negative_zero)
    first = np.ceil(lower - 1e-9)
    last = np.ceil(upper - 1e-9) - 1
    last = np.where((np.asarray(values) == 0) & ~np.asarray(negative_zero),
                    np.maximum(last, 32), last)
    valid = first <= last
    # Uniquely recover the stored Fahrenheit value when the code identifies it.
    return np.where(valid & (first == last), first, nominal), np.where(valid, first, np.nan), np.where(valid, last, np.nan)


def _complete_minute_windows(rows):
    """Rebuild the ASOS rolling average from five complete whole-Fahrenheit inputs."""
    rows = rows.loc[rows.observed_at.dt.floor("min").eq(rows.observed_at)]
    rows = (rows.sort_values(["available_at", "priority", "record_id"], ascending=[True, False, True])
            .drop_duplicates("observed_at").sort_values("observed_at"))
    observed = _time_ns(rows.observed_at)
    available = _time_ns(rows.available_at)
    temp = rows.temp_f.to_numpy(dtype=float)
    if len(rows) < 5:
        return rows.iloc[:0]
    values = np.lib.stride_tricks.sliding_window_view(temp, 5)
    complete = (observed[4:] - observed[:-4] == 4 * MINUTE_NS) & (
        np.isclose(values, np.rint(values), atol=1e-5, rtol=0).all(axis=1))
    ready = np.lib.stride_tricks.sliding_window_view(available, 5).max(axis=1)
    stored = np.floor(values.mean(axis=1) + .5)[complete]
    return rows.iloc[4:].loc[complete].assign(
        available_at=pd.to_datetime(ready[complete], utc=True), nominal=stored, lower=stored, upper=stored,
        precision="asos_rolling_1f", rank=4)


def temperature_evidence(reports):
    """Decode report groups before considering provider-converted Fahrenheit fields."""
    rows = reports.copy()
    rows["priority"] = rows.get("priority", 0)
    rows["record_id"] = rows.get("record_id", "")
    rows["source"] = rows.get("source", "unknown")
    rows = rows.dropna(subset=["observed_at", "available_at"])
    rows["available_at"] = rows.available_at.where(rows.available_at.ge(rows.observed_at), rows.observed_at)
    minute = rows.source.isin(RAW_MINUTE)
    native = _complete_minute_windows(rows.loc[minute & rows.temp_f.notna()])
    samples = rows.loc[~minute].assign(nominal=lambda f: f.temp_f.astype(float), lower=np.nan, upper=np.nan,
                                       precision="unknown", rank=0, correction=False)
    if not samples.empty:
        raw = samples.get("metar", pd.Series(index=samples.index, dtype="string")).astype("string").fillna("")
        parts = raw.str.split(r"\sRMK\s", n=1, expand=True).reindex(columns=[0, 1])
        body = parts[0].str.extract(r"(?:^|\s)(M?\d{2})/(?:M?\d{2}|//|XX)?(?=\s|$)")[0]
        tgroup = parts[1].astype("string").str.extract(r"(?:^|\s)T([01])(\d{3})(?:[01]\d{3}|////)?(?=\s|=|$)")
        tenth = pd.to_numeric(tgroup[1]) / 10 * np.where(tgroup[0].eq("1").fillna(False), -1, 1)
        whole = pd.to_numeric(body.str.replace("M", "-", regex=False))
        samples["correction"] = parts[0].str.contains(r"(?:^|\s)COR(?:\s|$)", regex=True)
        # The local GHCNh archive carries both rounded and tenths METAR values. A whole
        # number alone cannot establish whether the transport retained the T group.
        archived = pd.to_numeric(samples.get("temperature", pd.Series(np.nan, index=samples.index)), errors="coerce")
        report_type = samples.get("temperature_Report_Type", pd.Series("", index=samples.index))
        source_code = samples.get("temperature_Source_Code", pd.Series("", index=samples.index)).astype(str)
        ghcn = samples.source.eq("noaa_ghcnh") & report_type.isin(["FM15", "FM16"]) & source_code.eq("413")
        archive_whole = ghcn & archived.mod(1).eq(0) & archived.ne(0)
        archive_tenth = ghcn & archived.mod(1).ne(0) & np.isclose(archived * 10, np.rint(archived * 10))
        for code, step, value, negative_zero, rank in (
            ("ghcnh_1c", 1., archived.where(archive_whole), False, 1),
            ("ghcnh_0.1c", .1, archived.where(archive_tenth), False, 3),
            ("metar_1c", 1., whole.where(tenth.isna()), body.eq("M00").fillna(False), 2),
            ("metar_0.1c", .1, tenth, tgroup[0].eq("1").fillna(False), 5),
        ):
            values = value.to_numpy(dtype=float, na_value=np.nan)
            nominal, low, high = asos_fahrenheit(values, step, negative_zero=np.asarray(negative_zero, dtype=bool))
            asos = samples.observed_at.ge(KNYC_ASOS_START).to_numpy()
            plausible = (values * 1.8 + 32 >= -100) & (values * 1.8 + 32 <= 145)
            valid = np.isfinite(low) & plausible & asos
            samples.loc[valid, ["nominal", "lower", "upper"]] = np.column_stack([nominal, low, high])[valid]
            samples.loc[valid, ["precision", "rank"]] = code, rank
            incompatible = plausible & ~np.isfinite(low) & asos & (samples["rank"].to_numpy() == 0)
            samples.loc[incompatible, "nominal"] = nominal[incompatible]
            samples.loc[incompatible, "precision"] = code + "_off_lattice"
    return pd.concat([samples, native.assign(correction=False)], ignore_index=True).dropna(subset=["nominal"])


def _time_ns(values):
    return pd.DatetimeIndex(values).as_unit("ns").asi8


def _issues(values, cutoffs):
    """Resolve duplicate report revisions only after their own arrival."""
    values = values.sort_values(["available_at", "rank", "correction", "priority", "record_id"],
                                ascending=[True, False, False, False, True])
    values = values.drop_duplicates(["available_at", "observed_at"])
    released, times = _time_ns(values.available_at), _time_ns(values.observed_at)
    nominal, low, high = values[["nominal", "lower", "upper"]].to_numpy().T
    rank, corrected = values["rank"].to_numpy(), values.correction.to_numpy(dtype=int)
    valid = rank > 0
    # Prefer measurements with established resolution over unclassified archive proxies.
    keys = np.lexsort((-times, rank, nominal, valid))
    order = np.empty(len(keys), dtype=int)
    order[keys] = np.arange(len(keys))
    last = released.searchsorted(cutoffs, side="right") - 1
    if len(np.unique(times)) == len(times):
        at = last.clip(0)
        return (np.where(last >= 0, keys[np.maximum.accumulate(order)[at]], -1),
                np.where(last >= 0, np.fmax.accumulate(low)[at], np.nan),
                np.where(last >= 0, np.fmax.accumulate(high)[at], np.nan), values)

    selected = np.full(len(cutoffs), -1, dtype=int)
    lower, upper = np.full(len(cutoffs), np.nan), np.full(len(cutoffs), np.nan)
    current, next_report = {}, 0
    for i in np.argsort(cutoffs, kind="stable"):
        for j in range(next_report, last[i] + 1):
            old = current.get(times[j])
            if old is None or (rank[j], corrected[j]) > (rank[old], corrected[old]) or (
                    corrected[j] and rank[j] == rank[old]):
                current[times[j]] = j
        next_report = last[i] + 1
        if current:
            indices = np.fromiter(current.values(), dtype=int)
            selected[i] = indices[order[indices].argmax()]
            lower[i] = np.fmax.reduce(low[indices])
            upper[i] = np.fmax.reduce(high[indices])
    return selected, lower, upper, values


def running_high(reports, cohort, *, cutoff="issue_at", day_timezone="Etc/GMT+5"):
    """Maximize point estimates and bounds independently within each climate day."""
    result = pd.DataFrame(index=pd.RangeIndex(len(cohort)), columns=HIGH_COLUMNS)
    for field in (HIGH_COLUMNS[0], HIGH_COLUMNS[1], HIGH_COLUMNS[2], HIGH_COLUMNS[4]):
        result[field] = np.nan
    result[HIGH_COLUMNS[-1]] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    if not reports.empty:
        values = temperature_evidence(reports.reset_index(drop=True))
        dates = pd.DatetimeIndex(values.observed_at).tz_convert(day_timezone).strftime("%Y-%m-%d")
        by_day = values.groupby(dates, sort=False).indices
        for day, ids in cohort.groupby("day", sort=False).indices.items():
            group = values.iloc[by_day.get(day, [])]
            if group.empty:
                continue
            selected, lower, upper, choices = _issues(group, _time_ns(cohort[cutoff].iloc[ids]))
            present = selected >= 0
            rows = choices.iloc[selected[present]].set_axis(ids[present])
            for dest, source in zip((HIGH_COLUMNS[0], HIGH_COLUMNS[3], *HIGH_COLUMNS[5:]),
                                    ("nominal", "precision", "source", "observed_at"), strict=True):
                result.loc[rows.index, dest] = rows[source]
            result.loc[ids, list(HIGH_COLUMNS[1:3])] = np.column_stack([lower, upper])
    result[HIGH_COLUMNS[4]] = result[HIGH_COLUMNS[2]] - result[HIGH_COLUMNS[1]]
    return result.set_axis(cohort.index)


def floor_argument(frame, target, slack=0.):
    """Return the observed argument for a consumer that still applies its legacy slack."""
    if target == "max" and HIGH_COLUMNS[1] in frame:
        return frame[HIGH_COLUMNS[1]].to_numpy(dtype=float) + slack
    return frame.observed_extreme.to_numpy(dtype=float)
