"""Measure point-forecast coverage, horizons, and verification overlap."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .features import SOURCES, read_files
from .store import utc

IDENTITY = {"station", "init_at", "valid_at", "lead_minutes", "run_key", "member", "model", "source",
            "product", "provider_model", "model_latitude", "model_longitude", "ingested_at", "units_json",
            "output_interval_minutes", "grib_steps_json", "zarr_arrays_json",
            "available_at", "availability_basis", "source_object", "source_etag", "model_version"}


def forecast_audit(root, stations, daily, *, tolerance_min=10):
    products, variables, horizons, overlap = [], [], [], []
    recent = {}

    @lru_cache(maxsize=640)
    def observed(station, month):
        period = pd.Period(month, freq="M")
        paths = [root / f"normalized/observations/source={s}/station={station}/month={m}/rows.parquet"
                 for s in SOURCES for m in (period - 1, period, period + 1)]
        obs = read_files((p for p in paths if p.exists()), ["observed_at", "temp_f"]).dropna()
        return pd.DatetimeIndex(obs.observed_at).as_unit("ns").unique().sort_values().asi8

    for folder in sorted(root.glob("normalized/nwp/source=*/model=*")):
        source, model = folder.parent.name[7:], folder.name[6:]
        product = f"{source}/{model}"
        frames = []
        for path in sorted(folder.glob("month=*/rows.parquet")):
            frame = read_files([path])
            frame["valid_month"] = frame.valid_at.dt.strftime("%Y-%m")
            data_fields = [c for c in frame if c not in IDENTITY and c != "valid_month"]
            group = frame.groupby(["valid_month", "station"], observed=True)
            found = group[data_fields].count().stack().rename_axis(["month", "station", "variable"]).reset_index(name="present")
            found["rows"] = group.size().reindex(pd.MultiIndex.from_frame(found[["month", "station"]])).to_numpy()
            variables.append(found.assign(product=product))
            frames.append(frame.reindex(columns=["station", "init_at", "valid_at", "lead_minutes", "run_key", "member",
                                                 "temp_f", "temperature_2m", "units_json", "model_latitude", "model_longitude"]))
        if not frames:
            continue
        frame = pd.concat(frames, ignore_index=True)
        frame["month"] = frame.valid_at.dt.strftime("%Y-%m")
        temp = frame.dropna(subset=["temp_f", "valid_at"])
        explicit = temp.dropna(subset=["init_at", "lead_minutes"])
        minutes = (frame.valid_at - frame.init_at).dt.total_seconds() / 60
        units = {key: set() for item in frame.units_json.dropna().unique() for key in json.loads(item)}
        temperature_units = {}
        for item in frame.units_json.dropna().unique():
            values = json.loads(item)
            temperature_units[item] = values.get("temperature_2m")
            for key, unit in values.items():
                if unit is not None:
                    units[key].add(unit)
        notation = temp.units_json.map(temperature_units).astype("string").str.lower()
        raw_temp = temp.temperature_2m
        converted = pd.Series(np.nan, index=temp.index)
        kelvin = notation.isin(["k", "kelvin"])
        celsius = notation.isin(["c", "°c", "degc", "degree_celsius", "degrees_celsius"])
        converted.loc[kelvin] = (raw_temp.loc[kelvin] - 273.15) * 1.8 + 32
        converted.loc[celsius] = raw_temp.loc[celsius] * 1.8 + 32
        products.append(dict(product=product, source=source, model=model, rows=len(frame),
            temperature_rows=len(temp), first=temp.valid_at.min(), last=temp.valid_at.max(),
            stations=frame.station.nunique(), temperature_stations=temp.station.nunique(),
            point_cells=frame[["model_latitude", "model_longitude"]].drop_duplicates().dropna().shape[0],
            initialization_count=frame.init_at.nunique(), members=frame.member.nunique(),
            member_ids=", ".join(sorted(map(str, frame.member.dropna().unique()))),
            negative_or_incorrect_lead=int((frame.init_at.notna() & (minutes.ne(frame.lead_minutes) | minutes.lt(0))).sum()),
            lead_without_init=int((frame.init_at.isna() & frame.lead_minutes.notna()).sum()),
            duplicate_keys=int(frame.duplicated(["station", "valid_at", "run_key", "member"]).sum()),
            implausible_temperature=int((~temp.temp_f.between(-100, 145)).sum()),
            missing_temperature_unit=int((raw_temp.notna() & converted.isna()).sum()),
            inconsistent_fahrenheit_conversion=int((converted.notna() & (converted - temp.temp_f).abs().gt(.03)).sum()),
            unmapped_stations=int((~frame.station.isin(stations)).sum()),
            units_json=json.dumps({k: sorted(v) for k, v in units.items()}, sort_keys=True),
            revision_pairs=int(explicit.groupby(["station", "valid_at", "member"]).init_at.nunique().gt(1).sum())))
        if not explicit.empty:
            runs = explicit.groupby(["month", "station", "lead_minutes"]).agg(
                rows=("temp_f", "size"), runs=("init_at", "nunique"), distinct_members=("member", "nunique")).reset_index()
            horizons.append(runs.assign(product=product))
            keys = ["station", "valid_at"]
            recent[product] = explicit.loc[explicit.init_at.le(explicit.valid_at - pd.Timedelta(hours=6)), keys].drop_duplicates()
        target_days = daily.set_index("day")
        coverage = temp.groupby(["month", "station"]).size().rename("forecast_rows").reset_index()
        coverage["verified_rows"] = 0
        coverage["exact_rows"] = 0
        coverage["verified_run_rows"] = 0
        for (month, station), group in temp.groupby(["month", "station"]):
            measured = observed(station, month)
            if not len(measured):
                continue
            valid = pd.DatetimeIndex(group.valid_at).as_unit("ns").asi8
            index = np.searchsorted(measured, valid)
            offset = np.minimum(np.abs(valid - measured[np.clip(index - 1, 0, len(measured) - 1)]),
                                np.abs(valid - measured[np.clip(index, 0, len(measured) - 1)]))
            matched = offset <= pd.Timedelta(minutes=tolerance_min).value
            loc = coverage.month.eq(month) & coverage.station.eq(station)
            coverage.loc[loc, ["verified_rows", "exact_rows", "verified_run_rows"]] = [
                int(matched.sum()), int((offset == 0).sum()), int((matched & group.init_at.notna().to_numpy()).sum())]
        # Re-evaluate Stage C for all stations with the same initialized member and valid hours.
        if not explicit.empty:
            stage = explicit[["station", "init_at", "valid_at", "member"]].copy()
            stage["day"] = (stage.valid_at - pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")
            issue = utc(stage.day) + pd.Timedelta(hours=12)
            keep = stage.init_at.le(issue) & stage.valid_at.gt(issue) & stage.valid_at.lt(issue + pd.Timedelta(hours=17))
            stage = stage.loc[keep & stage.valid_at.dt.minute.eq(0)]
            full = stage.groupby(["day", "init_at", "member", "station"]).valid_at.nunique().eq(16).rename("full").reset_index()
            if not full.empty:
                hits = full.pivot_table(index=["day", "init_at", "member"], columns="station", values="full", aggfunc="max",
                                        fill_value=False).reindex(columns=stations, fill_value=False)
                joint = hits.assign(full_network=hits.all(axis=1)).groupby(level="day")[["KNYC", "full_network"]].any()
                joint = joint.rename(columns={"KNYC": "full_knyc"}).join(target_days[["cli_final_f", "settlement_f", "native_minutes"]])
                resume = joint.reset_index().assign(product=product)
                overlap.append(resume)
        coverage["product"] = product
        products[-1]["verified_rows"] = int(coverage.verified_rows.sum())
        products[-1]["verified_run_rows"] = int(coverage.verified_run_rows.sum())
        yield "nwp_verification", coverage

    disagreements = []
    for left, a in recent.items():
        for right, b in recent.items():
            if left >= right or left.split("/")[-1] == right.split("/")[-1]:
                continue
            matched = a.merge(b, on=["station", "valid_at"])
            monthly = matched.assign(month=matched.valid_at.dt.strftime("%Y-%m")).groupby("month").size()
            disagreements.extend((left, right, month, int(count)) for month, count in monthly.items())
    for name, frames in (("nwp_products", products), ("nwp_variables", variables), ("nwp_horizons", horizons),
                         ("stage_c_days", overlap)):
        yield name, pd.concat(frames, ignore_index=True) if frames and isinstance(frames[0], pd.DataFrame) else pd.DataFrame(frames)
    yield "nwp_intermodel", pd.DataFrame(disagreements, columns=["left", "right", "month", "station_valid_pairs"])
