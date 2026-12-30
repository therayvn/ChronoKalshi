"""Adapters for the normalized lake. Raw minute reports and run trajectories stay in the lake."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .. import ifs_archive
from ..temperature import HIGH_COLUMNS, TEMPERATURE_COLUMNS, running_high
from . import EASTERN

OBS = ("temp_f", "dewpoint_f", "rh_pct", "wind_kt", "wind_from_deg", "gust_kt",
       "precip_1min_in", "precip_1h_in", "station_pressure_inhg", "altimeter_inhg",
       "slp_hpa", "cloud_fraction", "visibility_mi")
NWP = ("temperature_2m", "dew_point_2m", "relative_humidity_2m", "shortwave_radiation",
       "cloud_cover", "wind_speed_10m", "wind_direction_10m", "surface_pressure",
       "precipitation", "temperature_850hPa", "wind_u_850hPa", "wind_v_850hPa",
       "boundary_layer_height")
CLOUD = {"CLR": 0, "SKC": 0, "FEW": .2, "SCT": .45, "BKN": .75, "OVC": 1, "VV": 1}


def time(values):
    return pd.to_datetime(values, utc=True, format="mixed").astype("datetime64[ns, UTC]")


def read(paths, columns):
    blocks = []
    for path in paths:
        names = pq.read_schema(path).names
        blocks.append(pd.read_parquet(path, columns=[col for col in columns if col in names]))
    return pd.concat(blocks, ignore_index=True).reindex(columns=columns) if blocks else pd.DataFrame(columns=columns)


def local_bounds(day):
    start = pd.Timestamp(day)
    return tuple(t.tz_localize(EASTERN).tz_convert("UTC") for t in (start, start + pd.Timedelta(days=1)))


def asof(grid, rows, fields):
    """One latest record per availability timestamp, with a source-age clock."""
    base = pd.DataFrame({"decision_at": time(grid)})
    if rows.empty:
        return base.assign(available_at=pd.NaT, **{key: np.nan for key in fields})
    rows = rows.assign(available_at=time(rows.available_at)).dropna(subset=["available_at"])
    rows = rows.sort_values("available_at", kind="stable")
    return pd.merge_asof(base, rows[["available_at", *fields]], left_on="decision_at",
                         right_on="available_at", direction="backward")


class WeatherLake:
    def __init__(self, root, config):
        self.root = Path(root) / "normalized"
        self.config = config
        self.climatology = read(sorted(self.root.glob("daily/source=noaa_ghcn_daily/year=*/rows.parquet")),
                                ["day", "station", "max_f", "quality_flag"])
        rows = self.climatology
        self.climatology = rows.loc[rows.station.eq("KNYC") & rows.quality_flag.fillna("").eq("")
                                    & rows.max_f.between(-40, 130)].copy()
        self.climatology["year"] = pd.to_datetime(self.climatology.day).dt.year
        self.climatology["season_day"] = pd.to_datetime(self.climatology.day).dt.dayofyear

    @lru_cache(maxsize=24)
    def observations(self, source, station, month):
        path = self.root / f"observations/source={source}/station={station}/month={month}/rows.parquet"
        cols = ["observed_at", "received_at", "record_id", *OBS, *TEMPERATURE_COLUMNS, "skyc1", "skyc2", "skyc3", "skyc4"]
        rows = read([path] if path.exists() else [], cols)
        rows["observed_at"] = time(rows.observed_at)
        delay = self.config["metar_delay_minutes" if source == "iem_metar" else "observation_delay_minutes"]
        floor = rows.observed_at + pd.Timedelta(minutes=delay)
        receipt = time(rows.received_at)
        rows["available_at"] = floor.where(receipt.isna() | floor.ge(receipt), receipt)
        rows["cloud_fraction"] = pd.concat([rows[key].map(CLOUD) for key in cols[-4:]], axis=1).max(axis=1)
        return rows.sort_values(["available_at", "observed_at"])

    @lru_cache(maxsize=18)
    def runs(self, model, month):
        """Canonical long-form station/run/valid-time/variable data with provenance."""
        columns = ["station", "init_at", "valid_at", "available_at", "variable", "value", "source"]
        archive = self.root / f"nwp_single_runs/model={model}/month={month}/rows.parquet"
        if archive.exists():
            rows = pd.read_parquet(archive).rename(columns={
                "station_id": "station", "initialization_time_utc": "init_at",
                "valid_time_utc": "valid_at", "available_time_utc": "available_at"})
            rows = rows.loc[~rows.availability_basis.eq("retrospective")].assign(source="run_archive")
        else:
            rows = pd.DataFrame(columns=columns)
        paths = sorted(self.root.glob(f"nwp/source=*/model={model}/month={month}/rows.parquet"))
        paths = [p for p in paths if p.parts[-4] != "source=open_meteo_history"]
        # Legacy Open-Meteo IFS runs precede the operational archive.
        if model == "ifs":
            paths = [p for p in paths if p.parts[-4] != "source=open_meteo_single"]
        legacy = read(paths, ["station", "init_at", "valid_at", "source", *NWP]).dropna(subset=["init_at"])
        if len(legacy):
            kelvin = legacy.source.astype("string").str.startswith("noaa_").fillna(False)
            for variable in ("temperature_2m", "dew_point_2m", "temperature_850hPa"):
                legacy[variable] = pd.to_numeric(legacy[variable], errors="coerce")
                legacy.loc[kelvin, variable] = legacy.loc[kelvin, variable] - 273.15
            legacy["available_at"] = time(legacy.init_at) + pd.Timedelta(
                hours=self.config["nwp_release_hours"][model])
            legacy = (legacy.groupby(columns[:4] + ["source"], as_index=False, observed=True)[list(NWP)]
                      .mean().melt(id_vars=columns[:4] + ["source"], var_name="variable").dropna(subset=["value"]))
            rows = pd.concat([rows, legacy], ignore_index=True)
        rows = rows.reindex(columns=columns)
        rows["value"] = pd.to_numeric(rows.value, errors="coerce").astype("float32")
        for key in ("init_at", "valid_at", "available_at"):
            rows[key] = time(rows[key])
        rows = rows.loc[rows.available_at.ge(rows.init_at) & rows.valid_at.ge(rows.init_at)]
        return rows

    def observation_features(self, grid, start, stop):
        months = {str(t)[:7] for t in (start - pd.Timedelta(hours=4), start, stop)}
        values = {}
        central = []
        cutoffs = pd.DataFrame({"issue_at": grid, "day": start.tz_convert(EASTERN).strftime("%Y-%m-%d")}, index=grid)
        for station in self.config["stations"]:
            for source in ("iem_minute", "iem_metar", "noaa_asos_minute"):
                blocks = [self.observations(source, station, m) for m in sorted(months)]
                parts = [b.loc[b.observed_at.between(start - pd.Timedelta(hours=4), stop, inclusive="left")]
                         for b in blocks if len(b)]
                rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                fields = [key for key in OBS if len(rows) and rows[key].notna().any()]
                if not fields:
                    continue
                rows = rows.sort_values(["available_at", "observed_at"], kind="stable")
                latest = rows.loc[rows.observed_at.eq(rows.observed_at.cummax())]
                current = asof(grid, latest, ["observed_at", *fields])
                suffix = "noaa_minute" if source == "noaa_asos_minute" else source.split("_")[-1]
                prefix = f"wx_{station}_{suffix}"
                max_age = 100 if source == "iem_metar" else 30
                age = (current.decision_at - current.observed_at).dt.total_seconds().to_numpy() / 60
                values[f"{prefix}_age"] = age
                for key in fields:
                    values[f"{prefix}_{key}"] = np.where(age <= max_age, current[key], np.nan)
                if station == "KNYC" and "temp_f" in fields:
                    daily = rows.assign(source=source, priority=int(source == "iem_minute"))
                    central.append(daily)
                    high = running_high(daily, cutoffs)
                    values[f"{prefix}_max_so_far"] = high[HIGH_COLUMNS[0]]
                    for minutes in (15, 30, 60, 120):
                        previous = asof(grid - pd.Timedelta(minutes=minutes), latest, ["observed_at", "temp_f"])
                        fresh = (previous.decision_at - previous.observed_at).dt.total_seconds() <= max_age * 60
                        values[f"{prefix}_trend_{minutes}"] = values[f"{prefix}_temp_f"] - previous.temp_f.where(fresh).to_numpy()
        out = pd.DataFrame(values, index=grid)
        if central:
            out = out.join(running_high(pd.concat(central), cutoffs))
        for station in self.config["stations"]:
            if station == "KNYC":
                continue
            for source in ("minute", "metar"):
                local, other = (f"wx_{key}_{source}_temp_f" for key in ("KNYC", station))
                if local in out and other in out:
                    out[f"wx_gradient_{station}_{source}"] = out[other] - out[local]
        for source in ("minute", "metar"):
            prefix = f"wx_KNYC_{source}"
            if f"{prefix}_trend_30" in out:
                out[f"{prefix}_acceleration"] = 2 * out[f"{prefix}_trend_15"] - out[f"{prefix}_trend_30"]
        return out

    def nwp_features(self, grid, start, stop, observed):
        months = {str(t)[:7] for t in (start - pd.Timedelta(hours=self.config["nwp_max_age_hours"]), start, stop)}
        output = {}
        for model in self.config["models"]:
            blocks = [self.runs(model, m) for m in sorted(months)]
            parts = [b.loc[b.init_at.between(start - pd.Timedelta(hours=self.config["nwp_max_age_hours"]),
                                            stop, inclusive="left") & b.station.eq("KNYC")]
                     for b in blocks if len(b)]
            if not parts:
                continue
            rows = pd.concat(parts, ignore_index=True)
            rows = rows.loc[rows.variable.isin(NWP)].copy()
            rows.loc[rows.variable.eq("temperature_2m"), "value"] = (
                rows.loc[rows.variable.eq("temperature_2m"), "value"] * 1.8 + 32)
            # Select a fully released run. Do not combine lead times from different initializations.
            history = sorted(rows.groupby(["init_at", "source"]), key=lambda item: item[0])
            ready = np.array([block.available_at.max().value for _, block in history], dtype="int64")
            if not len(ready):
                continue
            start_ns = np.array([key[0].value for key, _ in history], dtype="int64")
            permitted = (ready[:, None] <= grid.asi8) & (
                grid.asi8 - start_ns[:, None] <= pd.Timedelta(hours=self.config["nwp_max_age_hours"]).value)
            ranking = np.where(permitted, np.arange(len(history))[:, None], -1)
            index = ranking.max(axis=0)
            previous = np.where(ranking < index, ranking, -1).max(axis=0)
            hours = self.config["trajectory_hours"]
            fields = [f"t_{hour:02d}" for hour in range(hours)] + [
                "run_age", "release_age", "temp_now", "remaining_max", "minutes_until_peak",
                "run_revision", "max_revision", "recent_error", "heating_potential", "advection_proxy"] + [
                f"{v}_{suffix}" for v in NWP[1:] for suffix in ("next", "mean")]
            result = {key: np.full(len(grid), np.nan, dtype=np.float32) for key in fields}
            tables = [b.pivot_table(index="valid_at", columns="variable", values="value").sort_index()
                      for _, b in history]
            for i, ((init, _), _) in enumerate(history):
                positions = np.flatnonzero(index == i)
                if not len(positions):
                    continue
                g = grid[positions]
                table = tables[i]
                h = g.ceil("h")
                slots = h.asi8[:, None] + np.arange(hours) * pd.Timedelta(hours=1).value
                valid = slots < stop.value
                if table.empty:
                    continue
                offsets = table.index.get_indexer(pd.to_datetime(slots.ravel(), utc=True), method="nearest",
                                                  tolerance=pd.Timedelta(minutes=31)).reshape(slots.shape)
                usable = valid & (offsets >= 0)
                result["run_age"][positions] = (g - init).total_seconds() / 3600
                result["release_age"][positions] = (g.asi8 - ready[i]) / pd.Timedelta(hours=1).value
                for var in table:
                    series = table[var].to_numpy(dtype=float)
                    path = np.where(usable, series[offsets], np.nan)
                    if var != "temperature_2m":
                        result[f"{var}_next"][positions] = path[:, 0]
                        n = np.isfinite(path).sum(axis=1)
                        result[f"{var}_mean"][positions] = np.divide(np.nansum(path, axis=1), n,
                                                                    out=np.full(len(g), np.nan), where=n > 0)
                        continue
                    for j in range(hours):
                        result[f"t_{j:02d}"][positions] = path[:, j]
                    finite = np.isfinite(path).any(axis=1)
                    imputed = np.where(np.isfinite(path), path, -np.inf)
                    peak = imputed.argmax(axis=1)
                    result["remaining_max"][positions] = np.where(finite, imputed.max(axis=1), np.nan)
                    result["minutes_until_peak"][positions] = np.where(
                        finite, (slots[np.arange(len(g)), peak] - g.asi8) / pd.Timedelta(minutes=1).value, np.nan)
                    now = table[var].reindex(g, method="pad", tolerance=pd.Timedelta(hours=3)).to_numpy()
                    result["temp_now"][positions] = now
                    result["recent_error"][positions] = observed[positions] - now
                    result["heating_potential"][positions] = result["remaining_max"][positions] - observed[positions]
                    for j in np.unique(previous[positions]):
                        if j < 0 or var not in tables[j]:
                            continue
                        use = previous[positions] == j
                        old = tables[j][var].reindex(h[use], method="nearest", tolerance=pd.Timedelta(minutes=31))
                        result["run_revision"][positions[use]] = path[use, 0] - old.to_numpy()
                        old_path = tables[j][var].reindex(pd.to_datetime(slots[use].ravel(), utc=True),
                                                         method="nearest", tolerance=pd.Timedelta(minutes=31))
                        old_path = old_path.to_numpy().reshape(-1, hours)
                        common = np.isfinite(path[use]) & np.isfinite(old_path)
                        supported = common.any(axis=1)
                        current_max = np.where(common, path[use], -np.inf).max(axis=1)
                        prior_max = np.where(common, old_path, -np.inf).max(axis=1)
                        result["max_revision"][positions[use][supported]] = (
                            current_max[supported] - prior_max[supported])
            result["advection_proxy"] = result["wind_v_850hPa_next"] * (
                result["t_03"] - result["t_00"]) if hours > 3 else result["advection_proxy"]
            output.update({f"nwp_{model}_{key}": values for key, values in result.items()})
        return pd.DataFrame(output, index=grid)

    def features(self, grid, day):
        start, stop = local_bounds(day)
        obs = self.observation_features(grid, start, stop)
        temp = obs.get("wx_KNYC_minute_temp_f", pd.Series(np.nan, index=grid)).combine_first(
            obs.get("wx_KNYC_metar_temp_f", pd.Series(np.nan, index=grid)))
        nwp = self.nwp_features(grid, start, stop, temp.to_numpy())
        obs["wx_KNYC_temperature"] = temp
        local = pd.Timestamp(day)
        seasonal = self.climatology.loc[(self.climatology.year < local.year)
                                        & (self.climatology.season_day - local.dayofyear).abs().isin(
                                            [*range(16), *range(350, 367)]), "max_f"]
        for q in (.1, .5, .9):
            obs[f"wx_climatology_{int(q * 100)}"] = seasonal.quantile(q)
        obs["wx_KNYC_anomaly"] = temp - obs.wx_climatology_50
        obs["wx_regime_heating"] = obs.get("wx_KNYC_minute_trend_60", pd.Series(np.nan, index=grid))
        nwp["nwp_disagreement"] = nwp.filter(regex="_remaining_max$").std(axis=1)
        # Station forecasts and sub-hourly native leads remain available through runs().
        return obs.join(nwp)
