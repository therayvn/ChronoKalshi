"""Past-valid Open-Meteo covariates with explicit release-lag and coverage diagnostics."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .nwp import extreme

NODE_WEATHER = ("temp_f", "dew_point_2m", "cloud_cover", "wind_u_10m", "wind_v_10m",
                "surface_pressure", "shortwave_radiation", "precipitation",
                "boundary_layer_height", "temperature_850hPa")
HOUR = pd.Timedelta(hours=1)


@dataclass
class Stitched:
    station_state: np.ndarray
    observations: dict
    daily_range: np.ndarray
    coverage: pd.DataFrame
    variables: pd.DataFrame
    attribution_state: np.ndarray | None = None
    attribution_fields: tuple = ()


def load(root, frame, stations, settings, *, attribution_fields=()):
    """Align by valid time. The lag is an availability proxy because run receipts are unknown."""
    base = root / "normalized/nwp/source=open_meteo_history"
    lag = settings["stitched_lag_hours"] * HOUR
    if lag < pd.Timedelta(0):
        raise ValueError("Stitched publication lag must be nonnegative")
    issues = pd.DatetimeIndex(frame.issue_at)
    last = (issues - lag).floor("h")
    climate_start = pd.DatetimeIndex(frame.start_at)
    climate_day = (last - pd.Timedelta(hours=5)).floor("D")
    clock = pd.date_range(last.min() - 24 * HOUR, last.max(), freq="h")
    columns, coverage, definitions, states, histories, daily = {}, [], [], [], {}, []
    attribution, names = [], []
    for model, native_minutes in settings["nwp_models"].items():
        paths = sorted((base / f"model={model}").glob("month=*/rows.parquet"))
        if not paths:
            continue
        parts = []
        for path in paths:
            month = path.parent.name.removeprefix("month=")
            if not (clock[0].strftime("%Y-%m") <= month <= clock[-1].strftime("%Y-%m")):
                continue
            parts.append(pd.read_parquet(path))
        if not parts:
            continue
        rows = pd.concat(parts, ignore_index=True)
        if rows.init_at.notna().any():
            raise ValueError(f"Initialized run found in stitched partition for {model}")
        rows["valid_at"] = pd.to_datetime(rows.valid_at, utc=True)
        # Open-Meteo emits hourly interpolants for coarser models. Use its native-hour grid.
        rows = rows.loc[((rows.valid_at.dt.hour * 60) % native_minutes).eq(0)]
        units = {}
        for definition in rows.units_json.dropna().unique():
            units.update(json.loads(definition))
        fields = sorted(set(units).intersection(rows.columns).union({"temp_f"}))
        measurements = rows[["valid_at", "station", *fields]].drop_duplicates(["valid_at", "station"])
        ordered = pd.MultiIndex.from_product([fields, stations], names=[None, "station"])
        values = measurements.set_index(["valid_at", "station"]).unstack("station").reindex(columns=ordered)
        values = values.reindex(clock).astype("float32")
        hourly_temp = values["temp_f"]
        expected = ((clock.hour * 60) % native_minutes == 0)
        for station in stations:
            series = hourly_temp[station].dropna()
            coverage.append(dict(model=model, provider_model=rows.provider_model.iloc[0], station=station,
                                 first_valid=series.index.min(), last_valid=series.index.max(),
                                 native_minutes=native_minutes, observed_native_hours=len(series),
                                 requested_native_hours=int(expected.sum())))
        definitions.extend(dict(model=model, variable=f, unit=units.get(f),
                                native_minutes=native_minutes, finite_values=int(values[f].count().sum()))
                           for f in fields)
        carry = max(1, native_minutes // 60 - 1)
        past = values.ffill(limit=carry)
        at_issue = past.reindex(last)
        for field in fields:
            local = at_issue[(field, stations[0])]
            if local.notna().any():
                columns[f"nwp__{model}_{field}"] = local.to_numpy()
        temp = at_issue["temp_f"]
        changes = temp.to_numpy() - past["temp_f"].reindex(last - 3 * HOUR).to_numpy()
        previous_day = temp.to_numpy() - past["temp_f"].reindex(last - 24 * HOUR).to_numpy()
        node = [at_issue[field].to_numpy() if field in fields else np.full(temp.shape, np.nan)
                for field in NODE_WEATHER]
        states.append(np.stack([*node, changes, previous_day], axis=-1).astype("float32"))
        for field in attribution_fields:
            if field in fields and at_issue[field].notna().to_numpy().any():
                attribution.append(at_issue[field].to_numpy(dtype="float32"))
                names.append((model, field))
        histories[model] = past["temp_f"]
        for j, station in enumerate(stations):
            columns[f"nwp__{model}_{station}_temp"] = temp[station].to_numpy()
        columns[f"nwp__{model}_available"] = temp[stations[0]].notna().to_numpy(dtype="float32")
        columns[f"nwp__{model}_temp_tendency_3h"] = changes[:, 0]
        columns[f"nwp__{model}_recent_residual"] = frame.KNYC__temp_f.to_numpy() - temp.iloc[:, 0].to_numpy()
        partitions = (hourly_temp.index - pd.Timedelta(hours=5)).floor("D")
        running = hourly_temp.groupby(partitions).cummax() if settings["target"] == "max" else hourly_temp.groupby(partitions).cummin()
        running = running.groupby(partitions).ffill(limit=carry).reindex(last)
        daily.append(np.where((climate_day + 5 * HOUR == climate_start)[:, None], running, np.nan))
    if not states:
        raise ValueError(f"No eligible Open-Meteo history under {base}")
    state = np.concatenate(states, axis=-1)
    model_temp = np.stack([a[:, 0, 0] for a in states], axis=1)
    both = np.isfinite(model_temp).sum(axis=1) >= 2
    columns["nwp__disagreement"] = np.where(both, extreme(model_temp, "max") - extreme(model_temp, "min"), np.nan)
    daily_range = extreme(np.stack(daily, axis=-1), settings["target"])
    columns["nwp__past_day_extreme"] = daily_range[:, 0]
    frame = pd.concat([frame, pd.DataFrame(columns, index=frame.index, dtype="float32")], axis=1)
    extra = np.stack(attribution, axis=-1) if attribution else None
    return frame, Stitched(state, histories, daily_range, pd.DataFrame(coverage),
                           pd.DataFrame(definitions), extra, tuple(names))


def station_mos(frame, stitched, train, held, station_ids):
    """Apply earlier verified station bias corrections out of fold, then freeze for holdouts."""
    primary = [stitched.observations[m] for m in ("hrrr", "gfs", "ifs") if m in stitched.observations]
    temperatures = np.stack([p.reindex(primary[0].index).to_numpy() for p in primary], axis=-1)
    count = np.isfinite(temperatures).sum(axis=-1)
    baseline = pd.DataFrame(np.nansum(temperatures, axis=-1) / np.where(count, count, np.nan),
                            index=primary[0].index, columns=station_ids)
    lagged = baseline.reindex(pd.DatetimeIndex(frame.issue_at).floor("h")).to_numpy()
    actual = frame[[f"{s}__temp_f" for s in station_ids]].to_numpy()
    x = np.stack([lagged, np.broadcast_to(frame.season_sin.to_numpy()[:, None], lagged.shape),
                  np.broadcast_to(frame.season_cos.to_numpy()[:, None], lagged.shape)], axis=-1)
    # Inference uses only the lagged station values already aligned by load().
    active = stitched.station_state[:, :, ::len(NODE_WEATHER) + 2]
    core = [i for i, name in enumerate(stitched.observations) if name in ("hrrr", "gfs", "ifs")]
    active = active[:, :, core]
    n = np.isfinite(active).sum(axis=-1)
    available = np.nansum(active, axis=-1) / np.where(n, n, np.nan)
    target_days = pd.to_datetime(frame.day)
    quarters = target_days.dt.to_period("Q")
    out = np.full_like(available, np.nan)
    rows, frozen = [], []
    folds = [(train & target_days.lt(q.start_time - pd.Timedelta(days=2)), train & quarters.eq(q), str(q))
             for q in quarters[train].unique()]
    folds.append((train, held, "frozen"))
    for fit, use, fold in folds:
        models = []
        # Each valid hour has one verifying measurement per station.
        unique = ~frame.loc[fit, "issue_at"].duplicated()
        fit_ids = unique.index[unique]
        for j in range(len(station_ids)):
            eligible = fit_ids[np.isfinite(x[fit_ids, j]).all(axis=1) & np.isfinite(actual[fit_ids, j])]
            if len(eligible) < 100:
                models.append(None)
                continue
            model = Ridge(alpha=100).fit(x[eligible, j], actual[eligible, j] - lagged[eligible, j])
            request = np.flatnonzero(use & np.isfinite(available[:, j]))
            if len(request):
                design = x[request, j].copy()
                design[:, 0] = available[request, j]
                out[request, j] = available[request, j] + model.predict(design)
            models.append(model)
        rows.append(dict(fold=fold, training_days=frame.loc[fit, "day"].nunique(),
                         predicted_days=frame.loc[use, "day"].nunique(),
                         stations=sum(model is not None for model in models)))
        if fold == "frozen":
            frozen = models
    return np.stack([out, out - available, stitched.daily_range], axis=-1).astype("float32"), pd.DataFrame(rows), frozen
