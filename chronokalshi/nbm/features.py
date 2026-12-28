"""Causal NBM run selection and station-level features shared by training and replay."""

import numpy as np
import pandas as pd

from ..features import weather_day
from .distributions import summarize, window_relation

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
KEY = ["day", "issue_at"]
TEMP = "temperature_2m"
DEW = "dew_point_2m"
MAX = "maximum_temperature_2m"
MIN = "minimum_temperature_2m"
TRAJECTORY_PRODUCTS = ("NBH", "NBS", "core", "cog_core", "NBE", "NBX")
PROB_PRODUCTS = ("qmd", "cog_qmd", "NBP")
PROVENANCE = ["init_at", "available_at", "availability_basis", "model_version", "source", "source_object"]


def eligible_runs(rows, issue, max_age_hours):
    """Rank by newest native initialization after filtering each object by availability."""
    lo = issue - max_age_hours * HOUR
    good = rows.loc[rows.available_at.le(issue) & rows.init_at.le(issue) & rows.init_at.ge(lo)]
    runs = good[["init_at", "source"]].drop_duplicates().sort_values(
        ["init_at", "source"], ascending=[False, True]).head(2)
    return [good.loc[good.init_at.eq(r.init_at) & good.source.eq(r.source)] for r in runs.itertuples(index=False)]


def statistics(trajectory, issue):
    temp = trajectory.loc[trajectory.variable.eq(TEMP)].drop_duplicates("valid_at").sort_values("valid_at")
    if temp.empty:
        return {}
    value = temp.value.to_numpy()
    peak = temp.iloc[int(value.argmax())]
    forward = temp.loc[temp.valid_at.ge(issue)]
    elapsed = temp.valid_at.diff().dt.total_seconds().div(3600)
    ramps = temp.value.diff().div(elapsed.where(elapsed.gt(0)))
    result = dict(sampled_max_f=value.max(), sampled_min_f=value.min(), diurnal_range_f=np.ptp(value),
                  peak_at=peak.valid_at, hours_to_peak=(peak.valid_at - issue) / HOUR,
                  native_temp_points=len(temp), max_warming_f_per_hour=ramps.max(),
                  last_minus_first_f_per_hour=(value[-1] - value[0]) / ((temp.valid_at.iat[-1] - temp.valid_at.iat[0]) / HOUR)
                  if len(value) > 1 else np.nan,
                  forward_points=len(forward), remaining_warming_f=(
                      forward.value.max() - forward.value.iat[0] if len(forward) else np.nan),
                  first_valid_at=temp.valid_at.iat[0], last_valid_at=temp.valid_at.iat[-1])
    for row in forward.itertuples(index=False):
        ahead = (row.valid_at - issue) / HOUR
        if ahead.is_integer() and ahead <= 48:
            result[f"temp_f_ahead_{int(ahead):02}h"] = row.value
    return result


def observations_asof(reports, start, end, issue):
    within = reports.loc[reports.observed_at.ge(start) & reports.observed_at.lt(end)
                         & reports.observed_at.le(issue) & reports.available_at.le(issue)]
    return within.sort_values(["observed_at", "available_at"], kind="stable").drop_duplicates("observed_at", keep="last")


def observed_floor(observations):
    """Use contiguous ASOS minute readings for a conservative CLI-temperature floor."""
    if "source" not in observations:
        return np.nan
    minutes = observations.loc[observations.source.isin(["noaa_asos_minute", "iem_minute"])].set_index("observed_at")
    if len(minutes) < 5:
        return np.nan
    five_minute = minutes.temp_f.resample("min").last().rolling(5, min_periods=5).mean()
    # Raw minute feeds and the CLI apply different averaging and rounding conventions.
    return five_minute.max() - 1.0


def selected_features(cohort, rows, reports, *, max_age_hours=48):
    """Return engine-ready station features and long issue, forecast, and probability tables."""
    primary = rows.loc[rows.grid_rank.eq(0) & (rows.unit.eq("degF") | rows.statistic.eq("probability")
                       | ~rows.variable.isin([TEMP, DEW, MAX, MIN]))].copy()
    if not primary.empty:
        midpoint = primary.window_start + (primary.window_end - primary.window_start) / 2
        target = midpoint.where(primary.variable.isin([MAX, MIN]), primary.valid_at).fillna(primary.valid_at)
        primary["day"] = weather_day(pd.DatetimeIndex(target))
    station = []
    trajectories = []
    distributions = []
    raw_distributions = []
    probabilistic_surface = []
    issues = []
    for day, schedule in cohort.groupby("day", sort=True):
        first, last = schedule.start_at.iat[0], schedule.end_at.iat[0]
        day_rows = primary.loc[primary.day.eq(day)] if "day" in primary else primary
        groups = dict(iter(day_rows.groupby(["station", "product"], sort=False)))
        daily_reports = reports.loc[reports.observed_at.between(first, last, inclusive="left")]
        for issue in schedule.itertuples(index=False):
            key = {"day": day, "issue_at": issue.issue_at}
            observed = observations_asof(daily_reports, first, last, issue.issue_at)
            observed_high = observed.temp_f.max()
            issues.append(dict(key, observed_high_f=observed_high, observed_floor_f=observed_floor(observed),
                               observed_available_at=observed.available_at.max(),
                               observation_count=len(observed)))
            for (station_id, product), group in groups.items():
                runs = eligible_runs(group, issue.issue_at, max_age_hours)
                if not runs:
                    continue
                current = runs[0]
                previous = runs[1] if len(runs) > 1 else current.iloc[:0]
                prefix = dict(key, station=station_id, product=product, init_at=current.init_at.iat[0])
                if product in TRAJECTORY_PRODUCTS:
                    current_track = current.loc[~current.variable.isin([MAX, MIN])
                                                & current.statistic.isin(["deterministic", "mean", "stddev", "probability"])]
                    summary = trajectory_features(current_track, previous, prefix, issue, observed)
                    for variable, name in ((MAX, "native_max_f"), (MIN, "native_min_f")):
                        native = current.loc[current.variable.eq(variable) & current.statistic.isin(["deterministic", "mean"])]
                        if len(native):
                            summary[name] = native.value.iat[0]
                            summary[f"{name}_window_start"] = native.window_start.iat[0]
                            summary[f"{name}_window_end"] = native.window_end.iat[0]
                    station.append(dict(prefix, available_at=current.available_at.max(), **summary))
                    if len(current_track):
                        trajectories.append(current_track.assign(issue_at=issue.issue_at))
                if product in PROB_PRODUCTS:
                    surface = current.loc[~current.variable.isin([MAX, MIN])
                                          & current.statistic.isin(["quantile", "probability", "mean", "stddev"])]
                    if not surface.empty:
                        probabilistic_surface.append(surface.assign(issue_at=issue.issue_at))
                    for _, variable in group.loc[group.variable.isin([MAX, MIN])].groupby("variable"):
                        probability_runs = eligible_runs(variable, issue.issue_at, max_age_hours)
                        if not probability_runs:
                            continue
                        selected = probability_runs[0]
                        prior = probability_runs[1] if len(probability_runs) > 1 else selected.iloc[:0]
                        raw, summarized = distribution_features(selected, prior, dict(prefix, init_at=selected.init_at.iat[0]), issue)
                        raw_distributions.extend(raw)
                        distributions.extend(summarized)
    frame = pd.DataFrame(station)
    for name in ("peak_at", "first_valid_at", "last_valid_at"):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], utc=True)
    return dict(issue_features=pd.DataFrame(issues), station_features=frame,
                trajectories=pd.concat(trajectories, ignore_index=True) if trajectories else pd.DataFrame(),
                distributions=pd.DataFrame(distributions),
                raw_distributions=pd.concat(raw_distributions, ignore_index=True) if raw_distributions else pd.DataFrame(),
                probabilistic_surface=pd.concat(probabilistic_surface, ignore_index=True)
                if probabilistic_surface else pd.DataFrame())


def trajectory_features(current, previous, prefix, issue, observed):
    values = current.loc[current.statistic.isin(["deterministic", "mean"])]
    summary = statistics(values, issue.issue_at)
    current_temp = values.loc[values.variable.eq(TEMP)].drop_duplicates("valid_at")
    prior_temp = previous.loc[previous.variable.eq(TEMP) & previous.statistic.isin(["deterministic", "mean"])]
    old = prior_temp.drop_duplicates("valid_at").set_index("valid_at").value
    revisions = current_temp.set_index("valid_at").value - old
    revisions = revisions.loc[revisions.index >= issue.issue_at].dropna()
    summary["mean_forward_revision_f"] = revisions.mean()
    summary["overlap_revision_hours"] = len(revisions)
    summary["previous_init_at"] = prior_temp.init_at.max()
    if prefix["station"] == "KNYC" and len(observed) and len(prior_temp):
        # Exact forecast slots only, with the observation and its matching forecast both released by issue.
        latest = observed.loc[observed.observed_at.isin(old.index)].tail(1)
        if len(latest):
            stamp = latest.observed_at.iat[0]
            summary["previous_observation_error_f"] = latest.temp_f.iat[0] - old.loc[stamp]
            summary["previous_observation_available_at"] = latest.available_at.iat[0]
    for variable, name in ((DEW, "dew_point_f"), ("wind_speed_10m", "wind_speed"),
                           ("wind_direction_10m", "wind_direction_deg"), ("temperature_2m", "temperature_f")):
        track = values.loc[values.variable.eq(variable) & values.valid_at.ge(issue.issue_at)].sort_values("valid_at")
        if not track.empty:
            summary[name] = track.value.iat[0]
            summary[f"{name}_valid_at"] = track.valid_at.iat[0]
            if variable == "wind_speed_10m":
                summary["wind_speed_unit"] = track.unit.iat[0]
    if ({"wind_speed", "wind_direction_deg"} <= summary.keys()
            and summary["wind_speed_valid_at"] == summary["wind_direction_deg_valid_at"]):
        theta = np.deg2rad(summary["wind_direction_deg"])
        speed = summary["wind_speed"] * {"kn": .514444, "km/h": 1 / 3.6}.get(summary["wind_speed_unit"], 1)
        summary.update(wind_u_ms=-speed * np.sin(theta), wind_v_ms=-speed * np.cos(theta))
    return summary


def distribution_features(current, previous, prefix, issue):
    dimensions = ["variable", "window_start", "window_end"]
    current = current.loc[current.variable.isin([MAX, MIN])]
    raw, summary = [], []
    for (variable, start, end), group in current.groupby(dimensions, dropna=False, sort=False):
        if not group.statistic.isin(["quantile", "probability", "mean", "stddev"]).any():
            continue
        relation = window_relation(start, end, issue.start_at, issue.end_at)
        raw.append(group.assign(issue_at=issue.issue_at, window_relation=relation))
        metrics = summarize(group)
        prior = previous.loc[previous.variable.eq(variable) & previous.window_start.eq(start) & previous.window_end.eq(end)]
        if not prior.empty:
            previous_metrics = summarize(prior)
            for name in ("p10", "p25", "p50", "p75", "p90", "mean", "stddev", "p90_p10", "p95_p05"):
                metrics[f"revision_{name}"] = metrics[name] - previous_metrics[name]
        summary.append(dict(prefix, variable=variable, window_start=start, window_end=end,
                            source_object=group.source_object.iat[0], source_object_count=group.source_object.nunique(),
                            model_version=group.model_version.iat[0], available_at=group.available_at.max(),
                            previous_init_at=prior.init_at.max(), native_quantiles=len(metrics["levels"]),
                            window_relation=relation, **metrics))
    return raw, summary


def spatial_features(station_features, stations):
    if station_features.empty:
        return pd.DataFrame()
    locations = stations[["station", "latitude", "longitude", "exposure_group"]].rename(
        columns={"exposure_group": "exposure"})
    frame = station_features.merge(locations, on="station", how="left", validate="many_to_one")
    if "temperature_f" not in frame:
        return pd.DataFrame()
    key = [*KEY, "product", "init_at", "temperature_f_valid_at"]
    anchor = frame.loc[frame.station.eq("KNYC"), key + ["temperature_f", "latitude", "longitude"]]
    anchor = anchor.rename(columns={c: f"knyc_{c}" for c in ["temperature_f", "latitude", "longitude"]})
    frame = frame.merge(anchor, on=key, how="left", validate="many_to_one")
    dlat = np.deg2rad(frame.latitude - frame.knyc_latitude)
    dlon = np.deg2rad(frame.longitude - frame.knyc_longitude)
    lat = np.deg2rad(frame.latitude)
    lat_ref = np.deg2rad(frame.knyc_latitude)
    distance = 12742 * np.arcsin(np.sqrt(np.sin(dlat / 2)**2 + np.cos(lat) * np.cos(lat_ref) * np.sin(dlon / 2)**2))
    frame["gradient_f_per_km"] = (frame.temperature_f - frame.knyc_temperature_f) / distance.where(distance.gt(0))
    if "dew_point_f" in frame:
        dew_keys = [*KEY, "product", "init_at", "dew_point_f_valid_at"]
        dew = frame.loc[frame.station.eq("KNYC"), dew_keys + ["dew_point_f"]].rename(
            columns={"dew_point_f": "knyc_dew_point_f"})
        frame = frame.merge(dew, on=dew_keys, how="left", validate="many_to_one")
        frame["dewpoint_gradient_f_per_km"] = (frame.dew_point_f - frame.knyc_dew_point_f) / distance.where(distance.gt(0))
    regional = frame.groupby(key).temperature_f.agg(["std", "count"]).rename(
        columns={"std": "regional_temperature_std_f", "count": "region_station_count"})
    exposures = frame.groupby(key + ["exposure"]).temperature_f.mean().unstack("exposure")
    if {"coastal", "inland"} <= set(exposures):
        regional["coastal_minus_inland_f"] = exposures.coastal - exposures.inland
    return frame.merge(regional, on=key, how="left", validate="many_to_one")


def regional_uncertainty(distributions):
    if distributions.empty:
        return pd.DataFrame()
    key = [*KEY, "product", "init_at", "variable", "window_start", "window_end"]
    rows = distributions.loc[distributions.native_quantiles.gt(0) | distributions.stddev.notna()]
    return rows.groupby(key, dropna=False).agg(
        stations=("station", "nunique"), available_at=("available_at", "max"), mean_station_std_f=("stddev", "mean"),
        spatial_p50_dispersion_f=("p50", "std"), regional_p90_p10_f=("p90_p10", "mean")).reset_index()


def graph_tensor(trajectories, issues, stations, *, product="NBH", leads=range(0, 49), variables=(TEMP, DEW)):
    """Return issue × station × lead × variable arrays, preserving the caller's graph node order."""
    stations, leads, variables = list(stations), list(leads), list(variables)
    index = pd.MultiIndex.from_tuples(
        [(key.day, key.issue_at, station, lead, variable) for key in issues[KEY].itertuples(index=False)
         for station in stations for lead in leads for variable in variables],
        names=[*KEY, "station", "hours_ahead", "variable"])
    if trajectories.empty:
        values = np.full(len(index), np.nan)
    else:
        tracks = trajectories.loc[trajectories["product"].eq(product) & trajectories.variable.isin(variables)
                                  & trajectories.statistic.isin(["deterministic", "mean"])].copy()
        tracks["hours_ahead"] = (tracks.valid_at - tracks.issue_at) / HOUR
        data = tracks.drop_duplicates(list(index.names)).set_index(list(index.names)).value
        values = data.reindex(index).to_numpy(dtype=float)
    tensor = values.reshape(len(issues), len(stations), len(leads), len(variables)).astype("float32")
    return tensor, np.isfinite(tensor)
