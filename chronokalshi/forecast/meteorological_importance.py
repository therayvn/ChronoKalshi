"""Controlled temperature forecast ablations on the existing as-of weather lake."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
import tomllib

from joblib import dump, load
import numpy as np
import pandas as pd
from pyarrow.parquet import read_schema

from ..features import read_observations, station_reports
from ..ifs_archive import TEMP
from ..store import atomic
from ..temperature import HIGH_COLUMNS, floor_argument
from . import data, full_gnn_report
from .distributions import settlement_bins
from .extended_metrics import block_indices, interval
from .full_gnn_nwp import HOUR, Schema, SingleRuns, clock_features, partitions, read_rows
from .ifs_features import IFSRuns, NAT
from .ifs_run import observation_delay, settings_from
from .models import apply_residual_samples, fit_residual_samples

LOG = logging.getLogger(__name__)
OUTPUT = Path("data/forecast/meteorological_feature_importance")
KEY = ["day", "issue_at"]
CORE = ["season_sin", "season_cos", "climate_position", "solar_elevation", "clock_sin", "clock_cos"]
VARIABLE_GROUP = {
    "temperature": "Temperature", "dew_point": "Moisture", "humidity": "Moisture",
    "shortwave": "Solar radiation", "cloud": "Clouds", "wind_speed": "Wind",
    "wind_dir": "Wind", "gust": "Wind", "pressure": "Pressure", "precip": "Precipitation",
    "structure": "Atmospheric structure", "spatial": "Spatial gradients",
}
NWP_FIELDS = {
    TEMP: "temperature", "dew_point_2m": "dew_point", "relative_humidity_2m": "humidity",
    "shortwave_radiation": "shortwave", "terrestrial_radiation": "structure",
    "cloud_cover": "cloud", "cloud_cover_low": "cloud", "cloud_cover_mid": "cloud", "cloud_cover_high": "cloud",
    "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_dir", "wind_gusts_10m": "gust",
    "surface_pressure": "pressure", "precipitation": "precip", "snowfall": "precip",
    "boundary_layer_height": "structure", "soil_temperature_0cm": "structure",
    "soil_moisture_0_to_1cm": "structure", "snow_depth": "structure",
}
GROUPS = tuple(dict.fromkeys(VARIABLE_GROUP.values()))
PRACTICAL = .05
START, VALIDATION, TEST, END = "2026-04-05", "2026-07-15", "2026-09-01", "2026-12-17"


@dataclass(frozen=True)
class Design:
    obs: frozenset
    nwp: frozenset
    path: frozenset = frozenset({"current", "daily", "remaining", "full", "change", "revision"})


def observation_variable(field):
    if field.startswith(("temp_", "minute_temp")):
        return "temperature"
    if field.startswith("dewpoint"):
        return "dew_point"
    if field == "rh_pct":
        return "humidity"
    if field == "cloud" or field.startswith("skyl"):
        return "cloud"
    if field == "wind_from_deg" or field.startswith("direction_"):
        return "wind_dir"
    if field.startswith(("wind_kt", "wind_change")):
        return "wind_speed"
    if field == "gust_kt":
        return "gust"
    if "pressure" in field or field in ("slp_hpa", "altimeter_inhg"):
        return "pressure"
    if field.startswith("precip_"):
        return "precip"
    return None


def supplemental_observations(lake, frame, stations, threads):
    grid = pd.DatetimeIndex(frame.observation_cutoff_utc.unique()).sort_values()
    fields = ("gust_kt", "station_pressure_inhg", "slp_hpa")

    def station_fields(station):
        rows = read_observations(lake, [station], grid[0] - 2 * HOUR, grid[-1] + pd.Timedelta(seconds=1), fields)
        reports = station_reports(rows, station)
        return {f"{station}__{name}": data._stream(reports, name, grid, 75, 5)[0]
                .reindex(frame.observation_cutoff_utc).to_numpy(dtype="float32") for name in fields}

    with ThreadPoolExecutor(max_workers=min(threads, 3)) as pool:
        parts = list(pool.map(station_fields, stations))
    return pd.DataFrame({name: x for part in parts for name, x in part.items()}, index=frame.index)


def prepare(lake, output):
    cache = output / "observations.joblib"
    if cache.exists():
        return load(cache)
    settings, graph = settings_from(Path("config/ifs_forecast.toml"))
    settings.update(start=START, validation_start=VALIDATION, test_start=TEST, end=END,
                    target="max", bootstrap_repeats=1200)
    settings["ifs"]["allow_hindcasts"] = False
    # The existing calibration helper uses only stage and lead here. Regimes are diagnostics.
    settings.pop("blend_start")
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, START, END, "max")
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    frame = observation_delay(frame, tuple(geo.station), settings)
    frame = data.add_labels(data.shared_features(frame, geo, edges), data.cli_labels(lake, "max"))
    split = data.split_days(frame, settings, START)
    frame = frame.loc[(split != "excluded") & frame.actual.notna()].copy().reset_index(drop=True)
    frame["split"] = data.split_days(frame, settings, START)
    frame = pd.concat([frame, supplemental_observations(lake, frame, geo.station, settings["threads"])], axis=1)
    hour = frame.clock_et.str.slice(0, 2).astype(int)
    frame["clock_sin"], frame["clock_cos"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12)
    frame["slot"] = frame.checkpoint
    running = frame.observed_extreme
    change = running.notna() & running.ne(running.groupby(frame.day).shift())
    last_changed = frame.observation_cutoff_utc.where(change).groupby(frame.day).ffill()
    frame["hours_since_running_max_changed"] = (frame.observation_cutoff_utc - last_changed) / HOUR
    if frame.duplicated(KEY).any() or frame.observation_cutoff_utc.gt(frame.issue_at).any():
        raise ValueError("Invalid causal observation clock")
    result = frame, geo, edges, settings, graph
    atomic(cache, lambda path: dump(result, path, compress=2))
    return result


class AIFSRuns:
    """Adapt the existing Single Runs run index to the arbitrary valid times used in this study."""

    source = "open_meteo_single_aifs"
    bias = "Publication is estimated from the existing configured AIFS lag."

    def __init__(self, lake, stations, first, last):
        available = partitions(lake, "open_meteo_single", "aifs", first - 2 * HOUR * 24, last)
        schema_fields = set().union(*(set(read_schema(path).names) for path in available))
        fields = tuple(field for field in NWP_FIELDS if field in schema_fields)
        self.schema = Schema(stations, ("aifs",), fields)
        settings = tomllib.loads(Path("config/conviction.toml").read_text())["data"]
        lags = settings["nwp_release_hours"]
        provider = SingleRuns(lake, self.schema, publication_lags=lags, max_age_hours=48)
        raw = read_rows(available, self.schema)
        self.runs = provider._index_runs(raw, "aifs")
        self.starts = np.asarray([run[0].value for run in self.runs])
        self.releases = np.asarray([run[1].value for run in self.runs])
        self.bases = np.asarray([
            "recorded" if group.available_at.notna().all() else "estimated"
            for _, group in raw.groupby("init_at", sort=True)
        ])
        if (len(self.bases) != len(self.runs) or np.any(np.diff(self.releases) < 0)
                or np.any(self.releases < self.starts)):
            raise ValueError("Invalid AIFS release sequence")
        self.max_age = 48 * HOUR

    def select(self, issues):
        issued = pd.DatetimeIndex(issues).as_unit("ns").asi8
        ids = np.searchsorted(self.releases, issued, side="right") - 1
        return np.where((ids >= 0) & (issued - self.starts[ids] < self.max_age.value), ids, -1)

    def values(self, selected, valid):
        out = np.full((*valid.shape, len(self.schema.stations), len(self.schema.fields)), np.nan, dtype="float32")
        for run_id in np.unique(selected[selected >= 0]):
            ids = np.flatnonzero(selected == run_id)
            _, _, clock, grid = self.runs[run_id]
            take = clock.get_indexer(pd.to_datetime(valid[ids].ravel(), utc=True)).reshape(valid[ids].shape)
            out[ids] = np.where(take[..., None, None] >= 0, grid[take], np.nan)
        return out


def provider_for(lake, cohort, frame, geo, settings):
    stations = tuple(geo.station)
    first, last = frame.issue_at.min(), frame.issue_at.max()
    if cohort == "AIFS":
        return AIFSRuns(lake, stations, first, last)
    schema = Schema(stations, ("ifs",), tuple(NWP_FIELDS))
    return IFSRuns.from_lake(lake, schema, settings["ifs"], first, last)


def mean_max(values):
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    mean = np.divide(np.nansum(values, axis=1), count, where=count > 0,
                     out=np.full(len(values), np.nan, dtype="float32"))
    maximum = np.where(valid, values, -np.inf).max(axis=1)
    return mean, np.where(count > 0, maximum, np.nan)


def weather_matrix(frame, geo, provider, output, cohort):
    cache = output / f"{cohort}_weather.joblib"
    if cache.exists():
        return load(cache)
    issued = pd.DatetimeIndex(frame.issue_at).as_unit("ns").asi8
    valid, relative, _, inside = clock_features(frame, 24)
    day_clock = pd.DatetimeIndex(frame.start_at).as_unit("ns").asi8[:, None] + HOUR.value * np.arange(24)
    selected = provider.select(frame.issue_at)
    have = selected >= 0
    latest = selected.clip(min=0)
    init = np.where(have, provider.starts[latest], NAT)
    released = np.where(have, provider.releases[latest], NAT)
    basis = np.where(have, provider.bases[latest], "missing")
    if np.any(have & ((released > issued) | (init > released))) or np.any(basis == "retrospective"):
        raise ValueError(f"Invalid {cohort} point-in-time model release")
    prior = latest - 1
    use_revision = have & (prior >= 0) & (provider.releases[prior] != NAT) & (provider.releases[prior] <= issued)
    prior = np.where(use_revision & (init - provider.starts[prior] <= 24 * HOUR.value), prior, -1)
    age = np.where(have, (issued - init.astype(float)) / HOUR.value, np.nan).astype("float32")
    cycle = pd.to_datetime(init, utc=True).hour.to_numpy(dtype="float32")
    meta = pd.DataFrame(dict(initialization=pd.to_datetime(init, utc=True), release=pd.to_datetime(released, utc=True),
                             release_basis=basis, run_age=age, cycle=cycle))
    fields = provider.schema.fields
    horizons = np.array([0, 3])
    point = provider.values(selected, issued[:, None] - HOUR.value * horizons)
    paths = provider.values(selected, valid)
    names, inventory = {}, []
    temp_index = fields.index(TEMP)
    daily_temp_all = provider.values(selected, day_clock)[..., temp_index] * 1.8 + 32
    _, partial_max = mean_max(daily_temp_all[..., 0])
    complete_max = np.where(np.isfinite(daily_temp_all[..., 0]).all(axis=1), partial_max, np.nan)
    remaining_temp = np.where(inside[..., None], paths[..., temp_index] * 1.8 + 32, np.nan)
    meta["partial_max_f"], meta["complete_max_f"] = partial_max, complete_max
    meta["first_lead"] = relative[:, 0] + age
    meta["forward_hours"] = np.isfinite(paths[:, :, 0, temp_index]).sum(axis=1)
    names["nwp|temperature|daily|KNYC|partial_max_f"] = partial_max
    names["nwp|temperature|daily|KNYC|complete_max_f"] = complete_max
    names["nwp|temperature|daily|KNYC|settlement_hours"] = np.isfinite(daily_temp_all[..., 0]).sum(axis=1)
    for j, field in enumerate(fields):
        variable = NWP_FIELDS[field]
        for s, station in enumerate(geo.station):
            forward = paths[..., s, j]
            at, earlier = point[:, :, s, j].T
            for split in ("train", "validation", "test"):
                ids = frame.split.eq(split).to_numpy()
                counts = np.isfinite(forward[ids]).sum(axis=1)
                inventory.append(dict(source=cohort, field=field, station=station, split=split,
                                      dates=frame.loc[ids & (np.isfinite(forward).any(axis=1) |
                                                            np.isfinite(at)), "day"].nunique(),
                                      current_pct=np.isfinite(at[ids]).mean(), forward_pct=(counts > 0).mean(),
                                      forward_hours=counts.mean()))
            if not np.isfinite(forward).any() and not np.isfinite(at).any():
                continue
            if field == "wind_direction_10m":
                components = (("sin", np.sin(np.deg2rad(at)), np.sin(np.deg2rad(earlier)),
                               np.sin(np.deg2rad(forward))),
                              ("cos", np.cos(np.deg2rad(at)), np.cos(np.deg2rad(earlier)),
                               np.cos(np.deg2rad(forward))))
            else:
                components = ((field, at, earlier, forward),)
            if field == TEMP:
                components = ((field, at * 1.8 + 32, earlier * 1.8 + 32, forward * 1.8 + 32),)
            for label, now, past, future in components:
                def put(kind, summary, values):
                    names[f"nwp|{variable}|{kind}|{station}|{label}_{summary}"] = values

                put("current", "now", now)
                if station == "KNYC":
                    if field == TEMP:
                        daily = daily_temp_all[..., 0]
                        for kind, values in (("daily", daily), ("remaining", remaining_temp[..., 0])):
                            for stat, value in zip(("mean", "max"), mean_max(values), strict=True):
                                put(kind, stat, value)
                    else:
                        daily = provider.values(selected, day_clock)[..., s, j]
                        if field == "wind_direction_10m":
                            daily = (np.sin if label == "sin" else np.cos)(np.deg2rad(daily))
                        for stat, value in zip(("mean", "max"), mean_max(daily), strict=True):
                            put("daily", stat, value)
                    rest = np.where(inside, future, np.nan)
                    for width in range(24):
                        put("remaining", f"h{width+1:02}", rest[:, width])
                        put("full", f"h{width+1:02}", future[:, width])
                    if field != TEMP:
                        for stat, value in zip(("mean", "max"), mean_max(rest), strict=True):
                            put("remaining", stat, value)
                    put("change", "3h_lookback", now - past)
                    put("change", "next_3h", future[:, 2] - now)
                    put("change", "next_6h", future[:, 5] - now)
                    previous = provider.values(prior, issued[:, None] + HOUR.value * np.array([0, 6, 12]))[..., s, j]
                    same_valid = np.column_stack([now, future[:, 5], future[:, 11]])
                    if field == TEMP:
                        previous = previous * 1.8 + 32
                    if field == "wind_direction_10m":
                        previous = (np.sin if label == "sin" else np.cos)(np.deg2rad(previous))
                    for k, h in enumerate((0, 6, 12)):
                        put("revision", f"h{h:02}", same_valid[:, k] - previous[:, k])
    for i, station in enumerate(geo.station[1:], 1):
        for kind, source in (("current", point[:, 0, :, temp_index] * 1.8 + 32),
                             ("daily", daily_temp_all), ("remaining", remaining_temp)):
            diff = source[..., i] - source[..., 0]
            if diff.ndim == 2:
                diff = mean_max(diff)[0]
            names[f"nwp|spatial|{kind}|{station}|temperature_gradient"] = diff
    result = (pd.DataFrame(names, dtype="float32"), pd.DataFrame(inventory), meta, paths)
    atomic(cache, lambda path: dump(result, path, compress=2))
    return result


def design_matrix(frame, geo, nwp, cohort):
    columns = {name: frame[name] for name in CORE}
    for station in geo.station:
        prefix = f"{station}__"
        for name in frame:
            if not name.startswith(prefix):
                continue
            field = name[len(prefix):]
            variable = observation_variable(field)
            if variable is None or field in ("wind_u", "wind_v"):
                continue
            if field == "wind_from_deg":
                angle = np.deg2rad(frame[name])
                for tag, values in (("sin", np.sin(angle)), ("cos", np.cos(angle))):
                    columns[f"obs|wind_dir|station|{station}|direction_{tag}"] = values
            else:
                columns[f"obs|{variable}|station|{station}|{field}"] = frame[name]
    for field in ("observed_extreme", "previous_cli", "network_coverage", "hours_since_running_max_changed"):
        columns[f"obs|temperature|station|KNYC|{field}"] = frame[field]
    for name in frame:
        if name.startswith("spatial__") and not name.endswith(("_wind_alignment", "_advection_min")):
            station, _, field = name.removeprefix("spatial__").partition("_")
            columns[f"obs|spatial|gradient|{station}|{field}"] = frame[name]
    matrix = pd.concat([pd.DataFrame(columns, index=frame.index, dtype="float32"), nwp], axis=1)
    records = []
    train_days = frame.loc[frame.split.eq("train"), "day"].nunique()
    for name in matrix.columns:
        source, variable, representation, station, field = (
            name.split("|") if "|" in name else ("common", "clock", "clock", "", name))
        row = dict(cohort=cohort, feature=name, source=source, variable=variable,
                   group=VARIABLE_GROUP.get(variable, "Temporal information"), representation=representation,
                   station=station, field=field)
        for split in ("train", "validation", "test"):
            found = frame.split.eq(split) & matrix[name].notna()
            row[f"{split}_dates"] = frame.loc[found, "day"].nunique()
            row[f"{split}_coverage"] = found.sum() / frame.split.eq(split).sum()
        # Exclude near-empty columns and constant fields using training support alone.
        training = matrix.loc[frame.split.eq("train"), name]
        row["eligible"] = (source == "common" or (row["train_dates"] >= max(10, .15 * train_days)
                                                 and training.nunique() >= 2))
        records.append(row)
    classification = pd.DataFrame(records)
    return matrix[classification.loc[classification.eligible, "feature"]], classification


def designs(classification):
    active = classification.loc[classification.eligible]
    obs, nwp = (frozenset(active.loc[active.source.eq(source), "variable"]) for source in ("obs", "nwp"))
    temperature = frozenset({"temperature"})
    empty = frozenset()
    out = {
        "A": Design(temperature, empty), "B": Design(empty, nwp & temperature),
        "C": Design(temperature, nwp & temperature), "D": Design(obs, nwp & temperature),
        "E": Design(temperature, nwp), "F": Design(obs, nwp), "G": Design(obs, empty), "H": Design(empty, nwp),
    }
    comparisons = []
    def compare(kind, label, ref, alt):
        comparisons.append((kind, label, ref, alt))

    for label, ref, alt in (
        ("NWP temperature on observed temperature", "A", "C"),
        ("Observed temperature on NWP temperature", "B", "C"),
        ("All non-temperature observations on temperature", "C", "D"),
        ("All non-temperature NWP on temperature", "C", "E"),
        ("All incremental variables", "C", "F"),
        ("Non-temperature NWP given full observations", "D", "F"),
        ("Non-temperature observations given full NWP", "E", "F"),
        ("NWP temperature on all observations", "G", "D"),
        ("All NWP given all observations", "G", "F"),
        ("All observations given all NWP", "H", "F"),
    ):
        compare("Baseline contrast", label, ref, alt)
    group_of = {group: frozenset(k for k, v in VARIABLE_GROUP.items() if v == group) for group in GROUPS}
    for group, variables in group_of.items():
        if not (variables & (obs | nwp)):
            continue
        if group != "Temperature":
            name = f"+ {group}"
            out[name] = Design(temperature | (obs & variables), (temperature | variables) & nwp)
            compare("Forward group", group, "C", name)
        name = f"- {group}"
        out[name] = Design(obs - variables, nwp - variables)
        compare("Backward group", group, name, "F")

    variable_controls = {}
    for variable in VARIABLE_GROUP:
        if variable not in obs | nwp:
            continue
        # A 2x2 local factorial holds all other temperature information fixed.
        neither = empty if variable == "temperature" else temperature
        names = {}
        for side, o, n in (("Neither", False, False), ("Obs only", True, False),
                           ("NWP only", False, True), ("Both", True, True)):
            name = f"{variable} / {side}"
            out[name] = Design((neither | ({variable} if o else empty)) & obs,
                               (neither | ({variable} if n else empty)) & nwp)
            names[side] = name
        variable_controls[variable] = names
        if variable in obs:
            compare("Observation only", variable, names["Neither"], names["Obs only"])
        if variable in nwp:
            compare("NWP only", variable, names["Neither"], names["NWP only"])
        if variable in obs & nwp:
            compare("Both sources", variable, names["Neither"], names["Both"])
            compare("Observation conditional on NWP", variable, names["NWP only"], names["Both"])
            compare("NWP conditional on observation", variable, names["Obs only"], names["Both"])
        out[f"Without {variable}"] = Design(obs - {variable}, nwp - {variable})
        compare("Backward variable", variable, f"Without {variable}", "F")

    for label, pair in {
        "Solar radiation + cloud": {"shortwave", "cloud"},
        "Temperature + moisture": {"dew_point", "humidity"},
        "Wind direction + spatial gradients": {"wind_dir", "spatial"},
        "Wind speed + atmospheric structure": {"wind_speed", "structure"},
        "Pressure tendency + wind direction": {"pressure", "wind_dir"},
    }.items():
        if not pair <= obs | nwp:
            continue
        name = f"Combo / {label}"
        out[name] = Design(temperature | (obs & pair), (temperature | pair) & nwp)
        compare("Combination", label, "C", name)
    # Pure pressure tendency control holds pressure level and other wind variables out.
    if "wind_dir" in obs and "pressure" in obs:
        out["Combo / pressure changes + direction only"] = out["Combo / Pressure tendency + wind direction"]
        compare("Combination", "Pressure changes + direction only", "C", "Combo / pressure changes + direction only")

    for label, path in (
        ("current", {"current"}), ("summary", {"current", "daily"}),
        ("remaining", {"current", "remaining"}), ("24h", {"current", "full"}),
        ("changes", {"current", "change"}), ("revisions", {"current", "revision"}),
    ):
        out[f"Trajectory / {label}"] = Design(obs, nwp, frozenset(path))
        if label != "current":
            compare("Trajectory", label, "Trajectory / current", f"Trajectory / {label}")
    for variable in sorted(nwp - {"spatial"}):
        for start, end in ((1, 3), (4, 6), (7, 12), (13, 18), (19, 24)):
            label = f"{variable} {start:02}–{end:02}h"
            out[f"Lead / {label}"] = Design(obs, nwp, frozenset({"current", "full"}))
            compare("Lead window", label, "Trajectory / current", f"Lead / {label}")
    for label in ("C", "F"):
        out[f"{label} / constant spread"] = out[label]
        out[f"{label} / learned spread"] = out[label]
        compare("Spread model", label, f"{label} / constant spread", f"{label} / learned spread")
    return out, comparisons, variable_controls


def features_for(name, design, matrix, meta):
    selected = list(CORE)
    for col in matrix:
        if col in CORE:
            continue
        source, variable, representation, station, field = col.split("|")
        if source == "obs" and variable in design.obs:
            if name == "Combo / pressure changes + direction only" and variable == "pressure" and "change" not in field:
                continue
            selected.append(col)
        if source != "nwp" or variable not in design.nwp or representation not in design.path:
            continue
        if name.startswith("Lead / ") and representation == "full":
            target, span = name.removeprefix("Lead / ").split()
            lo, hi = map(int, span[:-1].split("–"))
            if variable != target or not lo <= int(field[-2:]) <= hi:
                continue
        selected.append(col)
    x = matrix[selected].copy()
    if design.nwp:
        x = x.assign(nwp_run_age=meta.run_age, nwp_cycle=meta.cycle)
    return x


def tree_model(family, settings):
    params = dict(n_estimators=72, max_depth=4, max_bin=64, learning_rate=.075,
                  n_jobs=settings["threads"], random_state=settings["seed"])
    if family == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", verbosity=0, **params)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(verbosity=-1, num_leaves=16, min_child_samples=24, **params)


def training_anchor(x, fit, actual):
    nwp = "nwp|temperature|current|KNYC|temperature_2m_now"
    observed = ["obs|temperature|station|KNYC|observed_extreme", "obs|temperature|station|KNYC|temp_f"]
    keys = [nwp] if nwp in x else [name for name in observed if name in x]
    default = float(np.mean(actual[fit]))
    return keys, default


def anchor(x, key, default):
    values = np.full(len(x), default, dtype=x[key[0]].dtype if key else float)
    for name in reversed(key):
        field = x[name].to_numpy()
        values = np.where(np.isfinite(field), field, values)
    return values


def draws_to_mass(values, settings):
    lower, upper = settings["outcome_min"], settings["outcome_max"]
    bins = settlement_bins(values, lower, upper) - lower + 1
    mass = np.zeros((len(values), upper - lower + 3), dtype="float32")
    np.add.at(mass, (np.arange(len(values))[:, None], bins), 1.)
    mass /= values.shape[1]
    return mass


def fit_tree(frame, x, design, split, family, settings, *, spread):
    train, first_val, last_val, held = split
    actual = frame.actual.to_numpy(dtype="float32")
    keys, default = training_anchor(x, train, actual)
    start = perf_counter()
    model = tree_model(family, settings)
    base = anchor(x, keys, default)
    model.fit(x.loc[train], (actual - base)[train])
    all_point = model.predict(x) + base
    scale_model = None
    scale = np.ones(len(x), dtype="float32")
    if spread == "learned":
        scale_model = tree_model(family, settings)
        log_abs = np.log(np.maximum(abs(actual[first_val] - all_point[first_val]), .25))
        scale_model.fit(x.loc[first_val], log_abs)
        scale = np.exp(scale_model.predict(x)).clip(.25, 12)
    calibration_rows = first_val | last_val if spread == "pooled" else last_val
    standardized = frame.assign(actual=(actual - all_point) / scale)
    fitted = fit_residual_samples(standardized, calibration_rows, np.zeros(len(frame)), settings)
    saved = dict(model=model, scale_model=scale_model, fitted=fitted, keys=keys, default=default,
                 floor="temperature" in design.obs, features=list(x), family=family)
    train_seconds = perf_counter() - start
    start = perf_counter()
    mass = predict_tree(frame.loc[held].reset_index(drop=True), x.loc[held], saved, settings)
    cost = dict(train_seconds=train_seconds, batch_seconds=perf_counter() - start,
                features=x.shape[1], train_rows=int(train.sum()), calibration_rows=int(calibration_rows.sum()),
                parameters=np.nan)
    return mass, saved, cost


def predict_tree(frame, x, saved, settings, *, floor=None):
    point = saved["model"].predict(x) + anchor(x, saved["keys"], saved["default"])
    model = saved["scale_model"]
    scale = np.exp(model.predict(x)).clip(.25, 12) if model is not None else np.ones(len(x))
    no_floor = frame.assign(observed_extreme=np.nan, **{HIGH_COLUMNS[1]: np.nan})
    values = np.stack(list(apply_residual_samples(no_floor, np.zeros(len(x)), settings, saved["fitted"]).values()))
    values = point[:, None] + scale[:, None] * values
    if saved["floor"]:
        slack = settings["measurement_slack_f"]
        obs = floor_argument(frame, "max", slack) if floor is None else floor
        values = np.maximum(values, np.where(np.isfinite(obs), obs - slack, -np.inf)[:, None])
    return draws_to_mass(values, settings)


def experiment_splits(frame):
    split = frame.split
    validation = split.eq("validation")
    middle = sorted(frame.loc[validation, "day"].unique())[validation.groupby(frame.day).any().sum() // 2]
    last_val = validation & frame.day.ge(middle)
    validation_issue = frame.loc[last_val, "issue_at"].min()
    first_val = validation & frame.day.lt(middle) & frame.label_at.lt(validation_issue)
    return tuple(x.to_numpy() for x in (split.eq("train"), first_val, last_val, split.eq("test")))


def save_table(output, name, table):
    atomic(output / f"{name}.parquet", lambda path: table.to_parquet(path, index=False))


def fit_trees(frame, matrix, meta, specs, cohort, output, settings):
    cache = output / f"{cohort}_trees.joblib"
    if cache.exists():
        return load(cache)
    unique, fitted, cost, identity = {}, {}, [], []
    split = experiment_splits(frame)
    for name, design in specs.items():
        x = features_for(name, design, matrix, meta)
        families = ("XGBoost", "LightGBM") if name in tuple("ABCDEFGH") or name.startswith(
            ("+ ", "- ", "Combo / ", "C / ", "F / ")) else ("XGBoost",)
        spread = name.split(" / ")[-1].split()[0] if name.endswith(" spread") else "pooled"
        for family in families:
            key = family, tuple(x.columns), "temperature" in design.obs, spread
            if key not in unique:
                mass, checkpoint, timing = fit_tree(frame, x, design, split, family, settings, spread=spread)
                unique[key] = name
                fitted[family, name] = (mass, checkpoint)
                cost.append(dict(cohort=cohort, model=family, design=name, **timing))
                LOG.info("%s %s %s (%.1fs)", cohort, family, name, timing["train_seconds"])
            first = unique[key]
            if first != name:
                fitted[family, name] = fitted[family, first]
            identity.append(dict(cohort=cohort, model=family, design=name, fitted_as=first,
                                 features=x.shape[1], obs=", ".join(sorted(design.obs)),
                                 nwp=", ".join(sorted(design.nwp))))
    result = fitted, pd.DataFrame(cost), pd.DataFrame(identity)
    atomic(cache, lambda path: dump(result, path, compress=2))
    return result


def score(frame, mass, settings):
    result = full_gnn_report.score(frame[[*KEY, "actual", "slot", "stage"]].reset_index(drop=True), mass, settings)
    grid = full_gnn_report.support(settings)
    cdf = mass.cumsum(axis=1).clip(0, 1)
    row = np.arange(len(frame))
    actual = result.actual.to_numpy(dtype=int)
    i = (actual - grid[0]).clip(0, len(grid) - 1)
    result["nll"] = -np.log(np.maximum(mass[row, i], 1e-6))
    result["mean_absolute_error"] = abs(result.mean_error)
    for probability in (.05, .10, .25, .50, .75, .90, .95):
        key = f"{probability:.2f}"
        q = grid[(cdf < probability).sum(axis=1).clip(max=len(grid) - 1)]
        result[f"hit_{key}"] = actual <= q
        result[f"strict_hit_{key}"] = actual < q
    baseline = mass @ grid
    std = result["std"].to_numpy()
    result["skewness"] = (mass * (grid - baseline[:, None])**3).sum(axis=1) / np.maximum(std, .5)**3
    for label, threshold in (("cold", 32), ("hot", 90)):
        p = cdf[:, threshold - grid[0]] if label == "cold" else 1 - cdf[:, threshold - grid[0] - 1]
        hit = actual <= threshold if label == "cold" else actual >= threshold
        result[f"{label}_tail_brier"] = (p - hit)**2
        result[f"{label}_tail_event"] = hit
    return result


def leaderboard(frame):
    columns = [name for name in frame.select_dtypes(include=[np.number, bool]) if name != "actual"]
    keyed = ["cohort", "model", "design"]
    daily = frame.groupby([*keyed, "day"], sort=False)[columns].mean()
    out = daily.groupby(keyed, sort=False).mean()
    out["dates"] = daily.groupby(keyed, sort=False).size()
    out["issues"] = frame.groupby(keyed, sort=False).size()
    out["rmse"] = np.sqrt(out.pop("square_error"))
    return out.rename(columns={"mean_error": "bias", "mean_absolute_error": "mae_mean",
                               "absolute_error": "mae_median"}).reset_index()


def delta_record(rows, days, draws, metric="crps"):
    daily = rows.groupby("day")[metric].mean()
    low, high = interval(daily, days, draws)
    value = daily.mean()
    return dict(gain=value, low=low, high=high, dates=len(daily), issues=len(rows),
                significant=bool(low > 0 or high < 0), practical=bool(abs(value) >= PRACTICAL))


def season(frame):
    return pd.to_datetime(frame.day).dt.month.map(
        {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
         6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})


def regimes(frame, nwp, meta):
    cloud, wind, direction = (frame[name] for name in ("KNYC__cloud", "KNYC__wind_kt", "KNYC__wind_from_deg"))
    warming = frame.KNYC__temp_change_180
    pressure = frame.KNYC__pressure_change_180
    dew_c = (frame.KNYC__dewpoint_f - 32) / 1.8
    coastal = frame[["KLGA__temp_f", "KFRG__temp_f", "KISP__temp_f"]].mean(axis=1)
    inland = frame[["KCDW__temp_f", "KSMQ__temp_f"]].mean(axis=1)
    eligible = frame.local_day_offset.eq(0)
    marine = direction.between(60, 170) & wind.ge(5)
    dawn = direction.where(frame.local_day_offset.eq(0) & frame.clock_et.eq("06:00"))
    dawn = dawn.groupby(frame.day).ffill()
    precip = frame.KNYC__precip_1h_in
    weather = {
        "Clear observed": cloud.le(.25), "Overcast observed": cloud.ge(.75),
        "Precipitation reported": precip.gt(.01), "Dry latest report": precip.notna() & precip.le(.01),
        "Strong wind (≥14 kt)": wind.ge(14), "Weak wind (≤5 kt)": wind.le(5),
        "Onshore (60–170°)": marine, "Offshore (240–330°)": direction.between(240, 330) & wind.ge(5),
        "Sea breeze proxy": eligible & frame.clock_et.between("11:00", "19:00") & marine &
                            dawn.notna() & ~dawn.between(60, 170) & coastal.sub(inland).lt(-3),
        "High RH (≥75%)": frame.KNYC__rh_pct.ge(75), "Low RH (≤45%)": frame.KNYC__rh_pct.le(45),
        "Moist air (dew point ≥16°C)": dew_c.ge(16), "Dry air (dew point ≤5°C)": dew_c.le(5),
        "Rapid warming (≥6°F/3h)": warming.ge(6), "Slow warming (0–2°F/3h)": warming.between(0, 2),
        "Frontal passage proxy": (warming.le(-8) & pressure.ge(2)) | (warming.ge(8) & pressure.le(-2)),
    }
    solar_name = "nwp|shortwave|daily|KNYC|shortwave_radiation_mean"
    if solar_name in nwp and nwp[solar_name].notna().any():
        radiation = nwp[solar_name]
        low, high = radiation.loc[frame.split.eq("train")].quantile([.33, .67])
        weather.update({"Low forecast shortwave": radiation.le(low), "High forecast shortwave": radiation.ge(high)})
    for name in ("DJF", "MAM", "JJA", "SON"):
        weather[f"Season {name}"] = season(frame).eq(name)
    # Use the same selected run; the realized error needs the settlement outcome.
    forecast = meta.partial_max_f.where(meta.complete_max_f.notna())
    error = abs(forecast - frame.actual)
    weather["Large complete-day NWP error (retrospective)"] = error.ge(6)
    weather["Small complete-day NWP error (retrospective)"] = error.le(2)
    # IFS has no full settlement-day run in this cohort. A separate archive-coverage proxy is diagnostic.
    partial_error = abs(meta.partial_max_f - frame.actual)
    weather["Large partial-day NWP error (retrospective)"] = partial_error.ge(6)
    weather["Small partial-day NWP error (retrospective)"] = partial_error.le(2)
    dates = frame.drop_duplicates("day").set_index("day")
    arrays = {key: pd.DataFrame(np.stack(dates[f"retro_{key}"]), index=dates.index)
              for key in ("cloud", "precip_1h_in", "precip_1min_in", "temp_f", "pressure_hpa", "wind_from_deg")}
    daylight = arrays["cloud"].iloc[:, 8:18]
    temp_change = arrays["temp_f"].diff(3, axis=1)
    pressure_change = arrays["pressure_hpa"].diff(3, axis=1)
    flow = arrays["wind_from_deg"]

    def onshore(block):
        return ((block.ge(60) & block.le(170)).sum(axis=1) /
                block.count(axis=1).replace(0, np.nan))

    retrospective = {
        "Clear day": daylight.count(axis=1).ge(5) & daylight.mean(axis=1).le(.25),
        "Overcast day": daylight.count(axis=1).ge(5) & daylight.mean(axis=1).ge(.75),
        "Precipitation day": arrays["precip_1h_in"].max(axis=1).gt(.02) |
                             arrays["precip_1min_in"].max(axis=1).gt(.01),
        "Frontal passage day": ((temp_change.le(-8) & pressure_change.ge(2)) |
                                (temp_change.ge(8) & pressure_change.le(-2))).any(axis=1),
        "Sea-breeze proxy day": onshore(flow.iloc[:, 6:12]).lt(.35) & onshore(flow.iloc[:, 12:19]).ge(.5) &
                                temp_change.iloc[:, 12:19].min(axis=1).le(-2),
    }
    weather.update({f"{label} (retrospective)": frame.day.map(mask).fillna(False)
                    for label, mask in retrospective.items()})
    temperature = arrays["temp_f"].to_numpy()
    peak_hour = pd.Series(np.where(np.isfinite(temperature), temperature, -np.inf).argmax(axis=1),
                          index=dates.index).where(np.isfinite(temperature).any(axis=1))
    peak = frame.start_at + pd.to_timedelta(frame.day.map(peak_hour), unit="h")
    distance = (frame.issue_at - peak) / HOUR
    weather["Over 2h before observed peak (retrospective)"] = distance.lt(-2)
    weather["Within 2h of observed peak (retrospective)"] = distance.between(-2, 2)
    weather["Over 2h after observed peak (retrospective)"] = distance.gt(2)
    return pd.DataFrame(weather, index=frame.index)


def compare_results(score_map, comparisons, test, membership, settings, cohort):
    records = []
    days = pd.Index(sorted(test.day.unique()))
    draws = block_indices(days, settings)
    for model, items in score_map.items():
        for kind, label, ref, alt in comparisons:
            if ref not in items or alt not in items:
                continue
            a, b = items[ref], items[alt]
            if not a[KEY].equals(b[KEY]):
                raise ValueError(f"Forecast keys differ for {model} {ref} / {alt}")
            vals = a[KEY + ["slot"]].assign(crps=a.crps - b.crps, mae=a.absolute_error - b.absolute_error)
            common = dict(cohort=cohort, model=model, contrast=kind, variable=label, reference=ref, candidate=alt)
            records.append(common | dict(view="Overall", window="All", **delta_record(vals, days, draws),
                                         mae_gain=vals.groupby("day").mae.mean().mean()))
            if kind in ("Baseline contrast", "Forward group", "Backward group", "NWP only", "Observation only",
                        "Observation conditional on NWP", "NWP conditional on observation"):
                for slot, block in vals.groupby("slot", sort=False):
                    records.append(common | dict(view="Issuance", window=slot, **delta_record(block, days, draws)))
            if kind in ("Baseline contrast", "Forward group", "Backward group", "Backward variable", "Both sources",
                        "NWP only", "Observation only", "Spread model"):
                for regime in membership:
                    block = vals.loc[membership[regime].to_numpy()]
                    if block.day.nunique() >= 8:
                        records.append(common | dict(view="Regime", window=regime, **delta_record(block, days, draws)))
    return pd.DataFrame(records)


def permutation_donors(frame, x, labels, rng, train_x=None):
    """Permute whole feature blocks within issuance, optionally within analog neighborhoods."""
    out = np.arange(len(frame))
    for ids in frame.groupby("slot", sort=False).indices.values():
        if len(ids) < 3:
            continue
        if train_x is None:
            shifted = rng.permutation(ids)
            out[shifted] = np.roll(shifted, 1)
            continue
        med = train_x[labels].median()
        spread = train_x[labels].std().replace(0, 1).fillna(1)
        state = ((x.iloc[ids][labels] - med) / spread).clip(-6, 6)
        values = np.concatenate([state.fillna(0).to_numpy(), state.isna().to_numpy() * .75], axis=1)
        distance = np.square(values[:, None] - values).sum(axis=2)
        same_date = frame.day.iloc[ids].to_numpy()
        distance[same_date[:, None] == same_date] = np.inf
        k = min(5, len(ids) - 1)
        nearby = np.argsort(distance, axis=1, kind="stable")[:, :k]
        out[ids] = ids[nearby[np.arange(len(ids)), rng.integers(0, k, len(ids))]]
    return out


def tree_diagnostics(frame, matrix, meta, trees, specs, settings, cohort, output):
    cache = output / f"{cohort}_tree_diagnostics.joblib"
    if cache.exists():
        return load(cache)
    import xgboost as xgb

    selected = frame.split.eq("test")
    test = frame.loc[selected].reset_index(drop=True)
    x = features_for("F", specs["F"], matrix, meta)
    _, checkpoint = trees["XGBoost", "F"]
    clean_mass = trees["XGBoost", "F"][0]
    x_train = x.loc[frame.split.eq("train")]
    x_test = x.loc[selected].reset_index(drop=True)
    clean_crps = score(test, clean_mass, settings).crps
    groups = pd.Series({name: VARIABLE_GROUP.get(name.split("|")[1], "Temporal information")
                        if "|" in name else "Temporal information" for name in x})
    days = pd.Index(sorted(test.day.unique()))
    draw = block_indices(days, settings)
    permutation, importance, interactions = [], [], []
    rng = np.random.default_rng(settings["seed"])
    for group in GROUPS:
        columns = groups.index[groups.eq(group)].tolist()
        if not columns:
            continue
        # Use the most correlated retained features (train only) plus a common clock
        # stratum. Exclude masks or members of the group being perturbed.
        train_values = x_train.astype("float32")
        anchor_names = [name for name in columns
                        if ("|KNYC|" in name and any(tag in name for tag in ("_now", "__", "_f", "_pct", "cloud")))
                        or "gradient" in name]
        signal_cols = (anchor_names or columns)[::max(1, len(anchor_names or columns) // 6)][:8]
        signal = train_values[signal_cols]
        retained = groups.index[groups.ne(group) & groups.ne("Temporal information")]
        strengths = pd.concat([train_values[retained].corrwith(signal[name]).abs() for name in signal],
                              axis=1).max(axis=1)
        keep = strengths.dropna().nlargest(6).index.to_list()
        for method in ("Grouped permutation", "Conditional analog permutation"):
            effect = np.zeros(len(test))
            for _ in range(5):
                donor = permutation_donors(test, x_test, keep, rng,
                                           x_train if method.startswith("Conditional") else None)
                changed = x_test.copy()
                changed.loc[:, columns] = x_test.iloc[donor][columns].to_numpy()
                floor = (floor_argument(test.iloc[donor], "max", settings["measurement_slack_f"])
                         if group == "Temperature" else None)
                mass = predict_tree(test, changed, checkpoint, settings, floor=floor)
                effect += (score(test, mass, settings).crps - clean_crps) / 5
            permutation.append(dict(cohort=cohort, method=method, variable=group,
                                    **delta_record(test.assign(crps=effect), days, draw)))

    # Native TreeSHAP is exact for the fitted correction head, including pair interactions.
    # The residual anchor and the empirical spread/floor are outside this tree.
    booster = checkpoint["model"].get_booster()
    ids = np.linspace(0, len(test) - 1, 96, dtype=int)
    dmat = xgb.DMatrix(x_test.iloc[ids])
    shap = booster.predict(dmat, pred_contribs=True)[:, :-1]
    for name, contribution in zip(x, shap.T, strict=True):
        importance.append(dict(cohort=cohort, feature=name, group=groups[name],
                               mean_abs_shap=np.abs(contribution).mean(), mean_shap=contribution.mean()))
    examples = []
    for i, ix in enumerate(ids[::5]):
        idx = i * 5
        for j in np.argsort(abs(shap[idx]))[-6:][::-1]:
            examples.append(dict(cohort=cohort, day=test.day.iloc[ix], slot=test.slot.iloc[ix],
                                 feature=x.columns[j], feature_value=x_test.iloc[ix, j],
                                 shap=shap[idx, j], actual=test.actual.iloc[ix]))
    interaction_ids = ids[::4]
    group_names = groups.unique()
    membership = np.column_stack([groups.eq(group) for group in group_names]).astype("float32")
    effect = []
    for ix in np.array_split(interaction_ids, 8):
        block = booster.predict(xgb.DMatrix(x_test.iloc[ix]), pred_interactions=True)[:, :-1, :-1]
        # Remove each feature's additive term before aggregating interaction strength.
        k = np.arange(block.shape[-1])
        block[:, k, k] = 0
        effect.append(membership.T @ block @ membership)
    actual_interactions = np.concatenate(effect)
    for i, a in enumerate(group_names):
        for j in range(i, len(group_names)):
            b = group_names[j]
            strength = np.abs(actual_interactions[:, i, j]).mean() * (1 if i == j else 2)
            interactions.append(dict(cohort=cohort, left=a, right=b, mean_abs_interaction=strength,
                                     issues=len(actual_interactions)))
    result = tuple(pd.DataFrame(part) for part in (permutation, importance, interactions, examples))
    atomic(cache, lambda path: dump(result, path, compress=2))
    return result


def matched_clock_blends(test, trees, graph_predictions):
    from .clock_blend import SmoothClockBlend, pool_pair

    slot = (24 * test.local_day_offset + test.clock_et.str.slice(0, 2).astype(int)).to_numpy()
    weights = SmoothClockBlend().gnn_weight(slot)
    result = {}
    for name in "ABCDEFGH":
        result["Crazy 8 refit", name] = pool_pair(
            trees["XGBoost", name][0], graph_predictions["Static GNN", name], weights)
    return result


def regime_blend(frame, matrix, meta, specs, trees, graph_validation, test_mass, settings):
    """Select a bounded C/F mixture for broad conditions on validation only."""
    from .clock_blend import SmoothClockBlend, pool_pair

    _, early, last, held = experiment_splits(frame)
    val = frame.loc[last].reset_index(drop=True)
    test = frame.loc[held].reset_index(drop=True)
    fit_baseline = {}
    for name in ("C", "F"):
        # For the gate, validate the tree using only the earlier residual calibration segment.
        trial = trees["XGBoost", name][1]
        x = features_for(name, specs[name], matrix, meta)
        point = trial["model"].predict(x) + anchor(x, trial["keys"], trial["default"])
        standardized = frame.assign(actual=frame.actual - point)
        calibration = fit_residual_samples(standardized, early, np.zeros(len(frame)), settings)
        recalibrated = trial | {"fitted": calibration}
        tree_mass = predict_tree(val, x.loc[last], recalibrated, settings)
        weights = SmoothClockBlend().gnn_weight(24 * val.local_day_offset + val.clock_et.str.slice(0, 2).astype(int))
        fit_baseline[name] = pool_pair(tree_mass, graph_validation[name], weights)
    grid = full_gnn_report.support(settings)
    choices = (0., .5, 1.)
    baseline = {w: score(val, pool_pair(fit_baseline["C"], fit_baseline["F"], np.full(len(val), w)), settings).crps
                for w in choices}
    def categories(rows):
        cloud = rows.KNYC__cloud
        wind = rows.KNYC__wind_kt
        return np.select([cloud.ge(.75), cloud.le(.25), wind.ge(14)], ["Cloudy", "Clear", "Windy"], default="Other")
    groups = categories(val)
    weights_by = {}
    table = []
    for regime in np.unique(groups):
        mask = groups == regime
        days = val.loc[mask, "day"].nunique()
        if days >= 12:
            losses = {w: loss[mask].groupby(val.loc[mask, "day"]).mean().mean() + .025 * abs(w - .5)
                      for w, loss in baseline.items()}
            weight = min(choices, key=losses.get)
        else:
            weight = .5
        weights_by[regime] = weight
        table.append(dict(regime=regime, validation_dates=days, full_weight=weight))
    # Preserve the exact predictor vintages used for gate selection on the test forecast.
    test_components = {}
    test_weights = SmoothClockBlend().gnn_weight(24 * test.local_day_offset + test.clock_et.str.slice(0, 2).astype(int))
    for name in ("C", "F"):
        trial = trees["XGBoost", name][1]
        x = features_for(name, specs[name], matrix, meta)
        point = trial["model"].predict(x) + anchor(x, trial["keys"], trial["default"])
        calibration = fit_residual_samples(frame.assign(actual=frame.actual - point), early, np.zeros(len(frame)), settings)
        tree = predict_tree(test, x.loc[held], trial | {"fitted": calibration}, settings)
        test_components[name] = pool_pair(tree, test_mass["Static GNN", name], test_weights)
    use = np.array([weights_by.get(regime, .5) for regime in categories(test)])
    return {
        "Gate temperature only": test_components["C"], "Gate full": test_components["F"],
        "Gate 50/50": pool_pair(test_components["C"], test_components["F"], np.full(len(test), .5)),
        "Regime gate": pool_pair(test_components["C"], test_components["F"], use),
    }, pd.DataFrame(table)


def market_mapping(lake):
    directory = lake / "forecast/kalshi_market_evaluation"
    market = pd.read_parquet(directory / "market_distributions.parquet")
    contracts = pd.read_parquet(directory / "hourly_contract_prices.parquet",
                                columns=["event_ticker", "high", "midpoint_f", "ticker", "winning"])
    contracts = contracts.loc[contracts.event_ticker.isin(market.event_ticker)].drop_duplicates(
        ["event_ticker", "ticker"]).sort_values(["event_ticker", "high"])
    mappings = {}
    for event, rows in contracts.groupby("event_ticker"):
        win = np.flatnonzero(rows.winning.fillna(False))
        if len(win) == 1:
            mappings[event] = (rows.high.to_numpy(), rows.midpoint_f.to_numpy(), rows.ticker.to_numpy(), int(win[0]))
    return market.loc[market.event_ticker.isin(mappings) & market.complete].copy(), mappings


def bucket_losses(rows, mass, grid, mappings):
    from .market_evaluation import _score_batch

    counted = rows.event_ticker.map({key: len(value[0]) for key, value in mappings.items()})
    values = rows.assign(mass=list(mass), support=[grid] * len(rows))
    return pd.concat([_score_batch(values.loc[ids], mappings)
                      for ids in counted.groupby(counted).groups.values()]).reindex(rows.index)


def market_scores(lake, frame, predictions, settings, cohort, membership):
    from .market_evaluation import contract_scores

    market, mappings = market_mapping(lake)
    strict = frame[KEY + ["actual", "slot"]].reset_index(drop=True).reset_index(names="row")
    matched = strict.merge(market[[*KEY, "event_ticker", "actual", "brier", "crps", "p", "market_age"]],
                           on=KEY, how="inner", suffixes=("", "_market"), validate="one_to_one")
    matched = matched.loc[matched.actual.eq(matched.actual_market)].copy().reset_index(drop=True)
    archive = pd.read_parquet(lake / "forecast/crazy8_pmf/scores.parquet")
    archive = archive.loc[archive.model.eq("Crazy 8"), [*KEY, "p", "actual", "event_ticker"]]
    archived = matched.merge(archive, on=[*KEY, "event_ticker", "actual"], suffixes=("", "_archive"),
                             validate="one_to_one")
    grid = full_gnn_report.support(settings)
    records, buckets, coverage, added = [], [], [], []
    views = [("Exact common fundamental + market", matched), ("Plus archived Crazy 8", archived)]
    for view, rows in views:
        if rows.empty:
            continue
        rows = rows.copy().reset_index(drop=True)
        offsets = rows.row.to_numpy()
        candidates = {"Kalshi": rows.p.to_list()}
        for name, mass in predictions.items():
            candidates[name] = bucket_losses(rows, mass[offsets], grid, mappings).p.to_list()
        if "p_archive" in rows:
            candidates["Crazy 8 archived"] = rows.p_archive.to_list()
        scores = {}
        days = pd.Index(sorted(rows.day.unique()))
        boot = block_indices(days, settings)
        for name, probability in candidates.items():
            crps, brier = [], []
            for i, (p, event, actual) in enumerate(zip(probability, rows.event_ticker, rows.actual, strict=True)):
                _, centers, tickers, winner = mappings[event]
                value, _, bs, _, _, _, individual = contract_scores(np.asarray(p), centers, winner, actual)
                crps.append(value)
                brier.append(bs)
                if view == views[0][0]:
                    buckets.extend(dict(cohort=cohort, model=name, day=rows.day.iat[i],
                                        issue_at=rows.issue_at.iat[i], slot=rows.slot.iat[i],
                                        bucket=j + 1, market_ticker=ticker, probability=p[j],
                                        event=j == winner, brier=individual[j])
                                   for j, ticker in enumerate(tickers))
            table = rows[KEY + ["slot"]].assign(crps=crps, brier=brier,
                                              crps_gain=rows.crps.to_numpy() - crps,
                                              brier_gain=rows.brier.to_numpy() - brier)
            scores[name] = table
            for window, subsets in (
                ("Overall", [("All", table)]),
                ("Issuance", table.groupby("slot", sort=False)),
                ("Regime", [(r, table.loc[membership[r].iloc[offsets].to_numpy()]) for r in membership]),
            ):
                for label, sub in subsets:
                    if sub.day.nunique() < 8:
                        continue
                    delta = delta_record(sub.rename(columns={"crps": "score", "crps_gain": "crps"}), days, boot)
                    bdelta = delta_record(sub, days, boot, "brier_gain")
                    mean = sub.groupby("day")[["crps", "brier"]].mean().mean()
                    records.append(dict(cohort=cohort, model=name, sample=view, view=window, window=label,
                                        crps=mean.crps, brier=mean.brier, brier_gain=bdelta["gain"],
                                        brier_low=bdelta["low"], brier_high=bdelta["high"], **delta))
        for name in scores:
            if not name.endswith(" F"):
                continue
            short_name = name.removesuffix(" F")
            reduced = scores[f"{short_name} C"]
            full = scores[name]
            paired = rows[KEY].assign(crps=reduced.crps - full.crps, brier=reduced.brier - full.brier)
            crps = delta_record(paired, days, boot)
            brier = delta_record(paired, days, boot, "brier")
            added.append(dict(cohort=cohort, model=short_name, sample=view, **crps,
                              brier_gain=brier["gain"], brier_low=brier["low"], brier_high=brier["high"]))
        coverage.append(dict(cohort=cohort, sample=view, scheduled=len(frame), paired=len(rows),
                             dates=rows.day.nunique(), first=rows.day.min(), last=rows.day.max()))
    return tuple(pd.DataFrame(part) for part in (records, buckets, coverage, added))


def compact_selection(frame, matrix, meta, trees, specs, settings, cohort):
    _, early, late, held = experiment_splits(frame)
    test, val = frame.loc[held].reset_index(drop=True), frame.loc[late].reset_index(drop=True)
    candidates = [*"ABCDEFGH"] + [name for name in specs if name.startswith(("+ ", "- ", "Combo / "))]
    results = []
    for name in candidates:
        saved = trees["XGBoost", name][1]
        x = features_for(name, specs[name], matrix, meta)
        point = saved["model"].predict(x) + anchor(x, saved["keys"], saved["default"])
        calibration = fit_residual_samples(frame.assign(actual=frame.actual - point), early, np.zeros(len(frame)), settings)
        p = predict_tree(val, x.loc[late], saved | {"fitted": calibration}, settings)
        value = score(val, p, settings).groupby("day").crps.mean().mean()
        results.append(dict(cohort=cohort, design=name, features=x.shape[1], validation_crps=value))
    result = pd.DataFrame(results).sort_values(["features", "validation_crps"], kind="stable").reset_index(drop=True)
    threshold = float(result.loc[result.design.eq("F"), "validation_crps"].iloc[0] + PRACTICAL)
    result["within_margin_validation"] = result.validation_crps.le(threshold)
    choice = result.loc[result.within_margin_validation, "design"].iat[0]
    days = pd.Index(sorted(test.day.unique()))
    boot = block_indices(days, settings)
    full = score(test, trees["XGBoost", "F"][0], settings).crps
    picked = score(test, trees["XGBoost", choice][0], settings).crps
    summary = delta_record(test.assign(crps=full - picked), days, boot)
    result["selected"] = result.design.eq(choice)
    result.loc[result.selected, "test_gain_vs_full"] = summary["gain"]
    result.loc[result.selected, "test_low"] = summary["low"]
    result.loc[result.selected, "test_high"] = summary["high"]
    result.loc[result.selected, "test_within_margin"] = float(summary["low"] >= -PRACTICAL)
    return result


def factorial_interaction(frame, scores, specs, settings, cohort, controls):
    days = pd.Index(sorted(frame.day.unique()))
    boot = block_indices(days, settings)
    records = []
    xgb = scores["XGBoost"]
    for variable, names in controls.items():
        if specs[names["Obs only"]] == specs[names["Neither"]] or specs[names["NWP only"]] == specs[names["Neither"]]:
            continue
        loss = {side: xgb[name].crps for side, name in names.items()}
        interaction = loss["Obs only"] + loss["NWP only"] - loss["Neither"] - loss["Both"]
        records.append(dict(cohort=cohort, variable=variable,
                            **delta_record(frame.assign(crps=interaction), days, boot)))
    return pd.DataFrame(records)


def architecture_interactions(frame, scores, settings, cohort):
    days = pd.Index(sorted(frame.day.unique()))
    boot = block_indices(days, settings)
    trees = scores["XGBoost"]
    records = []
    for family, predictions in scores.items():
        if family == "XGBoost":
            continue
        for reduced, expanded in (("C", "F"), ("C", "D"), ("C", "E")):
            gain = predictions[reduced].crps - predictions[expanded].crps
            xgb_gain = trees[reduced].crps - trees[expanded].crps
            records.append(dict(cohort=cohort, model=family, candidate=expanded,
                                **delta_record(frame.assign(crps=gain - xgb_gain), days, boot)))
    return pd.DataFrame(records)


def summarize_variables(contrasts):
    names = dict(temperature="Temperature", dew_point="Dew point", humidity="Relative humidity",
                 shortwave="Solar radiation", cloud="Cloud cover", wind_speed="Wind speed",
                 wind_dir="Wind direction", pressure="Pressure", gust="Wind gusts",
                 precip="Precipitation", spatial="Spatial gradients", structure="Atmospheric structure")
    rows = []
    operational = contrasts.loc[contrasts.model.eq("XGBoost") & contrasts.cohort.eq("AIFS")]
    ifs = contrasts.loc[contrasts.model.eq("XGBoost") & contrasts.cohort.eq("IFS") &
                        contrasts.view.eq("Overall") & contrasts.contrast.eq("Backward variable")]

    def estimate(rows_):
        if rows_.empty:
            return "Unavailable"
        row = rows_.iloc[0]
        return f"{row.gain:+.3f} [{row.low:+.3f}, {row.high:+.3f}]"

    for key, label in names.items():
        data = operational.loc[operational.variable.eq(key)]
        overall = data.loc[data.view.eq("Overall")]
        unique = overall.loc[overall.contrast.eq("Backward variable")]
        o = overall.loc[overall.contrast.eq("Observation only")]
        n = overall.loc[overall.contrast.eq("NWP only")]
        if unique.empty:
            recommendation = "Acquire a matched sample before judging utility"
        else:
            item = unique.iloc[0]
            if key == "temperature":
                recommendation = "Retain temperature and the running-high constraint when available"
            elif item.low >= PRACTICAL:
                recommendation = "Retain in the full configuration"
            elif ifs.loc[ifs.variable.eq(key), "low"].ge(PRACTICAL).any():
                recommendation = "Retain in the IFS observation refit and validate before transfer to AIFS"
            elif item.high < -PRACTICAL:
                recommendation = "Validate a model without this group on a second season"
            else:
                recommendation = "Defer adoption pending replication"
        regimes_ = data.loc[data.view.eq("Regime") & data.contrast.eq("Backward variable") &
                            data.dates.ge(20) & data.gain.gt(0)].nlargest(1, "gain")
        hours = data.loc[data.view.eq("Issuance") & data.contrast.isin(["Observation only", "NWP only"]) &
                         data.dates.ge(20) & data.gain.gt(0)]
        hours = hours.loc[hours.contrast.eq("NWP only")] if key == "temperature" else hours
        hours = hours.nlargest(2, "gain")
        source = overall.loc[overall.contrast.eq("Both sources")]
        if source.empty:
            source = o if n.empty else n
        rows.append({
            "Variable": label, "Observation utility": estimate(o), "NWP utility": estimate(n),
            "Unique information": estimate(unique),
            "Most useful regime": (f"{regimes_.window.iat[0]} ({regimes_.gain.iat[0]:+.3f})"
                                   if len(regimes_) else "Unresolved"),
            "Most useful hours": ", ".join(f"{w} ({c}, {g:+.3f})"
                                           for w, c, g in zip(hours.window, hours.contrast, hours.gain, strict=True))
                                 or "Unresolved",
            "CRPS improvement": estimate(source), "Recommendation": recommendation,
        })
    return pd.DataFrame(rows)


def source_screen(lake):
    from ..ifs_archive import archive_paths
    record = []
    dates = pd.date_range(START, END, inclusive="left", tz="UTC")
    periods = {"train": dates[dates < VALIDATION], "validation": dates[(dates >= VALIDATION) & (dates < TEST)],
               "test": dates[dates >= TEST]}
    for source in ("open_meteo_single", "noaa_hrrr_zarr", "noaa_hrrr_grib", "noaa_gefs_grib"):
        for base in sorted((lake / f"normalized/nwp/source={source}").glob("model=*")):
            parts = []
            for path in sorted(base.glob("month=*/rows.parquet")):
                if not {"station", "init_at"} <= set(read_schema(path).names):
                    continue
                part = pd.read_parquet(path, columns=["station", "init_at"])
                parts.append(part.loc[part.station.eq("KNYC"), "init_at"].dropna())
            if not parts:
                continue
            init = pd.DatetimeIndex(pd.concat(parts).unique())
            rec = dict(source=source, model=base.name.removeprefix("model="), total_initialization_dates=init.normalize().nunique(),
                       first=init.min(), last=init.max())
            rec.update({f"{split}_initialization_dates": init.normalize().unique().intersection(days).size
                        for split, days in periods.items()})
            record.append(rec)
    paths = archive_paths(lake, dates.min(), dates.max())
    raw = pd.concat([pd.read_parquet(path, columns=["station_id", "initialization_time_utc",
                                                   "availability_basis", "variable"]) for path in paths])
    ix = raw.station_id.eq("KNYC") & raw.availability_basis.ne("retrospective") & raw.variable.eq(TEMP)
    init = pd.DatetimeIndex(raw.loc[ix, "initialization_time_utc"].unique())
    record.append(dict(source="ifs_hres_single_runs", model="ifs", total_initialization_dates=init.normalize().nunique(),
                       first=init.min(), last=init.max(), **{
                           f"{split}_initialization_dates": init.normalize().unique().intersection(days).size
                           for split, days in periods.items()}))
    return pd.DataFrame(record)


def run(lake, output, *, graphs=True):
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    frame, geo, edges, settings, graph = prepare(lake, output)
    test = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    out = {}
    def add(name, table):
        if not table.empty:
            out.setdefault(name, []).append(table)

    screen = source_screen(lake)
    add("source_screen", screen)
    split_table = frame.groupby("split").agg(first=("day", "min"), last=("day", "max"),
                                              dates=("day", "nunique"), issues=("day", "size")).reset_index()
    add("splits", split_table)
    add("stations", geo)
    add("slots", frame[["slot", "local_day_offset", "clock_et", "offset_et", "minutes_left"]].sort_values(
        ["local_day_offset", "clock_et", "offset_et", "minutes_left"], ascending=[True, True, True, False])
        .drop_duplicates("slot").reset_index(drop=True))
    for cohort in ("IFS", "AIFS"):
        prep = perf_counter()
        path = output / f"{cohort}_weather.joblib"
        if path.exists():
            nwp, inventory, meta, paths = load(path)
        else:
            nwp, inventory, meta, paths = weather_matrix(frame, geo, provider_for(lake, cohort, frame, geo, settings),
                                                        output, cohort)
        matrix, classes = design_matrix(frame, geo, nwp, cohort)
        add("classifications", classes)
        add("nwp_coverage", inventory)
        if cohort == "IFS":
            archive = lake / "forecast/ifs_hres_single_run_max/run_inventory.parquet"
            if archive.exists():
                raw = pd.read_parquet(archive).query("available_leads > 0")
                add("ifs_archive_span", raw.groupby("variable").initialization_time_utc.agg(
                    first="min", last="max", runs="nunique").reset_index())
        init = frame[KEY + ["split"]].join(meta)
        add("nwp_timing", init.assign(cohort=cohort))
        add("cost_preparation", pd.DataFrame([dict(cohort=cohort, matrix_seconds=perf_counter() - prep,
                                                  cache_mb=path.stat().st_size / 2**20)]))
        specs, comparisons, controls = designs(classes)
        trees, cost, identity = fit_trees(frame, matrix, meta, specs, cohort, output, settings)
        add("fit_cost", cost)
        add("designs", identity)
        for name, piece in zip(("permutation", "shap", "shap_interactions", "shap_examples"),
                               tree_diagnostics(frame, matrix, meta, trees, specs, settings, cohort, output), strict=True):
            add(name, piece)
        add("compact", compact_selection(frame, matrix, meta, trees, specs, settings, cohort))
        predictions = {key: value[0] for key, value in trees.items()}
        if graphs:
            from .meteorological_graphs import fit_graphs

            gnn, costs, attribution, validation = fit_graphs(
                frame, geo, edges, paths, tuple(inventory.field.unique()), meta, specs, cohort, output, settings, graph)
            add("fit_cost", costs)
            add("graph_attribution", attribution)
            predictions.update(gnn)
            predictions.update(matched_clock_blends(test, trees, gnn))
            gated, weights = regime_blend(frame, matrix, meta, specs, trees, validation, gnn, settings)
            predictions.update({("Crazy 8 refit", name): value for name, value in gated.items()})
            add("gate_weights", weights.assign(cohort=cohort))
            comparisons.extend([
                ("Station refit", "Surrounding station observations", "F center observations", "F"),
                ("Station refit", "Central Park observations plus running-high floor", "F surrounding observations", "F"),
                ("Regime-gate control", "Against 50/50", "Gate 50/50", "Regime gate"),
                ("Regime-gate control", "Against temperature", "Gate temperature only", "Regime gate"),
                ("Regime-gate control", "Against full", "Gate full", "Regime gate"),
            ])
        membership = regimes(frame, nwp, meta).loc[frame.split.eq("test")].reset_index(drop=True)
        add("regime_membership", test[KEY].join(membership).assign(cohort=cohort))
        score_map = {}
        for (model, design), mass in predictions.items():
            if (len(mass) != len(test) or not np.isfinite(mass).all() or (mass < 0).any()
                    or not np.allclose(mass.sum(axis=1), 1, atol=2e-6)):
                raise ValueError(f"Invalid forecast PMF: {cohort} {model} {design}")
            score_map.setdefault(model, {})[design] = score(test, mass, settings)
        all_scores = pd.concat([values.assign(cohort=cohort, model=model, design=design)
                                for model, items in score_map.items() for design, values in items.items()],
                               ignore_index=True)
        add("leaderboard", leaderboard(all_scores))
        save_table(output, f"{cohort}_issue_scores", all_scores)
        comparison = compare_results(score_map, comparisons, test, membership, settings, cohort)
        add("contrasts", comparison)
        add("factorial_interactions", factorial_interaction(test, score_map, specs, settings, cohort, controls))
        add("architecture_interactions", architecture_interactions(test, score_map, settings, cohort))

        market_entries = {f"{model} {name}": mass for (model, name), mass in predictions.items()
                          if name in ("C", "F") or name == "Regime gate"}
        market, bucket, coverage, added = market_scores(lake, test, market_entries, settings, cohort, membership)
        add("market", market)
        add("market_coverage", coverage)
        add("market_incremental", added)
        save_table(output, f"{cohort}_market_buckets", bucket)
        add("bucket_reliability", bucket.assign(bin=pd.cut(bucket.probability, np.linspace(0, 1, 11),
                                                            labels=np.arange(10), include_lowest=True))
            .groupby(["cohort", "model", "bin"], observed=True)[["probability", "event", "brier"]].agg(
                probability=("probability", "mean"), frequency=("event", "mean"), brier=("brier", "mean"),
                contracts=("event", "size")).reset_index())
        LOG.info("Finished %s on %d matched test dates", cohort, test.day.nunique())

    add("variable_summary", summarize_variables(pd.concat(out["contrasts"], ignore_index=True)))
    add("run_cost", pd.DataFrame([dict(report_wall_seconds=perf_counter() - started,
                                      bootstrap_draws=settings["bootstrap_repeats"],
                                      bootstrap_block_days=settings["bootstrap_block_days"],
                                      threads=settings["threads"])]))
    for name, tables in out.items():
        save_table(output, name, pd.concat(tables, ignore_index=True))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trees-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.lake, args.output, graphs=not args.trees_only)


if __name__ == "__main__":
    main()
