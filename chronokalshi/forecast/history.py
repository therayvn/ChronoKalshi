"""Matched and longest-available KNYC-only experiments using sparse reports."""

import argparse
import logging
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

from ..features import read_observations, solar_elevation, station_reports
from ..store import utc
from ..temperature import HIGH_COLUMNS, running_high
from . import data
from .evaluate import archive, evaluate
from .models import tree_models
from .nwp import MODELS
from .run import write


def long_history(root, destination, settings):
    labels = data.cli_labels(root, settings["target"])
    begin = max(settings["extended_start"], labels.day.min())
    frame = data.schedule(begin, settings["primary_end"], settings["issue_minutes"])
    start = frame.issue_at.min() - pd.Timedelta(days=1)
    stop = frame.issue_at.max() + pd.Timedelta(minutes=1)
    rows = read_observations(root, ["KNYC"], start, stop, ["temp_f", "dewpoint_f"],
                             sources=("noaa_ghcnh", "iem_metar"))
    reports = station_reports(rows, "KNYC")
    frame = frame.join(running_high(reports, frame))
    reports = reports.dropna(subset=["temp_f"]).sort_values(
        ["available_at", "observed_at", "priority", "record_id"], ascending=[True, False, False, True])
    reports = reports.drop_duplicates("available_at")
    reports = reports.loc[reports.observed_at.eq(reports.observed_at.cummax())]
    arrival = utc(reports.available_at).array.as_unit("ns").asi8
    observed = utc(reports.observed_at).array.as_unit("ns").asi8
    issues = frame.issue_at.array.as_unit("ns").asi8
    values = reports.temp_f.to_numpy()
    for minutes in (0, 60, 180, 720, 1440):
        stamp = issues - pd.Timedelta(minutes=minutes).value
        pos = np.searchsorted(arrival, stamp, side="right") - 1
        nearest = np.maximum(pos, 0)
        eligible = (pos >= 0) & (stamp - observed[nearest] <= pd.Timedelta(minutes=75).value)
        state = np.where(eligible, values[nearest], np.nan)
        if minutes == 0:
            frame["KNYC__temp_f"] = state.astype(np.float32)
            continue
        frame[f"KNYC__temp_change_{minutes}"] = (frame.KNYC__temp_f - state).astype(np.float32)
    frame["solar_elevation"] = solar_elevation(pd.DatetimeIndex(frame.issue_at), 40.78, -73.97)
    frame["observed_extreme"] = (frame[HIGH_COLUMNS[0]] if settings["target"] == "max"
                                 else data.running_extremes(reports, frame, "min"))
    frame["previous_cli"] = np.nan
    frame["nwp__stitched_point"] = np.nan
    phase = 2 * np.pi * (pd.to_datetime(frame.day).dt.dayofyear - 1) / 365.2425
    frame["season_sin"], frame["season_cos"] = np.sin(phase), np.cos(phase)
    frame["climate_position"] = (1440 - frame.minutes_left) / 1440
    frame["season"] = (pd.to_datetime(frame.day).dt.month % 12 // 3).map(dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    frame["regimes"] = ""
    frame = data.add_labels(frame, labels)
    destination.mkdir(parents=True, exist_ok=True)
    settings["station_ids"] = ["KNYC"]
    predictions = []
    for experiment, first in (("equal", settings["primary_start"]), ("longest", begin)):
        frame["split"] = data.split_days(frame, settings, first)
        train = frame.split.eq("train").to_numpy()
        validation = frame.split.eq("validation").to_numpy()
        predict = validation | frame.split.eq("test").to_numpy()
        models, _ = tree_models(frame, train, validation, predict, settings, destination / "models",
                                run=experiment, designs=["knyc"], attribution=False)
        predictions += models
    empty_products = {key: {"provenance": {}} for key in (*MODELS, "stitched")}
    frame = frame.merge(data.settlement_outcomes(root, settings["target"]), on="day", how="left")
    results = archive(frame, predictions, empty_products, settings, destination)
    evaluate(results, settings, destination)
    write(destination, "training", pd.DataFrame([dict(model=p.name, family=p.family, **p.details) for p in predictions]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("config/forecast.toml"))
    parser.add_argument("--target", choices=["max", "min"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = tomllib.loads(args.config.read_text())["experiment"]
    settings["target"] = args.target or settings["target"]
    long_history(args.lake, args.lake / f"forecast/history_{settings['target']}", settings)


if __name__ == "__main__":
    main()
