"""Replay or serve a Boosted GNN bundle using information available at issuance."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import boosted_gnn as hybrid
from . import data
from .extended_metrics import KEY, clock_slot
from .full_gnn_nwp import Schema
from .ifs_features import IFSRuns, issue_features
from .ifs_inference import point_in_time
from .ifs_run import observation_delay
from ..ifs_archive import MODEL


def observed_anchors(model, lake, row, encoder_names, *, hindcast=False):
    """Recreate prior noon forecasts only for dates with a published official label."""
    settings = model.settings
    issue = row.issue_at.iat[0]
    day = pd.Timestamp(row.day.iat[0])
    freeze = pd.Timestamp(model.manifest["experiment"]["experiment"]["correction_start"])
    start = max(freeze, day - pd.Timedelta(days=hybrid.HISTORY_DAYS))
    label_fields = [*KEY, "actual", "label_at", "error"]
    empty = row.iloc[:0][KEY].assign(actual=pd.Series(dtype=float),
        label_at=pd.Series(dtype="datetime64[ns, UTC]"), error=pd.Series(dtype=float))
    if start >= day:
        return dict.fromkeys(encoder_names, empty)
    published = data.cli_labels(lake, "max")
    labels = published.loc[published.day.ge(start.date().isoformat()) & published.day.lt(day.date().isoformat())
                           & published.label_at.le(issue)]
    if labels.empty:
        return dict.fromkeys(encoder_names, empty)
    weather_start = start - pd.Timedelta(days=1)
    end = pd.Timestamp(labels.day.max()) + pd.Timedelta(days=1)
    frame, geo = data.observations(lake, lake / "forecast/cache", settings, weather_start.date().isoformat(),
                                   end.date().isoformat(), "max")
    frame = observation_delay(frame, settings["station_ids"], settings)
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    # Use all published label records for previous_cli, with its own issue-time gate.
    frame = data.add_labels(data.shared_features(frame, geo, edges), published)
    frame = frame.loc[frame.day.isin(labels.day) & clock_slot(frame).eq(12)].reset_index(drop=True)
    if frame.empty:
        return dict.fromkeys(encoder_names, empty)
    schema = Schema(tuple(settings["station_ids"]), (MODEL,), tuple(settings["ifs_fields"]))
    timing = settings["ifs"] | {"allow_hindcasts": hindcast and settings["ifs"]["allow_hindcasts"]}
    provider = IFSRuns.from_lake(lake, schema, timing, frame.issue_at.min(), frame.issue_at.max())
    meta, _ = issue_features(frame, provider)
    frame = pd.concat([frame, meta], axis=1)
    future, _ = hybrid.weather_paths(frame, provider)
    return {key: hybrid.anchor_errors(frame, model.encoders[key].predict(frame, future)[0],
                                     settings["quantiles"])[label_fields] for key in encoder_names}


def forecast_issue(model, lake, day, issue, names=None, *, hindcast=False):
    """Return settlement PMFs keyed by model on the bundle's common integer support."""
    if day < model.settings["test_start"]:
        raise ValueError("This bundle was fitted for target dates beginning with the held-out test period")
    if names is None:
        names = (hybrid.XGB, hybrid.STATIC, hybrid.BLEND, hybrid.FROZEN,
                 hybrid.V1, hybrid.V2, hybrid.V3, hybrid.V4)
    row, _, provider = point_in_time(lake, day, issue, model.settings, hindcast=hindcast)
    models = model.manifest["variants"]
    encoders = {models[name]["encoder"] for name in names if name in models}
    if hybrid.FROZEN in names:
        encoders.add("primary")
    anchors = observed_anchors(model, lake, row, encoders, hindcast=hindcast) if encoders else {}
    return model.predict(row, provider, anchors, names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--day", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--model", action="append", help="Model label from the comparison table")
    parser.add_argument("--hindcast", action="store_true")
    args = parser.parse_args(argv)
    model = hybrid.BoostedGNN(args.run or args.lake / "forecast/boosted_gnn_max")
    mass = forecast_issue(model, args.lake, args.day, args.issue, args.model, hindcast=args.hindcast)
    print(json.dumps({"day": args.day, "issue_at": args.issue, "outcomes": model.grid.tolist(),
                      "forecasts": {key: pmf[0].tolist() if pmf[0].any() else None for key, pmf in mass.items()}}))


if __name__ == "__main__":
    main()
