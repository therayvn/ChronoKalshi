"""Replay a trained IFS HRES checkpoint at a scheduled Central Park cutoff."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from joblib import load
import numpy as np
import pandas as pd
import torch

from . import data, full_gnn
from .full_gnn_nwp import Schema
from .full_gnn_report import support
from .ifs_features import IFSRuns, issue_features
from .inference import predict_neural_batch
from .models import apply_residual_samples
from .distributions import constrain, quantile_samples, settlement_bins
from ..temperature import HIGH_COLUMNS, floor_argument


def point_in_time(lake, day, issue, settings, *, hindcast=False):
    stamp = pd.Timestamp(issue)
    if stamp.tzinfo is None:
        raise ValueError("Pass a timezone offset or Z in the issuance timestamp")
    stamp = stamp.tz_convert("UTC")
    stop = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    row = data.schedule(day, stop, settings["issue_minutes"]).loc[lambda table: table.issue_at.eq(stamp)]
    if row.empty:
        raise ValueError("The issue timestamp is outside the settlement day's scheduled issuances")
    cutoff = stamp - pd.Timedelta(minutes=settings["observation_delay_minutes"])
    weather_day = day
    if cutoff < data.schedule(day, stop, settings["issue_minutes"]).issue_at.min():
        weather_day = (pd.Timestamp(day) - pd.Timedelta(days=1)).date().isoformat()
    weather_stop = (pd.Timestamp(weather_day) + pd.Timedelta(days=1)).date().isoformat()
    weather, geo = data.observations(lake, lake / "forecast/cache", settings, weather_day, weather_stop,
                                    "max", cutoff=cutoff)
    weather = weather.iloc[[-1]].reset_index(drop=True)
    station_fields = [name for name in weather if name.partition("__")[0] in settings["station_ids"]]
    row = pd.concat([row.reset_index(drop=True), weather[[*station_fields, "history"]]], axis=1)
    row["observed_extreme"] = weather.observed_extreme if weather_day == day else np.nan
    if HIGH_COLUMNS[0] in weather:
        row[list(HIGH_COLUMNS)] = weather[list(HIGH_COLUMNS)] if weather_day == day else np.nan
    row["observation_cutoff_utc"] = cutoff
    center = geo.set_index("station").loc["KNYC"]
    row["solar_elevation"] = data.solar_elevation(pd.DatetimeIndex(row.issue_at), center.latitude, center.longitude)
    edges = pd.read_parquet(lake / "metadata/edges.parquet")
    row = data.shared_features(row, geo, edges)
    row = data.add_labels(row, data.cli_labels(lake, "max")).drop(columns=["actual", "label_at", "label_product"])
    if tuple(geo.station) != tuple(settings["station_ids"]):
        raise ValueError("The live station registry differs from checkpoint station order")
    schema = Schema(tuple(settings["station_ids"]), ("ifs",), tuple(settings["ifs_fields"]))
    timing = settings["ifs"] | {"allow_hindcasts": hindcast and settings["ifs"]["allow_hindcasts"]}
    provider = IFSRuns.from_lake(lake, schema, timing, stamp, stamp)
    features, nodes = issue_features(row, provider)
    return pd.concat([row, features], axis=1), nodes, provider


def sample_mass(samples, settings):
    lo, hi = settings["outcome_min"], settings["outcome_max"]
    bins = settlement_bins(np.asarray(samples), lo, hi) - lo + 1
    return np.bincount(bins, minlength=hi - lo + 3) / len(bins)


def mos_future(run, frame, nodes, provider):
    from .ifs_benchmark import apply_mos

    frozen = load(run / "models/ifs_station_mos.joblib")
    j = provider.schema.fields.index("temperature_2m")
    current = nodes[:, :, j] * 1.8 + 32.
    selected = provider.select(frame.issue_at)
    valid = pd.DatetimeIndex(frame.observation_cutoff_utc).floor("h").as_unit("ns").asi8
    counterpart = provider.values(selected, valid[:, None])[:, 0, :, j] * 1.8 + 32.
    correction = apply_mos(frame, counterpart, frozen) - counterpart
    past = np.broadcast_to(frame.nwp__ifs_past_max.to_numpy()[:, None], correction.shape)
    return np.stack([current + correction, correction, past], axis=-1).astype("float32")


def node_future(run, name, frame, nodes, provider):
    if name == "stgnn_ifs":
        return nodes
    forecast = np.broadcast_to(frame.raw_ifs_archived_hours.to_numpy()[:, None], nodes.shape[:2])
    summary = np.concatenate([nodes, forecast[..., None]], axis=-1)
    if not name.startswith("mos_"):
        return summary
    mos = mos_future(run, frame, nodes, provider)
    return mos if name == "mos_stgnn_ifs" else np.concatenate([summary, mos], axis=-1)


def checkpoint_mass(run, name, frame, nodes, provider, settings):
    models = run / "models"
    path = models / f"{name}.pt"
    tree = models / f"{name.removesuffix('_residual_calibrated')}.joblib"
    if path.is_file():
        saved = torch.load(path, weights_only=False, map_location="cpu")
        if "schema" in saved:
            if saved["source"] != provider.source:
                raise ValueError("The requested trajectory checkpoint was trained with a different forecast source")
            model, features, saved = full_gnn.load(path, full_gnn.Inputs(frame, provider, settings))
            return full_gnn.predict(model, features, saved, [0])[2][0]
        if "variant" in saved:
            from .ifs_ablation import controlled_quantiles, graph_inputs

            geo = pd.DataFrame({"station": settings["station_ids"]})
            mos = mos_future(run, frame, nodes, provider)
            q = controlled_quantiles(saved, graph_inputs(frame, nodes, mos, geo, None, settings), np.array([0]))
        else:
            q = predict_neural_batch(saved, frame, settings, future=node_future(run, name, frame, nodes, provider))
        if not np.isfinite(q).all():
            raise ValueError("The model's required point-in-time inputs are unavailable")
        return full_gnn.settlement_mass(q, floor_argument(frame, settings["target"], settings["measurement_slack_f"]), settings)[1][0]
    if tree.is_file():
        saved = load(tree)
        x = frame[saved["features"]].astype("float32")
        prior = saved.get("residual_base")
        point = saved["point"].predict(x) + (frame[prior].to_numpy() if prior else 0.)
        if not np.isfinite(point).all():
            raise ValueError("The model requires finite IFS HRES residual inputs")
        fitted = saved["quantiles"]
        if fitted and not name.endswith("_residual_calibrated"):
            q = fitted[0].predict(x) if len(fitted) == 1 else np.column_stack([model.predict(x) for model in fitted])
            q = q + (frame[prior].to_numpy()[:, None] if prior else 0.)
            values = quantile_samples(q, np.asarray(saved["levels"]), settings["samples"])
            values = constrain(values, floor_argument(frame, settings["target"], settings["measurement_slack_f"]), "max", settings["measurement_slack_f"])
            return sample_mass(values[0], settings)
        draws = apply_residual_samples(frame, point, settings, saved.get("calibration"))
        return sample_mass(draws.get(0, point), settings)
    if name.startswith(("raw_ifs_", "bias_corrected_ifs_", "calibrated_ifs_")):
        from .ifs_benchmark import baseline_groups

        field = "raw_ifs_daily" if name.endswith("daily") else "raw_ifs_archived_hours"
        value = frame[field].iat[0]
        if not np.isfinite(value):
            raise ValueError("The selected run does not cover this IFS HRES reference")
        if name.startswith("raw_"):
            return sample_mass([value], settings)
        saved = load(models / f"ifs_reference_{field.removeprefix('raw_ifs_')}.joblib")
        groups = baseline_groups(frame)
        offset, distribution = next((values[k] for fields, values in saved["density"].items()
                                     if (k := tuple(groups.loc[0, list(fields)])) in values), saved["pooled"])
        return sample_mass(value + (np.array([offset]) if name.startswith("bias_") else distribution), settings)
    raise FileNotFoundError(f"Unknown IFS HRES checkpoint: {name}")


def apply_ensemble(manifest, checkpoint, probabilities):
    """Pool available component predictions using frozen validation weights."""
    order = manifest["constituents"]
    weights = np.asarray(manifest["by_checkpoint"].get(checkpoint, manifest["static"]), dtype=float)
    keep = np.array([name in probabilities for name in order])
    if not keep.any():
        raise ValueError("No constituent forecasts are available for this issuance")
    mass = np.stack([probabilities[name] for name, active in zip(order, keep, strict=True) if active])
    if not np.isfinite(mass).all() or (mass < 0).any() or not np.allclose(mass.sum(axis=1), 1.):
        raise ValueError("The ensemble requires normalized settlement PMFs")
    active_weights = weights[keep]
    if not active_weights.sum():
        active_weights = np.ones_like(active_weights)
    return np.average(mass, axis=0, weights=active_weights)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/forecast/ifs_hres_single_run_max"))
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--hindcast", action="store_true", help="Enable simulated release of retrospective runs")
    args = parser.parse_args(argv)
    settings = json.loads((args.run / "configuration.json").read_text())["settings"]
    torch.set_num_threads(settings["threads"])
    started = perf_counter()
    frame, nodes, provider = point_in_time(args.lake, args.day, args.issue, settings, hindcast=args.hindcast)
    feature_ms = 1000 * (perf_counter() - started)
    started = perf_counter()
    mass = checkpoint_mass(args.run, Path(args.model).stem, frame, nodes, provider, settings)
    row = frame.iloc[0]
    print(json.dumps({"day": args.day, "model": args.model, "issue_at": row.issue_at.isoformat(),
                      "initialization_time_utc": row.initialization_time_utc.isoformat(),
                      "available_time_utc": row.available_time_utc.isoformat(),
                      "availability_basis": row.availability_basis,
                      "observation_cutoff_utc": row.observation_cutoff_utc.isoformat(),
                      "forward_knyc_leads": int(row.forward_knyc_leads), "feature_ms": feature_ms,
                      "inference_ms": 1000 * (perf_counter() - started),
                      "pmf": {int(k): float(v) for k, v in zip(support(settings), mass) if v > 0}}, indent=2))


if __name__ == "__main__":
    main()
