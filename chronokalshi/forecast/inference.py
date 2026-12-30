"""Load a trained daily-extreme model and forecast one archived or current cutoff."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..temperature import floor_argument
from . import data, nwp
from .distributions import Distribution, constrain, quantile_samples


def point_in_time(root, day, issue_at, settings):
    stamp = pd.Timestamp(issue_at)
    if stamp.tzinfo is None:
        raise ValueError("The issue timestamp must include its UTC offset")
    finish = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    age = perf_counter()
    frame, geo = data.observations(root, root / "forecast/cache", settings, day, finish, settings["target"], cutoff=stamp)
    settings["station_ids"] = geo.station.tolist()
    edges = pd.read_parquet(root / "metadata/edges.parquet")
    frame = data.shared_features(frame, geo, edges)
    frame = data.add_labels(frame, data.cli_labels(root, settings["target"]))
    # Retain only labels of prior days that were published by the cutoff.
    frame = frame.drop(columns=["actual", "label_at", "label_product"])
    products = nwp.select(frame, nwp.initialized_rows(root), settings["station_ids"], settings, settings["target"])
    frame = nwp.features(frame, products, settings, settings["target"])
    return frame, products, (perf_counter() - age) * 1000


def predict_artifact(artifact, frame, products, settings):
    if artifact.suffix == ".pt":
        return _neural(artifact, frame, products, settings)
    from joblib import load

    model = load(artifact)
    last = frame.iloc[[-1]].reindex(columns=model["features"]).astype("float32")
    base = frame[model["residual_base"]].iat[-1] if model.get("residual_base") else 0.
    if not np.isfinite(base):
        raise ValueError("The residual model needs a point-in-time NWP baseline")
    if any(c.startswith("nwp__") for c in model["features"]) and not np.isfinite(frame.nwp__stitched_point.iat[-1]):
        raise ValueError("The fitted configuration requires a point-in-time NWP trajectory")
    point = float(model["point"].predict(last)[0] + base)
    fitted = model["quantiles"]
    if len(fitted) == 1:
        q = fitted[0].predict(last)
    elif fitted:
        q = np.column_stack([m.predict(last) for m in fitted])
    else:
        return point, Distribution(np.array([point]), settings["outcome_min"], settings["outcome_max"])
    return point, _distribution(q + base, model["levels"], floor_argument(frame, settings["target"], settings["measurement_slack_f"])[-1], settings)


def _distribution(q, levels, observed, settings):
    draws = quantile_samples(q, levels, settings["samples"])
    draws = constrain(draws, [observed], settings["target"], settings["measurement_slack_f"])
    return Distribution(draws[0], settings["outcome_min"], settings["outcome_max"])


def _neural(artifact, frame, products, settings):
    import torch

    from .data import NODE
    from .neural import TemporalModel, _future_summary

    saved = torch.load(artifact, weights_only=False, map_location="cpu")
    arch = saved["architecture"]
    model = TemporalModel(**arch)
    model.load_state_dict(saved["state"])
    model.eval()
    if artifact.stem.startswith("mos_"):
        raise ValueError("A MOS deployment must provide fitted station-corrected future inputs")
    last = frame.iloc[-1]
    history = last.history.reshape(1, settings["context_steps"], len(settings["station_ids"]), len(NODE))
    positions = [settings["station_ids"].index(key) for key in saved["station_ids"]]
    history = history[:, :, positions]
    state = history[:, -1, :, :][:, :, [0, 3, 4]]
    state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
    state = np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1)
    common = last[["season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme"]].to_numpy(dtype=float)[None, :]
    if arch["future_fields"]:
        future = products["stitched"]["deterministic"].get(len(frame) - 1)
        if future is None:
            raise ValueError("The fitted configuration requires a point-in-time NWP trajectory")
        summary = _future_summary({0: future[:, positions]}, frame.iloc[[-1]], settings, len(positions))
    else:
        summary = np.empty((1, len(positions), 0))

    def transform(values, center, scale, mask):
        normalized = np.nan_to_num(np.clip((values - center) / scale, -12, 12))
        if mask:
            normalized = np.concatenate([normalized, np.isfinite(values)], axis=-1)
        return torch.as_tensor(normalized, dtype=torch.float32)

    with torch.inference_mode():
        q, _ = model(transform(history, saved["means"], saved["scales"], True),
            transform(common, saved["aux_mean"], saved["aux_scale"], False),
            transform(summary, saved["future_mean"], saved["future_scale"], True),
            torch.as_tensor(state, dtype=torch.float32))
    base = last[saved["residual_base"]] if saved["residual_base"] else 0.
    q = q.numpy() * saved["scale"] + saved["center"] + base
    dist = _distribution(q, saved["levels"], floor_argument(frame, settings["target"], settings["measurement_slack_f"])[-1], settings)
    return dist.median, dist


def predict_neural_batch(saved, frame, settings, *, future=None, batch_size=256, model=None, trace=False):
    """Run the saved temporal model using the same normalization as training."""
    import torch

    from .data import NODE
    from .neural import TemporalModel

    arch = saved["architecture"]
    if model is None:
        model = TemporalModel(**arch)
        model.load_state_dict(saved["state"])
        model.eval()
    positions = [settings["station_ids"].index(key) for key in saved["station_ids"]]
    if arch["future_fields"] and future is None:
        raise ValueError("The checkpoint requires its original NWP feature schema")

    def normalize(values, center, scale, *, mask=False):
        result = np.nan_to_num(np.clip((values - center) / scale, -12, 12))
        if mask:
            result = np.concatenate([result, np.isfinite(values)], axis=-1)
        return torch.as_tensor(result, dtype=torch.float32)

    out, traces = [], {}
    for first in range(0, len(frame), batch_size):
        batch = frame.iloc[first:first + batch_size]
        history = np.stack(batch.history).reshape(len(batch), settings["context_steps"],
                                                  len(settings["station_ids"]), len(NODE))[:, :, positions]
        state = history[:, -1][:, :, [0, 3, 4]].copy()
        state[:, :, 0] = (state[:, :, 0] - 60.) / 20.
        state = np.concatenate([np.nan_to_num(state), np.isfinite(history[:, -1, :, :1])], axis=-1)
        common = batch[["season_sin", "season_cos", "climate_position", "solar_elevation", "observed_extreme"]]
        nwp = (np.empty((len(batch), len(positions), 0), dtype="float32") if future is None else
               future[first:first + len(batch), positions])
        with torch.inference_mode():
            q, details = model(normalize(history, saved["means"], saved["scales"], mask=True),
                         normalize(common.to_numpy(), saved["aux_mean"], saved["aux_scale"]),
                         normalize(nwp, saved["future_mean"], saved["future_scale"], mask=True),
                         torch.as_tensor(state, dtype=torch.float32), trace=trace)
        if trace:
            for key, tensor in details.items():
                traces.setdefault(key, []).append(tensor.numpy())
        shift = batch[saved["residual_base"]].to_numpy()[:, None] if saved["residual_base"] else 0.
        out.append(q.numpy() * saved["scale"] + saved["center"] + shift)
    quantiles = np.concatenate(out)
    if trace:
        return quantiles, {key: np.concatenate(parts) for key, parts in traces.items()}
    return quantiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/forecast/primary_max"))
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--issue-minutes", type=int, choices=[1, 5, 15, 60])
    args = parser.parse_args()
    settings = json.loads((args.run / "manifest.json").read_text())["settings"]
    if args.issue_minutes:
        settings["issue_minutes"] = args.issue_minutes
    path = args.run / "models" / args.model
    frame, products, feature_ms = point_in_time(args.lake, args.day, args.issue, settings)
    t0 = perf_counter()
    point, dist = predict_artifact(path, frame, products, settings)
    duration = (perf_counter() - t0) * 1000
    outcomes, pmf = dist.pmf()
    print(json.dumps(dict(model=path.stem, target=settings["target"], target_date=args.day,
        issue_at=frame.issue_at.iat[-1].isoformat(), point=point, mean=dist.mean, median=dist.median,
        std=dist.std, quantiles=dict(zip(settings["quantiles"], dist.quantiles(settings["quantiles"]))),
        interval_90=dist.interval(.90).tolist(), pmf=dict(zip(outcomes.tolist(), pmf.tolist())),
        feature_ms=feature_ms, inference_ms=duration), indent=2))


if __name__ == "__main__":
    main()
