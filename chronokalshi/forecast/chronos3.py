"""Zero-shot aggregate forecasting of the remaining Central Park climate window."""

import logging
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.linear_model import Ridge

from ..temperature import floor_argument
from ..store import atomic
from .distributions import constrain, quantile_samples
from .models import Prediction, residual_samples
from .nwp import future_grid

LOG = logging.getLogger(__name__)


def run(frame, stitched, predict, calibration, models, settings, checkpoint, *, cache_directory=None,
        ifs_temperatures=None, only=None):
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(settings["threads"])
    pipeline = Chronos3Pipeline.from_pretrained(str(checkpoint), device_map="cpu", local_files_only=True)
    levels = np.asarray(settings["quantiles"])
    stations = settings["station_ids"]
    steps = settings["chronos_context_steps"]
    interval = pd.Timedelta(hours=1)
    time = pd.DatetimeIndex(frame.issue_at)
    ticks = pd.date_range(time.min() - (steps - 1) * interval, time.max(), freq="h")
    obs = frame.drop_duplicates("issue_at").set_index("issue_at")[[f"{s}__temp_f" for s in stations]]
    obs = obs.reindex(ticks).to_numpy(dtype="float32")
    if ifs_temperatures is None:
        aligned = [series.reindex(ticks - settings["stitched_lag_hours"] * interval).to_numpy(dtype="float32")
                   for name, series in stitched.observations.items() if name in ("hrrr", "ifs", "gfs")]
        nwp = np.stack(aligned, axis=-1)
        n = np.isfinite(nwp).sum(axis=-1)
        mean_nwp = (np.nansum(nwp, axis=-1) / np.where(n, n, np.nan)).astype("float32")
    else:
        mean_nwp = ifs_temperatures.reindex(ticks).to_numpy(dtype="float32")
    observed = frame.observed_extreme.to_numpy()
    grid = future_grid(frame, 60)
    issues = time.as_unit("ns").asi8
    loc = ticks.get_indexer(time)
    pending = np.flatnonzero(predict)
    regions = (("coastal", ("KEWR", "KFRG", "KISP", "KLGA")), ("inland", ("KCDW", "KHPN", "KSMQ", "KTEB")))

    def aggregate(block, names):
        selected = block[:, [stations.index(name) for name in names]]
        count = np.isfinite(selected).sum(axis=1)
        return (np.nansum(selected, axis=1) / np.where(count, count, np.nan)).astype("float32")

    network_series = {name: aggregate(obs, sites) for name, sites in regions}
    spatial_series = {name + "_residual": aggregate(obs - mean_nwp, sites) for name, sites in regions}
    result = []
    for name, network, conditioned, residual in (
        ("chronos3_knyc", False, False, False),
        ("chronos3_network", True, False, False),
        ("chronos3_nwp", False, True, False),
        ("chronos3_spatial_residual", True, True, True),
    ):
        if only is not None and name not in only:
            continue
        cache = cache_directory / f"{name}_stage.joblib" if cache_directory else None
        if cache is not None and cache.exists():
            result.extend(load(cache))
            continue
        started = perf_counter()
        stride = max(1, settings.get("chronos_covariate_stride", 2)) if conditioned or network else 1
        step = stride * interval.value
        context_length = (steps + stride - 1) // stride
        offsets_ns = grid - issues[:, None]
        leads = {}
        for i in pending:
            active = tuple(int(k // step - 1) for k in offsets_ns[i] if k > 0 and k % step == 0)
            leads.setdefault(active, []).append(i)
        native = {}
        case_times = []

        def inference(inputs, lead, batch_size):
            return pipeline.predict_quantiles(inputs, prediction_length=lead[-1] + 1,
                aggregation=settings["target"], aggregation_indices=lead, quantile_levels=levels.tolist(),
                context_length=context_length, cross_learning=False, batch_size=batch_size)[0]

        for j, (lead, ids) in enumerate(leads.items()):
            if not lead:
                for i in ids:
                    value = observed[i] if np.isfinite(observed[i]) else obs[loc[i], 0]
                    if np.isfinite(value):
                        native[i] = np.repeat(value, len(levels))
                continue
            inputs, eligible, offsets = [], [], []
            for i in ids:
                sl = slice(loc[i] - (context_length - 1) * stride, loc[i] + 1, stride)
                context = obs[sl, 0]
                base = mean_nwp[sl, 0]
                offset = 0.
                if residual:
                    available = base[np.isfinite(base)]
                    if not len(available):
                        continue
                    offset = float(available[-1])
                    context = context - base
                if np.isfinite(context).sum() < max(8, 24 // stride):
                    continue
                sources = spatial_series if residual else network_series if network else {}
                cov = {station: series[sl] for station, series in sources.items()}
                if conditioned and not residual:
                    cov["nwp_knyc"] = mean_nwp[sl, 0]
                inputs.append({"target": context, "past_covariates": cov})
                eligible.append(i)
                offsets.append(offset)
            for start in range(0, len(inputs), 240):
                # Disable cross-window learning. Each issue's own observations and covariates are independent.
                predicted = inference(inputs[start:start + 240], lead, settings["chronos_batch_series"])
                for i, offset, q in zip(eligible[start:start + 240], offsets[start:start + 240], predicted):
                    values = q.numpy().reshape(-1, len(levels))[0] + offset
                    if np.isfinite(values).all():
                        native[i] = values
            if inputs and j % 10 == 0:
                started_case = perf_counter()
                inference(inputs[:1], lead, settings["chronos_batch_series"])
                case_times.append((perf_counter() - started_case) * 1000)
                LOG.info("%s: completed %s of %s lead groups (%s forecasts)", name, j + 1, len(leads), len(native))
        ids = np.asarray(sorted(native), dtype=int)
        if not len(ids):
            continue
        quantiles = np.stack([native[i] for i in ids])
        elapsed = perf_counter() - started
        details = dict(checkpoint=str(checkpoint), zero_shot=True, context_steps=context_length,
                       context_minutes=60 * stride, single_ms=float(np.median(case_times)) if case_times else np.nan,
                       batch_seconds=elapsed, inference_rows=len(ids), train_seconds=0.,
                       method="Chronos 3 aggregate quantile head",
                       condition=(("past issue-aligned IFS HRES" if ifs_temperatures is not None
                                   else "past-only stitched NWP") if conditioned else ""))
        point = dict(zip(ids, quantiles[:, np.argmin(abs(levels - .5))]))
        point_mask = np.full(len(frame), np.nan)
        point_mask[ids] = list(point.values())
        draws = constrain(quantile_samples(quantiles, levels, settings["samples"]), floor_argument(frame, settings["target"], settings["measurement_slack_f"])[ids],
                          settings["target"], settings["measurement_slack_f"])
        outputs = [Prediction(name, "chronos", "native_aggregate_quantiles", dict(zip(ids, draws)), predict,
                              point=point, details=details, native_quantiles=native)]
        calibrated = residual_samples(frame, calibration, point_mask, point_mask, settings)
        outputs.append(Prediction(name + "_calibrated", "chronos", "validation_residual", calibrated,
                                  predict, point=point, details=details, native_quantiles=native))
        outputs.append(Prediction(name + "_point", "chronos", "point", {i: np.array([v]) for i, v in point.items()},
                                  predict, point=point, details=details))
        result.extend(outputs)
        if cache is not None:
            atomic(cache, lambda path: dump(outputs, path, compress=2))
        LOG.info("%s generated %s forecasts in %.1fs", name, len(ids), elapsed)
    boost = next((m for m in models if m.name == "lightgbm_full_extended"), None)
    network = next((m for m in result if m.name == "chronos3_network"), None)
    if boost and network:
        result.extend(boost_residual(frame, boost, network, calibration, predict, settings))
    return result


def boost_residual(frame, boost, chronos, calibration, predict, settings):
    """Use the zero-shot aggregate's disagreement to predict boosted-model residuals."""
    started = perf_counter()
    ids = np.asarray(sorted(boost.point.keys() & chronos.point.keys()), dtype=int)
    base = np.asarray([boost.point[i] for i in ids])
    difference = np.asarray([chronos.point[i] for i in ids]) - base
    remaining = frame.minutes_left.to_numpy()[ids] / (40 * 60)
    features = np.column_stack([difference, remaining, difference * remaining])
    actual = frame.actual.to_numpy()[ids]
    eligible = calibration[ids] & np.isfinite(actual)
    fit_days = frame.day.to_numpy()[ids[eligible]]
    if len(np.unique(fit_days)) < 32:
        return []
    model = Ridge(alpha=100).fit(features[eligible], actual[eligible] - base[eligible])
    shift = model.predict(features)
    observed = floor_argument(frame, settings["target"], settings["measurement_slack_f"])[ids]
    draws = np.stack([boost.samples[i] for i in ids]) + shift[:, None]
    draws = constrain(draws, observed, settings["target"], settings["measurement_slack_f"])
    return [Prediction("chronos3_lightgbm_residual", "chronos", "boost_distribution_with_residual",
                       dict(zip(ids, draws)), predict, point=dict(zip(ids, base + shift)),
                       details=dict(method="validation ridge on Chronos 3 minus boosted forecast",
                                    ridge_alpha=100, ridge_coefficients=list(model.coef_), intercept=float(model.intercept_),
                                    batch_seconds=perf_counter() - started, inference_rows=len(ids)))]
