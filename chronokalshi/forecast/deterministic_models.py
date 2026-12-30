"""Train the existing residual, Full GNN and Crazy 8 architectures on matched inputs."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from joblib import dump, load
from xgboost import XGBRegressor

from ..temperature import floor_argument
from ..store import atomic
from . import full_gnn
from .boosted_gnn import SMOOTH
from .clock_blend import pool_pair
from .deterministic_features import Provider, TrioDisagreement, static_nodes
from .deterministic_nwp import SOURCES
from .distributions import settlement_bins
from .extended_metrics import clock_slot
from .full_gnn_report import score
from .ifs_run import save_mass
from .inference import predict_neural_batch
from .models import apply_residual_samples, feature_sets, fit_residual_samples, tree_attributions
from .neural import neural_models
from .run import write

FAMILIES = ("Residual", "Full GNN", "Crazy 8")
PRIMARY = {"IFS": ("ifs",), "HRRR": ("hrrr",), "NBM": ("nbm",), "Trio": SOURCES}
NO_DISAGREEMENT = "Trio No Disagreement"
ABLATIONS = {NO_DISAGREEMENT: SOURCES, **{
    f"Trio Without {label}": tuple(s for s in SOURCES if s != sources[0])
    for label, sources in PRIMARY.items() if len(sources) == 1
}}


def slug(text):
    return text.lower().replace(" ", "_")


def as_mass(draws, ids, settings):
    low, high = settings["outcome_min"], settings["outcome_max"]
    return np.stack([np.bincount(settlement_bins(draws[i], low, high) - low + 1, minlength=high - low + 3)
                     / len(draws[i]) for i in ids]).astype("float32")


def residual(frame, train, validation, ids, settings, output, name, columns, baseline):
    settings = settings | {"blend_start": settings["validation_start"]}
    output.mkdir(parents=True, exist_ok=True)
    file = output / f"{name}.joblib"
    y = frame.actual.to_numpy() - baseline
    x = frame[columns].astype("float32", copy=False)
    if file.exists():
        checkpoint = load(file)
        if checkpoint["features"] != columns:
            raise ValueError(f"Prepared feature schema differs from {file}")
    else:
        options = dict(n_estimators=settings["tree_estimators"], learning_rate=.06, tree_method="hist",
                       verbosity=0, n_jobs=settings["threads"], random_state=settings["seed"])
        val_days = frame.loc[validation, "day"]
        mid = val_days.unique()[val_days.nunique() // 2]
        early = validation & frame.day.lt(mid).to_numpy()
        late = validation & ~early
        candidates = {}
        for depth in (3, 5):
            model = XGBRegressor(max_depth=depth, **options)
            model.fit(x.loc[train], y[train])
            point = np.full(len(frame), np.nan)
            point[validation] = model.predict(x.loc[validation]) + baseline[validation]
            if early.any() and late.any():
                fitted = fit_residual_samples(frame, early, point, settings)
                late_ids = np.flatnonzero(late)
                draws = apply_residual_samples(frame, np.where(late, point, np.nan), settings, fitted)
                loss = score(frame.iloc[late_ids][["actual"]], as_mass(draws, late_ids, settings), settings).crps.mean()
            else:
                loss = abs(point[validation] - frame.actual.to_numpy()[validation]).mean()
            candidates[depth] = (float(loss), model, point)
        depth = min(candidates, key=lambda key: candidates[key][0])
        loss, model, point = candidates[depth]
        checkpoint = dict(point=model, features=columns, depth=depth, selection_loss=loss,
                          calibration=fit_residual_samples(frame, validation, point, settings))
        atomic(file, lambda tmp: dump(checkpoint, tmp, compress=2))
    model = checkpoint["point"]
    point = np.full(len(frame), np.nan)
    point[ids] = model.predict(x.iloc[ids]) + baseline[ids]
    draws = apply_residual_samples(frame, point, settings, checkpoint["calibration"])
    sample = attribution_ids(frame, ids, settings)
    selected = frame.index.isin(sample)
    shap = pd.DataFrame(tree_attributions(frame, x, model, selected, name, "xgboost"))
    if not shap.empty:
        write(output.parent, f"{name}_shap", shap)
        gains = model.get_booster().get_score(importance_type="gain")
        write(output.parent, f"{name}_gain", pd.DataFrame(
            {"model": name, "feature": columns, "gain": [gains.get(key, 0.) for key in columns]}))
    return as_mass(draws, ids, settings)


def attribution_ids(frame, ids, settings):
    size = min(len(ids), settings["attribution_issues"])
    return np.sort(np.random.default_rng(settings["seed"]).choice(ids, size=size, replace=False))


def graph_importance(frame, ids, model, features, saved, settings, batch_size):
    sample = attribution_ids(frame, ids, settings)
    if not len(sample):
        return pd.DataFrame()
    provider = features.inputs.provider
    schema = provider.schema
    groups = {key: [i] for i, key in enumerate(schema.models) if key in SOURCES}
    if len(schema.models) > len(groups):
        groups["disagreement"] = [i for i, name in enumerate(schema.models) if name not in SOURCES]
    results = {key: [] for key in groups}
    with torch.inference_mode():
        for batch in features.inputs.batches(sample, batch_size):
            rows = frame.iloc[batch]
            original = provider.get(rows, features.hours)
            observed = floor_argument(rows, settings["target"], settings["measurement_slack_f"])

            def crps(path):
                q = model(*features.batch(batch, override=path)).numpy() * saved["scale"] + saved["center"]
                _, mass = full_gnn.settlement_mass(q, observed, settings)
                return score(rows[["actual"]], mass, settings).crps.to_numpy()

            reference = crps(original)
            for group, positions in groups.items():
                values = original.values.copy()
                values[..., positions, :] = np.nan
                age = original.initialization_age.copy()
                age[:, positions] = np.nan
                path = replace(original, values=values, initialization_age=age)
                results[group].extend(crps(path) - reference)
    return pd.DataFrame([{"group": group, "mean_crps_increase": np.mean(loss), "issues": len(loss)}
                         for group, loss in results.items()])


def static_model(frame, geo, edges, train, validation, ids, settings, directory, nodes):
    path = directory / "stgnn_static.pt"
    if not path.exists():
        use = train | validation
        view = frame.loc[use].reset_index(drop=True).assign(nwp__stitched_point=np.nan)
        fit, check = train[use], validation[use]
        result, *_ = neural_models(
            view, {"stitched": {"deterministic": {}}}, geo, edges, fit, check, check, settings, directory,
            only=["stgnn_static"], observation_only=True, static_future=nodes[use],
        )
        if not result[0].samples:
            raise ValueError(f"Static GNN unavailable: {result[0].details}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    q = predict_neural_batch(checkpoint, frame.iloc[ids], settings, future=nodes[ids])
    _, mass = full_gnn.settlement_mass(q, floor_argument(frame, settings["target"], settings["measurement_slack_f"])[ids], settings)
    return mass


def suite(frame, geo, edges, runs, masks, settings, graph_config, output, label, sources, cohort,
          *, enabled_families=FAMILIES):
    train, validation, test = masks
    ids = np.flatnonzero(test)
    enhanced = label == "Trio"
    name = slug(label)
    directory = output / "fits" / cohort / name
    directory.mkdir(parents=True, exist_ok=True)
    local = directory / "models"
    prediction_dir = output / cohort
    features = feature_sets(frame, settings["station_ids"])["residual"]
    prefixes = tuple(f"nwp__{key}__" for key in (*sources, *(("dis",) if enhanced else ())))
    columns = [key for key in features if not key.startswith("nwp__") or key.startswith(prefixes)]
    # Consensus is a residual target offset. Each model's features enter independently.
    raw = frame[[f"raw_{key}" for key in sources]].mean(axis=1, skipna=False).to_numpy()
    residual_name = f"{name}_residual"
    if {"Residual", "Crazy 8"}.intersection(enabled_families):
        residual_file = prediction_dir / "predictions" / f"{residual_name}.parquet"
        if residual_file.exists():
            saved = pd.read_parquet(residual_file)
            pd.testing.assert_frame_equal(saved[["day", "issue_at"]].reset_index(drop=True),
                                          frame.iloc[ids][["day", "issue_at"]].reset_index(drop=True))
            xgb = np.stack(saved.pmf)
        else:
            xgb = residual(frame, train, validation, ids, settings, local, residual_name, columns, raw)
            save_mass(prediction_dir, residual_name, frame, ids, xgb,
                      {"baseline": sources[0] if len(sources) == 1 else "consensus", "sources": sources})
        if enhanced and cohort == "matched":
            for source in SOURCES:
                key = f"{name}_residual_baseline_{source}"
                if (prediction_dir / "predictions" / f"{key}.parquet").exists():
                    continue
                mass = residual(frame, train, validation, ids, settings, local, key, columns,
                                frame[f"raw_{source}"].to_numpy())
                save_mass(prediction_dir, key, frame, ids, mass, {"baseline": source, "sources": sources})
    key = f"{name}_full_gnn"
    if "Full GNN" in enabled_families and not (prediction_dir / "predictions" / f"{key}.parquet").exists():
        local.mkdir(parents=True, exist_ok=True)
        provider = TrioDisagreement(runs) if enhanced else Provider(runs, sources)
        inputs = full_gnn.Inputs(frame, provider, settings)
        model, fitted, saved = full_gnn.fit("full_gnn", inputs, geo, edges, train, validation, ids, settings,
                                           local, graph_config, resume=True)
        _, _, mass, _ = full_gnn.predict(model, fitted, saved, ids, batch_size=graph_config["batch_size"])
        importance = graph_importance(frame, ids, model, fitted, saved, settings, graph_config["batch_size"])
        if not importance.empty:
            write(directory, "full_gnn_occlusion", importance.assign(model=key))
        save_mass(prediction_dir, key, frame, ids, mass, saved["training"] | {"sources": sources})
    key = f"{name}_crazy_8"
    if "Crazy 8" in enabled_families and not (prediction_dir / "predictions" / f"{key}.parquet").exists():
        local.mkdir(parents=True, exist_ok=True)
        nodes = static_nodes(frame, sources, settings["station_ids"], enhanced)
        static = static_model(frame, geo, edges, train, validation, ids, settings, local, nodes)
        weight = SMOOTH.gnn_weight(clock_slot(frame.iloc[ids]))
        mass = pool_pair(xgb, static, weight)
        save_mass(prediction_dir, key, frame, ids, mass,
                  {"sources": sources, "blend_hours_et": [SMOOTH.start, SMOOTH.end],
                   "gnn_weight_endpoints": [SMOOTH.early_gnn, SMOOTH.late_gnn]})
