"""Train and replay the Boosted GNN experiment on the frozen IFS benchmark calendar."""

import argparse
import json
import logging
from pathlib import Path
from shutil import copyfile
from time import perf_counter
import tomllib

from filelock import FileLock
from joblib import dump, load
import numpy as np
import pandas as pd
import torch

from ..ifs_archive import MODEL
from ..store import atomic
from ..temperature import HIGH_COLUMNS
from . import boosted_gnn as hybrid
from .blending import day_weights
from .extended_metrics import KEY
from .full_gnn_nwp import Schema
from .ifs_features import issue_features
from .ifs_run import prepare, validate_schedule
from .neural import neural_models
from .run import write

LOG = logging.getLogger(__name__)
ARCHIVE = {hybrid.XGB: "xgboost_residual_ifs_residual_calibrated", hybrid.STATIC: "stgnn_static"}
DEFAULT_OUTPUT = "forecast/boosted_gnn_max"
DEFAULT_BENCHMARK = "forecast/ifs_hres_single_run_max"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/boosted_gnn.toml"


def save_json(path, value):
    atomic(path, lambda tmp: tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"))


def save_joblib(path, value):
    atomic(path, lambda tmp: dump(value, tmp, compress=2))


def inputs(lake, benchmark, settings):
    archived = pd.read_parquet(benchmark / "schedule.parquet")
    schema = Schema(tuple(settings["station_ids"]), (MODEL,), tuple(settings["ifs_fields"]))
    frame, geo, edges, provider, _, calibration, blend, _ = prepare(lake, settings, schema)
    frame["validation_role"] = np.select([calibration, blend], ["early_stopping", "blend_fit"], default="")
    meta, _ = issue_features(frame, provider)
    frame = pd.concat([frame, meta], axis=1)
    fields = [*KEY, "actual", "label_at", "split", "validation_role", "observation_cutoff_utc",
              "initialization_time_utc", "available_time_utc", "availability_basis"]
    if HIGH_COLUMNS[0] in archived:
        fields += ["observed_extreme", *HIGH_COLUMNS]
    pd.testing.assert_frame_equal(frame[fields], archived[fields], check_dtype=False)
    validate_schedule(frame)
    return frame, geo, edges, provider


def engine_partitions(frame, config):
    val_start = config["encoder_validation_start"]
    freeze = config["correction_start"]
    train = frame.split.eq("train")
    first_val = frame.loc[frame.day.ge(val_start), "issue_at"].min()
    first_residual = frame.loc[frame.day.ge(freeze), "issue_at"].min()
    first_selection = frame.loc[frame.validation_role.eq("blend_fit"), "issue_at"].min()
    first_test = frame.loc[frame.split.eq("test"), "issue_at"].min()
    if not (first_val < first_residual < first_selection < first_test):
        raise ValueError("Invalid hybrid calendar boundaries")
    masks = {
        "encoder_fit": train & frame.day.lt(val_start) & frame.label_at.lt(first_val),
        "encoder_validation": train & frame.day.ge(val_start) & frame.day.lt(freeze) & frame.label_at.lt(first_residual),
        "correction_fit": train & frame.day.ge(freeze),
        "gate_fit": frame.validation_role.eq("early_stopping") & frame.label_at.lt(first_selection),
        "selection": frame.validation_role.eq("blend_fit") & frame.label_at.lt(first_test),
        "test": frame.split.eq("test") & frame.actual.notna(),
    }
    audit = []
    seen = set()
    last_label = None
    for stage, mask in masks.items():
        subset = frame.loc[mask]
        days = set(subset.day)
        if not days or days & seen or (last_label is not None and last_label >= subset.issue_at.min()):
            raise ValueError(f"Empty, overlapping, or unobservable labels before {stage}")
        seen |= days
        last_label = subset.label_at.max()
        if stage == "correction_fit":
            # The archived training embargo already gates labels against all validation issues.
            if last_label >= frame.loc[frame.split.eq("validation"), "issue_at"].min():
                raise ValueError("Correction fitting would use future labels")
        audit.append(dict(stage=stage, first_day=min(days), last_day=max(days), days=len(days), issues=len(subset),
                          first_issue=subset.issue_at.min(), latest_label=last_label))
    return masks, pd.DataFrame(audit)


def train_encoder(output, key, frame, geo, edges, future, masks, settings, config, seed):
    path = output / "models" / f"{key}.pt"
    if path.is_file():
        return path
    LOG.info("Fitting frozen %s encoder", key)
    use = masks["encoder_fit"] | masks["encoder_validation"]
    view = frame.loc[use].copy()
    view["nwp__stitched_point"] = np.nan
    fit = masks["encoder_fit"][use].to_numpy()
    check = masks["encoder_validation"][use].to_numpy()
    work = output / "training" / key
    work.mkdir(parents=True, exist_ok=True)
    local = settings | {"seed": seed, "minimum_training_days": 120, "neural_epochs": config["encoder_epochs"]}
    forward = (future[use] if future is not None else
               np.empty((len(view), len(settings["station_ids"]), 0), dtype=np.float32))
    predictions, *_ = neural_models(view, {"stitched": {"deterministic": {}}}, geo, edges, fit, check, check,
        local, work, only=["stgnn_static"], observation_only=True, static_future=forward)
    save_joblib(output / "training" / f"{key}.joblib", predictions[0].details)
    (work / "stgnn_static.pt").replace(path)
    return path


def prepare_experiment(lake, benchmark, output, config_path):
    start = perf_counter()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    reference = json.loads((benchmark / "configuration.json").read_text(encoding="utf-8"))
    definition = {"experiment": config, "benchmark": reference}
    run_config = output / "configuration.json"
    if run_config.is_file() and json.loads(run_config.read_text(encoding="utf-8")) != definition:
        raise ValueError("Use a fresh output directory when changing the experiment or reference configuration")
    save_json(run_config, definition)
    settings = reference["settings"]
    torch.set_num_threads(settings["threads"])
    cache = output / "prepared.joblib"
    if cache.is_file():
        LOG.info("Loading prepared issue features")
        return settings, config, load(cache)
    LOG.info("Rebuilding the archived benchmark schedule and checking information cutoffs")
    frame, geo, edges, provider = inputs(lake, benchmark, settings)
    masks, audit = engine_partitions(frame, config["experiment"])
    write(output, "partitions", audit)
    paths = hybrid.weather_paths(frame, provider)
    LOG.info("Prepared %d issues in %.1fs", len(frame), perf_counter() - start)
    bundle = dict(frame=frame, geo=geo, edges=edges, paths=paths, masks=masks)
    save_joblib(cache, bundle)
    return settings, config, bundle


def build_encoders(output, settings, config, state):
    frame, geo, edges, paths, masks = (state[k] for k in ("frame", "geo", "edges", "paths", "masks"))
    specs = {"primary": (paths[0], settings["seed"]), "observation": (None, settings["seed"]),
             "seed": (paths[0], config["experiment"]["alternate_seed"])}
    names = {}
    for key, (future, seed) in specs.items():
        names[key] = train_encoder(output, key, frame, geo, edges, future, masks,
                                   settings, config["experiment"], seed).name
    return names



def archive_models(lake, benchmark, output, frame, settings):
    names = {"archive_xgb.joblib": benchmark / "models/xgboost_residual_ifs.joblib",
             "archive_static.pt": lake / "forecast/extended_probabilistic_max/models/stgnn_static.pt"}
    for key, source in names.items():
        atomic(output / "models" / key, lambda tmp: copyfile(source, tmp))
    original = load(output / "models/archive_xgb.joblib")["features"]
    return original, archive_mass(benchmark, frame, settings)


def archive_mass(benchmark, frame, settings):
    """Read and blend the frozen component PMFs on the full saved schedule."""
    bins = settings["outcome_max"] - settings["outcome_min"] + 3
    keys = pd.MultiIndex.from_frame(frame[KEY])
    archived = {}
    for name, artifact in ARCHIVE.items():
        saved = pd.read_parquet(benchmark / "predictions" / f"{artifact}.parquet", columns=[*KEY, "pmf"])
        ids = keys.get_indexer(pd.MultiIndex.from_frame(saved[KEY]))
        pmf = np.stack(saved.pmf)
        if ((ids < 0).any() or len(set(ids)) != len(ids) or pmf.shape[1] != bins
                or not np.isfinite(pmf).all() or (pmf < 0).any() or not np.allclose(pmf.sum(axis=1), 1.)):
            raise ValueError(f"Invalid archive rows for {name}")
        mass = np.zeros((len(frame), bins), dtype=np.float32)
        mass[ids] = pmf
        archived[name] = mass
    archived[hybrid.BLEND] = hybrid.pool_pair(archived[hybrid.XGB], archived[hybrid.STATIC],
        hybrid.SMOOTH.gnn_weight(hybrid.clock_slot(frame)))
    return archived


def variant_specs(design, groups, original, *, alternate_seed):
    cols = list(design)
    latent = [c for c in cols if groups[c] in ("Spatial attention", "GNN embeddings")]
    distributions = [c for c in cols if groups[c] == "GNN distribution statistics"]
    no_nwp = [c for c in cols if groups[c] != "NWP features"]
    no_attention = [c for c in cols if groups[c] != "Spatial attention"]
    no_embed = [c for c in cols if groups[c] != "GNN embeddings"]

    def spec(tree, selected=cols, weight=1., *, encoder="primary", direct=False, fraction=1., seed=None):
        return dict(tree=tree, columns=list(selected), weight=weight, encoder=encoder,
                    direct=direct, fraction=fraction, seed=seed)

    return {
        hybrid.V1: spec("v1", [c for c in cols if c not in latent]),
        hybrid.V2: spec("v2"),
        hybrid.V3: spec("v2", weight="smooth"),
        hybrid.V4: spec("v2", weight="regime"),
        hybrid.TIME: spec("v2", weight="time"),
        hybrid.FIXED: spec("v2", weight="fixed"),
        "Without embeddings": spec("no_embeddings", no_embed),
        "Without GNN quantile inputs": spec("no_quantiles", [c for c in cols if c not in distributions]),
        "Without attention": spec("no_attention", no_attention),
        "Without original XGBoost features": spec("no_original", [c for c in cols if c not in original]),
        "Without explicit NWP features": spec("no_nwp_features", no_nwp),
        "Without NWP inputs": spec("no_nwp", no_nwp, encoder="observation"),
        "Direct XGBoost with embeddings": spec("direct", direct=True),
        "V4 · Half correction dates": spec("half", weight="half_regime", fraction=.5),
        "V4 · Alternate seed": spec("alternate", weight="seed_regime", encoder="seed", seed=alternate_seed),
    }


def tree_predictions(frame, base, design, spec, mask, output, settings, config):
    import xgboost as xgb

    location = output / "models" / spec["tree"]
    times_path = location / "training.json"
    levels = settings["quantiles"]
    fit_days = sorted(frame.loc[mask, "day"].unique())
    if spec["fraction"] < 1:
        # Systematically thin dates across the same training period.
        fit_days = fit_days[::2]
        mask = mask & frame.day.isin(fit_days)
    fit = design.loc[mask, spec["columns"]]
    row_weights = day_weights(frame.loc[mask, "day"].to_numpy()) * len(fit)
    tree_config = config["trees"] | {"n_jobs": settings["threads"],
                                   "random_state": spec["seed"] or settings["seed"]}
    if times_path.is_file():
        trees = []
        for i in range(len(levels)):
            tree = xgb.Booster(params={"nthread": settings["threads"]})
            tree.load_model(location / f"{i:02d}.ubj")
            trees.append(tree)
        details = json.loads(times_path.read_text(encoding="utf-8"))
    else:
        LOG.info("Fitting %s on %d days (%d features)", spec["tree"], len(fit_days), fit.shape[1])
        started = perf_counter()
        trees = hybrid.residual_trees(fit, base.quantiles[mask], frame.loc[mask, "actual"].to_numpy(),
                                     row_weights, tree_config, levels, direct=spec["direct"])
        seconds = perf_counter() - started
        location.mkdir(parents=True, exist_ok=True)
        for i, tree in enumerate(trees):
            atomic(location / f"{i:02d}.ubj", lambda tmp: tmp.write_bytes(tree.save_raw(raw_format="ubj")))
        details = dict(tree=spec["tree"], training_seconds=seconds, days=len(fit_days), issues=len(fit),
                       features=fit.shape[1], bytes=sum(file.stat().st_size for file in location.glob("*.ubj")),
                       parameters=tree_config)
        save_json(times_path, details)
    delta = hybrid.predict_trees(trees, design[spec["columns"]])
    return delta, trees, details


def train_gates(frame, base, design, delta, mask, settings, penalty):
    rows = frame.loc[mask]
    weights = day_weights(rows.day.to_numpy())
    grid, losses = hybrid.weight_grid(rows, base.quantiles[mask], delta[mask], settings)
    fixed = float(grid[(weights @ losses).argmin()])
    kwargs = dict(penalty=penalty)
    return fixed, hybrid.fit_gate(design.loc[mask], grid, losses, weights, fixed, regime=False, **kwargs), \
        hybrid.fit_gate(design.loc[mask], grid, losses, weights, fixed, regime=True, **kwargs)


def run_models(lake, benchmark, output, settings, config, state, encoders):
    from .boosted_gnn_report import evaluate, measure_latency, summarize

    original, archived = archive_models(lake, benchmark, output, state["frame"], settings)
    full = state["frame"]
    use = full.day.ge(config["experiment"]["correction_start"])
    frame = full.loc[use].reset_index(drop=True)
    paths = state["paths"][0][use], state["paths"][1].loc[use].reset_index(drop=True)
    masks = {name: mask[use].to_numpy() for name, mask in state["masks"].items()}
    archive = {name: mass[use] for name, mass in archived.items()}
    manifest = dict(settings=settings, encoders=encoders, original_features=original, experiment=config,
                    recommended_benchmark=hybrid.BLEND)
    # Report experiments share the same issue keys, including fallback cohorts.
    banks, metadata = {}, {}
    for key, artifact in encoders.items():
        model = hybrid.Encoder(output / "models" / artifact, settings)
        q, trace = model.predict(frame, paths[0])
        anchors = hybrid.anchor_errors(frame, q, settings["quantiles"])
        base = hybrid.make_forecast(frame, q, np.zeros_like(q), 0., settings)
        design, groups = hybrid.features(frame, original, paths[1], q, base.pmf, trace, anchors, settings)
        banks[key] = base, design, trace, anchors
        if key == "primary":
            metadata = groups
            write(output, "error_anchors", anchors)
    base, design, trace, _ = banks["primary"]
    manifest["feature_groups"] = metadata
    specs = variant_specs(design, metadata, original, alternate_seed=config["experiment"]["alternate_seed"])
    penalty = config["experiment"]["gate_penalty"]
    gates, fitted, details = {}, {}, []
    forecasts = {hybrid.FROZEN: base}
    for name, spec in specs.items():
        baseline, table = banks[spec["encoder"]][:2]
        tree = spec["tree"]
        if tree not in fitted:
            delta, trees, stats = tree_predictions(frame, baseline, table, spec, masks["correction_fit"],
                                                   output, settings, config)
            fitted[tree] = delta, trees
            details.append(stats)
        delta, _ = fitted[tree]
        weight = spec["weight"]
        if tree == "v2" and name == hybrid.V2:
            fixed, gates["time"], gates["regime"] = train_gates(frame, baseline, table, delta, masks["gate_fit"],
                                                               settings, penalty)
        if weight in ("half_regime", "seed_regime"):
            _, _, gates[weight] = train_gates(frame, baseline, table, delta, masks["gate_fit"], settings, penalty)
        if weight == "fixed":
            spec["weight"] = weight = fixed
        if weight == "smooth":
            weight = 1 - hybrid.SMOOTH.gnn_weight(table.issue_slot)
        elif isinstance(weight, str):
            weight = hybrid.gate_weight(table, gates[weight])
        forecasts[name] = hybrid.make_forecast(frame, baseline.quantiles, delta, weight, settings, direct=spec["direct"])
    selector = masks["selection"] & archive[hybrid.XGB].any(axis=1) & archive[hybrid.STATIC].any(axis=1)
    validation = evaluate(frame, forecasts, archive, selector, settings)
    validation_summary = summarize(validation, ["model"])
    shortlist = validation_summary.loc[validation_summary.model.isin([hybrid.V1, hybrid.V2, hybrid.V3, hybrid.V4])]
    picked = shortlist.sort_values(["crps", "model"]).iloc[0]["model"]
    manifest.update(variants=specs, gates=gates, validation_selected=picked)
    save_json(output / "manifest.json", manifest)
    write(output, "validation", validation_summary)
    save_json(output / "training_costs.json", details)
    model = hybrid.BoostedGNN(output)
    model.trees.update((key, pair[1]) for key, pair in fitted.items())
    sample = np.flatnonzero(masks["test"] & archive[hybrid.XGB].any(axis=1))[0]
    latency = measure_latency(model, frame, paths, banks, sample)
    write(output, "latency", latency)

    # Split the gate-fit calendar as a stability diagnostic, keeping the official gate frozen.
    dates = sorted(frame.loc[masks["gate_fit"], "day"].unique())
    stability = []
    for label, half in (("Early fit half", frame.day.lt(dates[len(dates) // 2])),
                        ("Late fit half", frame.day.ge(dates[len(dates) // 2]))):
        _, _, gate = train_gates(frame, base, design, fitted["v2"][0], masks["gate_fit"] & half, settings, penalty)
        stability.append((label, hybrid.gate_weight(design, gate)))
    from .boosted_gnn_report import report
    report(output, model, frame, forecasts, archive, masks, design, trace, fitted["v2"][0], latency, stability)
    LOG.info("Saved the completed experiment to %s", output.resolve())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("encoders", "all"), default="all")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    benchmark = args.benchmark or args.lake / DEFAULT_BENCHMARK
    output = args.output or args.lake / DEFAULT_OUTPUT
    if output.resolve() == benchmark.resolve():
        raise ValueError("Hybrid outputs must be separate from the preserved benchmark")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    with FileLock(output / "run.lock"):
        settings, config, prepared = prepare_experiment(args.lake, benchmark, output, args.config)
        encoders = build_encoders(output, settings, config, prepared)
        if args.phase == "all":
            run_models(args.lake, benchmark, output, settings, config, prepared, encoders)


if __name__ == "__main__":
    main()
