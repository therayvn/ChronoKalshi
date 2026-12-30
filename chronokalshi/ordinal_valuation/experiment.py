"""Run the experimental valuation study against the audited local KNYC archive."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock
from joblib import dump, load

from ..forecast.artifacts import json_write, signature, write
from ..forecast.consolidated_evaluation import archive_root
from ..forecast.extended_metrics import KEY
from ..forecast.remaining_upside_run import read_pointer
from ..forecast.settlement_scores import support
from ..store import atomic
from ..temperature import HIGH_COLUMNS
from .calibration import SimplexCalibrator, blend_weight
from .data import BACKBONES, load_snapshot, market_inputs, meta_partitions, prepare_backbones
from .evaluation import ContractPanel, ScorePanel, paired_intervals, pareto, summarize
from .features import ThresholdFeatureBuilder, clock_groups
from .heads import HeadConfig, OrdinalPricingHead
from .probability import DistributionBlender, MonotonicSurvivalProjection, SettlementOperator, from_survival

LOG = logging.getLogger(__name__)
DEFAULT_OUTPUT = Path("forecast/ordinal_bucket_valuation")
TOLERANCES = (0., .005, .01, .02)
HEADS = {
    "v1_logistic": HeadConfig("logistic"),
    "v1_weighted": HeadConfig("logistic", weighted=True),
    "v2_tree": HeadConfig("tree"),
    "v2_unconstrained": HeadConfig("tree", constraints=False),
    "v3_neural": HeadConfig("neural", alpha=.01),
    "v3_threshold_brier": HeadConfig("neural", loss="brier", alpha=.01),
    "v3_bucket_only": HeadConfig("neural", loss="bucket", alpha=0., crps_weight=0.),
    "v3_joint_half_crps": HeadConfig("neural", loss="joint", alpha=.1, crps_weight=.5),
    "v3_joint_equal": HeadConfig("neural", loss="joint", alpha=.1),
    "v3_joint_anchor": HeadConfig("neural", loss="joint", alpha=1.),
    "v3_joint_double_crps": HeadConfig("neural", loss="joint", alpha=.1, crps_weight=2.),
    "v4_residual": HeadConfig("residual", alpha=.02),
    "v4_residual_light": HeadConfig("residual", alpha=.002),
    "v4_residual_strong": HeadConfig("residual", alpha=.2),
    "v4_monotone_residual": HeadConfig("monotone_residual", alpha=.2, loss="joint"),
}
CALIBRATORS = ("temperature", "clock_temperature", "isotonic", "dirichlet", "shrinkage", "conditional")
ABLATIONS = ("fundamental", "threshold", "running_high", "intraday", "mesonet", "nwp_disagreement", "rounding")
ARCHIVED = {"static_gnn": "trio_static_gnn_high", "trio_crazy_8": "trio_crazy_8_residual",
            "trio_crazy_8_high": "trio_crazy_8_high"}


class Experiment:
    def __init__(self, out, rows, grid, panel, parts, settings):
        self.out, self.rows, self.grid = out, rows, grid
        self.panel, self.parts, self.settings = panel, parts, settings
        self.scoring = ScorePanel(rows, grid, panel, settings["seed"])
        self.ids = np.flatnonzero(parts["calibration"] | parts["selection"] | parts["test"])
        self.hours = rows.issue_at.dt.tz_convert("America/New_York").dt.hour.to_numpy()
        self.high_age = rows["KNYC__hours_since_peak"].to_numpy()
        self.clock = clock_groups(self.hours)
        self.evidence = dict(estimated_low=rows[HIGH_COLUMNS[1]].to_numpy(),
                             estimated_high=rows[HIGH_COLUMNS[2]].to_numpy())
        self.settlement = SettlementOperator(grid)
        self.metadata = []

    def fit(self, name, factory):
        path = self.out / "models" / f"{name}.joblib"
        if path.is_file():
            return load(path)
        begin = perf_counter()
        fitted = factory()
        atomic(path, lambda stage: dump(fitted, stage, compress=2))
        LOG.info("Fitted %s in %.1f seconds", name, perf_counter() - begin)
        return fitted

    def emit(self, name, mass, *, backbone, stage, candidate=False, conditioned=False, raw=None, model=None):
        self.metadata.append(dict(model=name, backbone=backbone, stage=stage, candidate=candidate,
                                  conditioned=conditioned, architecture=model or name.split("_")[1]))
        directory = self.out / "predictions"
        keep = self.ids[np.isfinite(mass[self.ids]).all(axis=1)]
        pmf = mass[keep]
        cached = self.rows.iloc[keep][KEY].assign(issue_id=keep,
                                                   pmf=list(pmf.astype("float32")))
        if raw is not None:
            violations, count, largest = MonotonicSurvivalProjection.violations(raw[keep])
            cached = cached.assign(raw_survival=list(raw[keep].astype("float32")), violation_mass=violations,
                                   violation_count=count, maximum_violation=largest)
        write(directory, name, cached)
        entries = []
        for split in ("selection", "test"):
            ids = keep[self.parts[split][keep]]
            if len(ids):
                entries.append(self.scoring.frame(mass[ids], ids, name, split, raw_curve=None if raw is None else raw[ids])
                               .assign(issue_id=ids))
        if entries:
            write(self.out / "scores", name, pd.concat(entries, ignore_index=True))

    def ordinal(self, backbone, base, market):
        design = ThresholdFeatureBuilder(self.grid).transform(self.rows, base)
        target = design.threshold_targets(self.scoring.actual, self.grid)
        buckets = self.panel.bucket_target(base, design.active)
        train = np.flatnonzero(self.parts["head"])
        cal = np.flatnonzero(self.parts["calibration"])
        y = self.scoring.actual[cal]
        cal_args = dict(hours=self.hours[cal], days=self.rows.day.iloc[cal].to_numpy(),
                        fundamental=base[cal], high_age=self.high_age[cal])
        transform_args = dict(hours=self.hours, fundamental=base, high_age=self.high_age)
        objective = self.scoring.joint_objective(base[cal], cal)
        self.emit(backbone + "_fundamental", base, backbone=backbone, stage="fundamental", model="fundamental")
        for variant, config in HEADS.items():
            name = f"{backbone}_{variant}"
            head = self.fit(name, lambda: OrdinalPricingHead(config).fit(design, target, train, buckets))
            raw = head.predict(design)
            monotone = self.settlement.apply(from_survival(MonotonicSurvivalProjection.transform(raw)), base)
            self.emit(name, monotone, backbone=backbone, stage="projected", candidate=True)
            if variant in ("v1_logistic", "v2_tree", "v2_unconstrained", "v4_residual", "v3_neural",
                           "v4_monotone_residual"):
                self.emit(name + "_raw", from_survival(raw), backbone=backbone, stage="raw diagnostic", raw=raw)
            if variant == "v2_tree" and backbone == "lightgbm":
                ids = np.flatnonzero(self.parts["test"])[::8]
                contributions = head.correction_attributions(design, ids)
                active_survival = np.take_along_axis(design.base[ids], design.active[ids], axis=1)
                central = (active_survival > .05) & (active_survival < .95)
                features = [*head.names, "intercept_minus_backbone_logit"]
                active = contributions[central] if central.any() else contributions.reshape(-1, len(features))
                write(self.out, "correction_shap", pd.DataFrame({"feature": features, "mean_abs_logit": np.abs(active).mean(axis=0),
                                                               "mean_logit": active.mean(axis=0)}))
            if variant in ("v1_logistic", "v2_tree", "v3_neural", "v4_residual", "v4_monotone_residual"):
                self.calibrate_and_blend(name, variant, backbone, base, monotone, cal, y, cal_args, transform_args, objective)
        if backbone == "lightgbm":
            for group in ABLATIONS:
                name = f"{backbone}_v2_omit_{group}"
                head = self.fit(name, lambda: OrdinalPricingHead(HEADS["v2_tree"], omit=group)
                                .fit(design, target, train))
                pmf = self.settlement.apply(from_survival(MonotonicSurvivalProjection.transform(head.predict(design))), base)
                self.emit(name, pmf, backbone=backbone, stage="ablation", model="v2")
        del design
        self.market_variants(backbone, base, market, train, cal)

    def calibrate_and_blend(self, name, variant, backbone, base, monotone, cal, y, cal_args, transform_args, objective):
        evidence_cal = {key: values[cal] for key, values in self.evidence.items()}
        def settle(weight):
            return SettlementOperator(self.grid, weight).apply(monotone[cal], base[cal], **evidence_cal)
        weight = min((.2, .5, .8), key=lambda w: objective(settle(w)))
        operator = SettlementOperator(self.grid, weight)
        settled = operator.apply(monotone, base, **self.evidence)
        self.emit(name + "_settled", settled, backbone=backbone, stage="settlement", candidate=True)
        self.fit(name + "_settlement_operator", lambda: operator)
        methods = CALIBRATORS if variant in ("v2_tree", "v4_residual") else ("temperature",)
        for method in methods:
            tag = name + "_" + method
            cal_model = self.fit(tag, lambda: SimplexCalibrator(method, self.grid).fit(
                settled[cal], y, **cal_args, score=objective))
            pmf = self.settlement.apply(cal_model.transform(settled, **transform_args), base)
            self.emit(tag, pmf, backbone=backbone, stage="calibrated", candidate=True)
        if variant in ("v2_tree", "v4_residual"):
            weights = {"global": blend_weight(base[cal], settled[cal], self.scoring.threshold_truth[cal], score=objective)}
            for clock in np.unique(self.clock[cal]):
                ids = cal[self.clock[cal] == clock]
                score = self.scoring.joint_objective(base[ids], ids)
                estimate = blend_weight(base[ids], settled[ids], self.scoring.threshold_truth[ids], score=score)
                weights[clock] = (estimate * len(ids) + weights["global"] * 120) / (len(ids) + 120)
            for suffix, blend in [("fixed", DistributionBlender(weights["global"])),
                                  ("clock", DistributionBlender(weights))]:
                tag = name + "_v5_" + suffix
                pool = self.fit(tag, lambda: blend)
                self.emit(tag, pool.transform(base, settled, self.clock), backbone=backbone,
                          stage="blend", candidate=True, model="v5")

    def market_variants(self, backbone, base, market, train, cal):
        available = self.panel.complete
        if available[train].sum() < 50 or available[cal].sum() < 50:
            return
        design = ThresholdFeatureBuilder(self.grid).transform(self.rows, base, market=market,
                                                              market_context=self.panel.market_features())
        comparisons = [(f"{backbone}_market_conditioned", None)]
        if backbone == "lightgbm":
            comparisons.append((f"{backbone}_market_omit_market", "market"))
        for tag, omit in comparisons:
            head = self.fit(tag, lambda: OrdinalPricingHead(HEADS["v2_tree"], omit=omit).fit(
                design, design.threshold_targets(self.scoring.actual, self.grid), train[available[train]]))
            curve = head.predict(design)
            pmf = self.settlement.apply(from_survival(MonotonicSurvivalProjection.transform(curve)), base)
            pmf[~available] = np.nan
            self.emit(tag, pmf, backbone=backbone, stage="market conditioned" if omit is None else "ablation",
                      conditioned=True, model="v2")
        ids = cal[available[cal]]
        weight = blend_weight(base[ids], market[ids], self.scoring.threshold_truth[ids],
                              score=self.scoring.joint_objective(base[ids], ids))
        tag = f"{backbone}_market_blend"
        blend = self.fit(tag, lambda: DistributionBlender(weight))
        pmf = blend.transform(base, market)
        self.emit(tag, pmf, backbone=backbone, stage="market blend", conditioned=True, model="v5")

    def retrospective(self, lake, run):
        archive = archive_root(lake) / "forecast/remaining_upside_precision"
        for name, stem in ARCHIVED.items():
            if not (archive / "latest.json").is_file():
                continue
            root = read_pointer(archive)
            path = root / "predictions" / (stem + ".parquet")
            if not path.is_file():
                continue
            ids, pmf = align_pmf(self.rows, pd.read_parquet(path), len(self.grid))
            pmf[~self.parts["test"]] = np.nan
            self.emit(name, pmf, backbone="retired_trio", stage="retrospective", model=name)
        for engine in BACKBONES:
            path = run / "predictions" / f"trio_{engine}_high_hurdle.parquet"
            if path.is_file():
                _, pmf = align_pmf(self.rows, pd.read_parquet(path), len(self.grid))
                self.emit(f"trio_{engine}_fundamental", pmf, backbone="trio", stage="retrospective", model=engine)


def align_pmf(rows, predictions, width):
    keys = pd.MultiIndex.from_frame(rows[KEY])
    target = keys.get_indexer(pd.MultiIndex.from_frame(predictions[KEY]))
    valid = target >= 0
    ids = target[valid]
    values = np.stack(predictions.pmf[valid])
    if (len(np.unique(ids)) != len(ids) or values.shape != (len(ids), width)
            or not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1., atol=2e-6)):
        raise ValueError("Incompatible cached probabilities")
    if "actual" in predictions and not np.array_equal(rows.actual.to_numpy()[ids], predictions.actual[valid]):
        raise ValueError("Cached outcomes disagree with the official settlement")
    pmf = np.full((len(rows), width), np.nan)
    pmf[ids] = values / values.sum(axis=1, keepdims=True, dtype=float)
    return ids, pmf


def decisions(selection, metadata):
    scored = selection.merge(metadata, on="model", validate="many_to_one")
    result = []
    for backbone in BACKBONES:
        reference = scored.loc[scored.model.eq(backbone + "_fundamental")].iloc[0]
        universe = scored.loc[scored.backbone.eq(backbone) & scored.candidate]
        for tolerance in TOLERANCES:
            eligible = universe.loc[universe.crps.le(reference.crps * (1 + tolerance)) &
                                    universe.bucket_brier.lt(reference.bucket_brier)]
            best = reference if eligible.empty else eligible.sort_values(["bucket_brier", "crps", "model"]).iloc[0]
            result.append(dict(backbone=backbone, tolerance=tolerance, reference=reference.model,
                               selected=best.model, selection_crps=best.crps, selection_bucket_brier=best.bucket_brier,
                               selection_crps_delta=best.crps - reference.crps,
                               selection_bucket_brier_delta=best.bucket_brier - reference.bucket_brier))
    return pd.DataFrame(result)


def evaluate_experiment(experiment):
    from .diagnostics import study_diagnostics

    root, settings = experiment.out, experiment.settings
    meta = pd.DataFrame(experiment.metadata)
    write(root, "models", meta)
    scores = pd.concat([pd.read_parquet(root / "scores" / f"{name}.parquet") for name in meta.model
                        if (root / "scores" / f"{name}.parquet").is_file()], ignore_index=True)
    independent = scores.merge(meta[["model", "backbone", "stage", "conditioned"]], on="model", validate="many_to_one")
    independent = independent.loc[independent.backbone.isin(BACKBONES) & ~independent.conditioned]
    matched = independent.loc[experiment.panel.listed[independent.issue_id]]
    selection = summarize(matched.loc[matched.split.eq("selection")])
    selected = decisions(selection, meta)
    write(root, "selection", selected)
    coverage = []
    indexed = scores.set_index("issue_id")
    for key, subset in [
        ("independent_ladders", matched[["issue_id", "model", "split", "day", *KEY[1:]]]),
        ("all_models_market_match", scores.loc[scores.market_complete & scores.split.eq("test")]),
        ("independent_all_issues", independent),
    ]:
        for split, snapshot in subset.groupby("split"):
            counts = snapshot.groupby("issue_id").model.nunique()
            shared = counts.index[counts.eq(snapshot.model.nunique())]
            sample = snapshot if key != "all_models_market_match" else snapshot.loc[snapshot.issue_id.isin(shared)]
            coverage.append(dict(cohort=key, split=split, issues=sample.issue_id.nunique(),
                                 dates=sample.day.nunique(), first_day=sample.day.min(), last_day=sample.day.max()))
            full = indexed.loc[sample.issue_id.unique()].reset_index()
            full = full.loc[full.split.eq(split) & full.model.isin(snapshot.model.unique())]
            if key != "all_models_market_match":
                full = full.loc[~full.model.isin(meta.loc[meta.conditioned, "model"])]
            summary = summarize(full).assign(cohort=key)
            parts = []
            for backbone, summaries in summary.merge(meta[["model", "backbone", "candidate", "stage"]], on="model").groupby("backbone"):
                eligible = summaries.candidate | summaries.stage.eq("fundamental")
                summaries["pareto"] = False
                summaries.loc[eligible, "pareto"] = pareto(summaries.loc[eligible])
                parts.append(summaries)
            if parts:
                write(root, f"summary_{key}_{split}", pd.concat(parts, ignore_index=True))
            if key == "all_models_market_match":
                write(root, "matched_scores", full)
    write(root, "cohort_coverage", pd.DataFrame(coverage))
    comparisons = list(dict.fromkeys(zip(selected.reference, selected.selected, strict=True)))
    comparisons += [(f"{engine}_fundamental", f"{engine}_{variant}") for engine in BACKBONES
                    for variant in ("v1_logistic", "v2_tree", "v3_neural", "v4_residual", "v4_residual_v5_clock")]
    independent_test = matched.loc[matched.split.eq("test")]
    effect = paired_intervals(independent_test, comparisons, settings)
    write(root, "paired_test", effect)
    joint = independent_test.groupby(["model", "day"])[["crps", "bucket_brier"]].mean().groupby("model").mean()
    for column in ("crps", "bucket_brier"):
        selected[f"test_{column}"] = selected.selected.map(joint[column])
        selected[f"test_{column}_delta"] = selected[f"test_{column}"] - selected.reference.map(joint[column])
    write(root, "selection_with_test", selected)
    study_diagnostics(experiment, meta, selected)


def run(lake, output):
    start = perf_counter()
    cache = prepare_backbones(lake, output)
    source, rows, settings, audit = load_snapshot(lake)
    grid = support(settings)
    inputs = sorted((lake / "forecast/kalshi_market_evaluation").glob("settlement_*audit.parquet"))
    inputs.append(lake / "forecast/kalshi_market_evaluation/hourly_contract_prices.parquet")
    fingerprint = signature([*Path(__file__).parent.glob("*.py"), *inputs, *[cache.root / f"{key}.parquet" for key in BACKBONES]])
    root = output / "runs" / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "workflow.lock"):
        if (root / "completed.json").is_file():
            json_write(output / "latest.json", {"run": root.relative_to(output).as_posix()})
            return root
        earliest = max(cache.predictions(key).day.min() for key in BACKBONES)
        rows = rows.loc[rows.day.ge(earliest)].reset_index(drop=True)
        panel = ContractPanel(grid, market_inputs(lake, rows, grid))
        parts = meta_partitions(rows, settings["test_start"])
        study = Experiment(root, rows, grid, panel, parts, settings)
        schedule = rows.assign(issue_id=np.arange(len(rows)), phase="purged", listed=panel.listed, quote_complete=panel.complete,
                               hour_et=study.hours, clock_group=study.clock)
        for name, ids in parts.items():
            schedule.loc[ids, "phase"] = name
        write(root, "issues", schedule)
        write(root, "ladders", rows[KEY].assign(issue_id=np.arange(len(rows)), lower=list(panel.lower),
            upper=list(panel.upper), winner=panel.winner, probability=list(panel.market)))
        json_write(root / "input_audit.json", {
            "snapshot": str(source), "snapshot_audit": str(audit), "backbone_cache": str(cache.root),
            "grid": grid.tolist(), "primary_release_basis": "HRRR estimated release lag; NBM archive modification",
            "excluded_inputs": ["retrospective IFS and any IFS-dependent training", "order-book depth",
                                "future observations, realized peak time and market outcomes as predictors"],
            "splits": {name: {"first": str(rows.day[mask].min()), "last": str(rows.day[mask].max()),
                               "issues": int(mask.sum()), "days": rows.day[mask].nunique()} for name, mask in parts.items()},
            "probability": "Bucket Brier is sum over buckets, averaging issue scores by date.",
            "market_reconstruction": "Uniform finite buckets and geometric tails with successive-cell ratio 0.65.",
        })
        market = panel.reconstruct_market()
        counts = np.bincount(study.scoring.actual[parts["head"]] - grid[0], minlength=len(grid)) + .15
        study.emit("kalshi_market", market, backbone="market", stage="market baseline", conditioned=True, model="market")
        study.emit("kalshi_climate_allocation", panel.reconstruct_market(counts), backbone="market",
                   stage="market reconstruction sensitivity", conditioned=True, model="market")
        for engine in BACKBONES:
            ids, base = align_pmf(rows, cache.predictions(engine), len(grid))
            if len(ids) != len(rows):
                raise ValueError("The backbone cache does not cover every issue in the common study window")
            study.ordinal(engine, base, market)
        study.retrospective(lake, source)
        evaluate_experiment(study)
        json_write(root / "completed.json", {"seconds": perf_counter() - start})
        json_write(output / "latest.json", {"run": root.relative_to(output).as_posix()})
    return root


def resume_diagnostics(lake, output, root):
    """Regenerate reports from a run that already scored its validation and test forecasts."""
    from .diagnostics import study_diagnostics

    audit = json.loads((root / "input_audit.json").read_text(encoding="utf-8"))
    settings = json.loads((Path(audit["snapshot"]) / "configuration.json").read_text(encoding="utf-8"))["settings"]
    grid = np.asarray(audit["grid"])
    rows = pd.read_parquet(root / "issues.parquet")
    panel = ContractPanel(grid, market_inputs(lake, rows, grid))
    if not np.array_equal(panel.listed, rows.listed) or not np.array_equal(panel.complete, rows.quote_complete):
        raise ValueError("Market coverage changed since scoring; start a new experiment")
    parts = {name: rows.phase.eq(name).to_numpy() for name in ("head", "calibration", "selection", "test")}
    study = Experiment(root, rows, grid, panel, parts, settings)
    with FileLock(root / "workflow.lock"):
        meta = pd.read_parquet(root / "models.parquet")
        selection = pd.read_parquet(root / "selection_with_test.parquet")
        study_diagnostics(study, meta, selection)
        if not (root / "completed.json").is_file():
            json_write(root / "completed.json", {"diagnostics_resumed": True})
        json_write(output / "latest.json", {"run": root.resolve().relative_to(output.resolve()).as_posix()})
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-diagnostics", type=Path, metavar="RUN", help="Rebuild diagnostics from saved scores")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = args.output or args.lake / DEFAULT_OUTPUT
    result = (resume_diagnostics(args.lake, output, args.resume_diagnostics) if args.resume_diagnostics
              else run(args.lake, output))
    print(result.resolve())
