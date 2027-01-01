"""Common-support scores, climate-date bootstrap, and shape diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..forecast.artifacts import json_write, write
from ..forecast.extended_metrics import KEY
from ..forecast.settlement_scores import score
from ..temperature import HIGH_COLUMNS
from .inputs import BASE, MARKET, XGB, aligned, read_inputs
from .settlement import normalize


LOSSES = ["crps", "bucket_brier", "bucket_log_loss", "threshold_brier", "rps", "absolute_error", "square_error"]
TRAJECTORY_CONTROLS = (BASE, XGB, "hrrr_lightgbm_latest_quantile")
SHAPE = ["p_up", "up_brier", "mean_error", "variance", "square_error", "skew", "tail_miss", "at_high",
         "adjacent_mass", "modes", "multimodal", "lower_tail_miss", "upper_tail_miss",
         "entropy", "boundary_mass", "width_90", "effective_size", "branch_brier", "branch_log_loss"]


def score_pmf(inputs, mass, ids):
    rows = inputs.rows.iloc[ids]
    grid = inputs.settlement.grid
    actual = rows.actual.to_numpy(int)
    anchors = np.floor(rows.observed_extreme.to_numpy())
    at = np.searchsorted(grid, anchors).clip(max=len(grid)-1)
    pmf = normalize(mass)
    original = score(rows[KEY + ["actual"]], pmf, inputs.settings,
                     fractions=np.random.default_rng(241).random(len(inputs.rows))[ids])
    output = original[[*KEY, "crps", "absolute_error", "square_error", "entropy", "pit", "mean_error",
                       "width_90", "std", "covered_90"]].copy()
    along = np.arange(len(ids))
    output["p_up"] = (pmf * (grid > anchors[:, None])).sum(axis=1)
    output["up_brier"] = (output.p_up.to_numpy() - (actual > anchors))**2
    output["up_observed"] = actual > anchors
    output["at_high"] = pmf[along, at]
    output["adjacent_mass"] = pmf[along, (at - 1).clip(0)] + pmf[along, (at + 1).clip(max=len(grid) - 1)]
    output["variance"] = original["std"]**2
    output["skew"] = (pmf * (grid - original["mean"].to_numpy()[:, None])**3).sum(axis=1) / (
        original["std"].to_numpy().clip(.1)**3)
    output["modes"] = ((pmf[:, 1:-1] > pmf[:, :-2] + .005) & (pmf[:, 1:-1] >= pmf[:, 2:] + .005)
                       & (pmf[:, 1:-1] >= .04)).sum(axis=1)
    output["multimodal"] = output.modes.ge(2)
    output["tail_miss"] = (~original.covered_90).astype(float)
    threshold = np.searchsorted(grid, inputs.settings["brier_thresholds_f"])
    cdf = pmf.cumsum(axis=1)
    output["lower_tail_miss"] = actual < grid[(cdf < .05).sum(axis=1).clip(max=len(grid)-1)]
    output["upper_tail_miss"] = actual > grid[(cdf < .95).sum(axis=1).clip(max=len(grid)-1)]
    output["threshold_brier"] = ((cdf[:, threshold] - (actual[:, None] <= grid[threshold]))**2).mean(axis=1)
    panel = inputs.contracts
    bucket = panel.aggregate(pmf, ids)
    winner = panel.winner[ids]
    listed = panel.audit.market_window.to_numpy()[ids] & (winner >= 0)
    complete = panel.audit.complete.to_numpy()[ids] & listed
    output["market_tv"] = np.where(complete, .5 * abs(bucket - panel.quotes[ids]).sum(axis=1), np.nan)
    win = np.eye(bucket.shape[1])[winner.clip(0)]
    output["listed"] = listed
    output["quoted"] = complete
    output["bucket_brier"] = np.where(listed, ((bucket - win)**2).sum(axis=1), np.nan)
    output["bucket_log_loss"] = np.where(listed, -np.log(bucket[along, winner.clip(0)].clip(1e-12)), np.nan)
    output["rps"] = np.where(listed, ((bucket.cumsum(axis=1) - win.cumsum(axis=1))**2).sum(axis=1), np.nan)
    output["boundary_mass"] = np.nan
    output["boundary_distance"] = np.nan
    for index, group in output.loc[listed].groupby(panel.group[ids][listed]):
        boundary = panel.listings[index][2][:-1] + .5
        edge = np.min(np.abs(grid[:, None] - boundary), axis=1)
        local = output.index.get_indexer(group.index)
        output.loc[group.index, "boundary_mass"] = pmf[local][:, edge <= .5].sum(axis=1)
        output.loc[group.index, "boundary_distance"] = abs(original["mean"].iloc[local].to_numpy()[:, None] -
                                                          boundary).min(axis=1)
    output["hour"] = rows.hour.to_numpy()
    output["season"] = rows.season.to_numpy()
    output["phase"] = rows.phase.to_numpy()
    count = panel.audit.n_contracts.to_numpy()[ids]
    return output, bucket, win, np.arange(bucket.shape[1]) < count[:, None]


def reliability_table(probability, truth, mask, dates, *, bins=10):
    weight = 1 / pd.Series(dates).map(pd.Series(dates).value_counts()).to_numpy()
    p, y = probability[mask], truth[mask]
    w = np.broadcast_to(weight[:, None], probability.shape)[mask]
    indices = (p * bins).astype(int).clip(0, bins - 1)
    records = []
    for i in np.unique(indices):
        selected = indices == i
        sampling = w[selected]
        records.append(dict(bin=int(i), opportunities=int(selected.sum()), weight=sampling.sum(),
                            forecast=np.average(p[selected], weights=sampling),
                            observed=np.average(y[selected], weights=sampling)))
    return pd.DataFrame(records, columns=["bin", "opportunities", "weight", "forecast", "observed"])


def reliability_stats(table):
    if table.empty:
        return dict(ece=np.nan, reliability=np.nan, resolution=np.nan, uncertainty=np.nan)
    normalized = table.weight / table.weight.sum()
    observed = normalized @ table.observed
    return dict(ece=normalized @ abs(table.forecast - table.observed),
                reliability=normalized @ (table.forecast - table.observed)**2,
                resolution=normalized @ (table.observed - observed)**2,
                uncertainty=observed * (1 - observed))


def summary(scores, group):
    columns = [key for key in [*LOSSES, *SHAPE] if key in scores]
    columns = list(dict.fromkeys(columns))
    daily = scores.groupby([*group, "day"], observed=True)[columns].mean()
    grouped = daily.groupby(level=group, observed=True)
    result = grouped.mean()
    result["days"] = grouped.size()
    result["issues"] = scores.groupby(group, observed=True).size()
    result["mae"] = result.pop("absolute_error")
    result["rmse"] = np.sqrt(result.pop("square_error"))
    return result.reset_index()


def pareto(frame):
    values = frame[["crps", "bucket_brier"]].to_numpy()
    dominates = (values[:, None, :] <= values).all(axis=2) & (values[:, None, :] < values).any(axis=2)
    return ~dominates.any(axis=0)


def select(summary_table):
    out = []
    for cohort, baseline in (("independent_ladders", BASE), ("market_matched", MARKET), ("trajectory_matched", BASE)):
        table = summary_table.loc[summary_table.cohort.eq(cohort) & summary_table.phase.eq("selection")
                                  & ~summary_table.oracle & ~summary_table.family.eq("Trajectory convergence")
                                  ].dropna(subset=["crps", "bucket_brier"])
        reference = table.loc[table.model.eq(baseline)]
        if reference.empty:
            continue
        reference = reference.iloc[0]
        for allowed in (0., .5, 1., 2.):
            feasible = table.loc[table.crps.le(reference.crps * (1 + allowed / 100))]
            row = feasible.sort_values(["bucket_brier", "crps", "model"]).iloc[0]
            out.append(dict(cohort=cohort, baseline=baseline, tolerance_pct=allowed, selected=row.model,
                            validation_crps=row.crps, validation_brier=row.bucket_brier))
    selected = pd.DataFrame(out)
    test = summary_table.loc[summary_table.phase.eq("test"), ["model", "cohort", "crps", "bucket_brier", "days", "issues"]]
    return selected.merge(test, left_on=["cohort", "selected"], right_on=["cohort", "model"], how="left").drop(columns="model")


def holm(values):
    p = np.asarray(values)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))).clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def bootstrap(candidate, reference, *, metric, draws=800, seed=19, block=7):
    joined = candidate[[*KEY, metric]].merge(reference[[*KEY, metric]], on=KEY, suffixes=("_model", "_base"),
                                             validate="one_to_one").dropna()
    date_groups = joined.groupby("day")
    daily = date_groups[[f"{metric}_model", f"{metric}_base"]].mean()
    diff = (daily.iloc[:, 0] - daily.iloc[:, 1]).to_numpy()
    if len(diff) < 8:
        return None
    block = min(len(diff), block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(diff) - block + 1, size=(draws, int(np.ceil(len(diff) / block))))
    blocks = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :len(diff)]
    samples = diff[blocks].mean(axis=1)
    observed = diff.mean()
    lo, hi = np.quantile(samples, [.025, .975])
    # Compare the observed mean with the centered paired bootstrap null.
    p = (1 + np.count_nonzero(abs(samples - observed) >= abs(observed))) / (draws + 1)
    return dict(metric=metric, delta=observed, lower=lo, upper=hi, p_value=p, baseline=daily.iloc[:, 1].mean(),
                days=len(diff), issues=len(joined))


def regime_dimensions(data):
    x, rows = data.weather, data.rows
    variables = pd.DataFrame(index=rows.index)
    variables["season"] = rows.season
    variables["regime"] = rows.regime
    variables["temperature"] = pd.cut(rows.observed_extreme, [-np.inf, 40, 60, 80, np.inf]).astype(str)
    variables["realized_upside"] = pd.cut(rows.actual - rows.observed_extreme,
                                          [-np.inf, 0, 2, 5, np.inf]).astype(str)
    variables["settlement_ambiguity"] = np.where(rows[HIGH_COLUMNS[4]].isna(), "unknown",
                                                np.where(rows[HIGH_COLUMNS[4]].gt(0), "two ASOS cells", "one ASOS cell"))
    variables["wind_direction"] = pd.cut(rows.KNYC__wind_from_deg % 360,
                                          [-.01, 90, 180, 270, 360], labels=["NE", "SE", "SW", "NW"]).astype(str)
    for key in ["KNYC__deficit", "KNYC__hours_since_peak", "nwp_disagreement", "clear_sky_solar_proxy",
                "KNYC__cloud", "KNYC__temp_change_180", "fundamental_entropy"]:
        values = x[key]
        cut = values.loc[rows.phase.eq("head")].quantile([.25, .75]).to_numpy()
        breaks = np.unique(np.r_[-np.inf, cut, np.inf])
        variables[key] = pd.cut(values, breaks).astype(str)
    return variables


def evaluate(lake, output):
    inputs = read_inputs(lake)
    metadata = pd.DataFrame([json.loads(path.read_text(encoding="utf-8"))
                             for path in sorted((output / "variants").glob("*.json"))])
    if metadata.empty:
        raise FileNotFoundError("Run the forecast experiments before scoring")
    metadata["parameters"] = metadata.parameters.map(json.dumps)
    write(output, "computational_performance", metadata)
    phases = inputs.rows.groupby("phase").agg(first_day=("day", "min"), last_day=("day", "max"),
                                                first_issue=("issue_at", "min"), last_label=("label_at", "max"),
                                                issues=("day", "size"), climate_days=("day", "nunique"))
    for left, right in [("head", "calibration"), ("calibration", "selection"), ("selection", "test")]:
        if not phases.at[left, "last_label"] < phases.at[right, "first_issue"]:
            raise ValueError(f"A climate-date label crosses the {left}/{right} boundary")
    json_write(output / "study_provenance.json", dict(snapshot=str(inputs.snapshot), folds=json.loads(
        phases.to_json(orient="index", date_format="iso")), settlement_grid=inputs.settlement.grid.tolist(),
        test_official_below_inferred_asos_issues=int((inputs.rows.actual.lt(inputs.rows[HIGH_COLUMNS[1]])
                                                    & inputs.rows.phase.eq("test")).sum()),
        rank_selection="chronological selection only", distribution_models=len(metadata)))
    observations = inputs.rows[KEY + ["actual", "observed_extreme", "observed_peak_at", "peak_timing",
                                    "running_high_observed_f", *HIGH_COLUMNS, "raw_hrrr", "raw_nbm"]]
    observations = observations.join(inputs.weather[inputs.weather.columns.difference(observations.columns)])
    write(output, "issues", observations)
    root = output / "predictions"
    variables = regime_dimensions(inputs)
    traj_common = None
    for model in metadata.loc[metadata.scope.eq("trajectory"), "model"]:
        keys = pd.read_parquet(root / f"{model}.parquet", columns=KEY)
        good = aligned(inputs.rows, keys) >= 0
        traj_common = good if traj_common is None else traj_common & good
    scopes = dict(zip(metadata.model, metadata.scope, strict=True))
    test_models, metric_tables, reliability, shape, slices, pit, hourly = {}, [], [], [], [], [], []
    for model, scope in scopes.items():
        archive = pd.read_parquet(root / f"{model}.parquet")
        ids = aligned(archive, inputs.rows)
        if (ids < 0).any():
            raise ValueError(f"Prediction outside audited issue panel for {model}")
        values, bucket, truth, valid = score_pmf(inputs, np.stack(archive.pmf), ids)
        for key in archive.columns.difference([*KEY, "phase", "pmf"]):
            values[key] = archive[key].to_numpy()
        if "branch_p_up" in values:
            probability = values.branch_p_up
            values["branch_brier"] = (probability - values.up_observed.astype(int))**2
            assigned = np.where(values.up_observed, probability, 1 - probability)
            values["branch_log_loss"] = -np.log(assigned.clip(1e-12))
        values["model"] = model
        values["effective_size"] = values.get("effective_size", np.nan)
        values["family"] = metadata.set_index("model").at[model, "family"]
        values["oracle"] = bool(metadata.set_index("model").at[model, "oracle"])
        masks = {}
        if scope == "weather":
            masks = {"temperature_all": np.ones(len(ids), bool), "independent_ladders": values.listed.to_numpy(),
                     "market_reproduction": values.quoted.to_numpy()}
        if scope == "market" or model in (BASE, MARKET):
            masks["market_matched"] = values.quoted.to_numpy()
        if model == MARKET:
            masks["market_reproduction"] = values.quoted.to_numpy()
        if traj_common is not None and (scope.startswith("trajectory") or model in TRAJECTORY_CONTROLS):
            masks["trajectory_matched"] = traj_common[ids] & values.listed.to_numpy()
            masks["trajectory_temperature"] = traj_common[ids]
        write(output / "scores", model, values)
        for cohort, mask in masks.items():
            if not mask.any():
                continue
            scored = values.loc[mask].copy()
            scored["cohort"] = cohort
            test = scored.loc[scored.phase.eq("test")]
            if cohort in ("independent_ladders", "market_matched", "trajectory_matched"):
                test_models[cohort, model] = test[[*KEY, *LOSSES, "hour", "season"]]
            rels = []
            for phase in ("test", "selection"):
                group = mask & values.listed.to_numpy() & values.phase.eq(phase).to_numpy()
                rel = reliability_table(bucket[group], truth[group], valid[group], values.day.to_numpy()[group])
                rels.append(dict(phase=phase, **reliability_stats(rel)))
                if not rel.empty and phase == "test":
                    reliability.append(rel.assign(model=model, cohort=cohort, kind="bucket"))
                    up = reliability_table(values.p_up.to_numpy()[group, None],
                                           values.up_observed.to_numpy()[group, None],
                                           np.ones((group.sum(), 1), bool), values.day.to_numpy()[group])
                    reliability.append(up.assign(model=model, cohort=cohort, kind="additional warming"))
            metric_tables.append(summary(scored, ["cohort", "phase", "model", "family", "oracle"]).merge(
                pd.DataFrame(rels), on="phase", validate="many_to_one"))
            if len(test) and cohort != "temperature_all":
                hourly.append(summary(test, ["cohort", "model", "hour"]))
                local = test.join(variables.iloc[ids].drop(columns="season"))
                local["boundary_bin"] = pd.cut(local.boundary_distance, [-np.inf, .25, .5, 1., np.inf]).astype(str)
                for field in [*variables.columns, "boundary_bin"]:
                    sliced = summary(local.rename(columns={field: "level"}), ["cohort", "model", "level"])
                    slices.append(sliced.assign(dimension=field))
                counts, edges = np.histogram(test.pit, bins=20, range=(0, 1))
                pit.append(pd.DataFrame(dict(model=model, cohort=cohort, lower=edges[:-1], upper=edges[1:], count=counts)))
                columns = [key for key in values if key.startswith("weight_")] + ["branch_p_up"]
                for column in set(columns).intersection(test.columns):
                    shape.append(test.groupby(["hour", "season"])[column].agg(["mean", "size"]).reset_index()
                                 .assign(model=model, cohort=cohort, quantity=column))
    metrics = pd.concat(metric_tables, ignore_index=True)
    metrics["pareto"] = False
    for _, group in metrics.loc[~metrics.oracle].dropna(subset=["crps", "bucket_brier"]).groupby(["cohort", "phase"]):
        metrics.loc[group.index, "pareto"] = pareto(group)
    comparisons = []
    for (cohort, model), test in test_models.items():
        baseline = MARKET if cohort == "market_matched" else BASE
        if model == baseline:
            continue
        control = test_models[cohort, baseline]
        for metric in ("crps", "bucket_brier"):
            result = bootstrap(test, control, metric=metric)
            if result:
                comparisons.append(dict(cohort=cohort, model=model, reference=baseline, **result))
    intervals = pd.DataFrame(comparisons)
    if len(intervals):
        eligible = ~intervals.model.isin(metadata.loc[metadata.oracle, "model"])
        intervals.loc[eligible, "holm_p"] = intervals.loc[eligible].groupby(["cohort", "metric"]).p_value.transform(holm)
        intervals["skill_pct"] = -100 * intervals.delta / intervals.baseline
    selection = select(metrics)
    checks = []
    for row in selection.drop_duplicates(["cohort", "selected"]).itertuples(index=False):
        if row.selected == row.baseline:
            continue
        candidate, reference = test_models[row.cohort, row.selected], test_models[row.cohort, row.baseline]
        truth = inputs.rows[KEY + ["actual", "observed_extreme"]]
        candidate = candidate.merge(truth, on=KEY, validate="one_to_one")
        primary = inputs.rows.loc[inputs.rows.phase.eq("head"), "actual"]
        lo, hi = primary.quantile([.05, .95])
        extreme = candidate.actual.lt(lo) | candidate.actual.gt(hi)
        more = [("extreme temperatures", candidate.loc[extreme]), ("excluding extremes", candidate.loc[~extreme])]
        more.extend((f"season {key}", group) for key, group in candidate.groupby("season"))
        more.extend((f"hour {key:g}", group) for key, group in candidate.groupby("hour"))
        for label, subset in more:
            for metric in ("crps", "bucket_brier"):
                result = bootstrap(subset, reference, metric=metric)
                if result is not None:
                    checks.append(dict(cohort=row.cohort, model=row.selected, slice=label, **result))
    tables = {"metrics": metrics, "selection": selection, "paired_intervals": intervals,
              "hourly": pd.concat(hourly), "conditional_regimes": pd.concat(slices),
              "reliability": pd.concat(reliability), "pit": pd.concat(pit)}
    if shape:
        tables["branch_and_component_diagnostics"] = pd.concat(shape)
    if checks:
        tables["robustness"] = pd.DataFrame(checks)
    for name, table in tables.items():
        write(output, name, table.reset_index(drop=True))
        if name in ("metrics", "selection", "paired_intervals"):
            table.to_csv(output / f"{name}.csv", index=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.lake, args.output or args.lake / "forecast/alternative_distributional/runs/stable_features")
