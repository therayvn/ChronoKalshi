"""Verify every forecast on the test issues shared with frozen Crazy 8."""

import numpy as np
import pandas as pd

from .clock_blend import CRAZY8
from .crazy8_benchmark import read_benchmark
from .deterministic_models import ABLATIONS, FAMILIES, NO_DISAGREEMENT, PRIMARY, slug
from .deterministic_nwp import SOURCES
from .distributions import settlement_bins
from .extended_metrics import KEY, block_indices, paired
from .full_gnn_report import score, support
from .run import write

FROZEN = "Existing Crazy 8"
DISAGREEMENT_BINS = [-np.inf, 2, 4, 6, np.inf]
DISAGREEMENT_LABELS = ["<2 °F", "2–<4 °F", "4–<6 °F", "≥6 °F"]
GROUPS = ("overall", "hour", "season", "horizon", "regime", "disagreement", "ifs_period")


def archived(lake, frame, settings):
    benchmark, mass, grid, _, _ = read_benchmark(lake)
    if not np.array_equal(grid, support(settings)):
        raise ValueError("Existing Crazy 8 uses a different settlement probability support")
    eligible = np.flatnonzero(frame.split.eq("test") & frame.actual.notna())
    keys = pd.MultiIndex.from_frame(frame.iloc[eligible][KEY])
    index = keys.get_indexer(pd.MultiIndex.from_frame(benchmark[KEY]))
    good = (index >= 0) & mass[CRAZY8].any(axis=1)
    ids = eligible[index[good]]
    if not np.array_equal(frame.actual.to_numpy()[ids], benchmark.actual.to_numpy()[good]):
        raise ValueError("Frozen Crazy 8 settlement labels differ on shared test keys")
    return ids, mass[CRAZY8][good]


def matched_test_mask(frame, frozen_ids):
    frozen_available = np.zeros(len(frame), dtype=bool)
    frozen_available[frozen_ids] = True
    source_available = frame[[f"{source}_available" for source in SOURCES]].all(axis=1)
    return (frame.split.eq("test") & frame.actual.notna() & source_available).to_numpy() & frozen_available


def verify(frame, ids, mass, settings, name, cohort, *, point=None):
    rows = frame.iloc[ids]
    columns = [*KEY, "actual", "hour", "season", "horizon", "regime", "disagreement",
               "disagreement_f", "ifs_period"]
    fractions = rows.pit_fraction.to_numpy()
    result = score(rows[columns], mass, settings, fractions=fractions).assign(model=name, cohort=cohort)
    if point is not None:
        error = point - rows.actual.to_numpy()
        result["absolute_error"] = abs(error)
        result["square_error"] = error**2
    thresholds = np.asarray(settings["brier_thresholds_f"])
    cdf = mass.cumsum(axis=1)
    index = thresholds - settings["outcome_min"] + 1
    probability = 1 - cdf[:, index]
    truth = rows.actual.to_numpy()[:, None] > thresholds
    result["brier"] = ((probability - truth) ** 2).mean(axis=1)
    probability_bin = np.minimum((probability * 10).astype(int), 9)
    reliab = pd.DataFrame({"threshold_f": np.tile(thresholds, len(rows)), "bin": probability_bin.ravel(),
                          "probability": probability.ravel(), "event": truth.ravel()})
    reliability = reliab.groupby(["threshold_f", "bin"], as_index=False).agg(
        issues=("event", "size"), mean_probability=("probability", "mean"), observed_frequency=("event", "mean"))
    reliability = reliability.assign(model=name, cohort=cohort)
    return result.drop(columns=["entropy"]), reliability


def summaries(scores):
    outcomes = []
    columns = ["crps", "brier", "absolute_error", "square_error", "std", "covered_50", "covered_80",
               "covered_90", "covered_95", "width_90"]
    for group in GROUPS:
        keys = ["cohort", "model", *([] if group == "overall" else [group])]
        daily = scores.groupby([*keys, "day"], observed=True)[columns].mean()
        grouped = daily.groupby(keys, observed=True)
        result = grouped.mean().assign(days=grouped.size())
        result["issues"] = scores.groupby(keys, observed=True).size()
        result["rmse"] = np.sqrt(result.pop("square_error"))
        result = result.reset_index().rename(columns={group: "slice", "absolute_error": "mae"})
        result["slice"] = "All" if group == "overall" else result["slice"].astype(str)
        outcomes.append(result.assign(group=group))
    return pd.concat(outcomes, ignore_index=True)


def comparisons(scores, settings):
    specs = [(FROZEN, f"{label} {family}", "existing benchmark")
             for label in PRIMARY for family in FAMILIES]
    specs += [(f"{label} {family}", f"Trio {family}", "standalone vs Trio")
              for label in ("IFS", "HRRR", "NBM") for family in FAMILIES]
    specs += [(f"{label} {family}", f"{NO_DISAGREEMENT} {family}", "drop one source")
              for label in ABLATIONS if label != NO_DISAGREEMENT for family in FAMILIES]
    specs += [(f"{NO_DISAGREEMENT} {family}", f"Trio {family}", "disagreement features") for family in FAMILIES]
    specs += [(f"Trio Residual ({source.upper()} baseline)", "Trio Residual", "residual baseline")
              for source in SOURCES]
    results = []
    for cohort, subset in scores.groupby("cohort", sort=False):
        groups = {name: rows for name, rows in subset.groupby("model", sort=False)}
        for reference, candidate, experiment in specs:
            if reference not in groups or candidate not in groups:
                continue
            first = max(groups[reference].day.min(), groups[candidate].day.min())
            last = min(groups[reference].day.max(), groups[candidate].day.max())
            if last < first:
                continue
            days = pd.date_range(first, last).strftime("%Y-%m-%d").to_numpy()
            draws = block_indices(days, settings)
            slices = (None, "disagreement") if experiment == "disagreement features" else (None,)
            for group in slices:
                for row in paired(groups[reference], groups[candidate], days, draws, group=group):
                    if row["dates"]:
                        results.append(row | {"reference": reference, "candidate": candidate, "study": experiment,
                                              "cohort": cohort, "group": group or "overall"})
    return pd.DataFrame(results, columns=[
        "window", "dates", "forecasts", "baseline_crps", "crps", "improvement", "pct", "low", "high",
        "pct_low", "pct_high", "reference", "candidate", "study", "cohort", "group",
    ])


def forecast_registry():
    registry = {f"{slug(label)}_{slug(family)}": f"{label} {family}"
                for label in (*PRIMARY, *ABLATIONS) for family in FAMILIES}
    registry.update({f"trio_residual_baseline_{name}": f"Trio Residual ({name.upper()} baseline)"
                     for name in SOURCES})
    return registry


def trained_forecasts(frame, output):
    index = pd.MultiIndex.from_frame(frame[KEY])
    registry = forecast_registry()
    predictions = output / "matched" / "predictions"
    for file in sorted(predictions.glob("*.parquet")):
        saved = pd.read_parquet(file)
        ids = index.get_indexer(pd.MultiIndex.from_frame(saved[KEY]))
        if (ids < 0).any() or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Forecast keys are not unique test keys in {file}")
        yield file.stem, (registry[file.stem], ids, np.stack(saved.pmf), None)


def raw_forecasts(frame, ids, settings):
    grid = support(settings)
    rows = frame.iloc[ids]
    for source in (*SOURCES, "consensus"):
        label = {"ifs": "IFS HRES", "hrrr": "HRRR", "nbm": "NBM NBH", "consensus": "Trio consensus"}[source]
        for tag, meaning in (("raw", "archived hours"), ("complete", "complete day")):
            if source == "consensus":
                point = rows[[f"{tag}_{name}" for name in SOURCES]].mean(axis=1, skipna=False).to_numpy()
            else:
                point = rows[f"{tag}_{source}"].to_numpy()
            if not np.isfinite(point).all():
                if tag == "raw":
                    raise ValueError(f"Raw {label} is missing on matched test issues")
                continue
            index = settlement_bins(point, grid[1], grid[-2]) - grid[0]
            mass = np.zeros((len(ids), len(grid)), dtype="float32")
            mass[np.arange(len(ids)), index] = 1.
            yield f"{tag}_{source}", (f"Raw {label} ({meaning})", ids, mass, point)


def report(lake, output, schedule, settings):
    frame = schedule.loc[schedule.split.eq("test") & schedule.actual.notna()].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No labeled held-out issues in the configured test period")
    frozen_ids, frozen_mass = archived(lake, frame, settings)
    test = matched_test_mask(frame, frozen_ids)
    common = np.flatnonzero(test)
    if not common.size:
        raise ValueError("No test issues have frozen Crazy 8 and all three NWP sources")
    frame["pit_fraction"] = np.random.default_rng(settings["seed"]).random(len(frame))
    frame["disagreement"] = pd.cut(frame.disagreement_f, DISAGREEMENT_BINS, labels=DISAGREEMENT_LABELS,
                                   right=False).cat.add_categories(["Missing"]).fillna("Missing")
    frame["ifs_period"] = np.select(
        [frame.ifs_basis.eq("retrospective"), frame.ifs_basis.eq("missing")],
        ["retrospective replay", "IFS unavailable"], default="operational archive")
    forecasts = dict(trained_forecasts(frame, output)) | dict(raw_forecasts(frame, common, settings))
    forecasts["existing_crazy_8"] = (FROZEN, frozen_ids, frozen_mass, None)
    all_scores, all_reliability, counts = [], [], []
    days = frame.day.iloc[common]
    for name, ids, mass, point in forecasts.values():
        mask = test[ids]
        if mask.sum() != len(common):
            raise ValueError(f"{name} is missing matched test predictions. Rerun training and evaluation.")
        rows, reliability = verify(frame, ids[mask], mass[mask], settings, name, "matched",
                                   point=point[mask] if point is not None else None)
        all_scores.append(rows)
        all_reliability.append(reliability)
        counts.append({"cohort": "matched", "model": name, "issues": len(common), "days": days.nunique(),
                       "first_day": days.min(), "last_day": days.max()})
    write(output, "evaluation_coverage", pd.DataFrame(counts))
    scores = pd.concat(all_scores, ignore_index=True)
    write(output, "scores", scores)
    write(output, "metrics", summaries(scores))
    write(output, "reliability", pd.concat(all_reliability, ignore_index=True))
    write(output, "paired_skill", comparisons(scores, settings))
    spread_scores = scores.loc[scores.disagreement_f.notna()]
    proxy = spread_scores.groupby(["model", "disagreement"], observed=True).agg(
        issues=("day", "size"), days=("day", "nunique"), mean_disagreement_f=("disagreement_f", "mean"),
        mean_absolute_error_f=("absolute_error", "mean"), mean_predictive_sd_f=("std", "mean"),
        mean_crps=("crps", "mean"), coverage_90=("covered_90", "mean")).reset_index()
    write(output, "uncertainty_proxy", proxy)
