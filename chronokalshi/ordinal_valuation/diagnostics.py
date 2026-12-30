"""Case selection, scoring attribution, reliability and indicative execution."""

import numpy as np
import pandas as pd

from ..forecast.artifacts import json_write, write
from ..forecast.extended_metrics import KEY
from ..temperature import HIGH_COLUMNS
from .evaluation import paired_intervals, reliability, summarize
from .execution import ExecutionValuationGate, FeeScenario, bucket_sensitivity
from .probability import BucketLadder, BucketValuationEngine, survival


def forecast(root, model, count, width):
    prediction = pd.read_parquet(root / "predictions" / f"{model}.parquet", columns=["issue_id", "pmf"])
    result = np.full((count, width), np.nan)
    result[prediction.issue_id] = np.stack(prediction.pmf)
    return result


def calibration_tables(study, meta):
    figures, decomposition, frequencies, violations = [], [], [], []
    root, panel = study.out, study.panel
    for model in meta.model:
        fields = ["issue_id", "pmf"]
        if meta.set_index("model").loc[model, "stage"] == "raw diagnostic":
            fields.extend(("violation_mass", "violation_count", "maximum_violation"))
        pred = pd.read_parquet(root / "predictions" / f"{model}.parquet", columns=fields)
        for cohort in ("market matched", "independent ladders"):
            mask = study.parts["test"] & (panel.complete if cohort == "market matched" else panel.listed)
            pred_test = pred.loc[mask[pred.issue_id]]
            if pred_test.empty:
                continue
            ids = pred_test.issue_id.to_numpy()
            mass = np.stack(pred_test.pmf)
            if "violation_count" in pred_test:
                count = pred_test.violation_count
                violations.append(dict(model=model, cohort=cohort, fraction_violating=count.gt(0).mean(),
                                       mean_violation_mass=pred_test.violation_mass.mean(),
                                       maximum_violation=pred_test.maximum_violation.max(), issues=len(ids)))
                continue
            bucket = panel.bucket_mass(mass, ids)
            active = panel.present[ids]
            pp, yy = survival(mass), study.scoring.threshold_truth[ids]
            for scope, probability, observed in [("bucket", bucket[active], panel.truth[ids][active]),
                                                 ("exceedance", pp, yy)]:
                binned, metrics = reliability(probability, observed)
                figures.append(binned.assign(model=model, cohort=cohort, scope=scope,
                                             stratum="all", value="all"))
                decomposition.append(dict(model=model, cohort=cohort, scope=scope, **metrics))
            if cohort != "market matched":
                continue
            clock = study.hours[ids]
            relevant = np.abs(study.grid[1:] - study.rows.observed_extreme.to_numpy()[ids, None]) <= 4.
            distance = study.grid[1:] - study.rows.observed_extreme.to_numpy()[ids, None]
            for hour in np.unique(clock):
                local = clock == hour
                binned, _ = reliability(bucket[local][active[local]], panel.truth[ids[local]][active[local]])
                figures.append(binned.assign(model=model, cohort=cohort, scope="bucket",
                                             stratum="hour", value=str(hour)))
            for label, local in [("at or below high", relevant & (distance <= 0)),
                                 ("0 to 2 F above", relevant & (distance > 0) & (distance <= 2)),
                                 ("2 to 4 F above", relevant & (distance > 2))]:
                binned, _ = reliability(pp[local], yy[local])
                figures.append(binned.assign(model=model, cohort=cohort, scope="exceedance",
                                             stratum="distance from inferred high", value=label))
            low, high = panel.lower[ids], panel.upper[ids]
            kind = np.where(np.isneginf(low), "lower tail", np.where(np.isposinf(high), "upper tail", "interior"))
            for label in ("lower tail", "interior", "upper tail"):
                slot = active & (kind == label)
                valid_width = np.where(np.isfinite(high - low), high - low + 1, 0)
                for width in np.unique(valid_width[slot]):
                    match = slot & (valid_width == width)
                    p, y = bucket[match], panel.truth[ids][match]
                    frequencies.append(dict(model=model, bucket_kind=label, width_f=width or np.nan,
                                            contracts=len(p), predicted=p.mean(), realized=y.mean(),
                                            component_brier=np.square(p - y).mean(), bias=(p - y).mean()))
    for name, records in [("reliability", figures), ("calibration_decomposition", decomposition),
                          ("bucket_frequencies", frequencies), ("monotonicity", violations)]:
        if records:
            write(root, name, pd.concat(records, ignore_index=True) if isinstance(records[0], pd.DataFrame)
                  else pd.DataFrame(records))


def attribution(study, scored, chosen):
    available = [*KEY, "hour_et", "clock_group", "minutes_left", "observed_extreme",
                 "running_high_observed_f", "KNYC__hours_since_peak", "peak_timing", HIGH_COLUMNS[4],
                 "raw_hrrr", "raw_nbm", "actual"]
    issues = pd.read_parquet(study.out / "issues.parquet", columns=available)
    table = scored.merge(issues, on=KEY, validate="many_to_one")
    season = pd.to_datetime(table.day).dt.month
    table["season"] = np.select([season.isin([12, 1, 2]), season.isin([3, 4, 5]), season.isin([6, 7, 8])],
                                ["winter", "spring", "summer"], default="fall")
    table["remaining_hours"] = pd.cut(table.minutes_left / 60, [-1, 3, 6, 12, 18, 24], include_lowest=True).astype(str)
    table["high_age_hours"] = pd.cut(table["KNYC__hours_since_peak"], [-1, 1, 3, 6, 24]).astype(str)
    table["nwp_disagreement"] = pd.cut((table.raw_hrrr - table.raw_nbm).abs(), [-.01, 1, 2, 4, np.inf]).astype(str)
    table["rounding"] = np.select([table[HIGH_COLUMNS[4]].gt(0), table[HIGH_COLUMNS[4]].eq(0)],
                                  ["ambiguous", "single cell"], default="unknown")
    for column, edges in {"forecast_boundary_distance": [0, .5, 1, 2, 5, np.inf],
                          "actual_boundary_distance": [0, .5, 1.5, 3.5, np.inf],
                          "near_boundary_mass": [0, .1, .25, .5, .75, 1.001],
                          "spread": [0, .5, 1, 2, 4, np.inf]}.items():
        table[column + "_bin"] = pd.cut(table[column], edges, include_lowest=True).astype(str)
    columns = ["hour_et", "clock_group", "remaining_hours", "high_age_hours", "peak_timing", "season",
               "forecast_boundary_distance_bin", "actual_boundary_distance_bin", "near_boundary_mass_bin",
               "spread_bin", "nwp_disagreement", "rounding"]
    table[columns] = table[columns].astype(str)
    strata = [summarize(table, by=("model", column)).rename(columns={column: "group"}).assign(diagnostic=column)
              for column in columns]
    write(study.out, "diagnostic_slices", pd.concat(strata, ignore_index=True))
    reference = "lightgbm_fundamental"
    # Use a fixed calibrated model for the cases when the winner has no fitted calibration.
    stage = pd.read_parquet(study.out / "models.parquet").set_index("model").stage
    case_model = chosen if stage[chosen] == "calibrated" else "lightgbm_v4_residual_temperature"
    baseline = table.loc[table.model.eq(reference)].set_index(KEY)
    candidate = table.loc[table.model.eq(case_model)].set_index(KEY)
    delta = candidate[["crps", "bucket_brier"]].subtract(baseline[["crps", "bucket_brier"]]).dropna()
    ids = candidate.issue_id.reindex(delta.index).to_numpy()
    shape = (len(study.rows), len(study.grid))
    base = forecast(study.out, reference, *shape)[ids]
    corrected = forecast(study.out, case_model, *shape)[ids]
    delta["size"] = delta.crps.abs() + delta.bucket_brier.abs()
    delta["ordinal_total_variation"] = .5 * np.abs(corrected - base).sum(axis=1)
    records = []
    for label, mask in {
        "Both improve": delta.crps.lt(0) & delta.bucket_brier.lt(0),
        "CRPS improves and bucket Brier worsens": delta.crps.lt(0) & delta.bucket_brier.gt(0),
        "Bucket Brier improves and CRPS worsens": delta.crps.gt(0) & delta.bucket_brier.lt(0),
        "Both worsen": delta.crps.gt(0) & delta.bucket_brier.gt(0),
        "Large ordinal correction": delta.ordinal_total_variation.eq(delta.ordinal_total_variation.max()),
    }.items():
        if mask.any():
            records.append(delta.loc[mask].nlargest(1, "size").reset_index().assign(
                diagnostic=label, model=case_model))
    rounding_model = "lightgbm_v1_logistic_temperature"
    ambiguous = table.loc[table.model.eq(rounding_model) & table.rounding.eq("ambiguous")].set_index(KEY)
    if not ambiguous.empty:
        ambiguity_ids = ambiguous.issue_id.to_numpy()
        projected = forecast(study.out, "lightgbm_v1_logistic", *shape)[ambiguity_ids]
        settled = forecast(study.out, "lightgbm_v1_logistic_settled", *shape)[ambiguity_ids]
        change = np.abs(study.panel.bucket_mass(projected - settled, ambiguity_ids)).max(axis=1)
        i = change.argmax()
        case = ambiguous.iloc[[i]][["crps", "bucket_brier"]]
        case = case.subtract(baseline[["crps", "bucket_brier"]].loc[case.index])
        records.append(case.reset_index().assign(diagnostic="Ambiguous ASOS rounding", model=rounding_model,
                                                 settlement_bucket_change=change[i]))
    if records:
        write(study.out, "cases", pd.concat(records, ignore_index=True))


def indicative_execution(study, model):
    panel, root = study.panel, study.out
    mass = forecast(root, model, len(study.rows), len(study.grid))
    probability = panel.bucket_mass(mass, slice(None))
    cal = np.flatnonzero(study.parts["calibration"] & panel.listed)
    active = panel.present[cal]
    stats, _ = reliability(probability[cal][active], panel.truth[cal][active])
    uncertainty = np.full(10, .10)
    pos = stats.bin.to_numpy(dtype=int)
    # Conservative indicative buffer using the number of independent calibration dates.
    independent_days = study.rows.day.iloc[cal].nunique()
    effective = np.minimum(stats["count"].to_numpy(), independent_days).clip(1)
    uncertainty[pos] = abs(stats.probability - stats.observed) + 1.96 * np.sqrt(.25 / effective)
    root_fee = FeeScenario(taker_rate=.07, maker_rate=.0175, slippage=.01)
    gate = ExecutionValuationGate(root_fee)
    engine = BucketValuationEngine(study.settlement)
    results = []
    for group, (_, low, high, _, tickers) in enumerate(panel.listings):
        ids = np.flatnonzero(study.parts["test"] & panel.listed & (panel.group == group))
        if not len(ids):
            continue
        quote = panel.book[ids, :len(low)]
        p = probability[ids, :len(low)].clip(0, 1)
        scenarios = bucket_sensitivity(engine, mass[ids], BucketLadder(low, high, tickers),
                                       **{key: values[ids] for key, values in study.evidence.items()})
        cal_slack = uncertainty[np.floor(p * 10).astype(int).clip(0, 9)]
        value = gate.value(p, quote[..., 0], quote[..., 1], downside=scenarios["downside"],
                           upside=scenarios["upside"], calibration_uncertainty=cal_slack)
        rows = study.rows.iloc[np.repeat(ids, len(low) * 2)][KEY].reset_index(drop=True)
        rows = rows.assign(model=model, side=np.tile(["YES", "NO"], len(ids) * len(low)),
                           ticker=np.tile(np.repeat(tickers, 2), len(ids)),
                           hour_et=np.repeat(study.hours[ids], len(low) * 2),
                           spread=np.repeat((quote[..., 1] - quote[..., 0]).ravel(), 2),
                           temperature_delta=np.stack([scenarios["delta"], -scenarios["delta"]], axis=-1).ravel(),
                           sensitivity=np.repeat(scenarios["max_change"].ravel(), 2),
                           calibration_buffer=np.repeat(cal_slack.ravel(), 2))
        for name, values in value.items():
            rows[name] = values.ravel()
        for name, values in scenarios["scenarios"].items():
            rows[name] = np.stack([values - p, p - values], axis=-1).ravel()
        results.append(rows.loc[rows.quote.notna()])
    if results:
        table = pd.concat(results, ignore_index=True)
        write(root, "indicative_execution", table)
    json_write(root / "execution_coverage.json", {
        "model": model, "status": "Indicative only; no standing depth or confirmed fills in this archive.",
        "eligible_quote_sides": int(sum(map(len, results))), "quantity": 1,
        "assumptions": {"taker_fee_coefficient": root_fee.taker_rate, "maker_fee_coefficient": root_fee.maker_rate,
                        "slippage": root_fee.slippage, "tick": root_fee.tick},
        "fees_scope": "Scenario coefficients; executable analysis requires the dated market fee and tick schedule.",
    })


def subgroup_intervals(root, meta, settings):
    matched = pd.read_parquet(root / "matched_scores.parquet", columns=[*KEY, "model", "crps",
                                                                       "bucket_brier", "threshold_brier"])
    market = [("kalshi_market", name) for name in meta.loc[meta.stage.isin(
        ("fundamental", "market conditioned", "market blend", "market reconstruction sensitivity")), "model"]]
    market += [("lightgbm_market_omit_market", "lightgbm_market_conditioned")]
    write(root, "paired_market", paired_intervals(matched, market, settings))

    ablations = meta.loc[meta.model.str.startswith("lightgbm_v2_omit_"), "model"].tolist()
    reference = "lightgbm_v2_tree"
    scores = pd.concat([pd.read_parquet(root / "scores" / f"{model}.parquet",
                                       columns=[*KEY, "model", "crps", "bucket_brier", "threshold_brier", "issue_id"],
                                       filters=[("split", "==", "test")]) for model in [reference, *ablations]])
    listed = pd.read_parquet(root / "issues.parquet", columns=["issue_id", "listed"]).set_index("issue_id").listed
    scores = scores.loc[scores.issue_id.map(listed)]
    write(root, "paired_ablation", paired_intervals(scores, [(reference, name) for name in ablations], settings))


def study_diagnostics(study, meta, selection):
    root = study.out
    scored = pd.read_parquet(root / "matched_scores.parquet")
    chosen = selection.loc[selection.backbone.eq("lightgbm") & selection.tolerance.eq(.01), "selected"].iat[0]
    calibration_tables(study, meta)
    attribution(study, scored, chosen)
    indicative_execution(study, chosen)
    subgroup_intervals(root, meta, study.settings)
    paired = pd.read_parquet(root / "paired_test.parquet")
    shortlist = selection.loc[selection.tolerance.le(.01) & selection.selected.ne(selection.reference)]
    verified = []
    for row in shortlist.itertuples():
        effect = paired.loc[paired.model.eq(row.selected) & paired.reference.eq(row.reference)]
        upper_brier = effect.loc[effect.metric.eq("bucket_brier"), "upper_95"].iat[0]
        prior = row.selection_crps - row.selection_crps_delta
        deltas_pass = row.test_crps_delta <= row.tolerance * (row.test_crps - row.test_crps_delta)
        if np.isfinite(prior) and deltas_pass and upper_brier < 0:
            verified.append(row.selected)
    verified = list(dict.fromkeys(verified))
    text = ("Validation-selected candidates passed the held-out bucket Brier and CRPS screen: " + ", ".join(verified)
            if verified else "Retain the fundamental backbone. No selected candidate cleared the paired bucket Brier "
            "and CRPS screen at a tolerance of 1% or less.")
    json_write(root / "recommendation.json", {"advance": verified, "summary": text,
                                              "indicative_valuation_model": chosen})
