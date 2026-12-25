"""Chronological calibration and stacking for the Crazy 8 probability experiments."""

import json
import logging

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ..store import atomic
from . import crazy8_pmf as pmf
from . import crazy8_pmf_data as inputs
from . import crazy8_pmf_run as workflow
from .clock_blend import CRAZY8, pool_pair
from .gnn_explainability import signature
from .market_models import XGB, STATIC

LOG = logging.getLogger(__name__)
KALSHI = "Kalshi"
NO_HISTORY = "Market without price history"
NO_EMBEDDING = "Market without GNN embeddings"
NO_NWP_ERROR = "Market without explicit NWP error"
NO_SHRINKAGE = "Market without residual penalty"
NO_PRIOR = "Weather residual without Kalshi"
PRICE_ONLY = "Market-only correction"
CORE = [KALSHI, CRAZY8, XGB, STATIC, pmf.XGB_PMF, pmf.GNN_PMF, pmf.PMF, pmf.SETTLEMENT,
        pmf.SIMPLE, pmf.MARKET, pmf.MARKET_PLUS, pmf.WEATHER_PLUS]


def write(output, name, frame):
    atomic(output / f"{name}.parquet", lambda path: frame.to_parquet(path, index=False))


def grid_baselines(root, frame, support, ids):
    run = root / "forecast/ifs_hres_single_run_max"
    schedule = pd.read_parquet(run / "schedule.parquet", columns=[*inputs.KEY, "availability_basis", "available_time_utc", "split"])
    rows = frame.iloc[ids][inputs.KEY].merge(schedule, on=inputs.KEY, how="left", validate="one_to_one")
    operational = rows.availability_basis.isin(["recorded", "estimated"]) & rows.available_time_utc.le(rows.issue_at)
    manifest = json.loads((run / "configuration.json").read_text())["settings"]
    archived_support = np.arange(manifest["outcome_min"] - 1, manifest["outcome_max"] + 2)
    if not np.array_equal(support, archived_support):
        raise ValueError("Original Crazy 8 support disagrees with the new integer grid")
    result = {}
    for source in (XGB, STATIC):
        saved = pd.read_parquet(run / "predictions" / f"{source}.parquet")
        joined = rows[inputs.KEY].merge(saved, how="left", on=inputs.KEY, validate="one_to_one")
        present = joined.pmf.notna() & rows.split.eq("test") & operational
        mass = np.zeros((len(rows), len(support)), dtype="float32")
        mass[present] = np.stack(joined.loc[present, "pmf"])
        result[source] = mass
    result[CRAZY8] = pmf.mixture(result[XGB], result[STATIC], frame.hour.to_numpy()[ids])
    return result


def settlement_stack(output, frame, audit, bank, target, feasible, buckets, winner, calendar, training, ledger):
    """Generate settlement PMFs trained only on previously issued, out-of-fold weather forecasts."""
    source = bank[pmf.PMF]
    time = frame.hour.to_numpy(dtype="float32", copy=True)
    valid = source.any(axis=1) & (winner >= 0) & (target >= 0) & feasible[np.arange(len(frame)), target]
    result = np.zeros_like(source)
    starts = [*calendar["fold_starts"][1:], calendar["validation_start"]]
    ends = [*starts[1:], calendar["end"]]
    for start, end in zip(starts, ends, strict=True):
        history = valid & inputs.fit_before(audit, start, label="actual_available_at")
        days = np.unique(frame.day[history])
        if len(days) < 30:
            raise ValueError(f"Fewer than 30 previous listed settlement days in {start}")
        tune_start = days[int(len(days) * .77)]
        fit = np.flatnonzero(history & inputs.fit_before(audit, tune_start, label="actual_available_at"))
        validation = np.flatnonzero(history & frame.day.ge(tune_start).to_numpy())
        ids = np.flatnonzero(inputs.day_cohort(frame, start, end))
        model, weights, losses = pmf.fit_settlement(source, feasible, time, target, buckets, winner,
                                                   fit, validation, training["settlement_weights"])
        with torch.inference_mode():
            result[ids] = model(torch.from_numpy(source[ids]), torch.from_numpy(feasible[ids]),
                                torch.from_numpy(time[ids])).numpy()
        used = np.r_[fit, validation]
        ledger.append(dict(stage="settlement", forecast_start=start, forecast_end=end,
                           train_first=frame.day.iloc[fit].min(), train_last=frame.day.iloc[fit].max(),
                           max_label_at=audit.actual_available_at.iloc[used].max(),
                           first_issue=frame.issue_at.iloc[ids].min(), fit_rows=len(fit),
                           forecast_rows=len(ids), fit_days=frame.day.iloc[fit].nunique(),
                           validation_days=frame.day.iloc[validation].nunique(), validation_start=tune_start))
        atomic(output / "models" / start / "settlement.pt", lambda path: torch.save(
            dict(state=model.state_dict(), weights=weights, validation_losses=losses), path))
        LOG.info("Selected settlement weights for %s on %d validation dates", start, frame.day.iloc[validation].nunique())
    return result


def market_design(frame, audit, ids, support, buckets, bank, market, lag, embedding):
    """Build features from available weather, archived market prices and delayed prices."""
    n, width = market.shape
    weather_fields = [*inputs.MARKET_WEATHER, *[f"nwp_path_{lead:02d}" for lead in range(1, 25)]]
    weather = frame.iloc[ids][weather_fields].to_numpy(dtype="float32")
    p = bank[pmf.PMF][ids]
    settlement = bank[pmf.SETTLEMENT][ids]
    base = pmf.moments(p, support)
    settled = pmf.moments(settlement, support)
    market_moments = pmf.moments(market, np.nan_to_num(buckets.centers[ids]))
    # Entropies in the market comparison refer to the same listed partition.
    pmf_bucket = buckets.aggregate(p, ids)
    settlement_bucket = buckets.aggregate(settlement, ids)
    base[:, 2] = pmf.moments(pmf_bucket, np.nan_to_num(buckets.centers[ids]))[:, 2]
    settled[:, 2] = pmf.moments(settlement_bucket, np.nan_to_num(buckets.centers[ids]))[:, 2]
    extra = audit.iloc[ids][["raw_sum", "max_price_age", "stale_count"]].to_numpy(dtype="float32")
    diffs = base - market_moments
    settle_diffs = settled - market_moments
    moment_labels = ["mean", "variance", "entropy", "skew"]
    embed_labels = [f"embedding_{j:02d}" for j in range(embedding.shape[1])]
    global_features = np.column_stack([weather, embedding[ids], base, settled, market_moments, diffs, settle_diffs, extra])
    global_names = [*weather_fields, *embed_labels,
                    *[f"{prefix}_{moment}" for prefix in ("pmf", "settlement", "market", "difference", "settlement_difference")
                      for moment in moment_labels], "raw_sum", "max_price_age", "stale_count"]
    current = frame.observed_extreme.to_numpy()[ids, None]
    local = np.stack([market, pmf_bucket, settlement_bucket, pmf_bucket - market, settlement_bucket - market,
                      market - lag[:, :, 0], market - lag[:, :, 1],
                      buckets.centers[ids] - current, buckets.centers[ids] - base[:, :1],
                      np.broadcast_to(np.arange(width), (n, width)) / np.maximum(buckets.count[ids, None] - 1, 1),
                      np.isinf(buckets.low[ids]), np.isinf(buckets.high[ids])], axis=-1)
    local_names = ["price", "pmf_bucket", "settlement_bucket", "bucket_difference", "settlement_bucket_difference",
                   "price_change_1h", "price_change_3h", "bucket_minus_observed", "bucket_minus_weather",
                   "bucket_rank", "low_tail", "high_tail"]
    full = np.concatenate([local, np.broadcast_to(global_features[:, None, :], (n, width, len(global_names)))],
                          axis=-1).astype("float32")
    return full, local_names + global_names, base, settled, market_moments


def settlement_score(prob, truth):
    """Validation objective with fixed Brier, log-loss and rank weights."""
    data = F.one_hot(truth, prob.shape[1])
    brier = (prob - data).square().sum(1)
    log_loss = -prob.gather(1, truth[:, None]).squeeze(1).clamp_min(pmf.EPS).log()
    rps = (prob.cumsum(1) - data.cumsum(1)).square().sum(1)
    return brier + .15 * log_loss + .10 * rps


def residual_fit(x, prior, possible, winner, fit, validation, floors, penalties, seed):
    torch.manual_seed(seed)
    best = None
    xc, means, scales = pmf.standardize(x, fit)
    xt = torch.from_numpy(xc)
    pt, mt, yt = map(torch.as_tensor, (prior, possible, winner))
    for floor in floors:
        for penalty in penalties:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = pmf.MarketCorrection(xt.shape[-1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
            for _ in range(20):
                for batch in np.array_split(rng.permutation(fit), int(np.ceil(len(fit) / 256))):
                    optimizer.zero_grad()
                    p, delta = model(xt[batch], pt[batch], mt[batch], floor)
                    loss = settlement_score(p, yt[batch]).mean() + penalty * delta.square().mean()
                    loss.backward()
                    optimizer.step()
            with torch.inference_mode():
                p, _ = model(xt[validation], pt[validation], mt[validation], floor)
                score = settlement_score(p, yt[validation]).mean().item()
            if best is None or score < best[0]:
                best = score, model, floor, penalty
    score, model, floor, penalty = best
    model.eval()
    with torch.inference_mode():
        probability, corrections = model(xt, pt, mt, floor)
    return probability.numpy(), corrections.numpy(), dict(model=model, floor=floor, penalty=penalty, score=score,
                                                           means=means, scales=scales), xc


def completion_fit(x, q_prior, atom, target, fit, validation, seed):
    """Estimate the exact observed-high atom via residual Bernoulli log odds."""
    known = (atom >= 0) & (target >= 0)
    fit = np.intersect1d(fit, np.flatnonzero(known))
    validation = np.intersect1d(validation, np.flatnonzero(known))
    if not len(fit) or not len(validation):
        raise ValueError("Completion needs labeled and observed highs in training and validation")
    centered, means, scales = pmf.standardize(x, fit)
    x_tensor = torch.from_numpy(centered)
    base = torch.from_numpy(q_prior).clamp(.005, .995).logit()
    truth = torch.as_tensor(atom == target, dtype=torch.float32)
    best = None
    for regularization in (.01, .3, 2.):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(nn.Linear(centered.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        for _ in range(18):
            for ids in np.array_split(rng.permutation(fit), int(np.ceil(len(fit) / 256))):
                optimizer.zero_grad()
                delta = model(x_tensor[ids]).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(base[ids] + delta, truth[ids])
                (loss + regularization * delta.square().mean()).backward()
                optimizer.step()
        with torch.inference_mode():
            logits = base[validation] + model(x_tensor[validation]).squeeze(-1)
            score = F.binary_cross_entropy_with_logits(logits, truth[validation]).item()
        if best is None or score < best[0]:
            best = score, model, regularization
    score, model, penalty = best
    with torch.inference_mode():
        q = (base + model(x_tensor).squeeze(-1)).sigmoid().numpy()
    return np.where(atom >= 0, q, np.nan), dict(state=model.state_dict(), penalty=penalty, score=score,
                                                means=means, scales=scales)


def find_blend(left, right, truth, *, integer=False):
    grid = np.linspace(0, 1, 101)
    if integer:
        expected = truth[:, None] <= np.arange(left.shape[1] - 1)
        error = left.cumsum(axis=1)[:, :-1] - expected
        delta = (right - left).cumsum(axis=1)[:, :-1]
    else:
        error = left - np.eye(left.shape[1])[truth]
        delta = right - left
    return float(grid[np.argmin(2 * np.mean(error * delta) * grid + np.mean(delta**2) * grid**2)])


def attribution(x, prior, possible, truth, hour, fit_result, feature_names, *, seed):
    """Held-out permutation attribution for bucket Brier and mean adjustment size."""
    model, floor = fit_result["model"], fit_result["floor"]
    groups = {
        "Market price and quote quality": lambda n: n == "price" or n.startswith("market_") or n in
        ("raw_sum", "max_price_age", "stale_count"),
        "Price changes": lambda n: n.startswith("price_change_"),
        "Weather probabilities and disagreement": lambda n: n.startswith(("pmf_", "settlement_", "difference_", "bucket_difference")),
        "Spatial embeddings": lambda n: n.startswith("embedding_"),
        "Explicit NWP error": lambda n: n == "recent_ifs_error",
        "NWP trajectory and radiation": lambda n: n.startswith("nwp_") or n in
        ("raw_remaining_leads", "raw_ifs_archived_hours", "remaining_shortwave_mean"),
        "Observation and completion context": lambda n: n in inputs.MARKET_WEATHER,
        "Bucket geometry": lambda n: n.startswith("bucket_") and "difference" not in n or n in ("low_tail", "high_tail"),
    }
    rows = []
    rng = np.random.default_rng(seed)
    pt, mt = map(torch.as_tensor, (prior, possible))
    observed = np.eye(prior.shape[1])[truth]
    with torch.inference_mode():
        fitted = model(torch.from_numpy(x), pt, mt, floor)[0].numpy()
        baseline = np.square(fitted - observed).sum(axis=1)
        for label, includes in groups.items():
            cols = np.flatnonzero([includes(name) for name in feature_names])
            cols = np.r_[cols, cols + len(feature_names)]
            changes, shift = [], []
            for _ in range(12):
                permutation = np.arange(len(x))
                for h in np.unique(hour):
                    current = np.flatnonzero(hour == h)
                    permutation[current] = rng.permutation(current)
                changed = x.copy()
                changed[:, :, cols] = x[permutation][:, :, cols]
                pred = model(torch.from_numpy(changed), pt, mt, floor)[0].numpy()
                changes.append(np.mean(np.square(pred - observed).sum(axis=1) - baseline))
                shift.append(np.abs(pred - fitted).sum(axis=1).mean() / 2)
            rows.append(dict(feature_group=label, brier_increase=np.mean(changes), permutation_sd=np.std(changes),
                             mean_probability_shift=np.mean(shift)))
    return pd.DataFrame(rows).sort_values("brier_increase", ascending=False)


def finish(root, output, frame, support, feasible, bank, embedding, ledger, calendar, training):
    validation_start, test_start = calendar["validation_start"], calendar["test_start"]
    pmf_seed = training["seed"]
    prices_dir = root / "forecast/kalshi_market_evaluation"
    frozen_dir = root / "forecast/ifs_hres_single_run_max"
    provenance = {
        "market": signature(prices_dir / f"{name}.parquet" for name in
                            ("settlement_event_audit", "settlement_contract_audit", "hourly_contract_prices")),
        "frozen_models": signature([frozen_dir / f"predictions/{model}.parquet" for model in (XGB, STATIC)]
                                   + [frozen_dir / "schedule.parquet", frozen_dir / "configuration.json"]),
        "weather_cache": signature([output / name for name in
                                    ("weather.parquet", "history.npy", "nwp_nodes.npy", "daily_weather.parquet")]
                                   + sorted(output.glob("midnight_*.npy"))
                                   + sorted(output.glob("midnight_weather.parquet"))),
    }
    atomic(output / "input_provenance.json", lambda path: path.write_text(json.dumps(provenance, indent=2)))
    events, contracts, prices = inputs.archived_market(root)
    audit, listings, group_ids, winner, raw_market, lag = inputs.price_snapshots(frame, events, contracts, prices, support)
    write(output, "market_coverage", audit.assign(split=frame.split, hour=frame.hour,
                                                 availability_basis=frame.availability_basis,
                                                 observation_missing=frame.KNYC__temp_f.isna()))
    buckets = pmf.Buckets.for_rows(listings, group_ids, raw_market.shape[1], support)
    official = workflow.class_targets(audit.actual, support)
    station = workflow.class_targets(frame.actual, support)
    atom = workflow.class_targets(frame.observed_extreme, support)
    audit["completion_label_at"] = frame.label_at.where(audit.actual.isna(), audit.actual_available_at)
    completion_truth = np.where(official >= 0, official, station)
    hour = frame.hour.to_numpy()
    bank[pmf.PMF] = pmf.mixture(bank[pmf.XGB_PMF], bank[pmf.GNN_PMF], hour)
    bank[pmf.SETTLEMENT] = settlement_stack(output, frame, audit, bank, official, feasible, buckets, winner,
                                            calendar, training, ledger)
    val_weather = frame.split.eq("validation").to_numpy() & inputs.fit_before(frame, test_start)
    val_ids = np.flatnonzero(val_weather & (station >= 0))
    constant = find_blend(bank[pmf.XGB_PMF][val_ids], bank[pmf.GNN_PMF][val_ids], station[val_ids], integer=True)
    bank[pmf.CONSTANT] = pool_pair(bank[pmf.XGB_PMF], bank[pmf.GNN_PMF], np.full(len(frame), constant))
    weather_ready = bank[pmf.SETTLEMENT].any(axis=1)
    use = audit.complete.to_numpy() & weather_ready & (official >= 0) & (winner >= 0)
    ids = np.flatnonzero(use)
    market = raw_market[ids]
    possible = buckets.aggregate(feasible[ids].astype("float32"), ids) > 0
    valid = possible[np.arange(len(ids)), winner[ids]]
    market_fit = inputs.fit_before(audit, validation_start, label="actual_available_at")[ids]
    market_val = (frame.split.eq("validation").to_numpy()
                  & inputs.fit_before(audit, test_start, label="actual_available_at"))[ids]
    fit = np.flatnonzero(market_fit & valid)
    validation = np.flatnonzero(market_val & valid)
    test = np.flatnonzero(frame.split.eq("test").to_numpy()[ids] & frame.availability_basis.isin(["estimated", "recorded"]).to_numpy()[ids])
    if min(len(fit), len(validation), len(test)) == 0:
        raise ValueError("An operational training, validation or test cohort is empty")
    LOG.info("Market sample has %d fit, %d validation and %d operational test issues", len(fit), len(validation), len(test))
    ledger.append(dict(stage="market", forecast_start=test_start, forecast_end=calendar["end"],
                       train_first=frame.day.iloc[ids[fit]].min(), train_last=frame.day.iloc[ids[fit]].max(),
                       max_label_at=audit.actual_available_at.iloc[ids[np.r_[fit, validation]]].max(),
                       first_issue=frame.loc[frame.split.eq("test"), "issue_at"].min(), fit_rows=len(fit),
                       forecast_rows=len(test), fit_days=frame.day.iloc[ids[fit]].nunique(),
                       validation_days=frame.day.iloc[ids[validation]].nunique(), validation_start=validation_start,
                       measurement_conflicts=int((market_fit & ~valid).sum())))
    x, names, base, settled, market_moments = market_design(frame, audit, ids, support, buckets, bank, market, lag[ids], embedding)
    outcomes = winner[ids]
    weather_prior = pmf.normalize(bank[pmf.SETTLEMENT][ids] + pmf.EPS, feasible[ids])
    controls = {
        pmf.MARKET: lambda name: False,
        NO_HISTORY: lambda name: name.startswith("price_change_"),
        NO_EMBEDDING: lambda name: name.startswith("embedding_"),
        NO_NWP_ERROR: lambda name: name == "recent_ifs_error",
        NO_SHRINKAGE: lambda name: False,
        NO_PRIOR: lambda name: name == "price" or name.startswith(("market_", "difference_", "settlement_difference",
                                                                  "price_change_", "bucket_difference", "settlement_bucket_difference"))
        or name in ("raw_sum", "max_price_age", "stale_count"),
        PRICE_ONLY: lambda name: not (name.startswith(("market_", "price_change_")) or name in
                                      ("price", "raw_sum", "max_price_age", "stale_count", "bucket_rank",
                                       "low_tail", "high_tail", "hour", "minutes_left")),
    }
    listed = np.arange(market.shape[1]) < buckets.count[ids, None]
    metadata = {}
    market_buckets, market_integer = {}, {}
    for label, exclude in controls.items():
        cols = [i for i, name in enumerate(names) if not exclude(name)]
        prior = buckets.aggregate(weather_prior, ids) if label == NO_PRIOR else market
        selected_floor = training["probability_floors"] if label == pmf.MARKET else [metadata[pmf.MARKET]["floor"]]
        selected_penalty = ([0.] if label == NO_SHRINKAGE else
                            [value for value in training["residual_penalties"] if value > 0] if label == pmf.MARKET
                            else [metadata[pmf.MARKET]["penalty"]])
        mask = listed if label == PRICE_ONLY else possible
        integer_prior = (buckets.market_prior(pmf.normalize(listed.astype("float32")), support, ids, "uniform")
                         if label == PRICE_ONLY else weather_prior)
        p, delta, model, transformed = residual_fit(x[:, :, cols], prior, mask, outcomes, fit, validation,
                                                     selected_floor, selected_penalty, pmf_seed)
        market_buckets[label] = p
        market_integer[label] = buckets.allocate(p, integer_prior, ids)
        metadata[label] = {key: model[key] for key in ("floor", "penalty", "score")}
        if label == pmf.MARKET:
            full_delta = delta
            attribution_frame = attribution(transformed[test], market[test], possible[test], outcomes[test], hour[ids[test]],
                                             model, names, seed=pmf_seed)
            write(output, "attribution", attribution_frame)
        filename = f"market_{list(controls).index(label)}.pt"
        atomic(output / "models" / filename, lambda path: torch.save(
            dict(label=label, state=model["model"].state_dict(), feature_names=[names[i] for i in cols],
                 **{k: value for k, value in model.items() if k != "model"}), path))
        LOG.info("Calibrated %s, validation score %.5f", label, model["score"])
    pmf_bucket = buckets.aggregate(bank[pmf.PMF][ids], ids)
    simple_weight = find_blend(market[validation], pmf_bucket[validation], outcomes[validation])
    market_buckets[pmf.SIMPLE] = market * (1 - simple_weight) + pmf_bucket * simple_weight
    representations = {name: buckets.market_prior(market, support, ids, name)
                       for name in ("midpoint", "uniform", "wide_tails")}
    market_integer[pmf.SIMPLE] = (representations["uniform"] * (1 - simple_weight)
                                   + bank[pmf.PMF][ids] * simple_weight)

    completion_weather_fields = [*inputs.MARKET_WEATHER, *[f"nwp_path_{lead:02d}" for lead in range(1, 25)]]
    wids = np.flatnonzero(weather_ready)
    weather_q_base = bank[pmf.SETTLEMENT][wids, atom[wids].clip(0)]
    pmom = pmf.moments(bank[pmf.PMF][wids], support)
    smom = pmf.moments(bank[pmf.SETTLEMENT][wids], support)
    wchoice = np.column_stack([frame.iloc[wids][completion_weather_fields].to_numpy(dtype="float32"),
                               embedding[wids], pmom, smom, weather_q_base])
    wfit = np.flatnonzero(inputs.fit_before(audit, validation_start, label="completion_label_at")[wids])
    wval = np.flatnonzero(frame.split.eq("validation").to_numpy()[wids]
                          & inputs.fit_before(audit, test_start, label="completion_label_at")[wids])
    qw, wmodel = completion_fit(wchoice, weather_q_base, atom[wids], completion_truth[wids], wfit, wval, pmf_seed)
    bank[pmf.WEATHER_PLUS] = np.zeros_like(bank[pmf.PMF])
    bank[pmf.WEATHER_PLUS][wids] = pmf.complete_distribution(bank[pmf.SETTLEMENT][wids], atom[wids], qw)

    positions = np.searchsorted(wids, ids)
    atom_bucket = buckets.index[ids, atom[ids].clip(0)]
    atom_price = market[np.arange(len(ids)), atom_bucket]
    market_atom = representations["uniform"][np.arange(len(ids)), atom[ids].clip(0)]
    q_base = np.asarray((market_atom + weather_q_base[positions]) / 2, dtype="float32")
    design = np.column_stack([wchoice[positions], market_moments, base - market_moments, settled - market_moments,
                              market_atom, atom_price, lag[ids, atom_bucket, 0], lag[ids, atom_bucket, 1],
                              audit.raw_sum.iloc[ids].to_numpy(dtype="float32")])
    q, qmodel = completion_fit(design, q_base, atom[ids], official[ids], fit, validation, pmf_seed)
    market_integer[pmf.MARKET_PLUS] = pmf.complete_distribution(market_integer[pmf.MARKET], atom[ids], q)
    market_buckets[pmf.MARKET_PLUS] = buckets.aggregate(market_integer[pmf.MARKET_PLUS], ids)
    atomic(output / "models" / "completion.pt", lambda path: torch.save(
        {"weather": wmodel, "market": qmodel, "weather_features": completion_weather_fields}, path))
    for label, represented in representations.items():
        market_integer[f"Kalshi ({label})"] = represented
        market_buckets[f"Kalshi ({label})"] = market
    market_integer[KALSHI] = representations["midpoint"]
    market_buckets[KALSHI] = market
    atomic(output / "fitted_parameters.json", lambda path: path.write_text(json.dumps(
        dict(constant_gnn_weight=constant, simple_weather_weight=simple_weight, residual=metadata,
             weather_completion_penalty=wmodel["penalty"], market_completion_penalty=qmodel["penalty"]), indent=2)))
    table = pd.DataFrame(ledger)
    if not table.max_label_at.lt(table.first_issue).all():
        raise ValueError("A stacked model used a label published after the first forecast of its fold")
    write(output, "walk_forward_audit", table)
    LOG.info("Scoring frozen test forecasts and matched ablations")

    from .crazy8_pmf_evaluation import evaluate
    from .crazy8_pmf_quantile import MATCHED_QUANTILE, matched_control

    bank[MATCHED_QUANTILE] = matched_control(output, frame, support, feasible, training, calendar)

    evaluate(root, output, frame, audit, support, buckets, bank, market_buckets, market_integer,
             ids, test, official, winner, atom, listings, group_ids, full_delta, training)
