"""Forecast archives and saved model replays for the Kalshi evaluation."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..features import read_files, read_observations, station_reports
from ..store import utc
from ..temperature import HIGH_COLUMNS, running_high
from .clock_blend import CRAZY8, SmoothClockBlend, fit_clock_blend, pool_pair
from .extended_metrics import clock_slot

KEY = ["day", "issue_at"]
IFS = "ifs_hres_single_run_max"
EXTENDED = "extended_probabilistic_max"
FULL = "full_gnn_max"
BOOSTED = "boosted_gnn_max"
LEGACY = ["extended_max", "primary_max", "history_max", "finetune_max", "chronos_15min_max"]
PIT = "Point-in-time replay"
ESTIMATED = "Point-in-time, estimated publication"
HINDSIGHT = "Look-ahead / retrospective NWP"
UNKNOWN = "Archive availability unverified"
OPERATIONAL = {PIT, ESTIMATED}
XGB = "xgboost_residual_ifs_residual_calibrated"
STATIC = "stgnn_static"
CORE = [CRAZY8, STATIC, XGB, "full_gnn", "lightgbm_residual_ifs_residual_calibrated",
        "ensemble_ifs", "raw_ifs_archived_hours", "stgnn_ifs", "Boosted GNN V4"]


@dataclass
class Forecast:
    model: str
    run: str
    frame: pd.DataFrame
    representation: str
    note: str = ""


def _config(root):
    return json.loads((root / "configuration.json").read_text(encoding="utf-8"))


def _support(settings):
    return np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 2)


def _existing_score_names(root):
    path = root / "scores.parquet"
    return set(pd.read_parquet(path, columns=["model"]).model.unique()) if path.is_file() else set()


def forecast_extent(lake):
    root = Path(lake) / "forecast"
    limits = []
    for run in [IFS, EXTENDED, FULL, BOOSTED, *LEGACY]:
        path = root / run / "schedule.parquet"
        if not path.exists():
            path = root / run / "scores.parquet"
        if path.exists():
            cols = pq.ParquetFile(path).schema_arrow.names
            frame = pd.read_parquet(path, columns=["day"] + (["split"] if "split" in cols else []))
            day = frame.loc[frame.split.eq("test"), "day"] if "split" in frame else frame.day
            if not day.empty:
                limits.extend([day.min(), day.max()])
    if not limits:
        raise FileNotFoundError("No held-out daily-high forecast archives were found.")
    return min(limits), max(limits)


def _finish(frame, *, status=None):
    frame = frame.copy()
    frame["day"] = frame.day.astype("string")
    frame["issue_at"] = utc(frame.issue_at).astype("datetime64[ns, UTC]")
    if status is not None:
        frame["lookahead"] = status
    frame["available_at"] = frame.issue_at
    keys = frame[KEY]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Forecast keys must be unique and non-null.")
    return frame


def _ifs_archive(root):
    settings = _config(root)["settings"]
    fields = [*KEY, "split", "availability_basis", "available_time_utc"]
    schedule = pd.read_parquet(root / "schedule.parquet", columns=fields)
    training = pd.read_parquet(root / "training.parquet", columns=["model", "family", "source"])
    training = training.drop_duplicates("model", keep="last").set_index("model")
    discovered = set()
    for path in sorted((root / "predictions").glob("*.parquet")):
        name = path.stem
        meta = training.loc[name] if name in training.index else {}
        observation = meta.get("family") in {"observation", "statistical"} or name in {
            "persistence", "running_extreme_climatology", "seasonal_climatology", "time_conditioned_climatology"}
        data = pd.read_parquet(path).merge(schedule, on=KEY, validate="one_to_one")
        if observation:
            data["lookahead"] = PIT
        else:
            data["lookahead"] = data.availability_basis.map({"estimated": ESTIMATED, "recorded": PIT,
                                                             "retrospective": HINDSIGHT}).fillna(UNKNOWN)
            late = data.lookahead.isin(OPERATIONAL) & (data.available_time_utc.isna() |
                                                      data.available_time_utc.gt(data.issue_at))
            data.loc[late, "lookahead"] = UNKNOWN
        data["support"] = [_support(settings)] * len(data)
        discovered.add(name)
        yield Forecast(name, IFS, _finish(data.loc[data.split.eq("test")].rename(columns={"pmf": "mass"})),
                       "settlement PMF", f"IFS ledger. {meta.get('source', '')}")
    for path in sorted((root / "retired_chronos2").glob("*.parquet")):
        data = pd.read_parquet(path).merge(schedule, on=KEY, validate="one_to_one")
        data["support"] = [_support(settings)] * len(data)
        yield Forecast(f"{path.stem} [retired IFS archive]", IFS,
                       _finish(data.loc[data.split.eq("test")].rename(columns={"pmf": "mass"}), status=PIT),
                       "settlement PMF", "Retired observation-only Chronos checkpoint.")
    for name in sorted((set(training.index) | _existing_score_names(root)) - discovered):
        yield Forecast(name, IFS, pd.DataFrame(), "unavailable", "Listed by the run without an archived PMF.")


def _legacy_status(run, name):
    if "stitched" in name and name != "raw_initialized_blend":
        return HINDSIGHT
    if run == EXTENDED:
        if name.startswith(("raw_", "persistence", "seasonal_climatology", "time_conditioned_climatology",
                            "running_extreme_climatology", "stgnn_static", "stgnn_dynamic", "tcn_knyc",
                            "tcn_network", "chronos3_knyc", "chronos3_network", "lightgbm_network",
                            "xgboost_network")):
            return ESTIMATED if name.startswith("raw_") else PIT
        return UNKNOWN
    if name.startswith(("persistence", "seasonal_climatology", "time_conditioned_climatology",
                        "running_extreme_climatology", "stgnn_static", "stgnn_dynamic", "tcn_knyc",
                        "tcn_network", "chronos_knyc", "xgboost_knyc", "lightgbm_knyc", "chronos_finetuned")):
        return PIT
    return UNKNOWN


def _sparse_archive(root, primary_names):
    run = root.name
    folders = sorted((root / "archive").glob("*"))
    discovered = {p.name for p in folders}
    fields = [*KEY, "split", "available", "diagnostic", "pmf_outcomes", "pmf_probabilities",
              "distribution_kind", "samples"]
    for folder in folders:
        name = f"{folder.name} [{run}]" if folder.name in primary_names else folder.name
        frame = read_files(sorted(folder.glob("*/forecasts.parquet")), fields)
        frame = frame.loc[frame.split.eq("test") & frame.available.eq(True)].copy()
        point = frame.distribution_kind.eq("point")
        for idx in frame.index[point]:
            sample = np.asarray(frame.at[idx, "samples"], dtype=float)
            if sample.size == 1 and np.isfinite(sample).all():
                frame.at[idx, "pmf_outcomes"] = sample
                frame.at[idx, "pmf_probabilities"] = np.ones(1)
        status = _legacy_status(run, folder.name)
        frame["lookahead"] = np.where(frame.diagnostic.eq(True) & (status != HINDSIGHT), UNKNOWN, status)
        frame = frame.rename(columns={"pmf_outcomes": "support", "pmf_probabilities": "mass"})
        yield Forecast(name, run, _finish(frame[[*KEY, "lookahead", "support", "mass"]]),
                       "saved PMF or deterministic point", "Archive test partition and source-specific availability status.")
    training = root / "training.parquet"
    declared = set(pd.read_parquet(training, columns=["model"]).model.unique()) if training.exists() else set()
    for name in sorted((declared | _existing_score_names(root)) - discovered):
        yield Forecast(f"{name} [{run}]", run, pd.DataFrame(), "unavailable", "Listed without an archived distribution.")


def _archived_pool(rows, weights, bank, grid, variant):
    coefficients = weights.loc[weights.variant.eq(variant)]
    if coefficients.empty or not set(coefficients.model).issubset(bank):
        return pd.DataFrame()
    selected = coefficients.model.unique()
    schedule = rows.assign(slot=clock_slot(rows))
    pool = np.zeros((len(rows), len(grid)))
    total = np.zeros(len(rows))
    active_count = np.zeros(len(rows))
    fallback = np.zeros_like(pool)
    index = pd.MultiIndex.from_frame(schedule[KEY])
    for name in selected:
        saved = bank[name]
        on = index.get_indexer(pd.MultiIndex.from_frame(saved[KEY]))
        valid = on >= 0
        dense = np.zeros_like(pool)
        for position, support, mass in zip(on[valid], saved.loc[valid, "support"], saved.loc[valid, "mass"]):
            if len(support):
                dense[position, support.astype(int) - grid[0]] = mass
        active = dense.sum(axis=1) > .99
        mapping = coefficients.loc[coefficients.model.eq(name)].set_index("slot").weight
        weight = schedule.slot.map(mapping).fillna(0).to_numpy() * active
        pool += dense * weight[:, None]
        total += weight
        active_count += active
        fallback += dense
    need_fallback = (total == 0) & (active_count > 0)
    pool[need_fallback], total[need_fallback] = fallback[need_fallback], active_count[need_fallback]
    have = total > 0
    out = schedule.loc[have, KEY].copy()
    out["mass"] = list(pool[have] / total[have, None])
    out["support"] = [grid] * len(out)
    return _finish(out, status=HINDSIGHT)


def _full_archives(root):
    if not (root / "configuration.json").exists():
        return
    settings = _config(root)["settings"]
    grid = _support(settings)
    bank = {}
    for path in sorted(root.glob("full_gnn*_forecasts.parquet")):
        data = pd.read_parquet(path, columns=[*KEY, "split", "model", "pmf_outcomes", "pmf_probabilities"])
        name = data.model.iat[0]
        data = data.rename(columns={"pmf_outcomes": "support", "pmf_probabilities": "mass"})
        data = data.loc[data.support.notna() & data.mass.notna() & data.split.eq("test"), [*KEY, "support", "mass"]]
        data = data.loc[data.mass.str.len().gt(0)].reset_index(drop=True)
        bank[name] = data
        status = PIT if name == "full_gnn_observation_only" else HINDSIGHT
        yield Forecast(f"{name} [historical Full GNN]", FULL, _finish(data, status=status), "settlement PMF")
    ext = root.parent / EXTENDED
    weights_path = root / "ensemble_weights.parquet"
    if weights_path.exists() and (ext / "schedule.parquet").exists():
        weights = pd.read_parquet(weights_path)
        schedule = pd.read_parquet(ext / "schedule.parquet")
        rows = schedule.loc[schedule.split.eq("test")].reset_index(drop=True)
        for name in set(weights.model) - bank.keys():
            saved = read_files(sorted((ext / "archive" / name).glob("*/forecasts.parquet")),
                               [*KEY, "split", "pmf_outcomes", "pmf_probabilities", "available"])
            saved = saved.loc[saved.split.eq("test") & saved.available.eq(True)]
            if not saved.empty:
                bank[name] = saved.rename(columns={"pmf_outcomes": "support", "pmf_probabilities": "mass"})
        for variant in weights.variant.unique():
            frame = _archived_pool(rows, weights, bank, grid, variant)
            yield Forecast(f"{variant} [historical Full GNN]", FULL, frame, "settlement PMF",
                           "Reconstructed using the saved validation weights and archived component PMFs.")


def _clock_blends(root):
    paths = [root / "predictions" / f"{name}.parquet" for name in (XGB, STATIC)]
    if not all(p.exists() for p in paths):
        yield Forecast(CRAZY8, IFS, pd.DataFrame(), "unavailable", "Both frozen component archives are required.")
        return
    settings = _config(root)["settings"]
    grid = _support(settings)
    rows = pd.read_parquet(root / "schedule.parquet")
    keys = pd.MultiIndex.from_frame(rows[KEY])
    mass = []
    for path in paths:
        saved = pd.read_parquet(path)
        ids = keys.get_indexer(pd.MultiIndex.from_frame(saved[KEY]))
        paired = ids >= 0
        dense = np.zeros((len(rows), len(grid)), dtype=np.float32)
        dense[ids[paired]] = np.stack(saved.loc[paired, "pmf"])
        mass.append(dense)
    slots = clock_slot(rows)
    variants = [(CRAZY8, SmoothClockBlend().gnn_weight(slots), "Frozen cubic handoff"),
                ("50/50 XGBoost–Static GNN", .5, "Equal component weights")]
    test = rows.split.eq("test") & rows.actual.notna()
    fit = rows.validation_role.eq("blend_fit") & rows.actual.notna()
    fit_rows = rows.loc[fit].assign(slot=slots[fit])
    shared = mass[0][fit].any(axis=1) & mass[1][fit].any(axis=1)
    if shared.any() and test.any() and fit_rows.label_at.notna().all() and fit_rows.label_at.max() < rows.loc[test, "issue_at"].min():
        linear, fixed, _ = fit_clock_blend(fit_rows, mass[0][fit], mass[1][fit], grid)
        variants.extend([("Linear XGBoost–Static GNN clock blend", linear.gnn_weight(slots), "Blend-validation linear handoff"),
                         ("Fixed XGBoost–Static GNN blend", fixed, "Blend-validation constant weight")])
    rows["lookahead"] = rows.availability_basis.map({"estimated": ESTIMATED, "recorded": PIT,
                                                     "retrospective": HINDSIGHT}).fillna(UNKNOWN)
    late = rows.lookahead.isin(OPERATIONAL) & (rows.available_time_utc.isna() |
                                               rows.available_time_utc.gt(rows.issue_at))
    rows.loc[late, "lookahead"] = UNKNOWN
    rows.loc[~mass[0].any(axis=1), "lookahead"] = PIT
    for name, weight, method in variants:
        blended = pool_pair(*mass, weight)
        use = blended.any(axis=1) & test.to_numpy()
        frame = rows.loc[use, [*KEY, "lookahead"]].copy()
        frame["support"] = [grid] * len(frame)
        frame["mass"] = list(blended[use])
        yield Forecast(name, IFS, _finish(frame), "settlement PMF", method + " from notebook 13.")


def _boosted(root, hourly, enabled):
    path = root / "manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frozen = "Frozen Hybrid GNN"
    names = [frozen, *manifest["variants"]]
    if enabled and (root / "prepared.joblib").exists():
        try:
            from joblib import load
            from .boosted_gnn import BoostedGNN, anchor_errors
            state = load(root / "prepared.joblib")
            model = BoostedGNN(root)
        except (ImportError, OSError) as err:
            for name in names:
                yield Forecast(name, BOOSTED, pd.DataFrame(), "unavailable", str(err))
            return
        frame = state["frame"]
        # Anchor all days available to the original experiment before selecting scoring rows.
        use = frame.day.ge(manifest["experiment"]["experiment"]["correction_start"])
        frame = frame.loc[use].reset_index(drop=True)
        paths = state["paths"][0][use], state["paths"][1].loc[use].reset_index(drop=True)
        # Preserve the archive cadence so an off-hour eligible issuance can be carried forward.
        needed = frame.split.eq("test") & frame.day.isin(hourly.day.unique())
        chosen = frame.loc[needed].reset_index(drop=True)
        if not chosen.empty:
            for encoder, network in model.encoders.items():
                q, traces = network.predict(frame, paths[0])
                anchors = anchor_errors(frame, q, model.settings["quantiles"]).loc[needed].reset_index(drop=True)
                from .boosted_gnn import make_forecast, features
                q = q[needed]
                base = make_forecast(chosen, q, np.zeros_like(q), 0., model.settings)
                trace = {key: value[needed] for key, value in traces.items()}
                design, _ = features(chosen, manifest["original_features"], paths[1].loc[needed].reset_index(drop=True),
                                     q, base.pmf, trace, anchors, model.settings)
                statuses = chosen.availability_basis.map({"estimated": ESTIMATED, "recorded": PIT,
                                                          "retrospective": HINDSIGHT}).fillna(UNKNOWN)
                late = statuses.isin(OPERATIONAL) & (chosen.available_time_utc.isna() |
                                                      chosen.available_time_utc.gt(chosen.issue_at))
                statuses.loc[late] = UNKNOWN
                for name in names:
                    if manifest["variants"].get(name, {}).get("encoder", "primary") != encoder:
                        continue
                    probabilities = base.pmf if name == frozen else model.forecast_prepared(chosen, base, design, name).pmf
                    data = chosen[KEY].assign(lookahead=statuses, support=[model.grid] * len(chosen),
                                              mass=list(probabilities))
                    yield Forecast(name, BOOSTED, _finish(data), "settlement PMF",
                                   "Replayed saved checkpoints and frozen correction gates.")
            return
    case_file = root / "case_pmfs.parquet"
    for name in names:
        data = pd.DataFrame()
        if case_file.exists():
            saved = pd.read_parquet(case_file)
            data = saved.loc[saved.model.eq(name), [*KEY, "pmf"]].rename(columns={"pmf": "mass"})
            if not data.empty:
                data["support"] = [_support(manifest["settings"])] * len(data)
                data = _finish(data, status=UNKNOWN)
        yield Forecast(name, BOOSTED, data, "case-only PMF" if not data.empty else "unavailable",
                       "Full replay requires the saved Boosted GNN bundle and forecast extras.")


def weather_context(lake, hours, *, missing_receipt_delay_minutes=60):
    """Construct deployable observation features on the same hourly clock."""
    start = hours.issue_at.min() - pd.Timedelta(hours=5)
    end = hours.issue_at.max() + pd.Timedelta(minutes=1)
    reports = read_observations(lake, ["KNYC"], start, end, variables=["temp_f"])
    receipt_missing = float(reports.received_at.isna().mean()) if not reports.empty else np.nan
    reports = station_reports(reports, "KNYC").dropna(subset=["temp_f"])
    out = hours.copy()
    if not reports.empty:
        assumed = reports.observed_at + pd.Timedelta(minutes=missing_receipt_delay_minutes)
        reports["available_at"] = reports.available_at.where(utc(reports.received_at).notna(), assumed)
    out = out.join(running_high(reports, out))
    out["observed_high"] = out[HIGH_COLUMNS[0]]
    if reports.empty:
        return out.assign(temp_now=np.nan, temp_3h_ago=np.nan, temp_change_3h=np.nan,
                          observation_age=np.nan), receipt_missing
    latest = (reports.sort_values(["available_at", "observed_at", "priority", "record_id"])
              .drop_duplicates("available_at", keep="last"))
    latest = latest.loc[latest.observed_at.eq(latest.observed_at.cummax())].copy()
    latest["available_at"] = latest.available_at.astype(out.issue_at.dtype)
    for lag, field in [(0, "temp_now"), (3, "temp_3h_ago")]:
        times = pd.DataFrame({"row": out.index, "at": out.issue_at - pd.Timedelta(hours=lag)}).sort_values("at")
        matched = pd.merge_asof(times, latest[["available_at", "observed_at", "temp_f"]],
                                left_on="at", right_on="available_at")
        age = (matched["at"] - matched.observed_at).dt.total_seconds() / 60
        out[field] = matched.temp_f.where(age.le(90)).set_axis(matched.row).reindex(out.index)
        if not lag:
            out["observation_age"] = age.set_axis(matched.row).reindex(out.index)
    out["temp_change_3h"] = out.temp_now - out.temp_3h_ago
    return out, receipt_missing


def _nwp_controls(lake, hours):
    from .crazy8_benchmark import historical_highs, single_run_highs, PIT_CONTROLS
    from .crazy8_history import trajectories
    hours = hours.reset_index(drop=True)
    hours["start_at"] = utc(hours.day) + pd.Timedelta(hours=5)
    hours["end_at"] = hours.start_at + pd.Timedelta(days=1)
    hours["observed_extreme"] = hours.observed_high
    schedule = Path(lake) / "forecast" / IFS / "schedule.parquet"
    columns = ["initialization_time_utc", "availability_basis", "available_time_utc"]
    metadata = read_files([schedule], [*KEY, *columns]) if schedule.exists() else pd.DataFrame(columns=[*KEY, *columns])
    if not metadata.empty:
        metadata["day"] = metadata.day.astype("string")
        metadata["issue_at"] = utc(metadata.issue_at).astype("datetime64[ns, UTC]")
        left = hours[KEY].assign(order=np.arange(len(hours))).sort_values("issue_at")
        right = metadata.rename(columns={"issue_at": "nwp_source_issue"}).sort_values("nwp_source_issue")
        matched = pd.merge_asof(left, right, by="day", left_on="issue_at", right_on="nwp_source_issue").sort_values("order")
        hours[columns] = matched[columns].to_numpy()
        hours["operational"] = (hours.availability_basis.isin(["recorded", "estimated"]) &
                                utc(hours.available_time_utc).le(hours.issue_at))
    else:
        hours["initialization_time_utc"] = pd.NaT
        hours["operational"] = False
    eligible = single_run_highs(lake, hours)
    paths, _, _ = trajectories(lake, hours.day.max(), download=False)
    historical = historical_highs(hours, paths)
    predictions = {"IFS single run": eligible.get(PIT_CONTROLS["ifs"]),
                   "HRRR single run": eligible.get(PIT_CONTROLS["hrrr"]),
                   "GFS single run": eligible.get(PIT_CONTROLS["gfs"])}
    predictions.update({name: value[:, 0] for name, value in historical.items()})
    for name, points in predictions.items():
        if points is None:
            yield Forecast(name, "NWP controls", pd.DataFrame(), "unavailable", "No archived run trajectory.")
            continue
        have = np.isfinite(points)
        status = HINDSIGHT if name in historical else ESTIMATED
        data = hours.loc[have, KEY].assign(support=list(points[have, None]), mass=[np.ones(1)] * have.sum())
        yield Forecast(name, "NWP controls", _finish(data, status=status), "deterministic point",
                       "Historical products are diagnostic. Initialized HRRR/GFS use availability lags of 3h/6h.")


def forecasts(lake, hours, *, replay_boosted=False, nwp_controls=False, historical=False):
    if not historical:
        from .remaining_upside_run import DEFAULT_OUTPUT, read_pointer

        folder = Path(lake) / DEFAULT_OUTPUT
        if not (folder / "latest.json").is_file():
            return
        run = read_pointer(folder)
        settings = _config(run)["settings"]
        grid = _support(settings)
        from .model_registry import PRIMARY

        prepared = pd.read_parquet(run / "prepared.parquet", columns=[*KEY, "ifs_basis", "hrrr_basis", "nbm_basis"],
                                   filters=[("split", "==", "test")])
        for path in sorted((run / "predictions").glob("*.json")):
            info = json.loads(path.read_text(encoding="utf-8"))
            if info["role"] != "primary":
                continue
            predictions = pd.read_parquet(path.with_suffix(".parquet"))
            predictions = predictions.merge(prepared, on=KEY, validate="one_to_one")
            sources = PRIMARY[info["configuration"]]
            status = np.where(predictions[[f"{source}_basis" for source in sources]].eq("retrospective").any(axis=1),
                              HINDSIGHT, ESTIMATED)
            rows = predictions[KEY].assign(support=[grid] * len(predictions), mass=predictions.pmf)
            yield Forecast(path.stem, "Running high", _finish(rows, status=status), "settlement PMF",
                           "Corrected METAR running high gradient boosting.")
        return
    root = Path(lake) / "forecast"
    used = {CRAZY8}
    if (root / IFS / "schedule.parquet").exists():
        for entry in _ifs_archive(root / IFS):
            used.add(entry.model)
            yield entry
        yield from _clock_blends(root / IFS)
    for name in [EXTENDED, *LEGACY]:
        if (root / name / "archive").exists():
            for entry in _sparse_archive(root / name, used):
                used.add(entry.model)
                yield entry
    yield from _full_archives(root / FULL)
    yield from _boosted(root / BOOSTED, hours, replay_boosted)
    if nwp_controls:
        try:
            yield from _nwp_controls(lake, hours)
        except ImportError as err:
            yield Forecast("Additional NWP controls", "NWP controls", pd.DataFrame(), "unavailable", str(err))
