"""Paired diagnostics and summaries for the GNN explainability notebook."""

import numpy as np
import pandas as pd
from joblib import load
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .extended import cached
from .gnn_explainability import (ARCHIVE_MODELS, KEY, archive_mass, score_mass,
                                 signature, summarize_delta, with_normal)


ARCH_COMPARISONS = {
    "stgnn_static": "tcn_network", "stgnn_dynamic": "tcn_network", "tcn_knyc": "tcn_network",
    "stgnn_stitched": "stgnn_dynamic", "mos_stgnn_stitched": "stgnn_dynamic",
    "matched_knyc": "matched_tcn", "matched_static": "matched_tcn", "matched_dynamic": "matched_tcn",
    "matched_nwp": "matched_nwp_tcn", "matched_nwp_tcn": "matched_tcn",
    "matched_mos": "matched_dynamic",
    "matched_hybrid": "matched_nwp", "matched_residual": "matched_hybrid",
    "matched_extended_nwp": "matched_nwp", "matched_temperature_only": "matched_dynamic",
    "matched_other_nwp": "matched_dynamic", "matched_direct_nwp": "matched_nwp",
    "matched_neighbor_nwp": "matched_nwp", "matched_direct_mos": "matched_mos",
    **{f"graph_{rule}": "matched_dynamic" for rule in
       ("uniform", "distance", "wind", "fully_connected", "local", "randomized")},
}
EVENTS = ("sea_breeze_proxy", "cold_front_proxy", "warm_front_proxy",
          "clear_radiational_heating", "inversion_proxy", "marine_influence",
          "precipitation_reported", "urban_heat_island_proxy", "persistent_cloud")
CORE_BASELINES = ("raw_initialized_blend", "xgboost_full_extended", "ensemble_issuance")


def metadata(inputs):
    frame = inputs.frame.loc[inputs.frame.split.eq("test")].copy()
    columns = [*KEY, "actual", "slot", "checkpoint", "clock_et", "stage", "season", "period", "wind",
               "minutes_left", "observed_extreme", "KNYC__temp_f", "KNYC__dewpoint_f",
               "KNYC__wind_kt", "KNYC__wind_from_deg", "KNYC__cloud", "KNYC__temp_change_180",
               "KNYC__pressure_hpa", "solar_elevation", "recent_nwp_error", "nwp__disagreement", "stability_proxy"]
    out = frame[columns].merge(inputs.events[["day", *EVENTS]], on="day", how="left", validate="many_to_one")
    out["speed"] = pd.cut(out.KNYC__wind_kt, [-.01, 3, 8, 14, np.inf], right=False)
    out["cloud"] = pd.cut(out.KNYC__cloud, [-.01, .25, .75, 1.01])
    out["recent_error"] = pd.cut(out.recent_nwp_error, [-.01, 2, 5, 8, np.inf])
    out["disagreement"] = pd.cut(out["nwp__disagreement"], [-.01, 2, 5, 8, np.inf])
    out["stability"] = pd.cut(out.stability_proxy, [-np.inf, -12, -8, -4, 0, np.inf])
    out["temperature_tendency"] = pd.cut(out.KNYC__temp_change_180, [-np.inf, -8, -3, 3, 8, np.inf])
    radiation = [c for c in frame if c.startswith("nwp__") and c.endswith("_shortwave_radiation")]
    out["radiation"] = pd.cut(frame[radiation].mean(axis=1).to_numpy(), [-.01, 20, 200, 500, np.inf])
    return out


def compare(scores, candidate, baseline):
    if candidate not in scores or baseline not in scores:
        return pd.DataFrame(columns=[*KEY, "model", "baseline", "delta"])
    left = scores[candidate].set_index(KEY)
    right = scores[baseline].set_index(KEY)
    values = left[["crps"]].join(right[["crps"]], how="inner", rsuffix="_reference")
    return values.reset_index().assign(model=candidate, baseline=baseline,
                                       delta=(values.crps - values.crps_reference).to_numpy())


def experiment_tables(run, trained, variants):
    scores = pd.read_parquet(run / "scores.parquet",
                            columns=[*KEY, "model", "crps", "absolute_error", "covered_90", "width_90", "log_score"])
    scores = {name: rows.drop(columns="model") for name, rows in scores.groupby("model")}
    training = pd.read_parquet(run / "training.parquet")
    trained_rows = []
    for variant in variants:
        path = trained / f"{variant.name}.joblib"
        if path.exists():
            out = load(path)
            scores[variant.name] = out["scores"].drop(columns="model")
            trained_rows.append(out["metadata"])
    return scores, training, pd.DataFrame(trained_rows)


def experiment_summary(scores, metadata, trained, settings):
    comparisons = dict(ARCH_COMPARISONS)
    comparisons.update({"matched_nwp vs observations": "matched_dynamic"})
    rows = []
    for name, baseline in comparisons.items():
        candidate = "matched_nwp" if name == "matched_nwp vs observations" else name
        rows.append(compare(scores, candidate, baseline).assign(model=name, experiment="Architecture"))
    for row in trained.itertuples(index=False):
        if row.model.startswith("nwp_without_"):
            ref, method = "matched_extended_nwp", "Retrained NWP removal"
        elif row.model.startswith("nwp_only_"):
            ref, method = "matched_dynamic", "Retrained NWP addition"
        elif row.model.startswith("nwp_provider_"):
            ref, method = "matched_dynamic", "Single NWP provider"
        elif row.model.startswith(("obs_without_", "without_")):
            ref, method = "matched_dynamic", "Retrained station removal" if row.station else "Retrained features"
        else:
            continue
        rows.append(compare(scores, row.model, ref).assign(experiment=method, station=row.station,
                    feature_group=row.feature_group or row.model.removeprefix("nwp_provider_")))
    comparisons = pd.concat(rows, ignore_index=True).merge(metadata, on=KEY, validate="many_to_one")
    summary = summarize_delta(comparisons, settings, ["experiment", "model", "baseline"],
                              calendar=metadata.day.unique())
    return comparisons, summary


def overall_and_conditional(table, conditions, settings, keys, calendar):
    """Keep calendar blocks intact even in narrow, overlapping weather cohorts."""
    results = [summarize_delta(table, settings, keys, calendar=calendar).assign(condition="All", cohort="All")]
    for name in conditions:
        if pd.api.types.is_bool_dtype(table[name]):
            variant = table.loc[table[name].fillna(False)].assign(cohort=name)
        else:
            variant = table.assign(cohort=table[name].astype("string"))
        results.append(summarize_delta(variant, settings, [*keys, "cohort"], calendar=calendar).assign(condition=name))
    return pd.concat(results, ignore_index=True)


def nwp_performance(scores, metadata):
    obs = scores["stgnn_dynamic"]
    nwp = scores["stgnn_stitched"]
    use = obs.merge(nwp, on=KEY, suffixes=("_obs", "_nwp"), validate="one_to_one")
    use["delta"] = use.crps_nwp - use.crps_obs
    use["point_delta"] = use.absolute_error_nwp - use.absolute_error_obs
    use["log_delta"] = use.log_score_nwp - use.log_score_obs
    use["width_delta"] = use.width_90_nwp - use.width_90_obs
    use["coverage_delta"] = use.covered_90_nwp.astype(float) - use.covered_90_obs.astype(float)
    use["skill_group"] = np.select([use.delta.le(-.25), use.delta.ge(.25)],
                                  ["Improves by at least 0.25°F", "Degrades by at least 0.25°F"],
                                  default="Within 0.25°F")
    return use.merge(metadata, on=KEY, validate="one_to_one")


def calibration_table(use, settings, calendar):
    diagnostics = []
    for group, subsets in (("All", [("All", use)]), ("Stage", use.groupby("stage")),
                           ("Season", use.groupby("season")), ("Recent NWP error", use.groupby("recent_error", observed=True))):
        for cohort, rows in subsets:
            daily = rows.groupby("day")[["coverage_delta", "covered_90_obs", "covered_90_nwp",
                                        "point_delta", "log_delta", "width_delta", "delta"]].mean()
            changes = daily.mean().to_dict()
            absolute_coverage_error = abs(changes["covered_90_nwp"] - .9) - abs(changes["covered_90_obs"] - .9)
            point = changes["point_delta"]
            direction = ("Better point accuracy, worse coverage" if point < 0 < absolute_coverage_error else
                         "Better coverage, no point gain" if absolute_coverage_error < 0 <= point else "")
            diagnostics.append(dict(group=group, cohort=str(cohort), dates=len(daily), issues=len(rows),
                coverage_error_delta=absolute_coverage_error, outcome=direction, **changes))
    out = pd.DataFrame(diagnostics)
    bounds = summarize_delta(use.assign(group="All"), settings, ["group"], calendar=calendar)
    out.loc[out.group.eq("All"), ["crps_low", "crps_high"]] = bounds[["low", "high"]].to_numpy()
    return out


def ensemble_without_graph(run, inputs, settings, manifest):
    """Refit one static simplex on May–August for each constituent set and score both on test."""
    from .blending import fit_pool

    frame = inputs.frame
    boundary = frame.loc[frame.day.ge(settings["selection_start"]), "issue_at"].min()
    eligible = (frame.split.eq("validation") & frame.day.ge(settings["blend_start"])
                & frame.day.lt(settings["selection_start"]) & frame.label_at.lt(boundary))
    selected = with_normal(frame.loc[eligible | frame.split.eq("test")], inputs)
    is_fit = eligible.loc[selected.index].to_numpy()
    test = ~is_fit
    names = list(manifest["constituents"].values())
    baseline = [i for i, name in enumerate(names) if "stgnn" not in name]
    pools = np.stack([archive_mass(run, name, selected, settings).astype("float32") for name in names], axis=1)
    complete = (pools.sum(axis=2) > .99).all(axis=1)
    usable = is_fit & complete
    thresholds = np.arange(settings["outcome_min"] - 1, settings["outcome_max"] + 1)
    truth = selected.actual.to_numpy()[:, None] <= thresholds
    results, weights = {}, []
    for label, subset in (("Refit ensemble with GNNs", list(range(len(names)))),
                          ("Refit ensemble without GNNs", baseline)):
        mass = pools[:, subset]
        initial = np.repeat(1 / len(subset), len(subset))
        cdf = mass[usable].cumsum(axis=2)[:, :, :-1]
        learned = fit_pool(cdf, truth[usable], selected.loc[usable, "day"], initial, 1e-6)
        results[label] = score_mass(np.einsum("nmb,m->nb", mass[test & complete], learned),
                                    selected.loc[test & complete], settings)
        weights.extend(dict(pool=label, model=names[idx], weight=w, fit_days=selected.loc[usable, "day"].nunique())
                       for idx, w in zip(subset, learned))
    return results, pd.DataFrame(weights)


def physical_associations(edge):
    primary = edge.loc[edge.origin.ne("KNYC")].copy()
    columns = ["distance_km", "bearing_deg", "elevation_delta_m", "coastline_km",
               "wind_alignment_ms", "temperature_gradient_f", "dewpoint_gradient_f", "forecast_error_f",
               "recent_nwp_error", "source_temperature_f", "stability_proxy", "nwp__disagreement"]
    result = []
    # Report pooled and within-origin associations. The latter remove station mean effects.
    for name in ("edge_hidden", "messages", "node_embedding"):
        matrix = pd.DataFrame(np.stack(primary[name]), index=primary.index).add_prefix("dimension_")
        xy = pd.concat([matrix, primary[columns]], axis=1)
        for label, subset in (("Pooled", xy),
                              ("Within origin", xy - xy.groupby(primary.origin).transform("mean"))):
            correlations = subset.corr(method="spearman").loc[columns, matrix.columns]
            result.append(correlations.rename_axis(index="characteristic", columns="dimension").stack()
                          .rename("spearman").reset_index().assign(scope=label, representation=name))
    return pd.concat(result, ignore_index=True)


def embedding_projection(edge, cache, seed, sample=3600):
    def calculate():
        from umap import UMAP

        rows = edge.loc[edge.origin.ne("KNYC")].copy()
        rows = rows.groupby(["origin", "season"], group_keys=False).sample(
            n=max(2, sample // (rows.origin.nunique() * rows.season.nunique())), random_state=seed)
        output = []
        for field in ("edge_hidden", "messages"):
            x = np.stack(rows[field])
            standardized = StandardScaler().fit_transform(x)
            pca = PCA(n_components=2)
            pc = pca.fit_transform(standardized)
            manifold = UMAP(n_neighbors=24, min_dist=.12, random_state=seed, n_jobs=1).fit_transform(standardized)
            out = rows[[*KEY, "origin", "wind", "season", "setting", "distance_km", "wind_alignment_ms",
                        "temperature_gradient_f", "dewpoint_gradient_f", "stability_proxy",
                        "forecast_error_f", "coastline_km", "regimes", "urbanization_group"]].copy()
            out[["PCA 1", "PCA 2"]] = pc
            out[["UMAP 1", "UMAP 2"]] = manifold
            out["field"] = field
            out["pca_fraction"] = pca.explained_variance_ratio_.sum()
            output.append(out)
        return pd.concat(output, ignore_index=True)
    return cached(cache, f"projections_{sample}_{signature([Path(__file__)])}", calculate, True)


def __file_path__():
    from pathlib import Path

    return Path(__file__)


def transfer_diagnostics(inputs, settings):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    frame = inputs.frame.loc[inputs.frame.split.isin(["train", "test"])].copy()
    frame = frame.sort_values(["issue_at", "day"]).drop_duplicates("issue_at")
    next_hour = frame.set_index("issue_at").KNYC__temp_f.reindex(
        frame.issue_at + pd.Timedelta(hours=3)).to_numpy()
    train_end = frame.loc[frame.split.eq("test"), "issue_at"].min()
    # Keep the train-to-validation embargo at the archived training boundary.
    val_start = inputs.frame.loc[inputs.frame.split.eq("validation"), "issue_at"].min()
    fit = frame.split.eq("train") & (frame.issue_at + pd.Timedelta(hours=3)).lt(val_start) & np.isfinite(next_hour)
    test = frame.split.eq("test") & frame.issue_at.ge(train_end) & np.isfinite(next_hour)
    basic = ["KNYC__temp_f", "KNYC__temp_change_180", "solar_elevation", "season_sin", "season_cos"]
    train = lambda features: make_pipeline(SimpleImputer(), Ridge(alpha=30)).fit(frame.loc[fit, features], next_hour[fit])
    prediction = train(basic).predict(frame.loc[test, basic])
    ref_error = abs(prediction - next_hour[test])
    results = []
    for station in inputs.geo.station:
        recent = [c for c in frame if c.startswith("past_error__") and c.endswith(f"__{station}")]
        sampled = frame.loc[test, recent]
        bias = sampled.mean()
        mae = sampled.abs().mean()
        results.extend(dict(station=station, provider=c.split("__")[1], bias_f=bias[c], mae_f=mae[c],
                            verified_hours=int(sampled[c].count())) for c in recent)
    pairs = []
    for station in inputs.geo.station.iloc[1:]:
        fields = [*basic, f"{station}__temp_f", f"{station}__temp_change_180"]
        residual = abs(train(fields).predict(frame.loc[test, fields]) - next_hour[test])
        block = frame.loc[test, ["day"]].assign(station=station, delta=residual - ref_error)
        pairs.append(block)
    station_scores = summarize_delta(pd.concat(pairs), settings, ["station"],
                                     calendar=inputs.frame.loc[inputs.frame.split.eq("test"), "day"].unique())
    return pd.DataFrame(results), station_scores


def event_response(metadata, edge, nwp, interventions):
    """Align repeatable issue-time proxy crossings and describe forecast/attention changes."""
    rows = metadata.sort_values(KEY).copy()
    grouped = rows.groupby("day")
    direction = grouped.KNYC__wind_from_deg.diff()
    rows["Wind shift ≥60°"] = (((direction + 180) % 360 - 180).abs().ge(60) & rows.KNYC__wind_kt.ge(4))
    marine = rows.wind.eq("Easterly") & rows.KNYC__temp_change_180.lt(0)
    rows["Onshore flow and cooling"] = marine & ~marine.groupby(rows.day).shift(fill_value=False)
    rows["Cloud cover jump ≥0.5"] = grouped.KNYC__cloud.diff().ge(.5)
    rows["Frontal pressure and temperature shift"] = (grouped.KNYC__pressure_hpa.diff(3).abs().ge(2)
                                                     & rows.KNYC__temp_change_180.abs().ge(8))
    rows["Recent NWP error jumps above 5°F"] = (rows.recent_nwp_error.ge(5)
                                              & grouped.recent_nwp_error.shift().lt(5))
    attention = edge.loc[edge.origin.ne("KNYC") & edge.wind_alignment_ms.notna()].copy()
    attention["upstream_attention"] = attention.attention * attention.upstream
    graph = attention.groupby(KEY).upstream_attention.sum().reset_index()
    change = interventions.loc[interventions.method.eq("nwp_mask"), [*KEY, "delta"]]
    case_metrics = graph.merge(nwp[[*KEY, "delta"]].rename(columns={"delta": "NWP − observational CRPS"}),
                               on=KEY).merge(change.rename(columns={"delta": "NWP mask CRPS change"}), on=KEY)
    results = []
    for name in rows.columns[-5:]:
        events = rows.loc[rows[name], KEY].drop_duplicates("day")
        for offset in range(-4, 5):
            use = events.assign(issue_at=events.issue_at + pd.Timedelta(hours=offset))
            matched = use.merge(case_metrics, on=KEY)
            for value in case_metrics.columns[2:]:
                results.append(dict(event=name, hours=offset, metric=value, average=matched[value].mean(),
                                    dates=matched.day.nunique()))
    return pd.DataFrame(results), rows


def select_cases(scores, nwp, availability, event_flags):
    dynamic = "stgnn_dynamic"
    cases = {}
    for name, label in (("raw_initialized_blend", "Largest gain over raw NWP"),
                        ("xgboost_full_extended", "Largest gain over XGBoost"),
                        ("tcn_network", "Largest gain over multistation TCN")):
        paired = compare(scores, dynamic, name).groupby("day").delta.agg(["mean", "size"])
        if not paired.empty:
            common = paired.loc[paired["size"].ge(12)]
            if len(common):
                cases[label] = common["mean"].idxmin()
    cases["Largest GNN error"] = scores[dynamic].groupby("day").crps.mean().idxmax()
    changes = nwp.groupby("day").delta.mean()
    cases["Largest NWP benefit"], cases["Largest NWP degradation"] = changes.idxmin(), changes.idxmax()
    for flag, label in (("sea_breeze_proxy", "Sea-breeze proxy"), ("cold_front_proxy", "Cold-front proxy"),
                        ("warm_front_proxy", "Warm-front proxy"),
                        ("clear_radiational_heating", "Radiational heating"), ("inversion_proxy", "Inversion proxy")):
        days = availability.loc[availability[flag], "day"].unique()
        if len(days):
            delta = changes.reindex(days).dropna()
            cases[label] = (delta - delta.median()).abs().idxmin()
    cloudy = event_flags.loc[event_flags["Cloud cover jump ≥0.5"]]
    if len(cloudy):
        cases["Unexpected cloud development"] = cloudy.sort_values("KNYC__temp_change_180").day.iloc[0]
    return pd.DataFrame({"selection": list(cases), "day": list(cases.values())})


def future_stitched_diagnostic(lake, metadata, settings, provider="hrrr"):
    """A future-valid diagnostic on complete windows, kept outside all forecast comparisons."""
    base = lake / "normalized/nwp/source=open_meteo_history" / f"model={provider}"
    days = metadata[["day", "actual"]].drop_duplicates("day")
    start, finish = days.day.min()[:7], days.day.max()[:7]
    end = (pd.Period(finish, freq="M") + 1).strftime("%Y-%m")
    tables = [pd.read_parquet(path, columns=["station", "valid_at", "init_at", "temp_f"],
                              filters=[("station", "==", "KNYC")])
              for path in sorted(base.glob("month=*/rows.parquet"))
              if start <= path.parent.name.removeprefix("month=") <= end]
    if not tables:
        return pd.DataFrame(columns=["day", "temp_f", "actual", "absolute_error"])
    raw = pd.concat(tables, ignore_index=True).drop_duplicates("valid_at")
    if raw.init_at.notna().any():
        raise ValueError("The retrospective stitched diagnostic expects no initialization metadata")
    raw["day"] = (pd.to_datetime(raw.valid_at, utc=True) - pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")
    aggregate = raw.groupby("day").temp_f.agg([settings["target"], "count"])
    full = aggregate.loc[aggregate["count"].eq(24), settings["target"]].rename("temp_f").reset_index()
    return days.merge(full, on="day").assign(absolute_error=lambda rows: abs(rows.temp_f-rows.actual))

