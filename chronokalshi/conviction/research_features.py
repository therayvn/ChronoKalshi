"""Causal weather and market features for the simple research baselines."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from ..temperature import HIGH_COLUMNS
from .models import Residual, normalized


WEATHER_VARIANTS = ("aligned", "aligned_ifs", "aligned_aifs", "provider_aligned")
EVENT_FEATURES = ("observation_event", "run_event", "repricing_event")
MARKET_FIELDS = ("price", "spread", "quote_age", "volume_15", "hour_sin", "hour_cos",
                 "scheduled_close_minutes", "history_change_5", "history_change_30")
NWS = "NWS CLINYC"


def settlement_observations(path, start, end):
    """Optional rule-matched temperature feed, keyed by its rule-defined settlement day."""
    if path is None:
        return {}
    observations = pd.read_parquet(Path(path), filters=[("day", ">=", start), ("day", "<=", end)])
    required = {"day", "provider", "observed_at", "available_at", "temp_f", "source"}
    if not required.issubset(observations):
        raise ValueError(f"Settlement observations require {sorted(required)}")
    for field in ("observed_at", "available_at"):
        if not isinstance(observations[field].dtype, pd.DatetimeTZDtype):
            raise ValueError(f"{field} must contain timezone-aware source timestamps")
        observations[field] = observations[field].dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if (observations[list(required)].isna().any().any()
            or observations.available_at.lt(observations.observed_at).any()
            or not np.isfinite(observations.temp_f).all()):
        raise ValueError("Settlement observations have invalid values or availability")
    return dict(tuple(observations.groupby(["day", "provider"], sort=False)))


def weather_features(frame, row, observations, interval, weather_delay):
    first = frame.drop_duplicates("decision_at").set_index("decision_at")
    clock = first.index
    weather = first.filter(regex=r"^(wx_|nwp_|running_high_)")
    weather = weather.reindex(clock - pd.Timedelta(minutes=weather_delay), method="ffill")
    weather.index = clock
    for col in weather.filter(regex=r"(_age|_release_age|_run_age)$"):
        weather[col] += weather_delay / (60 if col.startswith("nwp_") else 1)

    def series(name):
        return weather.get(name, pd.Series(np.nan, index=clock))

    air = series("wx_KNYC_minute_temp_f").combine_first(series("wx_KNYC_metar_temp_f"))
    age = series("wx_KNYC_minute_age").where(series("wx_KNYC_minute_temp_f").notna(),
                                             series("wx_KNYC_metar_age"))
    # The observation timestamp can advance even when the reported temperature is unchanged.
    seen = pd.Series(clock, index=clock) - pd.to_timedelta(age.fillna(0), unit="min")
    age = age.where(air.notna())
    released = (seen.gt(seen.shift()) | age.shift().isna()) & age.notna()
    if HIGH_COLUMNS[0] in weather:
        proxy_high = series(HIGH_COLUMNS[0])
    else:
        proxy_high = series("wx_KNYC_minute_max_so_far").combine_first(
            series("wx_KNYC_metar_max_so_far")).combine_first(air.cummax())
    # With no long-coverage NWP run, use current trend and time remaining as a simple proxy.
    trend = series("wx_KNYC_minute_trend_60").combine_first(air - air.shift(max(1, 60 // interval)))
    daylight = (17 - first.hour - weather_delay / 60).clip(0, 4)
    projected = np.maximum(proxy_high, air + trend.fillna(0).clip(0, 3) * daylight)
    sources = pd.Series("Central Park observation proxy", index=clock)
    aligned = observations.get((row.day, row.provider))
    if aligned is not None:
        aligned = aligned.sort_values(["available_at", "observed_at"])
        source_values = {}
        highs = []
        for observation in aligned.itertuples(index=False):
            source_values[observation.observed_at] = observation.temp_f
            highs.append(max(source_values.values()))
        official = aligned.assign(high=highs, ready=aligned.available_at)
        aligned = pd.merge_asof(pd.DataFrame({"at": clock - pd.Timedelta(minutes=weather_delay)}),
                                official[["ready", "observed_at", "high", "source"]],
                                left_on="at", right_on="ready", direction="backward").set_axis(clock)
        remaining_heating = (projected - proxy_high).clip(lower=0).fillna(0.)
        projected = (aligned.high + remaining_heating).combine_first(projected)
        proxy_high = aligned.high.combine_first(proxy_high)
        sources = aligned.source.combine_first(sources)
        released |= aligned.ready.notna() & aligned.ready.ne(aligned.ready.shift())
    else:
        aligned = pd.DataFrame({"high": np.nan}, index=clock)
    peak = weather.filter(regex=r"^nwp_(ifs|aifs|hrrr|gfs)_minutes_until_peak$").median(axis=1)
    revisions = {}
    for model in ("ifs", "aifs", "hrrr", "gfs"):
        release = series(f"nwp_{model}_release_age")
        maximum = series(f"nwp_{model}_remaining_max")
        revision = series(f"nwp_{model}_max_revision").combine_first(maximum.diff())
        revisions[model] = revision.where(release.diff().lt(-.001))
    revision = pd.DataFrame(revisions, index=clock).median(axis=1).fillna(0.)
    daily = pd.DataFrame({
        "running_high": proxy_high, "projected_high": projected,
        "verified_weather": aligned.high.notna(), "weather_source": sources.where(proxy_high.notna(), "missing"),
        "freshness": (1 - age / 100).clip(0, 1).fillna(0),
        "observation_event": released.astype(float), "run_event": revision.abs().ge(1.).astype(float),
        "observation_change": air.diff().where(released, 0.).fillna(0.),
        "run_change": revision,
        "minutes_to_peak": peak.sub(weather_delay).clip(lower=0).fillna((16 - first.hour).clip(lower=0) * 60),
    }, index=clock)
    for model in ("ifs", "aifs"):
        maximum = series(f"nwp_{model}_remaining_max")
        daily[f"{model}_high"] = np.maximum(proxy_high, maximum)
        daily[f"{model}_covered"] = maximum.notna() & proxy_high.notna()
    weather["wx_KNYC_temperature"] = air
    weather["wx_price_vs_heating"] = np.nan  # contract-level interaction is rebuilt below
    market = frame.drop(columns=frame.columns.intersection(weather.columns)).join(weather, on="decision_at")
    market["wx_price_vs_heating"] = market.history_change_30 * market.get("wx_KNYC_minute_trend_30", np.nan)
    market = market.join(daily, on="decision_at")
    market["repricing_event"] = market.history_change_5.abs().ge(.05).astype(float)
    return market


def temperature_probability(frame, power):
    return normalized(frame.market_probability.to_numpy().clip(1e-7, 1) ** power, frame)


def loss(probability, frame):
    use = frame.win.eq(1).to_numpy() & frame.distribution_coverage.eq(1).to_numpy()
    if not use.any():
        return np.inf
    values = -np.log(probability[use].clip(1e-12, 1))
    return pd.Series(values, index=frame.day.to_numpy()[use]).groupby(level=0).mean().mean()


class SettlementScreen:
    """Coherent market calibration and validation-only shrinkage of simple weather forecasts."""

    def fit(self, train, validation, spec, min_provider_dates):
        self.residual = Residual(spec, "local").fit(train)
        self.errors = {}
        winners = train.loc[train.win.eq(1)].copy()
        for name, field in (("aligned", "projected_high"), ("aligned_ifs", "ifs_high"),
                            ("aligned_aifs", "aifs_high"), ("provider_aligned", "projected_high")):
            rows = winners.loc[winners.verified_weather] if name == "provider_aligned" else winners
            supported = rows.dropna(subset=[field]).assign(error=lambda x: x.actual - x[field])
            for provider, subset in [("pooled", supported), *supported.groupby("provider")]:
                days = subset.groupby("day").error.mean()
                if len(days) >= min_provider_dates and (name != "provider_aligned" or provider != "pooled"):
                    self.errors[name, provider] = (float(days.median()), float(max(1.5, days.std())))
        self.power = 1.
        if validation.loc[validation.distribution_coverage.eq(1)].shape[0]:
            self.power = float(minimize_scalar(
                lambda power: loss(temperature_probability(validation, power), validation),
                bounds=(.35, 3.), method="bounded").x)
        self.weights = {}
        raw, gates = self.candidates(validation)
        base = raw["temperature"]
        for name in gates:
            weather, gate = raw[name], gates[name]
            self.weights[name] = min((0., .1, .25, .5, .75, 1.), key=lambda w:
                                     loss(base + w * gate * (weather - base), validation))
        return self

    def candidates(self, frame):
        base = temperature_probability(frame, self.power)
        residual = self.residual.predict(frame).probability
        raw = {"consensus": frame.market_probability.to_numpy(), "temperature": base, "residual_local": residual}
        freshness = frame.freshness.to_numpy()
        gates = {"residual_shrunk": freshness}
        raw["residual_shrunk"] = residual
        for variant, field in zip(WEATHER_VARIANTS, ("projected_high", "ifs_high", "aifs_high", "projected_high"),
                                  strict=True):
            bias = frame.provider.map({p: v[0] for (name, p), v in self.errors.items() if name == variant})
            spread = frame.provider.map({p: v[1] for (name, p), v in self.errors.items() if name == variant})
            if (variant, "pooled") in self.errors:
                mean, sigma = self.errors[variant, "pooled"]
                bias, spread = bias.fillna(mean), spread.fillna(sigma)
            peak = (frame[field] + bias).to_numpy()
            supported = np.isfinite(peak) & np.isfinite(spread.to_numpy())
            if variant == "provider_aligned":
                supported &= frame.verified_weather.to_numpy()
            upper = ndtr((frame.bucket_high.fillna(np.inf) + .5 - peak) / spread)
            lower = ndtr((frame.bucket_low.fillna(-np.inf) - .5 - peak) / spread)
            values = np.where(supported, (upper - lower).clip(1e-7, 1), base)
            raw[variant] = normalized(values, frame)
            gates[variant] = supported * freshness
        return raw, gates

    def predict(self, frame):
        raw, gates = self.candidates(frame)
        base = raw["temperature"]
        for name, gate in gates.items():
            raw[name] = base + self.weights[name] * gate * (raw[name] - base)
        return raw
