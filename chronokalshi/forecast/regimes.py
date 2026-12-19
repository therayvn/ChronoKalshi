"""Issue-time predictors and multilabel retrospective meteorological diagnostics."""

import numpy as np
import pandas as pd


def regimes(frame, target):
    cloud = frame.KNYC__cloud
    wind = frame.KNYC__wind_kt
    coastal = frame[[f"{s}__temp_f" for s in ("KLGA", "KFRG", "KISP")]].mean(axis=1)
    inland = frame[[f"{s}__temp_f" for s in ("KCDW", "KSMQ")]].mean(axis=1)
    easterly = frame.KNYC__wind_from_deg.between(60, 170)
    change = frame.KNYC__temp_change_180
    disagreement = frame.nwp__disagreement
    frame["available_regime"] = np.select(
        [disagreement.ge(5), easterly & (coastal - inland).lt(-3), change.abs().ge(8),
         cloud.ge(.75), cloud.le(.25) & frame.solar_elevation.gt(10), wind.ge(14)],
        ["high_disagreement", "marine_flow", "rapid_change", "cloudy", "clear", "windy"], default="other")
    one = frame.drop_duplicates("day").set_index("day")
    arrays = {key.removeprefix("retro_"): pd.DataFrame(np.stack(one[key]), index=one.index)
              for key in one if key.startswith("retro_")}
    temp, cover, speed, direction = (arrays[key] for key in ("temp_f", "cloud", "wind_kt", "wind_from_deg"))
    pressure, dew = arrays["pressure_hpa"], arrays["dewpoint_f"]
    change3 = temp.diff(max(1, temp.shape[1] // 8), axis=1)
    pressure3 = pressure.diff(max(1, temp.shape[1] // 8), axis=1)
    noon = cover.iloc[:, cover.shape[1] // 3:cover.shape[1] * 3 // 4]
    sea = direction.ge(60) & direction.le(170)
    last = slice(sea.shape[1] // 2, sea.shape[1] * 5 // 6)
    morning = slice(sea.shape[1] // 4, sea.shape[1] // 2)
    verify = np.stack(one.verification.to_numpy()).reshape(len(one), temp.shape[1], -1)
    frame_daily = frame.groupby("day", sort=False)
    any_precip = ((arrays["precip_1h_in"].max(axis=1) > .02) | (arrays["precip_1min_in"].max(axis=1) > .01))
    high = temp.max(axis=1)
    low = temp.min(axis=1)
    warm_end = high.ge(90).rolling(3).sum().ge(3)
    cold_end = low.le(20).rolling(3).sum().ge(3)
    warm = warm_end | warm_end.shift(-1, fill_value=False) | warm_end.shift(-2, fill_value=False)
    cold = cold_end | cold_end.shift(-1, fill_value=False) | cold_end.shift(-2, fill_value=False)
    urban = (temp.iloc[:, :temp.shape[1] // 4] -
             pd.DataFrame(verify[:, :temp.shape[1] // 4, -1], index=temp.index)).median(axis=1).ge(5)
    raw = frame.loc[frame.local_day_offset.lt(0)].groupby("day").nwp__stitched_point.first()
    forecast_error = raw.sub(one.actual).abs()
    available_bl = frame_daily.nwp__future_boundary_layer_height.max() if "nwp__future_boundary_layer_height" in frame else None
    snow = frame_daily.nwp__future_snow_depth.max() if "nwp__future_snow_depth" in frame else None
    tests = {
        "clear_radiational_heating": noon.mean(axis=1).le(.25) & noon.count(axis=1).ge(4) & high.sub(low).ge(10),
        "persistent_cloud": cover.mean(axis=1).ge(.75) & cover.count(axis=1).ge(10),
        "marine_influence": sea.iloc[:, last].mean(axis=1).ge(.5) & dew.mean(axis=1).gt(45),
        "sea_breeze_proxy": sea.iloc[:, morning].mean(axis=1).lt(.35) & sea.iloc[:, last].mean(axis=1).gt(.5)
                            & change3.iloc[:, last].min(axis=1).le(-2),
        "cold_front_proxy": change3.min(axis=1).le(-8) & pressure3.max(axis=1).ge(2),
        "warm_front_proxy": change3.max(axis=1).ge(8) & pressure3.min(axis=1).le(-2),
        "inversion_proxy": (temp.iloc[:, :temp.shape[1] // 3].min(axis=1).sub(
                            temp.iloc[:, :temp.shape[1] // 3].iloc[:, 0]).le(-5)
                            & cover.iloc[:, :cover.shape[1] // 3].mean(axis=1).le(.3)
                            & speed.iloc[:, :speed.shape[1] // 3].median(axis=1).le(5)),
        "strong_mixing_proxy": speed.quantile(.8, axis=1).ge(14) if available_bl is None else
                               speed.quantile(.8, axis=1).ge(14) & available_bl.ge(850),
        "heat_wave": warm, "cold_spell": cold, "precipitation_reported": any_precip,
        "rapid_temperature_change": change3.abs().max(axis=1).ge(10),
        "urban_heat_island_proxy": urban,
        "high_nwp_disagreement": frame_daily.nwp__disagreement.max().ge(5),
        "large_day_ahead_nwp_error": forecast_error.ge(6),
    }
    if snow is not None:
        tests["snow_cover_nwp_proxy"] = snow.gt(.01)
    membership = pd.DataFrame(tests, index=one.index).fillna(False)
    frame["regimes"] = frame.day.map(membership.apply(lambda row: ",".join(row.index[row]), axis=1)).fillna("")
    frame["season"] = (pd.to_datetime(frame.day).dt.month % 12 // 3).map(dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    return frame, membership.reset_index()
