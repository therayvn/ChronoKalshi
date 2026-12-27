"""Read native station cards without collapsing their fixed-width sparse cells."""

import re

import pandas as pd

from .schema import as_utc, provenance, records, station_metadata

HEADER = re.compile(r"^\s*(\S+)\s+NBM\s+(?:V\s*([\d.]+)\s+)?(NB[HSEXP])\s+GUIDANCE\s+(\d+/\d+/\d+)\s+(\d{4})\s+UTC")
CELL = re.compile(r"-?\d+(?:\.\d+)?")
FIELDS = {
    "TMP": ("temperature_2m", "degF", 1), "TSD": ("temperature_2m", "degF", 1),
    "DPT": ("dew_point_2m", "degF", 1), "DSD": ("dew_point_2m", "degF", 1),
    "RH": ("relative_humidity_2m", "percent", 1), "SKY": ("cloud_cover", "percent", 1),
    "SSD": ("cloud_cover", "percent", 1), "WDR": ("wind_direction_10m", "degree", 10),
    "WSP": ("wind_speed_10m", "kn", 1), "WSD": ("wind_speed_10m", "kn", 1),
    "GST": ("wind_gusts_10m", "kn", 1), "GSD": ("wind_gusts_10m", "kn", 1),
    "SLP": ("sea_level_pressure", "hPa", 1), "SOL": ("shortwave_radiation", "W m-2", 10),
    "TXN": ("temperature_extreme_2m", "degF", 1), "XND": ("temperature_extreme_2m", "degF", 1),
    "TXNMN": ("temperature_extreme_2m", "degF", 1), "TXNSD": ("temperature_extreme_2m", "degF", 1),
}
QUANTILE_DIGITS = {"1": .10, "2": .25, "5": .50, "7": .75, "9": .90}
STD = {"TSD", "DSD", "SSD", "WSD", "GSD", "XND", "TXNSD"}


def station_cards(lines, stations):
    wanted = set(stations)
    station, block, header = None, [], None
    for line in lines:
        line = line.decode("ascii", "replace") if isinstance(line, bytes) else line
        if " GUIDANCE" in line and (match := HEADER.match(line)):
            if station in wanted:
                yield header, block
                wanted.remove(station)
                if not wanted:
                    break
            station, header, block = match[1], match, []
        elif station in wanted:
            block.append(line)
    else:
        if station in wanted:
            yield header, block


def field(code, valid, product, model_version):
    quantile = QUANTILE_DIGITS.get(code[-1]) if re.search(r"P[12579]$", code) else None
    base = code[:-2] if quantile is not None else code
    if base in {"X/N", "N/X"}:
        base = "TXN"
    variable, unit, scale = FIELDS.get(base, ("bulletin_" + base.lower(), "native", 1))
    statistic = "quantile" if quantile is not None else (
        "stddev" if base in STD else "mean" if base == "TXNMN" else "deterministic")
    start, end = pd.NaT, pd.NaT
    if variable == "temperature_extreme_2m":
        if valid.hour not in (0, 12):
            raise ValueError(f"Unexpected NBM extrema reporting hour {valid}")
        is_max = valid.hour == 0
        variable = "maximum_temperature_2m" if is_max else "minimum_temperature_2m"
        # Card labels are the nominal 00/12 UTC reporting slots, not the native window ends.
        start = valid - pd.Timedelta(hours=12)
        end = start + pd.Timedelta(hours=18)
    elif match := re.fullmatch(r"([PQSTI])(\d{2})", base):
        kind, hours = match[1], int(match[2])
        start, end = valid - pd.Timedelta(hours=hours), valid
        if kind in "PT":
            variable, unit = ("precipitation" if kind == "P" else "thunderstorm"), "percent"
            statistic = "probability"
        elif kind in "QI":
            variable, unit, scale = ("precipitation" if kind == "Q" else "ice_accumulation"), "in", .01
        else:
            variable, unit, scale = "snowfall", "in", .1
    elif base == "SOL":
        if product in {"NBE", "NBX"}:
            start, end = valid - pd.Timedelta(hours=12), valid
        if model_version.startswith("3."):
            scale = 1
    return dict(variable=variable, unit=unit, statistic=statistic, quantile=quantile,
                window_start=start, window_end=end), scale


def parse(lines, points, init, product, url, modified=None, etag=None, *, fetched_at=None):
    locations = {point.station: point for point in points.itertuples(index=False)}
    rows = []
    for header, lines in station_cards(lines, locations):
        station, embedded, card, date, hhmm = header.groups()
        card_init = as_utc(f"{date} {hhmm[:2]}:{hhmm[2:]}")
        if card != product or card_init != init:
            raise ValueError(f"Station card run does not match {product} at {init}")
        clock = next((line for line in lines if line.startswith(" FHR ")), None)
        relative = clock is not None
        if clock is None:
            clock = next((line for line in lines if line.startswith(" UTC ")), "")
        slots = list(re.finditer(r"\d+", clock))
        if not slots:
            raise ValueError(f"No forecast clock for {station} in {url}")
        leads = [int(slot[0]) for slot in slots]
        if not relative:
            # NBH clocks repeat after midnight and may have both t+1 and t+25.
            last = 0
            for i, hour in enumerate(leads):
                leads[i] = last = last + (hour - init.hour - last - 1) % 24 + 1
        info = provenance(init, product, url, modified, etag, fetched_at=fetched_at, embedded=embedded)
        info.update(station_metadata(locations[station]), grid_rank=0, grid_resolution_km=2.5,
                    extraction="noaa_station_card_closest_usable_cell")
        for line in lines:
            prefix = re.match(r"^ (X/N|N/X|[A-Z][A-Z0-9]{1,5})(?=\s)", line)
            if not prefix or prefix[1] in {"DT", "UTC", "FHR"}:
                continue
            code = prefix[1]
            for slot, lead in zip(slots, leads):
                value = line[slot.end() - 3:slot.end()].strip()
                if not CELL.fullmatch(value) or (not code.startswith("SLP") and value in {"999", "-99", "-88", "998"}):
                    continue
                value = float(value)
                valid = init + pd.Timedelta(hours=lead)
                definition, scale = field(code, valid, product, info["model_version"])
                # The station card omits the thousands digit from whole-millibar SLP.
                native_unit = definition["unit"]
                if definition["variable"] == "sea_level_pressure" and product == "NBP":
                    normalized = (1000 if value < 500 else 0) + value
                    native_unit = "encoded_hPa"
                else:
                    normalized = value * scale
                    if scale != 1:
                        native_unit = f"{scale:g} {native_unit}"
                rows.append(dict(info, **definition, lead_minutes=lead * 60, valid_at=valid,
                                 native_field=code, native_value=value, native_unit=native_unit, value=normalized))
    return records(rows)
