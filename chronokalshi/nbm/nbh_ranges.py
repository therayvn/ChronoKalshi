"""Locate the requested NBH station cards with verified HTTP ranges."""

import re
from threading import Lock

from .schema import version

HEADER = re.compile(rb"^[ \t]*([^\s]+)[ \t]+NBM[ \t]+(?:V[ \t]*[\d.]+[ \t]+)?"
                    rb"NBH[ \t]+GUIDANCE[ \t]+\d+/\d+/\d+[ \t]+\d{4}[ \t]+UTC", re.M)
WINDOW = 96 * 1024
MAX_REQUESTS = 27
STATIONS = ("KCDW", "KEWR", "KFRG", "KHPN", "KISP", "KLGA", "KNYC", "KSMQ", "KTEB")
# Initial search hints from verified NOAA objects. A hint is never used as
# evidence of a station's presence or absence.
SEEDS = {
    "3.2": (15317669, [6007124, 6847904, 7049918, 7584275, 7865507, 8127866, 9036200, 10170848, 10414577]),
    "4.2": (28756136, [13061009, 14572712, 14983382, 15868631, 16372613, 16994207, 18647822, 20717939, 21182555]),
    "5.1": (28399674, [11892461, 13379009, 13784999, 14653193, 15146627, 15749366, 17363957, 19397030, 19846742]),
}


def windows(centers, size):
    merged = []
    for center in sorted(centers):
        first = max(0, min(center - WINDOW // 2, size - WINDOW))
        last = min(size - 1, first + WINDOW - 1)
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(last, merged[-1][1])
        else:
            merged.append((first, last))
    return merged


class CardSearch:
    def __init__(self):
        self.hints = {}
        self.lock = Lock()

    def remember(self, obj, offsets):
        model = version(obj.init)[0]
        with self.lock:
            self.hints.setdefault(model, {}).update(offsets)
            self.hints.setdefault((model, obj.init.hour), {}).update(offsets)

    def track(self, chunks, obj, stations):
        """Learn exact offsets during the ordinary streaming fallback."""
        offset, pending, offsets = 0, b"", {}
        try:
            for chunk in chunks:
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if b" GUIDANCE" in line and (header := HEADER.match(line)):
                        station = header[1].decode("ascii")
                        if station in stations and station not in offsets:
                            offsets[station] = offset / obj.size
                    offset += len(line) + 1
                    yield line
            if pending:
                yield pending
        finally:
            self.remember(obj, offsets)

    def read(self, client, obj, stations, budget, telemetry):
        """Return complete target cards, or let the caller stream the original bulletin."""
        model = version(obj.init)[0]
        seed = {"3": "3.2", "4": "4.2", "5": "5.1"}.get(model.split(".")[0], "5.1")
        total, origin = SEEDS[seed]
        baseline = {station: offset / total for station, offset in zip(STATIONS, origin, strict=True)}
        with self.lock:
            hints = {**baseline, **self.hints.get(model, {}), **self.hints.get((model, obj.init.hour), {})}
        centers = {station: int(hints.get(station, .5) * obj.size) for station in stations}
        bounds = {station: (0, obj.size - 1) for station in stations}
        found, offsets, seen = {}, {}, {}
        requested = set()
        while centers:
            ranges = [item for item in windows(centers.values(), obj.size) if item not in requested]
            if not ranges or len(requested) + len(ranges) > MAX_REQUESTS:
                return None
            for first, last in ranges:
                if not budget.reserve(last - first + 1):
                    telemetry["range_budget_deferred"] = True
                    return None
                raw = client.range(obj, first, last)
                telemetry["payload_bytes"] += len(raw)
                requested.add((first, last))
                # A range can start or end in the middle of a card. Only cards
                # bounded by the next verified header (or EOF) are eligible.
                prefix = raw.find(b"\n") + 1 if first else 0
                matches = list(HEADER.finditer(raw, prefix))
                for index, match in enumerate(matches):
                    name = match[1].decode("ascii")
                    seen[first + match.start()] = name
                    if name not in stations or name in found:
                        continue
                    if index + 1 < len(matches) or last == obj.size - 1:
                        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
                        found[name] = raw[match.start():end]
                        offsets[name] = (first + match.start()) / obj.size
            missing = stations - found.keys()
            if not missing:
                self.remember(obj, offsets)
                return b"\n".join(found[station] for station in sorted(found)).splitlines()
            for station in missing:
                lower, upper = bounds[station]
                lower = max((offset for offset, name in seen.items() if name < station), default=lower)
                upper = min((offset for offset, name in seen.items() if name > station), default=upper)
                bounds[station] = lower, upper
                if upper <= lower:
                    return None
            centers = {station: (bounds[station][0] + bounds[station][1]) // 2 for station in missing}
        return None
