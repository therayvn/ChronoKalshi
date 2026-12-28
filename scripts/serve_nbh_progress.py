"""Serve the NBH backfill dashboard on this computer."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo

from watch_nbh import Manifests, PHASE, read_log, snapshot


def stored_bytes(root):
    areas = ("normalized/nbm/product=NBH", "nbm/manifest/product=NBH",
             "normalized/nwp/source=noaa_nbm_nbh/model=nbh")
    size = 0
    for area in areas:
        for path in (root / area).rglob("*.parquet"):
            try:
                size += path.stat().st_size
            except FileNotFoundError:
                pass  # A compacted partition replaced the input shard.
    return size


class Dashboard:
    def __init__(self, lake, log, window, timezone):
        self.lake, self.log, self.window, self.timezone = lake, log, window, timezone
        self.manifests = Manifests(lake)
        self.lock = Lock()
        self.cached = None
        self.refreshed = 0

    def read(self):
        with self.lock:
            if self.cached is not None and monotonic() - self.refreshed < 5:
                return self.cached
            lines = read_log(self.log)
            errors = read_log(self.log.with_name(self.log.name.removesuffix(".out.log") + ".err.log"))
            phases = [match for line in lines if (match := PHASE.fullmatch(line))]
            published = [line for line in lines if line.startswith("Published ")]
            complete = next((line for line in reversed(lines) if "NBH backfill finished with exit code" in line), None)
            result = snapshot(self.manifests.read(), phases, self.window, include_months=True) if phases else None
            self.cached = json.dumps({
                "progress": result, "stored_bytes": stored_bytes(self.lake), "timezone": self.timezone,
                "log": self.log.name, "output": lines[-22:], "retries": errors[-16:],
                "latest_publication": published[-1] if published else None, "completion": complete,
            }, allow_nan=False).encode("utf-8")
            self.refreshed = monotonic()
            return self.cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--log", type=Path, help="Backfill output log. Defaults to the latest launch.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--window", type=int, default=30, help="Minutes of recent progress used for the ETA.")
    parser.add_argument("--timezone", default="America/New_York")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.window <= 0:
        parser.error("use a valid TCP port and a positive ETA window")
    ZoneInfo(args.timezone)
    log = args.log or max((args.lake / "nbm").glob("nbh_backfill_*.out.log"), default=None)
    if log is None or not log.is_file():
        parser.error("no NBH backfill output log found")
    dashboard = Dashboard(args.lake, log, args.window, args.timezone)
    html = Path(__file__).with_name("nbh_progress.html").read_bytes()
    hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                self.send_error(403)
                return
            if self.path == "/":
                content, mime = html, "text/html"
            elif self.path == "/api/progress":
                try:
                    content = dashboard.read()
                except Exception as exc:
                    self.log_error("NBH snapshot unavailable: %s", exc)
                    self.send_error(503, "Progress snapshot unavailable")
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def log_request(self, code="-", size="-"):
            if code != 200 and self.path != "/favicon.ico":
                super().log_request(code, size)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"NBH dashboard at http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
