"""Copy frozen forecast artifacts into the local retirement archive."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from chronokalshi.forecast.artifacts import json_write
from chronokalshi.store import atomic

FORECASTS = (
    "boosted_gnn_max", "chronos3_tiny", "chronos_15min_max", "crazy8_pmf",
    "crazy8_pmf_precision", "crazy8_score_diagnostic", "deterministic_nwp",
    "deterministic_nwp_smoke", "extended_max", "extended_probabilistic_max", "finetune_max",
    "full_gnn_max", "gnn_explainability_max", "history_max", "ifs_hres_max",
    "ifs_hres_single_run_max", "ifs_report_smoke", "primary_max", "primary_min",
    "remaining_upside", "remaining_upside_precision", "meteorological_feature_importance",
)
CONFIGS = ("boosted_gnn", "conviction", "crazy8_pmf", "crazy8_prime", "deterministic_nwp",
           "extended_forecast", "forecast", "full_gnn", "ifs_forecast")
EXCLUDE = {"run_cache", "observation_cache", "__pycache__", "prepared.parquet", "workflow.lock"}
SOURCE_REVISION = "5e9e3c6609517a9c23f14ed4a0b85a3fc8217aa9"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive(lake, configs):
    destination = lake / "archive/model_retirement"
    manifest = destination / "manifest.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        for name, expected in files.items():
            if checksum(destination / name) != expected["sha256"]:
                raise ValueError(f"Archived artifact failed verification for {name}")
        return destination, len(files)
    inputs = [(lake / "forecast" / name, Path("forecast") / name) for name in FORECASTS]
    inputs.append((lake / "forecast/hf", Path("forecast/hf")))
    files = [(configs / f"{name}.toml", Path("config") / f"{name}.toml") for name in CONFIGS]
    inventory = {}
    for source, relative in inputs:
        if not source.is_dir():
            continue
        for path in sorted(source.rglob("*")):
            part = path.relative_to(source)
            if path.is_file() and not (set(part.parts) & EXCLUDE) and path.suffix != ".lock":
                files.append((path, relative / part))
    for source, relative in files:
        if not source.is_file():
            continue
        target = destination / relative
        digest = checksum(source)
        if not target.exists():
            atomic(target, lambda stage: shutil.copy2(source, stage))
        if checksum(target) != digest:
            raise ValueError(f"Archive differs from source for {relative}. Preserve both versions for review.")
        inventory[relative.as_posix()] = {"bytes": target.stat().st_size, "sha256": digest}
    json_write(destination / "manifest.json", {"source_revision": SOURCE_REVISION, "files": inventory})
    return destination, len(inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data"))
    parser.add_argument("--configs", type=Path, default=Path("config"))
    args = parser.parse_args()
    target, count = archive(args.lake, args.configs)
    print(f"Verified {count:,} files in {target}")


if __name__ == "__main__":
    main()
