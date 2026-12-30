"""Active daily-high model configurations and benchmark roles."""

from .deterministic_nwp import SOURCES

PRIMARY = {"IFS": ("ifs",), "HRRR": ("hrrr",), "NBM": ("nbm",), "Trio": SOURCES}
ENGINES = ("xgboost", "lightgbm")
ROLES = {"latest": "primary", "high": "primary", "direct": "benchmark", "residual": "benchmark"}
RETIRED = frozenset(("boosted_gnn", "full_gnn", "static_gnn", "crazy_8", "trio_crazy_8", "checkpoint"))
DEFAULT_METHODS = {"latest": ("point", "quantile"), "high": ("hurdle",)}


def slug(text):
    return text.lower().replace(" ", "_")
