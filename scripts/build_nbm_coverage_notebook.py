"""Generate the historical NBM ingestion notebook."""

from pathlib import Path
from textwrap import dedent

import nbformat as nb


def text(source):
    return nb.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    return nb.v4.new_code_cell(dedent(source).strip())


notebook = nb.v4.new_notebook(cells=[
    text("""
        # Historical NBM coverage and storage

        The archive preserves UTC initializations, native forecast windows, and individual object
        availability. An archive prefix is evidence that NOAA listed a day. A stored run requires
        at least one extracted point value. Missing cells in the coverage figures can reflect
        unattempted dates, unpublished objects, or an acquisition problem.

        Set `NBM_LAKE`, `NBM_AUDIT_START`, and `NBM_AUDIT_END` before running the notebook.
        The audit range is half-open and UTC. The default spans the known native GRIB2 archive.
    """),
    code("""
        import os
        from pathlib import Path

        import pandas as pd
        import plotly.express as px
        import plotly.io as pio
        from IPython.display import display

        from chronokalshi.nbm import archive, report
        from chronokalshi.nbm.schema import FIRST_DAY, RELEASES, as_utc
        from chronokalshi.nbm.storage import Storage

        root = Path(os.getenv("NBM_LAKE", "data"))
        start = as_utc(os.getenv("NBM_AUDIT_START", FIRST_DAY))
        end = as_utc(os.getenv("NBM_AUDIT_END", pd.Timestamp.now(tz="UTC").normalize().date().isoformat()))
        pio.renderers.default = "plotly_mimetype"
        px.defaults.template = "plotly_white"
        tables = report.audit(root, start, end)
        runs, manifest = tables["runs"], tables["manifest"]
        days = report.inventory(root, start, end)
        if not days.empty:
            print(f"{days.prefix_available.sum():,} listed daily prefixes across {len(days):,} inventoried days.")
        storage = Storage(root)
        usage = storage.usage()
        print(f"{usage:,} persistent bytes across all NBM files. Hard ceiling {storage.limit:,} bytes.")
        display(report.product_storage(root))
    """),
    text("## Hourly initialization completeness and acquisition outcomes"),
    code("""
        if not runs.empty:
            coverage = report.totals(runs, ["product"])
            coverage["utc_hours_in_scope"] = len(pd.date_range(start, end, freq="h", inclusive="left"))
            coverage["share_of_utc_hours"] = coverage.runs / coverage.utc_hours_in_scope
            display(coverage)
            # All 24 hours are shown for comparison. Some secondary products publish on fewer cycles.
            products = sorted(runs["product"].unique())
            for product in products:
                native = runs.loc[runs["product"].eq(product), ["init_at"]].drop_duplicates()
                found = pd.Series(1, index=pd.DatetimeIndex(native.init_at))
                if manifest.empty:
                    recorded = pd.Series(dtype="int64")
                else:
                    product_rows = manifest.loc[manifest["product"].eq(product)]
                    codes = {"not_listed": 1, "day_not_listed": 1, "download_failed": 2,
                             "inventory_failed": 2, "storage_deferred": 2, "budget_deferred": 2,
                             "no_selected_messages": 3, "no_point_values": 3, "stations_not_in_card": 3}
                    recorded = (product_rows.assign(code=product_rows.status.map(codes).fillna(0))
                                .groupby("init_at").code.max())
                hours = pd.date_range(start, end, freq="h", inclusive="left")
                flags = recorded.reindex(hours).fillna(0)
                flags.loc[found.index] = 4
                heat = pd.DataFrame({"day": hours.date, "UTC hour": hours.hour, "coverage": flags.to_numpy()})
                fig = px.imshow(heat.pivot(index="UTC hour", columns="day", values="coverage"), aspect="auto",
                                title=f"{product} by UTC initialization",
                                color_continuous_scale=["#f4f4f4", "#9098a1", "#a83422", "#dfa527", "#23665c"],
                                zmin=0, zmax=4)
                fig.update_coloraxes(colorbar=dict(tickvals=[0, 1, 2, 3, 4],
                    ticktext=["Untracked", "No listing", "Failed or deferred", "No usable field", "Stored"]))
                fig.show()
        if not manifest.empty:
            display(manifest.groupby(["product", "status"]).agg(
                runs=("init_at", "nunique"), objects=("source_object", "size")).reset_index())
        if not tables["quality"].empty:
            display(tables["quality"].groupby("product")[["rows", "invalid"]].sum())
    """),
    text("## Features, native forecast horizons, and station coverage"),
    code("""
        features = report.totals(tables["features"], ["product", "model_version", "variable", "statistic", "unit"])
        display(features)
        indexed = report.indexed_features(root, start, end)
        if not indexed.empty:
            print("Fields advertised in sampled NOAA GRIB indexes, including fields outside the downloaded profile.")
            display(indexed)
        horizons = report.totals(tables["horizons"], ["product", "model_version", "lead_minutes"])
        if not horizons.empty:
            horizons["lead_hours"] = horizons.lead_minutes / 60
            px.scatter(horizons, x="lead_hours", y="runs", color="model_version", facet_row="product",
                       title="Initializations with retained data at each native lead").show()
        stations = report.totals(tables["stations"], ["product", "station"])
        if not stations.empty:
            display(stations)
            px.imshow(stations.pivot(index="station", columns="product", values="runs").fillna(0),
                      aspect="auto", title="Stored initialization count by station and product").show()
        if not features.empty and not runs.empty:
            denominators = runs.groupby(["product", "model_version"]).init_at.nunique()
            observed = features.groupby(["product", "model_version", "variable"]).runs.max()
            missing = (1 - observed / denominators).clip(0, 1)
            missing = missing.rename("missing").reset_index()
            missing["product / version"] = missing["product"] + " / " + missing.model_version
            px.imshow(missing.pivot(index="variable", columns="product / version", values="missing"),
                      aspect="auto", zmin=0, zmax=1,
                      title="Share of stored runs lacking the most available statistic for each observed variable").show()
    """),
    text("""
        ## Operational version transitions

        Native index availability can vary by cycle, forecast projection, and product. The version
        calendar applies to native GRIB. A station bulletin can carry its own embedded version.
        The feature table lists fields observed in the local sample for each version.
        See the [NOAA version history](https://vlab.noaa.gov/web/mdl/nbm-versions) and
        [operational product inventory](https://www.nco.ncep.noaa.gov/pmb/products/blend/).
    """),
    code("""
        display(pd.DataFrame(RELEASES, columns=["start_utc", "version"]))
        display(report.totals(runs, ["product", "model_version"]))
    """),
    text("""
        ## Measured storage, transfer, and expansion estimates

        GB are decimal. Raw bytes describe full source objects associated with the successful sample.
        Download bytes use measured payloads where recorded and the reserved object or range bytes
        otherwise. Estimates scale each sampled run to its listed native horizon count when known,
        then to the number of inventoried UTC slots, stratified by version where the sample permits.
        The estimates assume 10 MB/s and six workers, use per-file overhead from the sample,
        and can overstate coverage for products that do not publish hourly. Product costs vary by
        season, cycle, lead mix, and transfer method. Use compaction and a wider pilot to refine estimates.
        GRIB processing streams at most one bounded range or one message per worker and uses zero
        raw GRIB staging bytes. Normalized Parquet staging requires space for new and existing shards.
    """),
    code("""
        estimates = report.cost_projection(root, tables, start, end)
        display(estimates)
        if not manifest.empty:
            measured = manifest.loc[manifest.status.isin(report.SUCCESS) & manifest.transfer.notna()]
            display(measured.groupby(["product", "transfer"]).agg(
                objects=("source_object", "size"), source_bytes=("object_bytes", "sum"),
                payload_bytes=("payload_bytes", "sum"), worker_seconds=("seconds", "sum")).reset_index())
        if not estimates.empty:
            cost = estimates.set_index("product")[["sampled_raw_bytes", "sampled_download_bytes", "sampled_station_bytes"]]
            px.bar(cost, barmode="group", log_y=True, title="Measured raw objects, payload, and station Parquet").show()
            available = max(0, storage.limit - storage.reserve - usage)
            print(f"{available:,} bytes remain before the forecast ingest reserve.")
            actual = report.product_storage(root).set_index("product")
            with_cost = estimates.set_index("product").projected_persistent_bytes
            with_cost = (with_cost - actual.forecast_bytes.reindex(with_cost.index).fillna(0)
                         - actual.manifest_bytes.reindex(with_cost.index).fillna(0)).clip(lower=0)
            planned = with_cost.reindex(["core", "qmd", "NBH", "NBS", "NBE", "NBX", "NBP"]).dropna()
            display(pd.DataFrame({"incremental_bytes": planned, "cumulative_bytes": planned.cumsum(),
                                  "fits_before_reserve": planned.cumsum() < available}))
    """),
    text("## Probabilistic Parquet layout benchmark"),
    code("""
        if not runs.empty:
            native = runs.loc[runs["product"].isin(["qmd", "cog_qmd", "NBP"])]
            for product, sample in native.groupby("product"):
                initializations = sample.init_at.drop_duplicates().head(4)
                points = pd.concat([archive.load(root, stamp, stamp + pd.Timedelta(hours=1), products=[product])
                                    for stamp in initializations], ignore_index=True)
                bench = report.probability_formats(points)
                if not bench.empty:
                    display(bench.assign(product=product, initializations=len(initializations)))
    """),
])
notebook.metadata.kernelspec = {"name": "python3", "language": "python", "display_name": "Python 3"}
nb.write(notebook, Path(__file__).resolve().parents[1] / "25_nbm_historical_coverage.ipynb")
