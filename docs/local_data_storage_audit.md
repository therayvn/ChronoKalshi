# Local data storage audit

Measured December 27, 2026. The ChronoKalshi `data/` tree contained **253,400 files, 32.19 GiB of logical data, and 32.37 GiB of allocated file storage**. The C: drive had **5.22 GiB free** at the time of measurement.

Logical size is the sum of file lengths. Allocated size uses Windows file allocation records, includes small files such as request manifests and checkpoints, and excludes filesystem directory overhead. The reported allocation includes **130.93 MiB shared with paths outside `data/`** through 915 hard links in `forecast/cache/uv`. Files exclusive to the data tree accounted for **32.24 GiB**. The two temporary directories that the initial scan could not list were confirmed to contain zero files with a read-only follow-up check.

## Lake inventory

| Path under `data/` | Contents | Files | Logical | Allocated |
| --- | --- | ---: | ---: | ---: |
| `raw/` | Source responses, raw Muse export, request manifests and cache metadata | 162,140 | 20.98 GiB | 21.10 GiB |
| `forecast/` | Forecast outputs, evaluation runs, caches and model weights | 6,424 | 5.85 GiB | 5.86 GiB |
| `normalized/` | Standardized observation, forecast and market partitions | 46,231 | 4.23 GiB | 4.28 GiB |
| `conviction/` | Datasets, holdout results and research runs | 3,807 | 495.47 MiB | 502.68 MiB |
| `mioe/` | Datasets, timelines and evaluation results | 1,274 | 287.36 MiB | 289.81 MiB |
| `event_surface/` | Minute panels, horizon labels and results | 1,869 | 211.21 MiB | 214.95 MiB |
| `derived/` | Features, targets, residuals and index reconstruction | 1,551 | 89.79 MiB | 90.57 MiB |
| `nbm/` | Prepared NBM data, acquisition plans and inventory | 220 | 8.37 MiB | 8.84 MiB |
| `readiness/`, `metadata/`, `checkpoints/`, `quarantine/` and root files | Audit outputs, operational files and notebooks | 29,884 | 54.39 MiB | 54.62 MiB |

The raw response cache and Muse delivery account for **65%** of the allocation. The largest raw sources are `iem_minute` (**9.99 GiB**), `noaa_ghcnh` (**4.45 GiB**), and `kalshi` (**3.61 GiB**). The readiness Kalshi repair also contains 32 raw cache files totaling 169.29 KiB of allocation, included in the readiness row.

Normalized observations account for **3.83 GiB** of the normalized layer. The largest forecast directories are `forecast/cache` (**1.02 GiB**), `forecast/extended_probabilistic_max` (**906.21 MiB**), and `forecast/crazy8_pmf` (**903.94 MiB**, including **696.46 MiB** in `history.npy`). In `forecast/cache/full_gnn`, SHA-256 confirmed that `historical_622e258b201fcb0b4569.npy` and `historical_ab68b048581746f46899.npy` contain identical bytes. They are separate files and each occupies **372.03 MiB**.

## Muse delivery

The project copy is stored at `data/raw/muse/chronokalshi_nwp_initialized_2026_part1_aifs/`. The move preserved all 40 files, including `README.txt`, `manifest.csv`, and `missing.csv`. The same-drive directory rename reclaimed no material disk space.

| Copy | Files | Logical | Allocated |
| --- | ---: | ---: | ---: |
| Project extraction | 40 | 684.87 MiB | 684.90 MiB |
| Downloads extraction | 40 | 684.87 MiB | 684.90 MiB |
| Downloads ZIP | 1 | 10.24 MiB | 10.24 MiB |

Both Downloads copies matched the project delivery byte for byte. The ZIP uses **674.65 MiB less** than one extracted copy. The Downloads copies remain in Downloads and are outside the lake inventory.

The NWP availability report defaults to `data/raw/muse` and discovers monthly CSVs recursively. `--muse` selects a custom directory. Older lakes with only `raw/backfill_muse` continue to work. The readiness inventory discovers the delivery under the `muse` source. Forecast jobs read normalized inputs, and the Muse delivery remains staged for coverage analysis.

All 37 monthly CSVs passed the delivery manifest's byte-size and SHA-256 checks after the move. The rebuilt availability report matched the pre-move report, with **894,498 valid rows**, **zero rejected rows**, and **26 header-only CSVs**. The delivery has 894,400 AIFS rows and 98 HRRR and GFS rows. [Report generator](../scripts/build_nwp_availability.py)
