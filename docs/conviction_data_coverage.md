# Conviction Engine data availability

The repository replay contains **894 validated KXHIGHNY or legacy HIGHNY settlement dates**, **257,341 decision timestamps**, 4,208,122 archived one-minute candle rows and 4,119,621 timestamped trade rows read before per-ticker deduplication and trading-window filtering. Coverage spans July 1, 2024 through December 17, 2026. The audit accepted 768 NWS CLINYC and 126 Weather Company events. Six candidate dates failed settlement or bucket validation. The targeted Kalshi refresh recovered usable minute-price records for five legacy July 2024 events.

| Split | First date | Last date | Independent dates |
| --- | --- | --- | ---: |
| Train | 2024-07-01 | 2026-04-13 | 646 |
| Validation | 2026-04-15 | 2026-07-30 | 107 |
| Test | 2026-08-01 | 2026-12-17 | 139 |
| Purged at split boundaries | 2026-04-14 | 2026-07-31 | 2 |

The percentage denominator for a market field is all decision-by-bucket rows in the split. For a weather field it is all decision timestamps. Missing days count as zero coverage. NWP coverage requires at least one remaining temperature lead from a released run. Quote coverage uses the feature freshness limit. The execution proxy applies a tighter freshness limit.

| Decision input | Train | Validation | Test | Test dates with any value |
| --- | ---: | ---: | ---: | ---: |
| Market reference price | 56.48% | 81.37% | 73.63% | 139 |
| Bid, ask, midpoint and spread | 25.88% | 37.65% | 39.33% | 132 |
| Last-trade reference | 54.66% | 80.95% | 72.76% | 139 |
| Recent candle volume | 42.85% | 68.98% | 80.84% | 132 |
| Candle open interest | 78.30% | 84.11% | 94.97% | 132 |
| Executed taker imbalance | 36.85% | 61.84% | 53.42% | 139 |
| Order-book depth or standing imbalance | 0% | 0% | 0% | 0 |
| KNYC native-minute temperature and humidity | 78.38% | 81.73% | 82.89% | 127 |
| KNYC METAR temperature | 99.71% | 100.00% | 99.18% | 138 |
| KNYC METAR cloud coverage | 98.64% | 99.96% | 99.11% | 138 |
| IFS HRES admitted to the primary replay | 1.76% | 96.18% | 96.18% | 139 |
| AIFS | 1.76% | 96.18% | 96.18% | 139 |
| HRRR | 9.77% | 88.36% | 90.03% | 139 |
| GFS | 1.59% | 84.14% | 85.90% | 138 |
| RRFS | 0% | 0% | 51.82% | 75 |
| GEFS | 0.42% | 0% | 0% | 0 |

### IFS HRES archive versus replay coverage

The local Central Park archive has **2,025 initialized IFS HRES runs with 2 m temperature**, starting **March 14, 2024**. The 1.76% in the table is the share of training decision timestamps with a remaining temperature lead admitted by the original replay's timing policy.

| Local KNYC IFS HRES release basis | First UTC initialization | Last UTC initialization | Runs with 2 m temperature |
| --- | --- | --- | ---: |
| Retrospective | 2024-03-14 00:00 | 2026-04-01 12:00 | 1,498 |
| Estimated release | 2026-04-02 00:00 | 2026-12-21 00:00 | 527 |

The retrospective rows have no recorded availability timestamp. The primary replay excludes them and uses the archived eight-hour release estimate for the later IFS rows. Its first populated IFS decision date is April 2, 2026, and it admits IFS at 3,276 training timestamps across 12 of 646 training dates. The separate stitched IFS history has no initialization timestamps and is excluded from this replay. [Archive rules](ifs_single_runs.md) · [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)

A coverage-only audit replayed the same decision timestamps, 48-hour run-age limit, and remaining-day temperature window. It reproduced the saved primary IFS counts in all splits. Assigning the retrospective runs a simulated release at initialization plus eight hours increased training coverage to **178,821 of 185,905 timestamps (96.19%) across all 646 training dates**. Validation and test counts were identical under both release policies. The extra training coverage supports a hindcast sensitivity experiment. It provides no record of real-time delivery in 2024–2026.

The normalized Central Park archive also contains 260 AIFS, 148 GFS, 129 HRRR, and 86 RRFS initializations with temperature data as of the original study. AIFS has usable features on 12 training dates. RRFS has no training or validation support in that split.

The candle adapter reconciles the legacy fields and the newer dollar and fixed-point fields. That normalization restores quote and volume coverage on 68 test dates from October 11, 2026 onward.

The [research notebook](../17_kalshi_conviction_engine.ipynb) visualizes monthly market, station, and NWP gaps. Detailed coverage is in `data/conviction/dataset/coverage.parquet`. The [research guide](conviction_engine.md) documents publication clocks, the acquisition scope, and execution assumptions.
