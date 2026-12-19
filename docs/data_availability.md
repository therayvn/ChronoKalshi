# Historical data availability and quality

The detailed audit scanned the lake from 2:35 to 2:53 a.m. EST on December 19, 2026. Table timestamps are UTC unless a column is a contract or climate date.

A separate footer scan at 2:52 a.m. EST counted **43,185,182 normalized rows** across **13,230 partitions** (2,206.5 MiB), including partitions added after the detailed audit began. At that scan, KNYC native minute files spanned July 2003 to December 2026 with gaps. The updated market inventory contains 1,888 daily-high settlement values from August 2021 and 2,324 hourly NYC Weather Index settlement values.

Raw cache uses 10,353.4 MiB, including request manifests. File-level coverage, sizes, and counts are in `data/metadata/inventory.parquet`.

| layer | files | rows | MiB |
| --- | --- | --- | --- |
| derived | 785 | 2608608 | 87.15 |
| normalized | 9174 | 26936672 | 1262.64 |

Observation checks cover station identifiers, UTC partitions, native minute timestamps and keys. Forecast checks cover valid timestamps, initialization-to-lead arithmetic and run keys.

| table | records_checked | inconsistent_rows |
| --- | --- | --- |
| nwp | 661986 | 0 |
| observations | 21709537 | 0 |

## Acquired observation coverage

First and last timestamps bound acquired records. Gaps can exist between the endpoints.

| source | station | rows | first | last | MiB |
| --- | --- | --- | --- | --- | --- |
| iem_metar | KCDW | 379097 | 1981-08-05 13:00:00 | 2026-12-16 21:53:00 | 30.64 |
| iem_metar | KEWR | 699824 | 1931-01-01 05:00:00 | 2026-12-16 22:05:00 | 56.96 |
| iem_metar | KFRG | 360879 | 1943-04-12 12:00:00 | 2026-12-16 21:53:00 | 29.62 |
| iem_metar | KHPN | 493526 | 1949-01-01 05:00:00 | 2026-12-16 21:56:00 | 39.78 |
| iem_metar | KISP | 435681 | 1973-01-01 00:00:00 | 2026-12-16 21:56:00 | 35.79 |
| iem_metar | KLGA | 621405 | 1935-02-22 11:00:00 | 2026-12-16 21:51:00 | 50.66 |
| iem_metar | KNYC | 349030 | 1943-12-01 05:00:00 | 2026-12-16 23:51:00 | 29.3 |
| iem_metar | KSMQ | 257657 | 1999-07-01 04:53:00 | 2026-12-16 21:53:00 | 19.51 |
| iem_metar | KTEB | 513096 | 1947-01-01 05:00:00 | 2026-12-16 21:51:00 | 39.54 |
| iem_minute | KCDW | 1670045 | 2022-08-01 00:00:00 | 2026-12-14 04:35:00 | 28.86 |
| iem_minute | KEWR | 1659604 | 2004-07-01 00:00:00 | 2026-12-14 01:11:00 | 29.41 |
| iem_minute | KFRG | 1810274 | 2022-09-18 03:14:00 | 2026-12-14 03:01:00 | 31.11 |
| iem_minute | KHPN | 1843283 | 2022-08-01 00:00:00 | 2026-11-23 09:27:00 | 32.06 |
| iem_minute | KISP | 2028399 | 2004-07-01 00:00:00 | 2026-12-14 03:03:00 | 35.69 |
| iem_minute | KLGA | 1682155 | 2004-07-01 00:00:00 | 2026-12-14 01:19:00 | 31.2 |
| iem_minute | KNYC | 1756905 | 2004-10-01 00:00:00 | 2026-12-14 01:23:00 | 30.97 |
| iem_minute | KSMQ | 1876987 | 2022-09-01 05:00:00 | 2026-12-14 03:18:00 | 30.8 |
| iem_minute | KTEB | 1599393 | 2022-09-01 05:00:00 | 2026-12-14 01:33:00 | 27.32 |
| noaa_ghcnh | KEWR | 1001109 | 1931-01-01 05:00:00 | 2026-12-14 18:51:00 | 304.39 |
| noaa_ghcnh | KNYC | 476229 | 1943-12-01 05:00:00 | 2026-12-14 18:51:00 | 154.44 |
| noaa_ghcnh | KTEB | 194959 | 1947-01-01 05:00:00 | 1982-03-31 23:00:00 | 63.43 |

## Native one-minute temperature completeness

The denominator is the full UTC calendar for each month with a normalized file, including the partial edge of a download window. Months with no file are absent from this denominator. Good months have at least 90% of native temperature minutes.

| station | downloaded_months | good_months | sampled_minutes | calendar_minutes | missing % in acquired UTC months | temp first | temp last | configured months | % of configured months with data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KCDW | 44 | 22 | 1636555 | 1928160.0 | 15.12 | 2022-08-01 00:00 | 2026-12-14 04:35 | 324 | 13.6 |
| KEWR | 49 | 13 | 1582513 | 2148480.0 | 26.34 | 2004-07-01 00:00 | 2026-12-14 01:11 | 324 | 15.1 |
| KFRG | 47 | 25 | 1773743 | 2056320.0 | 13.74 | 2022-09-18 03:15 | 2026-12-14 03:01 | 324 | 14.5 |
| KHPN | 47 | 23 | 1803778 | 2059200.0 | 12.4 | 2022-08-01 00:00 | 2026-11-23 09:27 | 324 | 14.5 |
| KISP | 52 | 29 | 1976223 | 2280960.0 | 13.36 | 2004-07-01 00:00 | 2026-12-14 03:03 | 324 | 16.0 |
| KLGA | 52 | 19 | 1611234 | 2279520.0 | 29.32 | 2004-07-01 03:37 | 2026-12-14 01:19 | 324 | 16.0 |
| KNYC | 52 | 7 | 1712936 | 2279520.0 | 24.86 | 2004-10-01 00:00 | 2026-12-14 01:23 | 324 | 16.0 |
| KSMQ | 48 | 28 | 1845763 | 2102400.0 | 12.21 | 2022-09-01 05:00 | 2026-12-14 03:18 | 324 | 14.8 |
| KTEB | 45 | 17 | 1550879 | 1969920.0 | 21.27 | 2022-09-01 05:00 | 2026-12-14 01:33 | 324 | 13.9 |

## Variable completeness by observation source

The denominator is the number of reports. Monthly and hourly detail is in the audited Parquet tables.

| source | variable | present | rows | missing % |
| --- | --- | --- | --- | --- |
| iem_metar | altimeter_inhg | 3910683 | 4110195 | 4.85 |
| iem_metar | dewpoint_f | 3921466 | 4110195 | 4.59 |
| iem_metar | gust_kt | 471291 | 4110195 | 88.53 |
| iem_metar | metar | 4110188 | 4110195 | 0.0 |
| iem_metar | precip_1min_in | 0 | 4110195 | 100.0 |
| iem_metar | ptype | 0 | 4110195 | 100.0 |
| iem_metar | received_at | 0 | 4110195 | 100.0 |
| iem_metar | rh_pct | 3920633 | 4110195 | 4.61 |
| iem_metar | skyc1 | 3832644 | 4110195 | 6.75 |
| iem_metar | skyl1 | 2456385 | 4110195 | 40.24 |
| iem_metar | slp_hpa | 3044664 | 4110195 | 25.92 |
| iem_metar | station_pressure_inhg | 0 | 4110195 | 100.0 |
| iem_metar | temp_f | 3932864 | 4110195 | 4.31 |
| iem_metar | visibility_mi | 4076915 | 4110195 | 0.81 |
| iem_metar | wind_from_deg | 3833900 | 4110195 | 6.72 |
| iem_metar | wind_kt | 4055659 | 4110195 | 1.33 |
| iem_metar | wxcodes | 1045907 | 4110195 | 74.55 |
| iem_minute | altimeter_inhg | 0 | 15927045 | 100.0 |
| iem_minute | dewpoint_f | 15514113 | 15927045 | 2.59 |
| iem_minute | gust_kt | 15490329 | 15927045 | 2.74 |
| iem_minute | metar | 0 | 15927045 | 100.0 |
| iem_minute | precip_1min_in | 15246194 | 15927045 | 4.27 |
| iem_minute | ptype | 15486316 | 15927045 | 2.77 |
| iem_minute | received_at | 0 | 15927045 | 100.0 |
| iem_minute | rh_pct | 15486592 | 15927045 | 2.77 |
| iem_minute | skyc1 | 0 | 15927045 | 100.0 |
| iem_minute | skyl1 | 0 | 15927045 | 100.0 |
| iem_minute | slp_hpa | 0 | 15927045 | 100.0 |
| iem_minute | station_pressure_inhg | 15554220 | 15927045 | 2.34 |
| iem_minute | temp_f | 15493624 | 15927045 | 2.72 |
| iem_minute | visibility_mi | 0 | 15927045 | 100.0 |
| iem_minute | wind_from_deg | 15490407 | 15927045 | 2.74 |
| iem_minute | wind_kt | 15472150 | 15927045 | 2.86 |
| iem_minute | wxcodes | 0 | 15927045 | 100.0 |
| noaa_ghcnh | altimeter_inhg | 1004869 | 1672297 | 39.91 |
| noaa_ghcnh | dewpoint_f | 1367579 | 1672297 | 18.22 |
| noaa_ghcnh | gust_kt | 128048 | 1672297 | 92.34 |
| noaa_ghcnh | metar | 0 | 1672297 | 100.0 |
| noaa_ghcnh | precip_1min_in | 0 | 1672297 | 100.0 |
| noaa_ghcnh | ptype | 0 | 1672297 | 100.0 |
| noaa_ghcnh | received_at | 0 | 1672297 | 100.0 |
| noaa_ghcnh | rh_pct | 1367012 | 1672297 | 18.26 |
| noaa_ghcnh | skyc1 | 0 | 1672297 | 100.0 |
| noaa_ghcnh | skyl1 | 0 | 1672297 | 100.0 |
| noaa_ghcnh | slp_hpa | 1199477 | 1672297 | 28.27 |
| noaa_ghcnh | station_pressure_inhg | 994135 | 1672297 | 40.55 |
| noaa_ghcnh | temp_f | 1371528 | 1672297 | 17.99 |
| noaa_ghcnh | visibility_mi | 1437801 | 1672297 | 14.02 |
| noaa_ghcnh | wind_from_deg | 1187155 | 1672297 | 29.01 |
| noaa_ghcnh | wind_kt | 1394612 | 1672297 | 16.61 |
| noaa_ghcnh | wxcodes | 0 | 1672297 | 100.0 |

## Forecast, market, and target products

A forecast period is covered when archived points were acquired. Native-run samples can be sparse. Market-price coverage describes acquired candles and trades, while contract inventories can extend beyond it.

| table | source | model | series | rows | first | last | MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| candles |  |  | KXHIGHNY | 1952443 | 2024-07-01 00:09:00 | 2026-12-18 23:59:00 | 28.43 |
| candles |  |  | KXTEMPNYCHS | 92412 | 2026-10-05 00:00:00 | 2026-12-16 23:59:00 | 4.99 |
| daily | noaa_ghcn_daily |  |  | 57693 | 1869-01-01 | 2026-12-16 | 1.17 |
| daily | nws_cli |  |  | 9087 | 2002-01-28 | 2026-12-16 | 1.21 |
| markets |  |  | KXHIGHNY | 10138 | 2021-08-05 15:15:00 | 2026-12-18 15:00:00 | 0.55 |
| markets |  |  | KXHIGHTEWR | 696 | 2026-08-25 17:05:49 | 2026-12-18 15:00:00 | 0.08 |
| markets |  |  | KXLOWTEWR | 696 | 2026-08-25 17:04:28 | 2026-12-18 15:00:00 | 0.08 |
| markets |  |  | KXLOWTNYC | 2232 | 2025-12-12 22:20:15 | 2026-12-18 15:00:00 | 0.16 |
| markets |  |  | KXMINNYC | 6 | 2021-11-08 15:00:00 | 2022-03-01 15:00:00 | 0.04 |
| markets |  |  | KXTEMPNYCH | 63328 | 2026-03-10 23:00:00 | 2026-09-10 13:00:00 | 1.1 |
| markets |  |  | KXTEMPNYCHS | 23394 | 2026-09-10 14:00:00 | 2026-12-19 07:00:00 | 0.7 |
| nwp | noaa_gefs_grib | gefs |  | 1395 | 2020-10-01 06:00:00 | 2026-12-10 06:00:00 | 0.06 |
| nwp | noaa_hrrr_grib | hrrr |  | 144 | 2014-10-01 01:00:00 | 2018-07-12 12:00:00 | 0.07 |
| nwp | noaa_hrrr_zarr | hrrr |  | 29160 | 2018-08-24 01:00:00 | 2026-11-12 00:00:00 | 0.97 |
| nwp | open_meteo_history | gefs_mean |  | 6696 | 2024-07-01 00:00:00 | 2024-07-31 23:00:00 | 0.04 |
| nwp | open_meteo_history | gfs |  | 197424 | 2021-03-01 00:00:00 | 2024-08-31 23:00:00 | 6.89 |
| nwp | open_meteo_history | hrrr |  | 391176 | 2022-01-01 00:00:00 | 2026-12-16 23:00:00 | 15.72 |
| nwp | open_meteo_history | ifs |  | 19872 | 2024-06-01 00:00:00 | 2024-08-31 23:00:00 | 0.53 |
| nwp | open_meteo_history | rrfs |  | 3240 | 2026-12-01 00:00:00 | 2026-12-15 23:00:00 | 0.15 |
| nwp | open_meteo_single | gfs |  | 4536 | 2026-10-05 00:00:00 | 2026-10-12 23:00:00 | 0.17 |
| nwp | open_meteo_single | ifs |  | 6048 | 2024-07-01 00:00:00 | 2024-07-09 11:00:00 | 0.2 |
| nwp | open_meteo_single | rrfs |  | 2295 | 2026-12-10 00:00:00 | 2026-12-14 12:00:00 | 0.11 |
| official_index |  |  | KXTEMPNYCHS | 2323 | 2026-09-10 15:00:00 | 2026-12-19 06:00:00 | 0.07 |
| reconstructed |  |  |  | 149171 | 2024-06-01 00:00:00 | 2026-10-14 23:59:00 | 1.26 |
| sampled_daily |  |  |  | 15224 | 1943-12-01 | 2026-12-16 | 1.75 |
| settled_daily_max |  |  | KXHIGHNY | 1888 | 2024-10-24 | 2026-12-17 | 0.05 |
| trades |  |  | KXHIGHNY | 2122018 | 2024-07-01 01:22:04 | 2026-12-18 23:59:19 | 60.03 |
| trades |  |  | KXTEMPNYCHS | 218081 | 2026-10-05 01:00:07 | 2026-12-16 23:59:58 | 7.22 |
| trajectories |  |  |  | 138185 | 2024-06-01 00:00:00 | 2026-10-14 23:59:00 | 1.97 |

| series | events with markets | events with candles | events with trades |
| --- | --- | --- | --- |
| KXHIGHNY | 1958 | 281 | 257 |
| KXHIGHTEWR | 116 | 0 | 0 |
| KXLOWTEWR | 116 | 0 | 0 |
| KXLOWTNYC | 372 | 0 | 0 |
| KXMINNYC | 5 | 0 | 0 |
| KXTEMPNYCH | 3807 | 0 | 0 |
| KXTEMPNYCHS | 2325 | 232 | 228 |

## Download issues and source limits

The journal counts attempts, including failures recovered later. The separate issue log contains the affected URLs and partitions.

| source | status | message | logged records |
| --- | --- | --- | --- |
| kalshi | failed | 429 Client Error: Too Many Requests | 279 |
| kalshi | failed | HTTPError('429 Client Error: Too Many Requests | 279 |
| iem_metar | failed | 429 Client Error: Too Many Requests | 110 |
| iem_metar | failed | HTTPError('429 Client Error: Too Many Requests | 110 |
| iem_minute | failed | ("Connection broken: ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host', None, 10054, None)", ConnectionResetError | 64 |
| iem_minute | failed | ChunkedEncodingError(ProtocolError("Connection broken: ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host', None, 1 | 62 |
| iem_metar | failed | ("Connection broken: ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host', None, 10054, None)", ConnectionResetError | 26 |
| iem_metar | failed | ChunkedEncodingError(ProtocolError("Connection broken: ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host', None, 1 | 17 |
| nws_cli | failed | ArrowInvalid("Could not convert 'T' with type str: tried to convert to double", 'Conversion failed for column precip with type object') | 14 |
| iem_minute | failed | HTTPSConnectionPool(host='mesonet.agron.iastate.edu', port=443): Read timed out. | 14 |
| iem_minute | failed | ConnectionError(ReadTimeoutError("HTTPSConnectionPool(host='mesonet.agron.iastate.edu', port=443): Read timed out.")) | 13 |
| noaa_hrrr_zarr | missing | 404 | 12 |
| nws_cli | failed | ArrowInvalid("Could not convert 'M' with type str: tried to convert to int64", 'Conversion failed for column high_record with type object') | 7 |
| iem_metar | failed | HTTPSConnectionPool(host='mesonet.agron.iastate.edu', port=443): Read timed out. | 4 |
| nws_cli | failed | ArrowTypeError("Expected bytes, got a 'float' object", 'Conversion failed for column precip with type object') | 3 |
| noaa_hrrr_grib | missing | 404 | 3 |
| noaa_hrrr_grib | empty | No indexed variables or archive object | 3 |
| nws_cli | failed | ArrowInvalid("Could not convert 'M' with type str: tried to convert to int64", 'Conversion failed for column high_normal with type object') | 1 |
| noaa_hrrr_grib | failed | DecodingError(-13) | 1 |
| iem_metar | failed | ConnectionError(ReadTimeoutError("HTTPSConnectionPool(host='mesonet.agron.iastate.edu', port=443): Read timed out.")) | 1 |
| noaa_ghcnh | failed | ('Connection broken: IncompleteRead(82769000 bytes read, 284244083 more expected)', IncompleteRead(82769000 bytes read, 284244083 more expected)) | 1 |
| noaa_ghcnh | failed | ChunkedEncodingError(ProtocolError('Connection broken: IncompleteRead(82769000 bytes read, 284244083 more expected)', IncompleteRead(82769000 bytes read, 2 | 1 |

The minute archive does not publish METAR ceilings or station receipt times. The METAR/SPECI archive provides cloud and visibility fields where reported. Hourly index settlement values come from Kalshi contract metadata. Historical order book snapshots and the continuous canonical NYC Weather Index were unavailable through the public routes used.

The daily maximum from sampled temperatures, NWS CLI maximum, NOAA GHCN-Daily maximum, and Kalshi-reported expiration value each retain their own origin and availability.
