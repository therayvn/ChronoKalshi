"""Build the final audit notebook. Execute via `python -m chronokalshi notebook`."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def md(value):
    return nbf.v4.new_markdown_cell(dedent(value).strip())


def code(value):
    return nbf.v4.new_code_cell(dedent(value).strip())


cells = [
    md("""
    # Final KNYC data readiness audit

    KNYC is the sole forecasting target. Nearby weather stations, numerical forecasts and market data provide covariates. The audit measures the downloaded archives and validates sample input structures. Run `python -m chronokalshi readiness` to refresh the underlying tables after acquisition.
    """),
    code("""
    import json
    import os
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from IPython.display import display, HTML

    root = Path(os.environ.get('CHRONOKALSHI_LAKE', 'data'))
    artifacts = root / 'readiness'
    load = lambda name: pd.read_parquet(artifacts / f'{name}.parquet')
    manifest = json.loads((artifacts / 'manifest.json').read_text(encoding='utf-8'))
    pio.templates.default = 'plotly_white'
    embedded = False

    def show(fig):
        global embedded
        fig.update_layout(font_family='Arial', margin=dict(l=50, r=22, t=64, b=48))
        fig.update_yaxes(automargin=True)
        display(HTML(fig.to_html(full_html=False, include_plotlyjs=True if not embedded else False,
                                 config={'displaylogo': False})))
        embedded = True

    display(pd.DataFrame([manifest])[['target', 'generated_at_utc', 'normalized_rows', 'normalized_partitions', 'unreadable_partitions']])
    models = load('models')
    display(models[['architecture', 'status', 'stage_a_longest_start', 'stage_a_longest_end', 'stage_a_samples',
                    'stage_c_reference_days', 'limitation']])
    """),
    md("""
    ## Inventory and observational coverage

    Monthly timelines display acquired values; missing timestamps are visible between bars. Regular temperature cells measure actual observed reports in right-closed bins. Native minute percentages use every calendar minute in each displayed month as the denominator.
    """),
    code("""
    inv = load('inventory_summary')
    display(inv.assign(MiB=(inv.bytes / 2**20).round(1)).drop(columns='bytes'))
    raw = load('raw_inventory')
    display(raw.assign(MiB=(raw.bytes / 2**20).round(1)).drop(columns='bytes'))
    spans = load('station_observation_spans')
    for column in ['first', 'last']:
        spans[column] = pd.to_datetime(spans[column], format='mixed', utc=True)
    show(px.timeline(spans, x_start='first', x_end='last', y='station', color='source',
                     hover_data=['rows', 'months'], title='Observation archive envelopes by station'))
    display(load('native_summary'))
    recovery = load('asos_recovery')
    if len(recovery):
        display(recovery.groupby('station')[['direct_rows','additional_temperature_minutes',
                                            'matched_temperature_minutes','agreement_to_0_01f']].sum())
    """),
    code("""
    obs = load('missingness')
    native = load('occupancy').query("profile == 'native' and resolution_min == 1").copy()
    native['coverage'] = 100 * native.present / native.slots
    hm = native.pivot(index='station', columns='month', values='coverage')
    calendar = pd.period_range(hm.columns.min(), hm.columns.max(), freq='M').astype(str)
    hm = hm.reindex(columns=calendar).fillna(0)
    show(px.imshow(hm, aspect='auto', zmin=0, zmax=100, color_continuous_scale='Tealgrn',
                   labels={'color': '% minutes'}, title='Native temperature availability by station and UTC month'))
    by_variable = obs.groupby(['source', 'station', 'variable'])[['nonnull_rows', 'rows']].sum().reset_index()
    by_variable['coverage'] = 100 * by_variable.nonnull_rows / by_variable.rows
    by_variable['station_source'] = by_variable.source + ' / ' + by_variable.station
    field_heatmap = by_variable.pivot(index='station_source', columns='variable', values='coverage')
    show(px.imshow(field_heatmap, aspect='auto', zmin=0, zmax=100, height=650, color_continuous_scale='Tealgrn',
                   labels={'color': '% reports'}, title='Observed fields present by archive and station'))
    variable = obs.loc[obs.station.eq('KNYC') & obs.nonnull_rows.gt(0)].copy()
    variable['year'] = variable.month.str[:4]
    variable['field'] = variable.source + ' / ' + variable.variable
    heat = variable.pivot_table(index='field', columns='year', values='nonnull_rows', aggfunc='sum')
    show(px.imshow(np.log10(heat + 1), aspect='auto', height=640, color_continuous_scale='Blues',
                   labels={'color': 'log10 reports'}, title='KNYC historical coverage by source, variable and year'))
    """),
    md("""
    ## Sample counts and context loss

    A regular target bin contains a genuine observation in `(endpoint − cadence, endpoint]`. Exact-endpoint counts impose timestamp equality. The network mask requires at least 80% of context bins for **each** of nine stations; the strict count requires every bin. Counts describe overlapping windows and do not measure independent training examples. Stage A uses observation-only history, Stage B uses paired verification, and Stage C uses initialized forecasts plus eligible observations.
    """),
    code("""
    samples = load('samples')
    native_counts = samples.query("profile == 'native' and context_min == 360")
    panels = native_counts.groupby(['resolution_min', 'horizon_min'])[['binned_pairs', 'network_masked_pairs']].sum().reset_index()
    show(px.imshow(panels.pivot(index='resolution_min', columns='horizon_min', values='network_masked_pairs'),
                   aspect='auto', labels={'color': 'samples'}, color_continuous_scale='Tealgrn',
                   title='Native paired targets with six hours of masked nine-station context'))
    losses = samples.query('horizon_min == 60 and context_compatible and horizon_compatible').groupby(
        ['profile', 'resolution_min', 'context_min'])[['binned_pairs','loss_insufficient_history','loss_sparse_context',
        'loss_additional_strict','network_masked_pairs','network_strict_pairs']].sum().reset_index()
    losses['usable_pct'] = 100 * losses.network_masked_pairs / losses.binned_pairs
    losses['sampling'] = losses.profile + ' / ' + losses.resolution_min.astype(str) + 'm'
    show(px.line(losses, x='context_min', y='usable_pct', color='sampling', log_x=True, markers=True,
                 hover_data=['binned_pairs','loss_insufficient_history','loss_sparse_context','loss_additional_strict'],
                 labels={'context_min':'Context (minutes)', 'usable_pct':'% paired targets retained'}, title='Context-window sample loss at +60 minutes'))
    by_horizon = samples.loc[samples.context_min.eq(5)].groupby(['profile','resolution_min','horizon_min']).agg(
        candidate_issues=('candidate_issues','sum'), binned_pairs=('binned_pairs','sum'),
        exact_pairs=('exact_endpoint_pairs','sum'), incompatible=('loss_incompatible_horizon','sum')).reset_index()
    display(by_horizon.query('horizon_min in [5, 60, 720, 1440]'))
    periods = load('overlap')
    dt = periods.loc[periods.active_months.gt(0)].copy()
    dt['start'] = pd.to_datetime(dt.longest_start)
    dt['end'] = pd.to_datetime(dt.longest_end) + pd.offsets.MonthEnd(1)
    show(px.timeline(dt.loc[~dt.combination.str.contains('synchronized')].head(48), x_start='start', x_end='end',
                     y='combination', color='stage', hover_data=['samples','active_months','first','last'], height=950,
                     title='Longest runs of calendar months with usable data'))
    display(periods.query("stage == 'C' and samples > 0").sort_values('samples', ascending=False).head(15))
    """),
    md("""
    ## Forecast completeness and point-in-time alignment

    Stitched products have unknown initialization. Run-resolved future inputs use initialization at or before issue, following the established HRRR assumption. For Stage B, verification uses a nearby observed value with a signed offset. Verification and its residual remain separate label-side fields until the corresponding observation is available.
    """),
    code("""
    nwp = load('nwp_products')
    display(nwp.drop(columns=['units_json','member_ids']))
    nvar = load('nwp_variables')
    available = nvar.groupby(['product', 'variable'])[['present', 'rows']].sum().reset_index()
    available['coverage'] = 100 * available.present / available.rows
    show(px.imshow(available.pivot(index='product', columns='variable', values='coverage'), aspect='auto',
                   zmin=0, zmax=100, color_continuous_scale='Tealgrn', labels={'color':'% forecast rows'},
                   title='NWP field availability by archive and model'))
    lead = load('nwp_horizons').query("station == 'KNYC'").groupby(['product','lead_minutes']).rows.sum().reset_index()
    lead['lead_hours'] = lead.lead_minutes / 60
    lead['log_rows'] = np.log10(lead.rows + 1)
    show(px.scatter(lead, x='lead_hours', y='product', color='log_rows', hover_data=['rows'], height=440,
                    color_continuous_scale='Tealgrn', title='KNYC initialized forecast horizons and sample density'))
    station_coverage = load('nwp_verification').groupby(['product','station'])[['forecast_rows','verified_rows','verified_run_rows']].sum().reset_index()
    station_coverage['verified_pct'] = 100 * station_coverage.verified_rows / station_coverage.forecast_rows
    show(px.imshow(station_coverage.pivot(index='product', columns='station', values='verified_pct'), aspect='auto',
                   zmin=0, zmax=100, color_continuous_scale='Tealgrn', labels={'color': '% verified'},
                   title='Station forecasts with an observation within ±10 minutes'))
    """),
    md("""
    ## Station and graph features

    The fixtures support a fully connected directed graph and a distance-based subset that retains every incoming KNYC edge. WorldCover built-up fraction and Natural Earth distances retain their source and geographic resolution. The contemporary land cover layer provides a fixed baseline for older records.
    """),
    code("""
    geo = load('station_metadata')
    geographic = load('geographic')
    show(px.scatter(geo, x='longitude', y='latitude', text='station', color='setting', size='elevation_m',
                    hover_data=['coastline_km','water_fraction','built_up_fraction','vegetation_fraction'],
                    title='KNYC and surrounding station geography'))
    display(geographic)
    """),
    md("""
    ## Exchange coverage and KNYC probabilistic targets

    Exact minute trajectories, the issue-time observed maximum, NWS CLI versions, GHCN daily maximum and exchange settlement remain identifiable. The climate boundary is fixed UTC−05. Retain separate product issue, exchange close, event hour and settlement times. Complete bracket quote sets allow an indicative price interval; open-ended temperature outcomes need explicit tail handling for moments.
    """),
    code("""
    market = load('market_coverage')
    display(market[[c for c in market if c in ['series','product','rows','events','first','last'] or c.startswith('with_')]])
    strikes = load('market_strikes')
    display(strikes.groupby('series').agg(events=('event_ticker','size'), usable_brackets=('exhaustive_integer_strikes','sum'),
        subtitle_strikes=('subtitle_strikes','sum'), rule_result_disagreements=('result_disagrees','sum'),
        synchronized_quote_sets=('complete_quote_times','sum'), feasible_quote_sets=('feasible_quote_times','sum')))
    index = load('index_reconciliation')
    display(index[['value_f_official','value_f_research','difference_f']].describe().loc[['count','mean','min','max']])
    daily = load('daily_reconciliation')
    ds = load('daily_summary')
    display(ds.query("reference == 'cli_final_f' or (reference == 'cli_at_settlement_f' and series == 'settlement_f')"))
    sample = daily.loc[daily.day.ge('2024-07-01') & daily.day.lt('2024-08-01')]
    show(px.line(sample, x='day', y=['native_max_f','cli_final_f','settlement_f','ghcn_max_f'], markers=True,
                 labels={'value':'Maximum (°F)'}, title='Observed, official and settled maxima | July 2024'))
    pair = daily.loc[daily[['settlement_minus_cli_f','native_minus_cli_f']].notna().any(axis=1)]
    show(px.histogram(pair, x=['settlement_minus_cli_f','native_minus_cli_f'], barmode='overlay', opacity=.72,
                      labels={'value':'Difference from latest CLI (°F)'}, title='Measurement and settlement discrepancies'))
    """),
    md("""
    ## Model contracts, live parity and quality

    Forecast samples use point-in-time initialization, past-only station histories and separate verifying targets. Operational weather receipt timestamps need live capture for exact retrospective replay. Public hourly reporting supports a defensible baseline; native-minute parity depends on the selected live feed. Market features remain optional throughout.
    """),
    code("""
    requirements = load('requirements')
    req = requirements.query("priority == 'essential'").groupby(['architecture','availability']).size().reset_index(name='requirements')
    show(px.bar(req, x='architecture', y='requirements', color='availability', title='Essential feature readiness by architecture'))
    display(requirements.query("priority == 'essential'")[['architecture','feature','availability','model_resolution','historical_context']])
    parity = load('parity')
    focus = ['native_temperature','routine_temperature','initialized_nwp_surface_temperature','observation_freshness_and_masks',
             'market_trades_quotes_liquidity','continuous_canonical_index_history','official_knyc_daily_max']
    display(parity.loc[parity.feature.isin(focus)])
    display(load('quality'))
    unreadable = load('unreadable')
    if len(unreadable):
        display(unreadable[['path','read_error']])
    display(load('examples'))
    examples = artifacts / 'examples'
    fixture = json.loads((examples / 'manifest.json').read_text(encoding='utf-8'))
    display(pd.DataFrame(fixture['sample_forecasts']))
    display(pd.DataFrame({'Verified input contracts': fixture['validation']}))
    with np.load(examples / 'stgnn_inputs.npz') as graph:
        assert graph['station_ids'][graph['target_node']] == 'KNYC'
        assert np.array_equal(graph['past_mask'], np.isfinite(graph['past_values']))
        assert np.array_equal(graph['future_nwp_mask'], np.isfinite(graph['future_nwp']))
        coordinates = geo.set_index('station').loc[graph['station_ids']]
        source, terminal = graph['edge_index'][:, graph['selective_edge_index']]
        x, y = coordinates.longitude.to_numpy(), coordinates.latitude.to_numpy()
        plot = go.Figure(go.Scatter(x=[v for i,j in zip(source,terminal) for v in (x[i],x[j],None)],
            y=[v for i,j in zip(source,terminal) for v in (y[i],y[j],None)], mode='lines', name='Selected directed edges',
            line=dict(color='#74a6aa', width=1)))
        plot.add_scatter(x=x, y=y, text=coordinates.index, mode='markers+text', textposition='top center', name='ASOS')
        plot.update_layout(title='Geographic subset of the 72 directed edges', xaxis_title='Longitude', yaxis_title='Latitude')
        show(plot)
    """),
    md("""
    ## Forecast checkpoint verification

    The forecast schedule uses 9 p.m. Eastern on the prior day, 8 a.m. Eastern, and hourly checkpoints through the end of the climate day. The underlying ledger keeps every five-minute checkpoint from 8 a.m. The first archived KNYC reading that matches the final daily high is available for retrospective diagnostics. All scheduled checkpoints remain eligible for scoring.
    """),
    code("""
    schedule_path = artifacts / 'verification' / '2024-01-01_to_2026-12-18'
    if (schedule_path / 'hourly_coverage.csv').exists():
        hourly = pd.read_csv(schedule_path / 'hourly_coverage.csv')
        checkpoint_coverage = pd.read_parquet(schedule_path / 'checkpoints.parquet')
        hourly['cutoff'] = hourly.checkpoint_et + hourly.local_day_offset.map({-1: ' prior day', 0: '', 1: ' next day'})
        show(px.line(hourly, x='cutoff', y=['cli_label_days', 'knyc_fresh_with_cli_days', 'all_stations_fresh_with_cli_days'],
                     markers=True, labels={'cutoff':'Eastern cutoff', 'value':'Target dates', 'variable':'Coverage'},
                     title='Fresh native station temperatures at verification cutoffs'))
        display(pd.DataFrame({'Target dates':[checkpoint_coverage.day.nunique()],
                              'Hourly scoring checkpoints':[checkpoint_coverage.score_hourly.sum()],
                              'Five-minute ledger checkpoints':[len(checkpoint_coverage)]}))
    else:
        print('Generate this coverage with python -m chronokalshi verification --start 2024-01-01 --end 2026-12-18')
    """),
    md("""
    ## Priority gaps

    1. Extend consecutive initialized NWP runs across seasons and expand real-member ensemble overlap. This is the main limit on the full hybrid and the common run-conditioned sample.
    2. Fill remaining high-value ASOS station-month and cloud-layer gaps, and establish live receipt and native-resolution parity for subhourly TCN/STGNN use.
    3. Reconcile settlement exceptions by date, CLI version and historical contract rule. Preserve exact native trajectories and provenance.
    4. Generate time-ordered out-of-fold station forecasts in the later modeling phase. Stage C can use the raw initialized forecast fixtures today.
    5. Capture prospective order book and index receipts and improve geographic epoch coverage where sources support it.

    Machine-readable matrices, exact overlap windows and the narrative quality report are under `docs/readiness/`. Monthly coverage, join diagnostics and sample arrays are under `data/readiness/`.
    """),
]

if __name__ == "__main__":
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.write(notebook, Path("02_final_data_readiness_audit.ipynb"))
