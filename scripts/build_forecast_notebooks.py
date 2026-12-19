"""Create and execute the weather-only research notebooks using saved forecasts."""

import argparse
from pathlib import Path
import sys
from textwrap import dedent

import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


setup = code("""
    from pathlib import Path
    import json, os
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.io as pio
    from chronokalshi.forecast import plots
    pio.renderers.default = 'plotly_mimetype'
    root = Path(os.environ.get('CHRONOKALSHI_LAKE', 'data')) / 'forecast'
    run = root / 'primary_max'
    manifest = json.loads((run / 'manifest.json').read_text())
    settings = manifest['settings']
    def read(name, directory=run):
        return pd.read_parquet(directory / f'{name}.parquet')
    def show(fig):
        fig.show()
    models = ['raw_hrrr', 'raw_ifs', 'xgboost_network_matched', 'lightgbm_network_matched',
              'tcn_network', 'stgnn_dynamic', 'chronos_network', 'mos_stgnn']
""")

training = [
    md("""
    # KNYC daily extreme model training

    Each issue predicts the same Central Park climate-date maximum or minimum. The ledger opens at
    10 a.m. Eastern on the preceding day and closes at the end of the midnight-to-midnight local
    standard time observation window. The endpoint is 1 a.m. Eastern during daylight saving time.

    NWS CLINYC supplies training and verification temperatures. Archived settlement temperatures
    are joined after model fitting for source reconciliation. The archive uses UTC issue timestamps.
    [NWS observation period](https://www.weather.gov/lot/weather_observations_faq)
    """), setup,
    code("""
    display(read('splits'))
    display(pd.Series({k: manifest[k] for k in ['suite', 'start', 'end', 'target', 'feature_seconds',
                                              'elapsed_seconds', 'models']}, name='Executed run'))
    """),
    md("""
    ## Configurations and model selection

    XGBoost and LightGBM share design columns, forecast instances and the depth search over 3 and 5.
    The deterministic objective is squared error. Quantile models train on the same splits, and a
    second probabilistic variant uses validation residuals. The temporal models share a two-layer
    dilated convolutional encoder and quantile loss. The graph models learn KNYC-bound weights using
    geographic edge characteristics and, in the dynamic version, wind alignment and temperature spread.
    MOS attains its downstream training inputs through expanding, embargoed station correction folds.
    Chronos-2 is evaluated zero-shot with validation residual trajectories resampled as complete paths.
    """),
    code("""
    training = read('training')
    fields = ['model','family','train_days','train_rows','validation_rows','depth','epoch',
              'validation_mae','validation_pinball','parameters','train_seconds','batch_seconds',
              'single_ms','rss_delta_mb','bytes','artifact','reason']
    display(training.reindex(columns=fields).loc[training.artifact.notna() | training.reason.notna()])
    if (run / 'cpu_profile.parquet').exists():
        display(read('cpu_profile').reindex(columns=fields + ['cached_feature_seconds','feature_rows','threads']))
    display(read('mos_folds'))
    """),
    code("""
    availability = read('availability')
    raw = availability.loc[availability.family.eq('raw_nwp')].groupby('model')[['available','expected']].sum()
    raw['coverage'] = raw.available / raw.expected
    display(raw)
    for other in ['extended_max','history_max','primary_min','finetune_max','chronos_15min_max']:
        path = root / other
        if (path / 'training.parquet').exists():
            cols = ['model','train_days','train_rows','train_seconds','single_ms']
            display(read('training', path).reindex(columns=cols).dropna(subset=['train_days']).head(18))
    """),
]

evaluation = [
    md("""
    # Cross-model evaluation

    The held-out dates are shared across models. The archive retains every missing prediction and
    identifies incomplete NWP trajectories. The median is used for MAE and signed error. The mean
    is used for RMSE. CRPS measures predictive distributions in °F, and accuracy against integer
    settlement bins uses nearest integer rounding. Paired uncertainty resamples whole target dates.
    """), setup,
    code("""
    scores = read('scores')
    leaderboard = read('leaderboard')
    availability = read('availability').groupby('model')[['available','expected']].sum()
    leaderboard = leaderboard.join(availability.available.div(availability.expected).rename('availability'), on='model')
    display(leaderboard.sort_values('mae')[['model','target_dates','forecasts','availability','mae','rmse','bias','exact']].head(18))
    probable = leaderboard.loc[leaderboard.distribution_kind.ne('point')]
    display(probable.sort_values('crps')[['model','target_dates','forecasts','availability','crps',
        'crps_skill_climatology','crps_skill_hrrr','coverage_90','width_90','calibration_error']].head(18))
    display(read('complete_case').reindex(columns=['model','target_dates','forecasts','mae','rmse','crps']))
    """),
    code("""
    hourly = read('hourly')
    for metric in ['mae', 'rmse', 'crps', 'bias', 'width_90', 'entropy', 'mean_abs_revision', 'calibration_error']:
        show(plots.evolution(hourly, scores, models, metric))
    """),
    code("""
    subset = plots.filter_scores(scores, start=settings['test_start'], end=settings['primary_end'])
    for metric in plots.METRICS:
        show(plots.spaghetti(subset, models[:4] if metric != 'error' else models, metric))
    """),
    code("""
    import ipywidgets as w
    from IPython.display import display, clear_output
    date_range = w.SelectionRangeSlider(options=sorted(scores.day.unique()), index=(0,scores.day.nunique()-1),
                                       description='Dates', layout=w.Layout(width='520px'))
    family = w.Dropdown(options=['All',*sorted(scores.family.unique())], description='Family')
    season = w.Dropdown(options=['All',*sorted(scores.season.unique())], description='Season')
    labels = sorted({item for items in scores.regimes.str.split(',') for item in items if item})
    regime = w.Dropdown(options=['All',*labels], description='Regime')
    metric = w.Dropdown(options=[(value,key) for key,value in plots.METRICS.items()], description='Measure')
    observed = w.FloatRangeSlider(min=55,max=110,value=(55,110),description='Observed °F')
    filter_observed = w.Checkbox(value=False,description='Filter running extreme')
    error = w.FloatSlider(min=0,max=15,value=0,step=.5,description='Min error °F')
    spread = w.FloatSlider(min=0,max=15,value=0,step=.5,description='Min NWP spread')
    filter_button = w.Button(description='Show spaghetti plots',button_style='primary')
    panel = w.Output()
    def redraw(_):
        view = plots.filter_scores(scores, start=date_range.value[0], end=date_range.value[1],
            season=None if season.value=='All' else season.value,
            model_family=None if family.value=='All' else family.value,
            regime=None if regime.value=='All' else regime.value,
            minimum_error=error.value or None, minimum_disagreement=spread.value or None,
            observed_range=observed.value if filter_observed.value else None)
        picked = [m for m in models if m in set(view.model)]
        if not picked:
            picked = view.model.drop_duplicates().head(4).tolist()
        with panel:
            clear_output(wait=True)
            if picked:
                show(plots.spaghetti(view, picked, metric.value))
            else:
                print('No forecasts match these filters.')
    filter_button.on_click(redraw)
    display(w.VBox([date_range,w.HBox([family,season,regime]),w.HBox([metric,error,spread]),
                   w.HBox([filter_observed,observed]),filter_button,panel]))
    """),
    code("""
    calibration = scores.loc[scores.model.isin(models) & scores.distribution_kind.ne('point')]
    show(px.histogram(calibration, x='pit', color='model', facet_col='model', facet_col_wrap=4,
        nbins=10, template='plotly_white', color_discrete_map={m:plots.color(m) for m in models},
        title='Randomized PIT across held-out dates'))
    nominal = [50, 80, 90, 95]
    reliability = probable.loc[probable.model.isin(models)].melt(id_vars='model',
        value_vars=[f'coverage_{p}' for p in nominal], var_name='interval', value_name='observed')
    reliability['nominal'] = reliability.interval.str.split('_').str[-1].astype(int) / 100
    fig = px.line(reliability.sort_values('nominal'), x='nominal', y='observed', color='model',
                  markers=True, template='plotly_white', color_discrete_map={m:plots.color(m) for m in models},
                  title='Interval coverage')
    fig.add_scatter(x=[.45,1], y=[.45,1], line=dict(color='black',dash='dash'), name='Nominal')
    show(fig)
    """),
    code("""
    tail_scores = []
    for model in ['ensemble_horizon_weighted','tcn_network','stgnn_nwp','chronos_network']:
        for date in scores.day.unique():
            forecast = plots.archived_day(run,date,model)
            for row in forecast.loc[forecast.available].itertuples():
                for threshold in (80,85,90,95):
                    outcomes = np.asarray(row.pmf_outcomes)
                    mass = np.asarray(row.pmf_probabilities)
                    prob = mass[outcomes >= threshold].sum()
                    actual = row.actual >= threshold
                    tail_scores.append((model,threshold,prob,actual,(prob-actual)**2))
    tail = pd.DataFrame(tail_scores, columns=['model','threshold','probability','observed','brier'])
    display(tail.groupby(['model','threshold']).agg(forecast_probability=('probability','mean'),
            realized_rate=('observed','mean'), brier=('brier','mean'), forecasts=('observed','size')))
    """),
    code("""
    paired = read('paired')
    cols = ['model_a','model_b','target_dates','forecast_count','mae_delta','mae_low','mae_high',
            'rmse_delta','rmse_low','rmse_high','crps_delta','crps_low','crps_high']
    display(paired.loc[paired.model_a.isin(models) & paired.model_b.isin(models), cols].head(18))
    display(read('stages').loc[lambda x: x.model.isin(models), ['model','stage','target_dates','mae','rmse','crps']])
    display(read('training').reindex(columns=['model','parameters','train_seconds','single_ms','batch_seconds',
        'distribution_seconds','rss_delta_mb','bytes']).dropna(subset=['train_seconds']).sort_values('single_ms').head(12))
    display(read('hindsight_oracle').describe())
    if (run / 'hourly_advantage.parquet').exists():
        display(read('hourly_advantage').loc[lambda x:x.model.isin(models) & x.reference.eq('raw_ifs_observed')])
    """),
    code("""
    for name in ['extended_max','history_max','finetune_max','chronos_15min_max']:
        path = root / name
        if (path / 'leaderboard.parquet').exists():
            extended = read('leaderboard', path)
            support = read('availability', path).groupby('model')[['available','expected']].sum()
            extended = extended.join(support.available.div(support.expected).rename('availability'), on='model')
            columns = ['model','target_dates','forecasts','availability','mae','rmse','crps','coverage_90']
            extended = extended.loc[extended.distribution_kind.ne('point')].sort_values('crps')
            if name == 'extended_max':
                display(extended.loc[extended.availability.ge(.98), columns].head(15))
                display(extended.loc[extended.availability.lt(.98), columns].head(12))
            else:
                display(extended[columns].head(15))
    """),
]

distribution = [
    md("""
    # Daily forecast distribution evolution

    Select a target, model, date and issuance to inspect saved probability distributions.
    The heatmap retains missing cutoffs as gaps. The line ending at the climate window endpoint
    shows the running extreme from eligible archived reports. The trajectory overlay uses
    separate verification temperatures and initialized weather forecasts.
    """), setup,
    code("""
    schedule = read('schedule')
    day = sorted(schedule.loc[schedule.split.eq('test'), 'day'].unique())[0]
    hist = plots.archived_day(run, day, 'chronos_network')
    if hist.empty or not hist.available.any():
        hist = plots.archived_day(run, day, 'lightgbm_network_matched')
    show(plots.distribution_heatmap(hist, settings['outcome_min'], settings['outcome_max']))
    show(plots.fan_chart(hist))
    """),
    code("""
    requested = [(-1,'10:00'),(-1,'18:00'),(0,'00:00'),(0,'06:00'),(0,'09:00'),
                 (0,'12:00'),(0,'15:00'),(0,'18:00')]
    cuts = schedule.loc[schedule.day.eq(day)].copy()
    local = cuts.issue_at.dt.tz_convert('America/New_York')
    cuts['key'] = list(zip((local.dt.tz_localize(None).dt.normalize() - pd.Timestamp(day)).dt.days, cuts.clock_et))
    for key in requested:
        stamp = cuts.loc[cuts.key.map(lambda item: item == key), 'issue_at']
        if len(stamp):
            show(plots.snapshots(run, day, ['seasonal_climatology','raw_ifs','stgnn_nwp','chronos_network'], stamp.iat[0]))
    selected = cuts.loc[cuts.clock_et.eq('09:00'), 'issue_at'].iat[0]
    show(plots.trajectory_plot(run, day, ['raw_ifs','raw_hrrr','chronos_network'], selected,
                               read('verified_trajectories'), settings, hist))
    revisions = read('scores').loc[lambda f: f.model.eq(hist.model.iat[0]) & f.day.eq(day)]
    show(px.bar(revisions, x='issue_at', y='revision', template='plotly_white',
                labels={'revision':'Forecast median revision (°F)'}, title='Signed revisions by issuance'))
    """),
    code("""
    import ipywidgets as w
    from IPython.display import display, clear_output
    suites = {}
    for suffix in ['primary_max','primary_min','extended_max','extended_min']:
        path = root / suffix
        if (path / 'manifest.json').exists():
            suites[suffix] = path
    experiment = w.Dropdown(options=list(suites), description='Target')
    date_widget = w.Dropdown(description='Date')
    model_widget = w.Dropdown(description='Model')
    issue_widget = w.Dropdown(description='Issuance')
    comparison = w.SelectMultiple(description='Compare')
    output = w.Output()
    def choose_suite(_=None):
        path = suites[experiment.value]
        ledger = read('schedule', path).loc[lambda d: d.split.eq('test')]
        date_widget.options = sorted(ledger.day.unique())
        metadata = read('training', path)
        model_widget.options = metadata.loc[metadata.available_predictions.gt(0), 'model'].tolist()
        comparison.options = model_widget.options
        choose_day()
    def choose_day(_=None):
        ledger = read('schedule', suites[experiment.value])
        dates = ledger.loc[ledger.day.eq(date_widget.value), 'issue_at']
        issue_widget.options = [(stamp.tz_convert('America/New_York').strftime('%b %d %H:%M %Z'), stamp) for stamp in dates]
    def render(_=None):
        path = suites[experiment.value]
        spec = json.loads((path/'manifest.json').read_text())['settings']
        rows = plots.archived_day(path, date_widget.value, model_widget.value)
        with output:
            clear_output(wait=True)
            if rows.empty:
                print('No archived data for this selection.')
                return
            show(plots.distribution_heatmap(rows, spec['outcome_min'], spec['outcome_max']))
            show(plots.fan_chart(rows))
            show(plots.snapshots(path, date_widget.value, [model_widget.value, *comparison.value], issue_widget.value))
            show(plots.trajectory_plot(path, date_widget.value, [model_widget.value, *comparison.value, 'raw_ifs'],
                issue_widget.value, read('verified_trajectories', path), spec, rows))
    choose_suite()
    experiment.observe(choose_suite, names='value')
    date_widget.observe(choose_day, names='value')
    button = w.Button(description='Show forecasts', button_style='primary')
    button.on_click(render)
    display(w.VBox([w.HBox([experiment,date_widget]), w.HBox([model_widget,issue_widget]), comparison,button,output]))
    """),
]

regimes = [
    md("""
    # Weather regimes and explainability

    The retrospective regime labels support diagnostic slicing. Front, sea-breeze and mixing
    classifications are station and NWP proxies. Regime weights use contemporaneous features
    only. SHAP summaries use held-out features. Graph weights represent information routing
    within the fitted network, and station omissions are evaluated on matching cutoffs.
    """), setup,
    code("""
    scores = read('scores')
    regime_run = root / 'extended_max'
    if not (regime_run / 'manifest.json').exists():
        regime_run = run
    regime = read('regime_scores', regime_run)
    if len(regime):
        counts = read('regimes', regime_run)
        dates = read('schedule', regime_run).loc[lambda f: f.split.eq('test'), 'day'].unique()
        display(counts.loc[counts.day.isin(dates)].drop(columns='day').sum().sort_values(ascending=False))
        ranked = regime.loc[~regime.model.str.contains('partial|_point|_omit_')]
        for stage in ['day_ahead','intraday','nowcast']:
            panel = ranked.loc[ranked.stage.eq(stage)].sort_values('crps')
            leaders = panel.groupby('regime').head(3)
            display(leaders[['regime','model','target_dates','crps','mae','rmse','crps_skill_stitched','coverage_90']].head(18))
        chosen = list(ranked.groupby('model').regime.nunique().nlargest(14).index)
        mesh = ranked.loc[ranked.model.isin(chosen)].pivot_table(index='regime', columns='model', values='crps')
        show(px.imshow(mesh, aspect='auto', color_continuous_scale='Teal', title='CRPS by regime and model'))
        mesh = ranked.loc[ranked.model.eq('seasonal_climatology') | ranked.model.str.contains('ensemble_equal')]
        horizon = mesh.pivot_table(index='regime', columns='stage', values='crps_skill_stitched')
        show(px.imshow(horizon, aspect='auto', color_continuous_scale='RdBu', color_continuous_midpoint=0,
                       title='CRPS skill against stitched NWP by regime and issuance stage'))
        if (regime_run / 'regime_intervals.parquet').exists():
            uncertainty = read('regime_intervals', regime_run)
            display(uncertainty.loc[lambda x: x.target_dates.ge(20)].head(18))
    """),
    code("""
    shap = read('shap')
    if len(shap):
        grouped = shap.groupby(['model','stage','group'], as_index=False).mean_abs_shap.sum()
        display(grouped.sort_values('mean_abs_shap', ascending=False).head(16))
        names = shap.groupby('feature').mean_abs_shap.mean().nlargest(20).index
        selected = shap.loc[shap.feature.isin(names)].groupby(['stage','feature'], as_index=False).mean_abs_shap.mean()
        show(px.bar(selected, x='mean_abs_shap', y='feature', color='stage', orientation='h',
                    template='plotly_white', title='Mean absolute SHAP by issuance stage'))
    if (run / 'shap_interactions.parquet').exists():
        pairs = read('shap_interactions')
        display(pairs.nlargest(16,'mean_abs_interaction'))
    base = scores.loc[scores.model.eq('xgboost_network_matched_residual_calibrated'),
                      ['day','issue_at','absolute_error']].rename(columns={'absolute_error':'network_error'})
    omitted = scores.loc[scores.model.str.contains('_omit_')].merge(base, on=['day','issue_at'])
    if len(omitted):
        omitted['added_error_f'] = omitted.absolute_error - omitted.network_error
        omitted['station'] = omitted.model.str.split('_').str[2]
        omitted['wind_sector'] = (omitted.KNYC__wind_from_deg.fillna(-45).floordiv(45) * 45).astype(int)
        display(omitted.groupby(['station','stage']).added_error_f.mean().unstack())
        display(omitted.groupby(['station','wind_sector']).added_error_f.mean().unstack())
    sensitivity = read('sensitivity')
    if len(sensitivity):
        display(sensitivity.assign(change=lambda x:x.median_change.abs())
            .groupby(['model','stage','group']).change.mean().sort_values(ascending=False).head(18))
    """),
    code("""
    attention = read('attention')
    sample = attention.loc[attention.model.eq('stgnn_dynamic') & attention.split.eq('test')]
    if len(sample):
        sample = sample.loc[sample.day.eq(sample.day.iat[-1])]
        weights = np.vstack(sample.weights.to_numpy()).T
        x = sample.issue_at.dt.tz_convert('America/New_York').dt.strftime('%m-%d %H:%M %Z')
        show(px.imshow(weights, x=x, y=sample.stations.iat[0], aspect='auto', color_continuous_scale='Teal',
                       title='Learned directed weights into KNYC on a held-out target date'))
    corr = read('correlations')
    base = corr.loc[corr.metric.eq('error') & corr.model_a.isin(models) & corr.model_b.isin(models)]
    show(px.imshow(base.pivot(index='model_a', columns='model_b', values='correlation'), aspect='auto',
        color_continuous_scale='RdBu', zmin=-1, zmax=1, title='Paired signed-error correlations'))
    pair = read('paired')
    pair = pair.loc[pair.model_a.isin(models) & pair.model_b.isin(models)]
    show(px.imshow(pair.pivot(index='model_a', columns='model_b', values='mae_win_rate'), aspect='auto',
        color_continuous_scale='RdBu', zmin=0, zmax=1, title='Paired MAE win rate'))
    display(scores.loc[scores.model.isin(models) & ~scores.diagnostic,
        ['model','day','checkpoint','median','actual','absolute_error','crps','regimes']].nlargest(12,'absolute_error'))
    """),
]

NOTEBOOKS = dict(zip(("03_model_training.ipynb", "04_cross_model_evaluation.ipynb",
                      "05_distribution_evolution.ipynb", "06_weather_regime_and_explainability.ipynb"),
                     (training, evaluation, distribution, regimes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", nargs="+", choices=list(NOTEBOOKS))
    args = parser.parse_args()
    for name in args.only or NOTEBOOKS:
        path = Path(name)
        notebook = nbf.v4.new_notebook(cells=NOTEBOOKS[name], metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        })
        if args.execute:
            manager = KernelManager(kernel_name="python3")
            manager.kernel_spec.argv[0] = sys.executable
            NotebookClient(notebook, km=manager, timeout=240).execute(cleanup_kc=True)
        nbf.write(notebook, path)
        print(f"{'Executed' if args.execute else 'Created'} {name}", flush=True)


if __name__ == "__main__":
    main()
